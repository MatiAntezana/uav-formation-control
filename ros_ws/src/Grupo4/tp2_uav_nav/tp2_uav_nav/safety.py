"""Mecanismos de seguridad y monitor de parada de emergencia (E-Stop).

Evalúa de manera continua las condiciones de riesgo exigidas en TP2:
1. Colisión de cualquier CF con la PARED virtual (fuera de la VENTANA).
2. Salida de cualquier CF fuera de los límites del ENTORNO.
3. Ausencia de pose de algún CF durante más de 0,2 s (watchdog).
4. Distancia entre cualquier par de CFs menor a 0,15 m.

Incluye además mecanismos adicionales configurables:
- Prevención de apilamiento vertical (efecto estela / downwash).
- Altura mínima de vuelo durante etapas de crucero.
- Parada de emergencia manual (tópico/servicio).
- Watchdog opcional sobre la transformación T_v.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config_model import TP2Config
from .geometry import (
    WallWindowGeometry,
    check_downwash_violation,
    is_within_environment,
    pairwise_distances,
)


class EmergencyCode(str, Enum):
    NONE = 'NONE'
    WALL_COLLISION = 'WALL_COLLISION'
    OUT_OF_BOUNDS = 'OUT_OF_BOUNDS'
    POSE_TIMEOUT = 'POSE_TIMEOUT'
    INTER_CF_COLLISION = 'INTER_CF_COLLISION'
    DOWNWASH_VIOLATION = 'DOWNWASH_VIOLATION'
    MIN_ALTITUDE_VIOLATION = 'MIN_ALTITUDE_VIOLATION'
    TV_TIMEOUT = 'TV_TIMEOUT'
    MANUAL_ESTOP = 'MANUAL_ESTOP'


@dataclass
class EmergencyEvent:
    """Descripción estructurada de una parada de emergencia."""

    triggered: bool = False
    code: EmergencyCode = EmergencyCode.NONE
    reason: str = ''
    timestamp: float = 0.0
    drones: Tuple[str, ...] = field(default_factory=tuple)

    def format_banner(self) -> str:
        if not self.triggered:
            return ''
        drones_str = ', '.join(self.drones) if self.drones else 'TODOS'
        return (
            '\n'
            '============================================================\n'
            f'  [PARADA DE EMERGENCIA ACTIVADA] ({self.code.value})\n'
            f'  Motivo: {self.reason}\n'
            f'  Aeronave(s): {drones_str} | t = {self.timestamp:.3f} s\n'
            '  Accion: Aterrizaje inmediato de TODAS las aeronaves.\n'
            '============================================================'
        )


class SafetyMonitor:
    """Supervisor determinístico y stateful de seguridad en vuelo."""

    def __init__(self, cfg: TP2Config) -> None:
        self.cfg = cfg
        self._event = EmergencyEvent()
        self._last_pose_time: Dict[str, float] = {}
        self._last_tv_time: Optional[float] = None
        self._armed: bool = False

    @property
    def triggered(self) -> bool:
        return self._event.triggered

    @property
    def event(self) -> EmergencyEvent:
        return self._event

    def arm(self, now: float, drone_names: List[str]) -> None:
        """Arma los watchdogs al iniciar la misión o al recibir las primeras poses."""
        self._armed = True
        for name in drone_names:
            self._last_pose_time.setdefault(name, now)
        if self._last_tv_time is None:
            self._last_tv_time = now

    def reset(self) -> None:
        """Reinicia el estado de emergencia (solo usar con aeronaves en tierra)."""
        self._event = EmergencyEvent()
        self._last_pose_time.clear()
        self._last_tv_time = None
        self._armed = False

    def register_pose(self, drone_name: str, timestamp: float) -> None:
        self._last_pose_time[drone_name] = float(timestamp)

    def register_wall_transform(self, timestamp: float) -> None:
        self._last_tv_time = float(timestamp)

    def trigger_manual(self, reason: str, now: float) -> EmergencyEvent:
        return self._latch(
            EmergencyCode.MANUAL_ESTOP,
            f'Parada manual solicitada: {reason}',
            now,
            tuple(self.cfg.mission.active_drones),
        )

    def _latch(
        self,
        code: EmergencyCode,
        reason: str,
        now: float,
        drones: Tuple[str, ...],
    ) -> EmergencyEvent:
        if not self._event.triggered:
            self._event = EmergencyEvent(
                triggered=True,
                code=code,
                reason=reason,
                timestamp=float(now),
                drones=drones,
            )
        return self._event

    def check(
        self,
        now: float,
        positions: Dict[str, np.ndarray],
        wall: Optional[WallWindowGeometry],
        enforce_min_altitude: bool = False,
        expected_drones: Optional[List[str]] = None,
        altitude_drones: Optional[List[str]] = None,
    ) -> EmergencyEvent:
        """Ejecuta todas las comprobaciones de seguridad en orden de prioridad.

        Una vez disparada, la parada de emergencia queda enclavada (latched) hasta
        llamar explícitamente a `reset()`.
        """
        if self._event.triggered:
            return self._event

        drones = expected_drones if expected_drones is not None else self.cfg.mission.active_drones
        safety_cfg = self.cfg.safety
        env_cfg = self.cfg.environment

        # 1. Watchdog de pérdida de pose (> 0.20 s)
        if self._armed:
            for name in drones:
                last_t = self._last_pose_time.get(name)
                if last_t is None:
                    return self._latch(
                        EmergencyCode.POSE_TIMEOUT,
                        f'No se recibio pose inicial de {name}.',
                        now,
                        (name,),
                    )
                age = float(now - last_t)
                if age > safety_cfg.pose_timeout_sec:
                    return self._latch(
                        EmergencyCode.POSE_TIMEOUT,
                        (
                            f'Sin registro de pose de {name} durante {age:.3f} s '
                            f'(limite {safety_cfg.pose_timeout_sec:.2f} s).'
                        ),
                        now,
                        (name,),
                    )

            if safety_cfg.tv_timeout_sec > 0.0 and self._last_tv_time is not None:
                tv_age = float(now - self._last_tv_time)
                if tv_age > safety_cfg.tv_timeout_sec:
                    return self._latch(
                        EmergencyCode.TV_TIMEOUT,
                        (
                            f'Sin actualizacion de T_v durante {tv_age:.3f} s '
                            f'(limite {safety_cfg.tv_timeout_sec:.2f} s).'
                        ),
                        now,
                        tuple(drones),
                    )

        active_positions = {n: positions[n] for n in drones if n in positions}

        # 2. Límites del ENTORNO
        for name, pos in active_positions.items():
            if not is_within_environment(pos, env_cfg, margin=0.0):
                return self._latch(
                    EmergencyCode.OUT_OF_BOUNDS,
                    (
                        f'{name} salio del ENTORNO en p=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m; '
                        f'limites X=[{env_cfg.x_min},{env_cfg.x_max}], '
                        f'Y=[{env_cfg.y_min},{env_cfg.y_max}], '
                        f'Z=[{env_cfg.z_min},{env_cfg.z_max}].'
                    ),
                    now,
                    (name,),
                )

        # 3. Colisión con la PARED (fuera de la VENTANA)
        if wall is not None:
            for name, pos in active_positions.items():
                if wall.collides_with_wall(pos, extra_margin=safety_cfg.wall_collision_margin):
                    s = wall.signed_distance(pos)
                    r = wall.radial_distance_to_window(pos)
                    return self._latch(
                        EmergencyCode.WALL_COLLISION,
                        (
                            f'{name} colisiono con la PARED en p=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m '
                            f'(|s|={abs(s):.3f} m, r_ventana={r:.3f} m >= r_v={wall.window_radius:.3f} m).'
                        ),
                        now,
                        (name,),
                    )

        # 4. Distancia mínima entre CF (< 0.15 m)
        for ni, nj, dist in pairwise_distances(active_positions):
            if dist < safety_cfg.min_inter_cf_distance:
                return self._latch(
                    EmergencyCode.INTER_CF_COLLISION,
                    (
                        f'Distancia critica entre {ni} y {nj}: {dist:.3f} m '
                        f'< {safety_cfg.min_inter_cf_distance:.2f} m.'
                    ),
                    now,
                    (ni, nj),
                )

        # 5. Mecanismo adicional: efecto estela del rotor (downwash)
        if safety_cfg.check_downwash and len(active_positions) >= 2:
            dw = check_downwash_violation(
                active_positions,
                xy_radius=safety_cfg.downwash_xy_radius,
                z_delta=safety_cfg.downwash_z_delta,
            )
            if dw:
                upper, lower, dxy, dz = dw[0]
                return self._latch(
                    EmergencyCode.DOWNWASH_VIOLATION,
                    (
                        f'Riesgo de estela del rotor (downwash): {lower} debajo de {upper} '
                        f'(d_xy={dxy:.3f} m < {safety_cfg.downwash_xy_radius:.2f} m, dz={dz:.3f} m).'
                    ),
                    now,
                    (upper, lower),
                )

        # 6. Mecanismo adicional: altura mínima en vuelo de crucero
        if enforce_min_altitude and safety_cfg.check_min_altitude_in_cruise:
            z_limit = self.cfg.mission.min_flight_altitude - safety_cfg.min_altitude_margin
            alt_set = set(altitude_drones) if altitude_drones is not None else set(active_positions.keys())
            for name, pos in active_positions.items():
                if name not in alt_set:
                    continue
                if pos[2] < z_limit:
                    return self._latch(
                        EmergencyCode.MIN_ALTITUDE_VIOLATION,
                        (
                            f'{name} descendio por debajo de la altura minima de vuelo: '
                            f'z={pos[2]:.3f} m < {z_limit:.2f} m.'
                        ),
                        now,
                        (name,),
                    )

        return self._event
