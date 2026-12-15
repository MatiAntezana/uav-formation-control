"""Seguidor sincronizado en formación con avance regulado y consenso entre pares."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .config_model import TP2Config
from .geometry import clamp_to_environment, pairwise_distances
from .planner import MissionPlan, MissionStage, MissionStep


@dataclass
class DroneCommand:
    """Consigna de control agnóstica al backend Crazyflie."""

    name: str
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: float = 0.0
    action: str = 'setpoint'  # 'setpoint', 'takeoff', 'takeoff_wait', 'land', 'land_wait', 'emergency_land'
    step_duration: float = 0.0
    target_z: float = 0.0
    active: bool = True


@dataclass
class FollowerOutput:
    """Salida de un ciclo del seguidor de trayectorias."""

    stage: MissionStage
    step_index: int
    total_steps: int
    step_progress: float
    in_formation: bool
    enforce_min_altitude: bool
    dwell_elapsed: float
    completed: bool
    commands: Dict[str, DroneCommand] = field(default_factory=dict)
    references: Dict[str, np.ndarray] = field(default_factory=dict)
    active_drones: List[str] = field(default_factory=list)
    altitude_drones: List[str] = field(default_factory=list)


class FormationFollower:
    """Ejecutor de un MissionPlan con sincronización multi-UAV."""

    def __init__(self, cfg: TP2Config, plan: MissionPlan) -> None:
        self.cfg = cfg
        self.plan = plan
        self.step_idx: int = 0
        self.s: float = 0.0
        self.dwell_elapsed: float = 0.0
        self.completed: bool = False
        self.emergency_active: bool = False
        self._step_started: bool = False

    @property
    def current_step(self) -> Optional[MissionStep]:
        if self.completed or self.step_idx >= len(self.plan.steps):
            return None
        return self.plan.steps[self.step_idx]

    @property
    def current_stage(self) -> MissionStage:
        if self.emergency_active:
            return MissionStage.EMERGENCY_LAND
        if self.completed:
            return MissionStage.DONE
        step = self.current_step
        return step.stage if step is not None else MissionStage.DONE

    def trigger_emergency(self) -> None:
        self.emergency_active = True

    def step(self, dt: float, positions: Dict[str, np.ndarray]) -> FollowerOutput:
        """Ejecuta un paso de control de duración dt con las poses medidas actuales."""
        names = self.plan.drone_names
        if self.emergency_active:
            cmds: Dict[str, DroneCommand] = {}
            refs: Dict[str, np.ndarray] = {}
            for name in names:
                p = positions.get(name, self.plan.origins[name]).copy()
                ground_z = float(self.plan.origins[name][2])
                p_land = p.copy()
                p_land[2] = ground_z
                vz = (
                    -abs(self.cfg.control.landing_speed)
                    if p[2] > ground_z + self.cfg.mission.landing_z_threshold
                    else 0.0
                )
                cmds[name] = DroneCommand(
                    name=name,
                    position=p_land,
                    velocity=np.array([0.0, 0.0, vz], dtype=float),
                    acceleration=np.zeros(3, dtype=float),
                    action='emergency_land',
                    target_z=ground_z,
                    active=True,
                )
                refs[name] = p_land
            return FollowerOutput(
                stage=MissionStage.EMERGENCY_LAND,
                step_index=self.step_idx,
                total_steps=len(self.plan.steps),
                step_progress=self.s,
                in_formation=False,
                enforce_min_altitude=False,
                dwell_elapsed=0.0,
                completed=False,
                commands=cmds,
                references=refs,
            )

        if self.completed or self.step_idx >= len(self.plan.steps):
            self.completed = True
            cmds = {
                name: DroneCommand(
                    name=name,
                    position=self.plan.origins[name].copy(),
                    velocity=np.zeros(3, dtype=float),
                    acceleration=np.zeros(3, dtype=float),
                    action='land',
                    target_z=float(self.plan.origins[name][2]),
                    active=False,
                )
                for name in names
            }
            return FollowerOutput(
                stage=MissionStage.DONE,
                step_index=len(self.plan.steps),
                total_steps=len(self.plan.steps),
                step_progress=1.0,
                in_formation=False,
                enforce_min_altitude=False,
                dwell_elapsed=0.0,
                completed=True,
                commands=cmds,
                references={name: self.plan.origins[name].copy() for name in names},
            )

        cur = self.plan.steps[self.step_idx]
        ctrl = self.cfg.control
        active_names = cur.get_active_drones()
        active_set = set(active_names)
        altitude_names = cur.get_altitude_drones()

        # Evaluamos referencia en el progreso actual s
        ref_pos, ref_vel, ref_acc = cur.evaluate(self.s)

        if ctrl.open_loop:
            return self._step_open_loop(dt, cur, active_names, active_set, altitude_names)

        # Error máximo de seguimiento entre los drones activos en este paso
        max_err = 0.0
        for name in active_names:
            if name in positions:
                err = float(np.linalg.norm(ref_pos[name] - positions[name]))
                if err > max_err:
                    max_err = err

        # Avance sincronizado del progreso s in [0, 1]
        # Solo frenamos el reloj virtual cuando hay formacion activa o error muy alto;
        # en pasos individuales (ej. cruce por ventana) evitamos tirones de stop-and-go.
        if self.s < 1.0:
            if cur.in_formation:
                excess_err = max(0.0, max_err - max(ctrl.sync_deadband, 0.025))
                sync_scale = 1.0 / (1.0 + min(ctrl.k_sync, 6.0) * excess_err)
            else:
                excess_err = max(0.0, max_err - 0.12)
                sync_scale = 1.0 / (1.0 + 3.0 * excess_err)
            ds = (dt / max(cur.duration, 1e-6)) * sync_scale
            self.s = min(1.0, self.s + ds)
            ref_pos, ref_vel, ref_acc = cur.evaluate(self.s)
        else:
            sync_scale = 0.0

        # Cálculo de comandos en lazo cerrado
        v_limit = ctrl.formation_max_velocity if cur.in_formation else ctrl.max_velocity
        if cur.is_takeoff:
            v_limit = max(ctrl.takeoff_speed, 0.25)
        elif cur.is_landing:
            v_limit = max(ctrl.landing_speed, 0.25)

        commands: Dict[str, DroneCommand] = {}
        for name in names:
            if name not in active_set:
                # Dron esperando en tierra para incorporarse en una ronda posterior
                commands[name] = DroneCommand(
                    name=name,
                    position=ref_pos[name].copy(),
                    velocity=np.zeros(3, dtype=float),
                    acceleration=np.zeros(3, dtype=float),
                    yaw=0.0,
                    action='land',
                    target_z=float(ref_pos[name][2]),
                    active=False,
                )
                continue

            p_meas = positions.get(name, ref_pos[name])
            pos_err = ref_pos[name] - p_meas
            v_ff = ref_vel[name] * sync_scale if self.s < 1.0 else np.zeros(3, dtype=float)
            v_cmd = v_ff + ctrl.kp_pos * pos_err

            # Término de consenso inter-CF solo durante vuelo en formación entre drones activos
            if cur.in_formation and len(active_names) >= 2 and name in cur.formation_offsets:
                consensus = np.zeros(3, dtype=float)
                oi = cur.formation_offsets[name]
                for other in active_names:
                    if other == name or other not in positions or other not in cur.formation_offsets:
                        continue
                    oj = cur.formation_offsets[other]
                    actual_rel = positions[other] - p_meas
                    desired_rel = oj - oi
                    consensus += (actual_rel - desired_rel)
                v_cmd = v_cmd + (ctrl.k_formation / max(len(active_names) - 1, 1)) * consensus

            speed = float(np.linalg.norm(v_cmd))
            if speed > v_limit:
                v_cmd = v_cmd * (v_limit / speed)

            # Setpoint de posición corregido (para backends de posición / go_to)
            p_set = p_meas + v_cmd * ctrl.position_lookahead_dt
            z_lo = (
                self.cfg.mission.min_flight_altitude
                if name in altitude_names
                else self.cfg.environment.z_min
            )
            p_set = clamp_to_environment(p_set, self.cfg.environment, margin=0.02, z_min_override=z_lo)

            is_climbing = cur.is_takeoff and (
                float(cur.end_positions[name][2]) - float(cur.start_positions[name][2]) > 0.05
            )
            is_descending = cur.is_landing and (
                float(cur.start_positions[name][2]) - float(cur.end_positions[name][2]) > 0.05
            )
            action = 'setpoint'
            if is_climbing:
                action = 'takeoff' if not self._step_started else 'takeoff_wait'
            elif is_descending:
                action = 'land' if not self._step_started else 'land_wait'

            commands[name] = DroneCommand(
                name=name,
                position=p_set if ctrl.control_mode in ('position', 'go_to') else ref_pos[name].copy(),
                velocity=v_cmd,
                acceleration=ref_acc[name] * (sync_scale * sync_scale),
                yaw=0.0,
                action=action,
                step_duration=float(cur.duration),
                target_z=float(cur.end_positions[name][2]),
                active=True,
            )

        self._step_started = True

        # Condición de finalización del paso actual (evaluada sobre drones activos)
        reported_dwell = self.dwell_elapsed
        if self.s >= 1.0:
            if cur.is_landing:
                all_arrived = all(
                    positions.get(n, cur.end_positions[n])[2]
                    <= float(cur.end_positions[n][2]) + self.cfg.mission.landing_z_threshold
                    for n in active_names
                )
            elif cur.is_takeoff:
                tol = self.cfg.mission.position_tolerance
                z_min = self.cfg.mission.min_flight_altitude
                all_arrived = all(
                    float(np.linalg.norm(cur.end_positions[n] - positions.get(n, cur.end_positions[n]))) <= tol
                    and positions.get(n, cur.end_positions[n])[2] >= z_min
                    for n in active_names
                )
            else:
                tol = self.cfg.mission.position_tolerance
                next_step = (
                    self.plan.steps[self.step_idx + 1]
                    if (self.step_idx + 1) < len(self.plan.steps)
                    else None
                )
                entering_formation = (
                    next_step is not None and next_step.in_formation and not cur.in_formation
                )
                is_precise_stop = (
                    cur.dwell_time > 0.0
                    or next_step is None
                    or next_step.is_landing
                    or next_step.is_takeoff
                    or next_step.stage == MissionStage.DWELL_TARGET
                )
                if entering_formation:
                    eff_tol = min(tol, 0.018)
                elif is_precise_stop:
                    eff_tol = tol
                else:
                    eff_tol = max(tol, 0.055)
                all_arrived = all(
                    float(np.linalg.norm(cur.end_positions[n] - positions.get(n, cur.end_positions[n]))) <= eff_tol
                    for n in active_names
                )
                if all_arrived and entering_formation and len(active_names) >= 2:
                    fcfg = self.cfg.formation
                    margin = 0.008
                    all_arrived = all(
                        (fcfg.min_distance + margin) <= d <= (fcfg.max_distance - margin)
                        for _, _, d in pairwise_distances({n: positions.get(n, cur.end_positions[n]) for n in active_names})
                    )

            if all_arrived:
                if cur.dwell_time > 0.0:
                    self.dwell_elapsed += dt
                    reported_dwell = self.dwell_elapsed
                    if self.dwell_elapsed >= cur.dwell_time:
                        self._advance_step()
                else:
                    self._advance_step()
            elif cur.dwell_time > 0.0 and cur.stage == MissionStage.DWELL_TARGET:
                # Exigir estabilidad continua en el OBJETIVO durante los 2 segundos
                self.dwell_elapsed = 0.0
                reported_dwell = 0.0

        return FollowerOutput(
            stage=cur.stage if not self.completed else MissionStage.DONE,
            step_index=self.step_idx,
            total_steps=len(self.plan.steps),
            step_progress=self.s,
            in_formation=cur.in_formation and not self.completed,
            enforce_min_altitude=cur.enforce_min_altitude and not self.completed,
            dwell_elapsed=reported_dwell,
            completed=self.completed,
            commands=commands,
            references={n: ref_pos[n].copy() for n in names},
            active_drones=active_names,
            altitude_drones=altitude_names,
        )

    def _step_open_loop(
        self,
        dt: float,
        cur: MissionStep,
        active_names: List[str],
        active_set: set,
        altitude_names: List[str],
    ) -> FollowerOutput:
        """Ejecuta un paso en lazo abierto: avanza s por tiempo y envia referencias directas."""
        names = self.plan.drone_names
        ctrl = self.cfg.control

        if self.s < 1.0:
            ds = dt / max(cur.duration, 1e-6)
            self.s = min(1.0, self.s + ds)
            moving = True
        else:
            moving = False

        ref_pos, ref_vel, ref_acc = cur.evaluate(self.s)

        v_limit = ctrl.formation_max_velocity if cur.in_formation else ctrl.max_velocity
        if cur.is_takeoff:
            v_limit = max(ctrl.takeoff_speed, 0.25)
        elif cur.is_landing:
            v_limit = max(ctrl.landing_speed, 0.25)

        commands: Dict[str, DroneCommand] = {}
        for name in names:
            if name not in active_set:
                commands[name] = DroneCommand(
                    name=name,
                    position=ref_pos[name].copy(),
                    velocity=np.zeros(3, dtype=float),
                    acceleration=np.zeros(3, dtype=float),
                    yaw=0.0,
                    action='land',
                    target_z=float(ref_pos[name][2]),
                    active=False,
                )
                continue

            z_lo = (
                self.cfg.mission.min_flight_altitude
                if name in altitude_names
                else self.cfg.environment.z_min
            )
            p_ref = clamp_to_environment(
                ref_pos[name], self.cfg.environment, margin=0.02, z_min_override=z_lo
            )
            v_ref = ref_vel[name].copy() if moving else np.zeros(3, dtype=float)
            spd = float(np.linalg.norm(v_ref))
            if spd > v_limit:
                v_ref = v_ref * (v_limit / spd)
            a_ref = ref_acc[name].copy() if moving else np.zeros(3, dtype=float)

            is_climbing = cur.is_takeoff and (
                float(cur.end_positions[name][2]) - float(cur.start_positions[name][2]) > 0.05
            )
            is_descending = cur.is_landing and (
                float(cur.start_positions[name][2]) - float(cur.end_positions[name][2]) > 0.05
            )
            action = 'setpoint'
            if is_climbing:
                action = 'takeoff' if not self._step_started else 'takeoff_wait'
            elif is_descending:
                action = 'land' if not self._step_started else 'land_wait'

            commands[name] = DroneCommand(
                name=name,
                position=p_ref,
                velocity=v_ref,
                acceleration=a_ref,
                yaw=0.0,
                action=action,
                step_duration=float(cur.duration),
                target_z=float(cur.end_positions[name][2]),
                active=True,
            )

        self._step_started = True

        # Transicion de etapa solo por tiempo (con breve asentamiento antes de formacion/despegue/aterrizaje)
        reported_dwell = self.dwell_elapsed if cur.dwell_time > 0.0 else 0.0
        if self.s >= 1.0:
            next_step = (
                self.plan.steps[self.step_idx + 1]
                if (self.step_idx + 1) < len(self.plan.steps)
                else None
            )
            entering_formation = (
                next_step is not None and next_step.in_formation and not cur.in_formation
            )
            if cur.dwell_time > 0.0:
                hold_time = cur.dwell_time
            elif entering_formation or cur.is_takeoff or cur.is_landing:
                hold_time = max(0.0, float(ctrl.open_loop_settle_time))
            else:
                hold_time = 0.0

            if hold_time > 0.0:
                self.dwell_elapsed += dt
                if cur.dwell_time > 0.0:
                    reported_dwell = self.dwell_elapsed
                if self.dwell_elapsed >= hold_time:
                    self._advance_step()
            else:
                self._advance_step()

        return FollowerOutput(
            stage=cur.stage if not self.completed else MissionStage.DONE,
            step_index=self.step_idx,
            total_steps=len(self.plan.steps),
            step_progress=self.s,
            in_formation=cur.in_formation and not self.completed,
            enforce_min_altitude=cur.enforce_min_altitude and not self.completed,
            dwell_elapsed=reported_dwell,
            completed=self.completed,
            commands=commands,
            references={n: ref_pos[n].copy() for n in names},
            active_drones=active_names,
            altitude_drones=altitude_names,
        )

    def _advance_step(self) -> None:
        self.step_idx += 1
        self.s = 0.0
        self.dwell_elapsed = 0.0
        self._step_started = False
        if self.step_idx >= len(self.plan.steps):
            self.completed = True
