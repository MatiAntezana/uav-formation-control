"""Planificador de misión y generador de trayectorias 3D unificado (Path-Velocity C^2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config_model import TP2Config
from .geometry import (
    WallWindowGeometry,
    check_segment_wall_clearance,
    clamp_to_environment,
    default_ground_origins,
    formation_circumradius,
    formation_normal_extent,
    formation_offsets,
    is_within_environment,
    optimal_slot_assignment,
    segment_to_segment_min_distance,
)
from .trajectories import (
    DEFAULT_RAMP_FRACTION,
    ArcLengthPath,
    compute_min_duration,
    compute_step_dynamics,
    evaluate_path_at_progress,
    recommended_blend_radius,
)


class MissionStage(str, Enum):
    IDLE = 'IDLE'
    TAKEOFF = 'TAKEOFF'
    FORM_UP = 'FORM_UP'
    CRUISE_OUT_1 = 'CRUISE_OUT_1'
    UNFORM_OUT = 'UNFORM_OUT'
    WINDOW_CROSS_OUT = 'WINDOW_CROSS_OUT'
    REFORM_OUT = 'REFORM_OUT'
    CRUISE_OUT_2 = 'CRUISE_OUT_2'
    DWELL_TARGET = 'DWELL_TARGET'
    CRUISE_RET_1 = 'CRUISE_RET_1'
    UNFORM_RET = 'UNFORM_RET'
    WINDOW_CROSS_RET = 'WINDOW_CROSS_RET'
    REFORM_RET = 'REFORM_RET'
    CRUISE_RET_2 = 'CRUISE_RET_2'
    BREAK_FOR_LAND = 'BREAK_FOR_LAND'
    LAND = 'LAND'
    DONE = 'DONE'
    EMERGENCY_LAND = 'EMERGENCY_LAND'


@dataclass
class MissionStep:
    """Paso de misión con formulación unificada Path-Velocity C^2."""

    stage: MissionStage
    description: str
    start_positions: Dict[str, np.ndarray]
    end_positions: Dict[str, np.ndarray]
    duration: float
    in_formation: bool = False
    formation_offsets: Dict[str, np.ndarray] = field(default_factory=dict)
    dwell_time: float = 0.0
    enforce_min_altitude: bool = True
    is_takeoff: bool = False
    is_landing: bool = False
    active_drones: Optional[List[str]] = None
    altitude_drones: Optional[List[str]] = None
    waypoints: Optional[Dict[str, List[np.ndarray]]] = None
    blend_radius: float = 0.18
    ramp_fraction: float = DEFAULT_RAMP_FRACTION
    arc_slices: Optional[Dict[str, Tuple[float, float]]] = None
    _cached_paths: Optional[Dict[str, ArcLengthPath]] = field(default=None, init=False, repr=False, compare=False)

    def get_active_drones(self) -> List[str]:
        if self.active_drones is not None:
            return list(self.active_drones)
        return list(self.start_positions.keys())

    def get_altitude_drones(self) -> List[str]:
        if self.altitude_drones is not None:
            return list(self.altitude_drones)
        return self.get_active_drones() if self.enforce_min_altitude else []

    def get_paths(self) -> Dict[str, ArcLengthPath]:
        """Construye y cachea los caminos ArcLengthPath por dron."""
        if self._cached_paths is None:
            built: Dict[str, ArcLengthPath] = {}
            for name, p0 in self.start_positions.items():
                if self.waypoints and name in self.waypoints and len(self.waypoints[name]) >= 2:
                    pts = self.waypoints[name]
                else:
                    pts = [p0, self.end_positions[name]]
                built[name] = ArcLengthPath(pts, blend_radius=self.blend_radius)
            self._cached_paths = built
        return self._cached_paths

    def evaluate(self, s: float) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Evalúa posición, velocidad y aceleración reales en progreso s in [0, 1]."""
        paths = self.get_paths()
        pos: Dict[str, np.ndarray] = {}
        vel: Dict[str, np.ndarray] = {}
        acc: Dict[str, np.ndarray] = {}
        for name, path in paths.items():
            sl = self.arc_slices.get(name) if self.arc_slices else None
            p, v, a = evaluate_path_at_progress(
                path,
                s=s,
                duration=self.duration,
                ramp=self.ramp_fraction,
                arc_slice=sl,
            )
            pos[name] = p
            vel[name] = v
            acc[name] = a
        return pos, vel, acc


@dataclass
class MissionPlan:
    """Plan completo de misión con metadatos geométricos y de tiempo."""

    drone_names: List[str]
    origins: Dict[str, np.ndarray]
    target_centroid: np.ndarray
    wall: WallWindowGeometry
    crosses_wall: bool
    steps: List[MissionStep]

    @property
    def total_duration(self) -> float:
        """Duración nominal total de la misión (movimiento + permanencias) [s]."""
        return float(sum(st.duration + st.dwell_time for st in self.steps))

    def max_dynamics(self, samples_per_step: int = 41) -> Tuple[float, float]:
        """Devuelve (velocidad_max [m/s], aceleracion_max [m/s^2]) sobre todo el plan."""
        max_v = 0.0
        max_a = 0.0
        for st in self.steps:
            v_s, a_s = compute_step_dynamics(
                st.get_paths(),
                duration=st.duration,
                ramp=st.ramp_fraction,
                arc_slices=st.arc_slices,
                samples=samples_per_step,
            )
            max_v = max(max_v, v_s)
            max_a = max(max_a, a_s)
        return max_v, max_a

    def scale_to_target_duration(self, target_duration: float) -> None:
        """Escala uniformemente los pasos de movimiento si target_duration > total_duration.

        Como v ~ 1/T y a ~ 1/T^2, escalar T por alpha >= 1 siempre mantiene ||v|| <= v_max
        y ||a|| <= a_max, logrando llegada exacta en el tiempo pedido.
        """
        if target_duration <= 0.0:
            return
        min_total = self.total_duration
        if target_duration <= min_total + 1e-6:
            return
        dwell_total = float(sum(st.dwell_time for st in self.steps))
        move_total = float(sum(st.duration for st in self.steps if st.dwell_time <= 0.0 or st.duration > 0.1))
        if move_total <= 1e-6:
            return
        extra = target_duration - min_total
        scale = 1.0 + extra / move_total
        for st in self.steps:
            if st.dwell_time <= 0.0 or st.duration > 0.1:
                st.duration = float(st.duration * scale)

    def sample_paths(self, points_per_step: int = 12) -> Dict[str, List[np.ndarray]]:
        """Muestrea las trayectorias planeadas por dron (útil para RViz2 y gráficos)."""
        paths: Dict[str, List[np.ndarray]] = {n: [] for n in self.drone_names}
        for step in self.steps:
            for s in np.linspace(0.0, 1.0, points_per_step):
                p, _, _ = step.evaluate(float(s))
                for n in self.drone_names:
                    paths[n].append(p[n].copy())
        return paths


def _build_step(
    stage: MissionStage,
    description: str,
    start_positions: Dict[str, np.ndarray],
    end_positions: Dict[str, np.ndarray],
    v_max: float,
    a_max: float,
    *,
    in_formation: bool = False,
    formation_offsets: Optional[Dict[str, np.ndarray]] = None,
    dwell_time: float = 0.0,
    enforce_min_altitude: bool = True,
    is_takeoff: bool = False,
    is_landing: bool = False,
    active_drones: Optional[List[str]] = None,
    altitude_drones: Optional[List[str]] = None,
    waypoints: Optional[Dict[str, List[np.ndarray]]] = None,
    blend_radius: Optional[float] = None,
    ramp_fraction: float = DEFAULT_RAMP_FRACTION,
    arc_slices: Optional[Dict[str, Tuple[float, float]]] = None,
    min_duration: float = 0.25,
) -> MissionStep:
    """Crea un MissionStep con duración calculada automáticamente para respetar v_max y a_max."""
    eff_radius = (
        recommended_blend_radius(v_max, a_max)
        if blend_radius is None
        else float(blend_radius)
    )
    step = MissionStep(
        stage=stage,
        description=description,
        start_positions={k: v.copy() for k, v in start_positions.items()},
        end_positions={k: v.copy() for k, v in end_positions.items()},
        duration=min_duration,
        in_formation=in_formation,
        formation_offsets={k: v.copy() for k, v in (formation_offsets or {}).items()},
        dwell_time=float(dwell_time),
        enforce_min_altitude=enforce_min_altitude,
        is_takeoff=is_takeoff,
        is_landing=is_landing,
        active_drones=list(active_drones) if active_drones is not None else None,
        altitude_drones=list(altitude_drones) if altitude_drones is not None else None,
        waypoints=(
            {k: [p.copy() for p in pts] for k, pts in waypoints.items()}
            if waypoints is not None
            else None
        ),
        blend_radius=eff_radius,
        ramp_fraction=ramp_fraction,
        arc_slices=dict(arc_slices) if arc_slices is not None else None,
    )
    step.duration = compute_min_duration(
        step.get_paths(),
        v_max=v_max,
        a_max=a_max,
        ramp=ramp_fraction,
        arc_slices=step.arc_slices,
        min_duration=min_duration,
    )
    return step


class MissionPlanner:
    """Planificador geométrico y generador de trayectorias 3D para Niveles 1, 2 y 3."""

    def __init__(self, cfg: TP2Config) -> None:
        self.cfg = cfg

    def resolve_origins(
        self,
        wall: WallWindowGeometry,
        measured_poses: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """Determina las posiciones de ORIGEN de cada dron según configuración o poses iniciales."""
        names = self.cfg.mission.active_drones
        if self.cfg.mission.use_initial_pose_as_origin and measured_poses:
            out: Dict[str, np.ndarray] = {}
            for name in names:
                if name not in measured_poses:
                    raise ValueError(f'Falta pose inicial de {name} para fijar ORIGEN.')
                p = np.asarray(measured_poses[name], dtype=float).reshape(3).copy()
                # Preserva la altura real del pad en piso (ej. z0 ~ 0.06 m) acotada a [z_min, z_min + 0.25]
                p[2] = float(np.clip(p[2], self.cfg.environment.z_min, self.cfg.environment.z_min + 0.25))
                out[name] = p
            return out

        if self.cfg.mission.origins and len(self.cfg.mission.origins) >= len(names):
            out = {}
            for name, orig in zip(names, self.cfg.mission.origins):
                p = np.asarray(orig, dtype=float).reshape(3).copy()
                p[2] = self.cfg.environment.z_min
                out[name] = p
            return out

        return default_ground_origins(
            drone_names=names,
            centroid=self.cfg.mission.origin_centroid,
            spacing=self.cfg.mission.ground_spacing,
            wall=wall,
            env=self.cfg.environment,
        )

    def resolve_target_centroid(self) -> np.ndarray:
        """Determina el centroide de OBJETIVO (desde centroid explícito o promedio de targets)."""
        names = self.cfg.mission.active_drones
        if self.cfg.mission.targets and len(self.cfg.mission.targets) >= len(names):
            pts = np.array([self.cfg.mission.targets[i] for i in range(len(names))], dtype=float)
            c = np.mean(pts, axis=0)
        else:
            c = np.asarray(self.cfg.mission.target_centroid, dtype=float).reshape(3).copy()
        c[2] = max(c[2], self.cfg.mission.min_flight_altitude)
        return c

    def _safe_formation_centroid(
        self,
        desired: np.ndarray,
        sector_sign: int,
        wall: WallWindowGeometry,
        r_form: float,
        r_form_n: Optional[float] = None,
    ) -> np.ndarray:
        """Ajusta un centroide para que TODOS los slots de formación respeten ENTORNO y D_P."""
        env = self.cfg.environment
        xy_margin = env.planning_margin + r_form
        z_margin = env.planning_margin
        z_min_fly = max(self.cfg.mission.min_flight_altitude, env.z_min + z_margin)
        z_max_fly = env.z_max - z_margin

        def _clamp_3d(pt: np.ndarray) -> np.ndarray:
            out = np.asarray(pt, dtype=float).reshape(3).copy()
            out[0] = float(np.clip(out[0], env.x_min + xy_margin, env.x_max - xy_margin))
            out[1] = float(np.clip(out[1], env.y_min + xy_margin, env.y_max - xy_margin))
            out[2] = float(np.clip(out[2], z_min_fly, z_max_fly))
            return out

        c = _clamp_3d(desired)
        ext_n = r_form if r_form_n is None else r_form_n
        required_standoff = wall.planning_standoff + ext_n + 0.02
        s = wall.signed_distance(c)
        if sector_sign * s < required_standoff:
            delta = required_standoff - sector_sign * s
            c = _clamp_3d(c + (sector_sign * delta) * wall.normal)
        return c

    def _window_crossing_standoff(
        self,
        win_center: np.ndarray,
        wall: WallWindowGeometry,
    ) -> float:
        """Calcula la distancia de entrada/salida a lo largo de la normal que cabe en ENTORNO."""
        env = self.cfg.environment
        z_min_fly = max(self.cfg.mission.min_flight_altitude, env.z_min + 0.05)
        z_max_fly = env.z_max - min(env.planning_margin, 0.12)
        xy_margin = min(env.planning_margin, 0.15)
        bounds = [
            (env.x_min + xy_margin, env.x_max - xy_margin),
            (env.y_min + xy_margin, env.y_max - xy_margin),
            (z_min_fly, z_max_fly),
        ]

        max_d = float('inf')
        for sign in (-1.0, 1.0):
            d_vec = sign * wall.normal
            for axis in range(3):
                comp = float(d_vec[axis])
                if comp > 1e-6:
                    max_d = min(max_d, (bounds[axis][1] - win_center[axis]) / comp)
                elif comp < -1e-6:
                    max_d = min(max_d, (bounds[axis][0] - win_center[axis]) / comp)

        desired = wall.planning_standoff + self.cfg.formation.window_standoff_extra
        return max(wall.planning_standoff + 0.01, min(desired, max_d - 0.01))

    @staticmethod
    def _horizontal_wall_axes(wall: WallWindowGeometry) -> Tuple[np.ndarray, np.ndarray]:
        """Base ortonormal (e1, e2) en el plano XY asociada a una pared 3D arbitraria.

        e1 es la proyección horizontal de tangent_u; e2 apunta en XY a lo largo de la
        proyección horizontal de la normal (si la pared está inclinada) o perpendicular a e1
        (si la pared es horizontal tipo techo).
        """
        e1 = wall.tangent_u.copy()
        e1[2] = 0.0
        n1 = float(np.linalg.norm(e1))
        e1 = e1 / n1 if n1 > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=float)

        n_xy = np.array([wall.normal[0], wall.normal[1], 0.0], dtype=float)
        n_xy_norm = float(np.linalg.norm(n_xy))
        if n_xy_norm > 0.15:
            e2 = n_xy / n_xy_norm
            # Re-ortogonalizar e1 frente a e2 en XY
            e1 = np.array([-e2[1], e2[0], 0.0], dtype=float)
        else:
            e2 = np.cross(np.array([0.0, 0.0, 1.0], dtype=float), e1)
            e2 = e2 / max(float(np.linalg.norm(e2)), 1e-9)
        return e1, e2

    def _compute_queue_slots(
        self,
        anchor: np.ndarray,
        sector_sign: int,
        num_drones: int,
        wall: WallWindowGeometry,
    ) -> List[np.ndarray]:
        """Calcula posiciones de espera pre/post ventana libres de colisión y downwash en 3D.

        - Pared vertical (|n_z| <= 0.30): cola lateral simétrica a lo largo de tangent_u.
        - Pared inclinada u horizontal tipo techo (|n_z| > 0.30): semicírculos horizontales
          en semiplanos XY OPUESTOS según `sector_sign`, garantizando que ningún dron que
          espera arriba quede jamás encima de uno que espera abajo (cero downwash).
        """
        if num_drones == 1:
            return [anchor.copy()]

        env = self.cfg.environment
        is_non_vertical = abs(float(wall.normal[2])) > 0.30

        if is_non_vertical:
            e1, e2 = self._horizontal_wall_axes(wall)
            side_dir = float(sector_sign) * e2
            base_angles = (
                [np.deg2rad(-35.0), np.deg2rad(35.0)]
                if num_drones == 2
                else [np.deg2rad(-48.0), 0.0, np.deg2rad(48.0)]
            )
            for radius in (0.48, 0.42, 0.38):
                for rot_deg in (0.0, 20.0, -20.0, 40.0, -40.0):
                    rot = np.deg2rad(rot_deg)
                    slots = [
                        anchor
                        + radius * (np.cos(a + rot) * side_dir + np.sin(a + rot) * e1)
                        for a in base_angles
                    ]
                    if all(
                        is_within_environment(p, env, margin=env.planning_margin * 0.8)
                        and sector_sign * wall.signed_distance(p) >= wall.planning_standoff - 1e-4
                        for p in slots
                    ):
                        return slots

        s_lat = float(self.cfg.formation.queue_lateral_spacing)
        u_horiz = wall.tangent_u.copy()
        u_horiz[2] = 0.0
        u_norm = float(np.linalg.norm(u_horiz))
        if u_norm < 1e-6:
            u_horiz = np.array([0.0, 1.0, 0.0])
        else:
            u_horiz /= u_norm

        # Buscamos un desplazamiento lateral shift para que todos los slots entren en ENTORNO
        for candidate_s_lat in (s_lat, max(0.32, s_lat * 0.85), 0.28):
            offs = [-candidate_s_lat, candidate_s_lat] if num_drones == 2 else [-candidate_s_lat, 0.0, candidate_s_lat]
            for shift in np.linspace(0.0, 0.8, 17):
                for sign in (0.0, 1.0, -1.0) if shift > 0.0 else (0.0,):
                    slots = [anchor + (off + sign * shift) * u_horiz for off in offs]
                    if all(
                        is_within_environment(p, env, margin=env.planning_margin)
                        and sector_sign * wall.signed_distance(p) >= wall.planning_standoff - 1e-4
                        for p in slots
                    ):
                        return slots

        # Fallback: cola longitudinal alejándose de la pared en el mismo sector
        back = sector_sign * wall.normal
        back_h = back.copy()
        back_h[2] = 0.0
        if np.linalg.norm(back_h) > 1e-6:
            back_h /= np.linalg.norm(back_h)
        else:
            back_h = np.array([1.0, 0.0, 0.0]) * sector_sign
        slots = [
            clamp_to_environment(
                anchor + (i * 0.35) * back_h,
                env,
                margin=env.planning_margin,
                z_min_override=self.cfg.mission.min_flight_altitude,
            )
            for i in range(num_drones)
        ]
        return slots

    def _is_single_drone_segment_clear(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        stationary_points: Sequence[np.ndarray],
        wall: WallWindowGeometry,
        clearance: float,
    ) -> bool:
        """Verifica que el segmento [p0, p1] respete ENTORNO, PARED y distancia a drones fijos."""
        env = self.cfg.environment
        if not is_within_environment(p1, env, margin=env.planning_margin * 0.5):
            return False
        if not check_segment_wall_clearance(p0, p1, wall, wall.planning_standoff - 0.02):
            return False
        for other_p in stationary_points:
            if segment_to_segment_min_distance(p0, p1, other_p, other_p) < clearance:
                return False
        return True

    def _find_clear_waypoint(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        stationary_points: Sequence[np.ndarray],
        wall: WallWindowGeometry,
        clearance: float,
    ) -> Optional[np.ndarray]:
        """Busca un punto intermedio coplanar libre para rodear drones estacionarios."""
        env = self.cfg.environment
        mid_base = 0.5 * (p0 + p1)
        delta = p1[:2] - p0[:2]
        norm_d = float(np.linalg.norm(delta))
        if norm_d > 1e-4:
            perp = np.array([-delta[1] / norm_d, delta[0] / norm_d, 0.0], dtype=float)
            fwd = np.array([delta[0] / norm_d, delta[1] / norm_d, 0.0], dtype=float)
        else:
            perp = np.array([0.0, 1.0, 0.0], dtype=float)
            fwd = np.array([1.0, 0.0, 0.0], dtype=float)

        sector_s = wall.sector(p0)
        away_wall = sector_s * wall.normal.copy()
        away_wall[2] = 0.0
        if np.linalg.norm(away_wall) > 1e-6:
            away_wall /= np.linalg.norm(away_wall)
        else:
            away_wall = np.array([sector_s, 0.0, 0.0], dtype=float)

        candidates: List[np.ndarray] = []
        for radius in (0.38, 0.52, 0.68):
            for direction in (perp, -perp, away_wall, away_wall + perp, away_wall - perp, fwd, -fwd):
                d_norm = float(np.linalg.norm(direction))
                if d_norm < 1e-6:
                    continue
                unit = direction / d_norm
                for base in (mid_base, p0, p1):
                    cand = clamp_to_environment(
                        base + radius * unit,
                        env,
                        margin=env.planning_margin * 0.6,
                        z_min_override=self.cfg.mission.min_flight_altitude,
                    )
                    cand[2] = mid_base[2]
                    candidates.append(cand)

        best_cand: Optional[np.ndarray] = None
        best_cost = float('inf')
        for cand in candidates:
            if (
                self._is_single_drone_segment_clear(p0, cand, stationary_points, wall, clearance)
                and self._is_single_drone_segment_clear(cand, p1, stationary_points, wall, clearance)
            ):
                cost = float(np.linalg.norm(cand - p0) + np.linalg.norm(p1 - cand))
                if cost < best_cost:
                    best_cost = cost
                    best_cand = cand
        return best_cand

    def _find_parking_spot(
        self,
        origin: np.ndarray,
        avoid_points: Sequence[np.ndarray],
        wall: WallWindowGeometry,
        clearance: float,
    ) -> Optional[np.ndarray]:
        """Encuentra un punto de espera temporal libre de todos los puntos indicados."""
        env = self.cfg.environment
        sector_s = wall.sector(origin)
        away = sector_s * wall.normal.copy()
        away[2] = 0.0
        away = away / np.linalg.norm(away) if np.linalg.norm(away) > 1e-6 else np.array([sector_s, 0.0, 0.0])
        u_h = wall.tangent_u.copy()
        u_h[2] = 0.0
        u_h = u_h / np.linalg.norm(u_h) if np.linalg.norm(u_h) > 1e-6 else np.array([0.0, 1.0, 0.0])

        for radius in (0.42, 0.58, 0.75):
            for angle in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                direction = np.cos(angle) * away + np.sin(angle) * u_h
                cand = clamp_to_environment(
                    origin + radius * direction,
                    env,
                    margin=env.planning_margin * 0.6,
                    z_min_override=self.cfg.mission.min_flight_altitude,
                )
                cand[2] = origin[2]
                if not check_segment_wall_clearance(origin, cand, wall, wall.planning_standoff - 0.02):
                    continue
                if all(float(np.linalg.norm(cand - ap)) >= clearance for ap in avoid_points):
                    return cand
        return None

    def _make_transition_steps(
        self,
        stage: MissionStage,
        description: str,
        current: Dict[str, np.ndarray],
        target: Dict[str, np.ndarray],
        v_max: float,
        wall: WallWindowGeometry,
        enforce_min_altitude: bool = True,
        avoid_xy_points: Sequence[np.ndarray] = (),
    ) -> List[MissionStep]:
        """Genera 1 paso simultáneo si las trayectorias no se cruzan, o pasos secuenciales seguros."""
        names = list(current.keys())
        n = len(names)
        a_max = self.cfg.control.max_acceleration
        clearance = self.cfg.formation.transit_min_clearance
        min_xy_avoid = self.cfg.safety.downwash_xy_radius + 0.08

        def _seg_avoids_xy(p0: np.ndarray, p1: np.ndarray) -> bool:
            if not avoid_xy_points:
                return True
            ts = np.linspace(0.0, 1.0, 21)
            pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
            for gp in avoid_xy_points:
                if float(np.min(np.linalg.norm(pts[:, :2] - gp[None, :2], axis=1))) < min_xy_avoid:
                    return False
            return True

        simultaneous_ok = all(_seg_avoids_xy(current[nm], target[nm]) for nm in names)
        for i in range(n):
            if not simultaneous_ok:
                break
            for j in range(i + 1, n):
                d = segment_to_segment_min_distance(
                    current[names[i]],
                    target[names[i]],
                    current[names[j]],
                    target[names[j]],
                )
                if d < clearance:
                    simultaneous_ok = False
                    break

        if simultaneous_ok:
            return [
                _build_step(
                    stage=stage,
                    description=description,
                    start_positions=current,
                    end_positions=target,
                    v_max=v_max,
                    a_max=a_max,
                    in_formation=False,
                    enforce_min_altitude=enforce_min_altitude,
                )
            ]

        # Movimiento secuencial determinístico con rodeo coplanar (sin downwash) y cota finita
        steps: List[MissionStep] = []
        state = {k: v.copy() for k, v in current.items()}
        remaining = [nm for nm in names if float(np.linalg.norm(state[nm] - target[nm])) > 1e-4]

        def _append_move(drone_nm: str, dest: np.ndarray, label: str) -> None:
            nonlocal state
            if float(np.linalg.norm(state[drone_nm] - dest)) < 1e-4:
                return
            nxt = {k: v.copy() for k, v in state.items()}
            nxt[drone_nm] = dest.copy()
            steps.append(
                _build_step(
                    stage=stage,
                    description=label,
                    start_positions=state,
                    end_positions=nxt,
                    v_max=v_max,
                    a_max=a_max,
                    in_formation=False,
                    enforce_min_altitude=enforce_min_altitude,
                )
            )
            state = nxt

        def _append_blended_move(drone_nm: str, wps: List[np.ndarray], label: str) -> None:
            nonlocal state
            clean = [wps[0].copy()]
            for wp in wps[1:]:
                if float(np.linalg.norm(wp - clean[-1])) > 1e-4:
                    clean.append(wp.copy())
            if len(clean) < 2:
                return
            nxt = {k: v.copy() for k, v in state.items()}
            nxt[drone_nm] = clean[-1].copy()
            steps.append(
                _build_step(
                    stage=stage,
                    description=label,
                    start_positions=state,
                    end_positions=nxt,
                    v_max=v_max,
                    a_max=a_max,
                    in_formation=False,
                    enforce_min_altitude=enforce_min_altitude,
                    waypoints={drone_nm: clean} if len(clean) > 2 else None,
                )
            )
            state = nxt

        # Paso 0: igualar altura Z de todos simultáneamente al Z objetivo (evita downwash en transiciones)
        z_target_common = float(np.mean([target[nm][2] for nm in names]))
        grounded_obs = [
            np.array([float(gp[0]), float(gp[1]), z_target_common], dtype=float)
            for gp in avoid_xy_points
        ]
        eff_clearance = max(clearance, min_xy_avoid) if grounded_obs else clearance
        if any(abs(state[nm][2] - z_target_common) > 1e-3 for nm in names):
            nxt_z = {nm: np.array([state[nm][0], state[nm][1], z_target_common], dtype=float) for nm in names}
            steps.append(
                _build_step(
                    stage=stage,
                    description=f'{description} (nivelacion Z)',
                    start_positions=state,
                    end_positions=nxt_z,
                    v_max=v_max,
                    a_max=a_max,
                    in_formation=False,
                    enforce_min_altitude=enforce_min_altitude,
                )
            )
            state = nxt_z

        max_iters = 4 * n + 4
        for _ in range(max_iters):
            if not remaining:
                break

            moved = False
            # 1) Intentar línea recta directa para algún dron pendiente
            for cand in list(remaining):
                others = [state[o] for o in names if o != cand] + grounded_obs
                if self._is_single_drone_segment_clear(state[cand], target[cand], others, wall, eff_clearance):
                    _append_move(cand, target[cand], f'{description} ({cand})')
                    remaining.remove(cand)
                    moved = True
                    break
            if moved:
                continue

            # 2) Intentar rodeo coplanar continuo (sin frenar en el punto intermedio)
            for cand in list(remaining):
                others = [state[o] for o in names if o != cand] + grounded_obs
                if all(float(np.linalg.norm(target[cand] - op)) >= eff_clearance for op in others):
                    mid = self._find_clear_waypoint(state[cand], target[cand], others, wall, eff_clearance)
                    if mid is not None:
                        _append_blended_move(
                            cand, [state[cand], mid, target[cand]], f'{description} (rodeo continuo {cand})'
                        )
                        remaining.remove(cand)
                        moved = True
                        break
            if moved:
                continue

            # 3) Destino ocupado por otro dron (ciclo de permutación): estacionar temporalmente un dron bloqueante
            cand = remaining[0]
            blockers = [
                o for o in names
                if o != cand and float(np.linalg.norm(target[cand] - state[o])) < clearance
            ]
            mover = blockers[0] if blockers else remaining[0]
            avoid = [state[o] for o in names if o != mover] + [target[o] for o in names] + grounded_obs
            park = self._find_parking_spot(state[mover], avoid, wall, eff_clearance)
            if park is None:
                park = self._find_parking_spot(
                    state[mover], [state[o] for o in names if o != mover] + grounded_obs, wall, eff_clearance
                )
            if park is not None:
                others_m = [state[o] for o in names if o != mover] + grounded_obs
                if self._is_single_drone_segment_clear(state[mover], park, others_m, wall, eff_clearance):
                    _append_move(mover, park, f'{description} (espera temporal {mover})')
                else:
                    mid = self._find_clear_waypoint(state[mover], park, others_m, wall, eff_clearance)
                    if mid is not None:
                        _append_blended_move(
                            mover, [state[mover], mid, park], f'{description} (espera temporal {mover})'
                        )
                    else:
                        _append_move(mover, park, f'{description} (espera temporal {mover})')
                if mover not in remaining:
                    remaining.append(mover)
                continue

            # Último recurso finito: mover directamente el primer pendiente para evitar bucle infinito
            _append_move(cand, target[cand], f'{description} ({cand})')
            remaining.remove(cand)

        return steps

    def _formation_heading(
        self,
        primary_dir: np.ndarray,
        fallback_dir: Optional[np.ndarray] = None,
    ) -> float:
        """Alinea la punta de la formación (k=0) con la dirección de avance XY (+ heading_rad)."""
        offset = float(self.cfg.formation.heading_rad)
        for vec in (primary_dir, fallback_dir):
            if vec is None:
                continue
            dx, dy = float(vec[0]), float(vec[1])
            if float(np.hypot(dx, dy)) >= 1e-4:
                return float(np.arctan2(dy, dx)) + offset
        return offset

    def _staging_centroid_for_sector(
        self,
        win_center: np.ndarray,
        sector_sign: int,
        wall: WallWindowGeometry,
        num_drones: int,
        r_form: float,
        heading_override: Optional[float] = None,
    ) -> np.ndarray:
        """Centroide seguro de armado/espera de formación en un lado de la pared 3D."""
        r_form_n = formation_normal_extent(
            num_drones, self.cfg.formation, wall.normal, heading_override=heading_override
        )
        cross_d = self._window_crossing_standoff(win_center, wall)
        if abs(float(wall.normal[2])) <= 0.30 and num_drones >= 2:
            # Alinea el centroide de formación con el punto medio de la fila india (single_file)
            d_sf = max(float(self.cfg.formation.single_file_spacing), self.cfg.formation.max_distance + 0.06)
            desired_dist = max(cross_d + r_form_n, cross_d + 0.5 * (num_drones - 1) * d_sf)
            desired = win_center + (sector_sign * desired_dist) * wall.normal
        else:
            desired = win_center + (sector_sign * (cross_d + r_form_n)) * wall.normal
            if abs(float(wall.normal[2])) > 0.30 and num_drones >= 2:
                _, e2 = self._horizontal_wall_axes(wall)
                desired = desired + (float(sector_sign) * 0.48) * e2
        return self._safe_formation_centroid(desired, sector_sign, wall, r_form, r_form_n=r_form_n)

    def _plan_formation_cruise(
        self,
        stage: MissionStage,
        description: str,
        start_positions: Dict[str, np.ndarray],
        start_centroid: np.ndarray,
        goal_centroid: np.ndarray,
        offsets_by_drone: Dict[str, np.ndarray],
        wall: WallWindowGeometry,
        r_form: float,
    ) -> Tuple[List[MissionStep], Dict[str, np.ndarray]]:
        """Planifica un tramo de vuelo en formación dentro de un mismo sector."""
        n = len(start_positions)
        in_form = n >= 2
        v_max = self.cfg.control.formation_max_velocity if in_form else self.cfg.control.max_velocity
        a_max = self.cfg.control.max_acceleration
        r_form_n = formation_normal_extent(n, self.cfg.formation, wall.normal)
        standoff = wall.planning_standoff + r_form_n

        waypoints: List[np.ndarray] = [goal_centroid]
        if not check_segment_wall_clearance(start_centroid, goal_centroid, wall, standoff):
            # Intercala punto intermedio alejado de la pared en el mismo sector
            sector_s = wall.sector(start_centroid)
            mid = 0.5 * (start_centroid + goal_centroid)
            mid = self._safe_formation_centroid(mid, sector_s, wall, r_form, r_form_n=r_form_n)
            waypoints = [mid, goal_centroid]

        steps: List[MissionStep] = []
        curr_pos = {k: v.copy() for k, v in start_positions.items()}
        for idx, wp in enumerate(waypoints):
            end_pos = {k: wp + offsets_by_drone[k] for k in start_positions}
            label = description if len(waypoints) == 1 else f'{description} (tramo {idx + 1})'
            steps.append(
                _build_step(
                    stage=stage,
                    description=label,
                    start_positions=curr_pos,
                    end_positions=end_pos,
                    v_max=v_max,
                    a_max=a_max,
                    in_formation=in_form,
                    formation_offsets=offsets_by_drone if in_form else None,
                    enforce_min_altitude=True,
                )
            )
            curr_pos = end_pos
        return steps, curr_pos

    def _build_single_file_rail(
        self,
        p_entry: np.ndarray,
        p_exit: np.ndarray,
        from_sector: int,
        num_drones: int,
        wall: WallWindowGeometry,
        avoid_xy_points: Sequence[np.ndarray] = (),
    ) -> Optional[Tuple[List[np.ndarray], float, List[np.ndarray], List[np.ndarray], List[float], List[float]]]:
        """Construye un riel 3D suave compartido para cruce continuo en fila india (single_file).

        Retorna (rail_pts, blend_radius, pre_slots, post_slots, u_starts, u_ends) con índice 0
        correspondiente al líder (frente de la fila) y N-1 a la cola, o None si no es factible.
        """
        env = self.cfg.environment
        to_sector = -from_sector
        d_sf = max(float(self.cfg.formation.single_file_spacing), self.cfg.formation.max_distance + 0.06)
        tail_len = (num_drones - 1) * d_sf
        min_xy_avoid = self.cfg.safety.downwash_xy_radius + 0.08

        u_horiz = wall.tangent_u.copy()
        u_horiz[2] = 0.0
        u_norm = float(np.linalg.norm(u_horiz))
        u_horiz = u_horiz / u_norm if u_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=float)

        def _segment_avoids_xy(a: np.ndarray, b: np.ndarray) -> bool:
            if not avoid_xy_points:
                return True
            ts = np.linspace(0.0, 1.0, 21)
            pts = a[None, :] + ts[:, None] * (b - a)[None, :]
            for gp in avoid_xy_points:
                if float(np.min(np.linalg.norm(pts[:, :2] - gp[None, :2], axis=1))) < min_xy_avoid:
                    return False
            return True

        def _tail_endpoint(anchor: np.ndarray, sector_sign: int) -> Optional[np.ndarray]:
            n_dir = float(sector_sign) * wall.normal
            # 1) Preferir riel completamente recto a lo largo del eje normal de la ventana
            cand_straight = anchor + tail_len * n_dir
            if (
                is_within_environment(cand_straight, env, margin=env.planning_margin * 0.85)
                and cand_straight[2] >= self.cfg.mission.min_flight_altitude - 1e-4
                and sector_sign * wall.signed_distance(cand_straight) >= wall.planning_standoff - 1e-4
                and _segment_avoids_xy(anchor, cand_straight)
            ):
                return cand_straight
            # 2) Si el espacio recto no alcanza, curvar suavemente la cola en paralelo a la pared
            for lat_sign in (1.0, -1.0):
                cand_bent = anchor + (tail_len + 0.16) * (lat_sign * u_horiz)
                if (
                    is_within_environment(cand_bent, env, margin=env.planning_margin * 0.85)
                    and cand_bent[2] >= self.cfg.mission.min_flight_altitude - 1e-4
                    and sector_sign * wall.signed_distance(cand_bent) >= wall.planning_standoff - 1e-4
                    and _segment_avoids_xy(anchor, cand_bent)
                ):
                    return cand_bent
            return None

        pre_end = _tail_endpoint(p_entry, from_sector)
        post_end = _tail_endpoint(p_exit, to_sector)
        if pre_end is None or post_end is None:
            return None

        rail_pts = [pre_end.copy(), p_entry.copy(), p_exit.copy(), post_end.copy()]
        blend_r = min(
            recommended_blend_radius(self.cfg.control.window_max_velocity, self.cfg.control.max_acceleration),
            0.22,
        )
        rail = ArcLengthPath(rail_pts, blend_radius=blend_r)
        if rail.total_length <= tail_len + 0.10:
            return None

        # Posiciones iniciales/finales en longitud de arco: todos recorren exactamente la misma distancia
        u_starts = [(num_drones - 1 - k) * d_sf for k in range(num_drones)]
        u_ends = [rail.total_length - k * d_sf for k in range(num_drones)]
        pre_slots = [rail.evaluate(u)[0] for u in u_starts]
        post_slots = [rail.evaluate(u)[0] for u in u_ends]

        # Verificar seguridad geométrica sobre todo el cruce simultáneo
        min_pair_req = max(self.cfg.formation.transit_min_clearance, self.cfg.safety.min_inter_cf_distance + 0.10)
        for p in pre_slots:
            if from_sector * wall.signed_distance(p) < wall.planning_standoff - 0.01:
                return None
        for p in post_slots:
            if to_sector * wall.signed_distance(p) < wall.planning_standoff - 0.01:
                return None

        travel = rail.total_length - tail_len
        for frac in np.linspace(0.0, 1.0, 25):
            pts_t = [rail.evaluate(u0 + float(frac) * travel)[0] for u0 in u_starts]
            for pt in pts_t:
                if not is_within_environment(pt, env, margin=0.04) or wall.collides_with_wall(pt):
                    return None
                if pt[2] < self.cfg.mission.min_flight_altitude - 1e-4:
                    return None
                for gp in avoid_xy_points:
                    if float(np.linalg.norm(pt[:2] - gp[:2])) < min_xy_avoid:
                        return None
            for i in range(num_drones):
                for j in range(i + 1, num_drones):
                    if float(np.linalg.norm(pts_t[i] - pts_t[j])) < min_pair_req:
                        return None

        return rail_pts, blend_r, pre_slots, post_slots, u_starts, u_ends

    def _try_simultaneous_curved_transition(
        self,
        stage: MissionStage,
        description: str,
        current: Dict[str, np.ndarray],
        target: Dict[str, np.ndarray],
        axis_dir: np.ndarray,
        axial_first: bool,
        v_max: float,
        wall: WallWindowGeometry,
        avoid_xy_points: Sequence[np.ndarray] = (),
    ) -> Optional[MissionStep]:
        """Intenta una transición simultánea suave (1 solo paso) entre triángulo y fila india.

        - `axial_first=True` (triángulo -> fila): cada dron se espacia primero a lo largo del eje
          del riel (manteniendo su separación lateral) y luego converge al eje.
        - `axial_first=False` (fila -> triángulo): cada dron se abre primero lateralmente
          (manteniendo la separación longitudinal de la fila) y luego cierra el triángulo.
        """
        names = list(current.keys())
        n = len(names)
        a_max = self.cfg.control.max_acceleration
        clearance = self.cfg.formation.transit_min_clearance
        env = self.cfg.environment
        min_xy_avoid = self.cfg.safety.downwash_xy_radius + 0.08

        axis = np.asarray(axis_dir, dtype=float).reshape(3)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1e-6:
            return None
        axis = axis / axis_norm

        wps_map: Dict[str, List[np.ndarray]] = {}
        for nm in names:
            p0 = current[nm]
            p1 = target[nm]
            d_ax = float(np.dot(p1 - p0, axis))
            mid = (p0 + d_ax * axis) if axial_first else (p1 - d_ax * axis)
            if float(np.linalg.norm(mid - p0)) > 0.02 and float(np.linalg.norm(p1 - mid)) > 0.02:
                wps_map[nm] = [p0.copy(), mid, p1.copy()]
            else:
                wps_map[nm] = [p0.copy(), p1.copy()]

        blend_r = min(recommended_blend_radius(v_max, a_max), 0.16)
        step = _build_step(
            stage=stage,
            description=description,
            start_positions=current,
            end_positions=target,
            v_max=v_max,
            a_max=a_max,
            in_formation=False,
            enforce_min_altitude=True,
            waypoints=wps_map,
            blend_radius=blend_r,
        )

        # Verificar seguridad completa sobre todo el paso simultáneo
        sector_ref = wall.sector(current[names[0]])
        for s in np.linspace(0.0, 1.0, 31):
            pos, _, _ = step.evaluate(float(s))
            for pt in pos.values():
                if not is_within_environment(pt, env, margin=0.04):
                    return None
                if sector_ref * wall.signed_distance(pt) < wall.planning_standoff - 0.02:
                    return None
                if pt[2] < self.cfg.mission.min_flight_altitude - 1e-4:
                    return None
                for gp in avoid_xy_points:
                    if float(np.linalg.norm(pt[:2] - gp[:2])) < min_xy_avoid:
                        return None
            for i in range(n):
                for j in range(i + 1, n):
                    if float(np.linalg.norm(pos[names[i]] - pos[names[j]])) < clearance:
                        return None
        return step

    def _plan_window_crossing(
        self,
        unform_stage: MissionStage,
        cross_stage: MissionStage,
        reform_stage: MissionStage,
        current: Dict[str, np.ndarray],
        from_sector: int,
        wall: WallWindowGeometry,
        r_form: float,
        avoid_xy_points: Sequence[np.ndarray] = (),
        post_heading: Optional[float] = None,
    ) -> Tuple[List[MissionStep], Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
        """Genera la secuencia completa de cruce por la VENTANA sin formación en 3D arbitrario.

        - N = 1: cruce continuo sobre ArcLengthPath (p_entry -> t_v* -> p_exit).
        - N >= 2 en pared vertical/rotada (|n_z| <= 0.30): cruce continuo simultáneo en
          fila india (`single_file`) sobre un riel compartido con separación > 0.30 m.
        - N >= 2 en pared inclinada o techo (|n_z| > 0.30): resguardo automático contra
          downwash cruzando 1 a 1 con zonas de espera en semiplanos XY opuestos.
        """
        names = list(current.keys())
        n = len(names)
        to_sector = -from_sector
        v_win = self.cfg.control.window_max_velocity
        v_trans = self.cfg.control.max_velocity
        a_max = self.cfg.control.max_acceleration

        win_center = wall.safe_crossing_center(self.cfg.mission.min_flight_altitude, self.cfg.environment)
        cross_dist = self._window_crossing_standoff(win_center, wall)
        p_entry = clamp_to_environment(
            win_center + (from_sector * cross_dist) * wall.normal,
            self.cfg.environment,
            margin=min(self.cfg.environment.planning_margin, 0.12),
            z_min_override=self.cfg.mission.min_flight_altitude,
        )
        p_exit = clamp_to_environment(
            win_center + (to_sector * cross_dist) * wall.normal,
            self.cfg.environment,
            margin=min(self.cfg.environment.planning_margin, 0.12),
            z_min_override=self.cfg.mission.min_flight_altitude,
        )

        steps: List[MissionStep] = []
        state = {k: v.copy() for k, v in current.items()}

        if n == 1:
            d0 = names[0]
            raw_wps = [state[d0].copy(), p_entry.copy(), p_exit.copy()]
            clean_wps = [raw_wps[0]]
            for wp in raw_wps[1:]:
                if float(np.linalg.norm(wp - clean_wps[-1])) > 1e-3:
                    clean_wps.append(wp)
            nxt = {d0: p_exit.copy()}
            steps.append(
                _build_step(
                    stage=cross_stage,
                    description='Cruce continuo por VENTANA',
                    start_positions={d0: state[d0].copy()},
                    end_positions=nxt,
                    v_max=v_win,
                    a_max=a_max,
                    in_formation=False,
                    enforce_min_altitude=True,
                    waypoints={d0: clean_wps},
                    min_duration=0.35,
                )
            )
            state = nxt
            c_post = self._staging_centroid_for_sector(win_center, to_sector, wall, n, r_form)
            return steps, state, c_post, {d0: np.zeros(3, dtype=float)}

        # Estrategia principal (pared vertical o rotada en yaw): cruce simultáneo en fila india (single_file)
        single_file_plan = (
            self._build_single_file_rail(p_entry, p_exit, from_sector, n, wall, avoid_xy_points=avoid_xy_points)
            if abs(float(wall.normal[2])) <= 0.30
            else None
        )

        if single_file_plan is not None:
            rail_pts, blend_r, pre_slots, post_slots, u_starts, u_ends = single_file_plan

            # 1. Romper formación y enfilar simultáneamente sobre los slots iniciales del riel
            pre_assign, _ = optimal_slot_assignment(
                state, pre_slots, min_clearance=self.cfg.formation.transit_min_clearance
            )
            unform_curved = self._try_simultaneous_curved_transition(
                stage=unform_stage,
                description='Enfilado en fila india (single_file) pre-ventana',
                current=state,
                target=pre_assign,
                axis_dir=float(to_sector) * wall.normal,
                axial_first=True,
                v_max=v_trans,
                wall=wall,
                avoid_xy_points=avoid_xy_points,
            )
            if unform_curved is not None:
                steps.append(unform_curved)
            else:
                steps.extend(
                    self._make_transition_steps(
                        stage=unform_stage,
                        description='Enfilado en fila india (single_file) pre-ventana',
                        current=state,
                        target=pre_assign,
                        v_max=v_trans,
                        wall=wall,
                    )
                )
            state = {k: v.copy() for k, v in pre_assign.items()}

            # 2. Cruce simultáneo continuo en fila india por el eje central de la ventana
            # Asociar cada dron al índice de slot que ocupa en pre_slots (0 = líder, n-1 = cola)
            drone_slot_idx: Dict[str, int] = {}
            used_slots: set[int] = set()
            for nm in names:
                ranked = sorted(range(n), key=lambda i: float(np.linalg.norm(state[nm] - pre_slots[i])))
                idx = next(i for i in ranked if i not in used_slots)
                used_slots.add(idx)
                drone_slot_idx[nm] = idx

            nxt = {nm: post_slots[drone_slot_idx[nm]].copy() for nm in names}
            arc_slices = {nm: (u_starts[drone_slot_idx[nm]], u_ends[drone_slot_idx[nm]]) for nm in names}
            shared_wps = {nm: [p.copy() for p in rail_pts] for nm in names}

            steps.append(
                _build_step(
                    stage=cross_stage,
                    description='Cruce continuo en fila india por VENTANA',
                    start_positions=state,
                    end_positions=nxt,
                    v_max=v_win,
                    a_max=a_max,
                    in_formation=False,
                    enforce_min_altitude=True,
                    waypoints=shared_wps,
                    blend_radius=blend_r,
                    arc_slices=arc_slices,
                    min_duration=0.35,
                )
            )
            state = nxt
        else:
            # Resguardo automático anti-downwash para paredes inclinadas o de techo (|n_z| > 0.30)
            q_pre_slots = self._compute_queue_slots(p_entry, from_sector, n, wall)
            q_post_slots = self._compute_queue_slots(p_exit, to_sector, n, wall)

            pre_assign, _ = optimal_slot_assignment(
                state, q_pre_slots, min_clearance=self.cfg.formation.transit_min_clearance
            )
            steps.extend(
                self._make_transition_steps(
                    stage=unform_stage,
                    description='Desarmado de formacion pre-ventana',
                    current=state,
                    target=pre_assign,
                    v_max=v_trans,
                    wall=wall,
                )
            )
            state = {k: v.copy() for k, v in pre_assign.items()}

            def _slot_index(pos: np.ndarray, slots: List[np.ndarray]) -> int:
                return int(np.argmin([float(np.linalg.norm(pos - s)) for s in slots]))

            if n == 3:
                slot_priority = {1: 0, 0: 1, 2: 2}
                crossing_order = sorted(
                    names,
                    key=lambda nm: (slot_priority.get(_slot_index(state[nm], q_pre_slots), 9), nm),
                )
                post_slot_order = [q_post_slots[0], q_post_slots[2], q_post_slots[1]]
            else:
                crossing_order = sorted(
                    names,
                    key=lambda nm: (_slot_index(state[nm], q_pre_slots), nm),
                )
                post_slot_order = [q_post_slots[0], q_post_slots[1]]

            for idx, drone in enumerate(crossing_order):
                dest_slot = post_slot_order[idx]
                raw_wps = [state[drone].copy(), p_entry.copy(), p_exit.copy(), dest_slot.copy()]
                clean_wps = [raw_wps[0]]
                for wp in raw_wps[1:]:
                    if float(np.linalg.norm(wp - clean_wps[-1])) > 1e-3:
                        clean_wps.append(wp)
                nxt = {k: v.copy() for k, v in state.items()}
                nxt[drone] = dest_slot.copy()
                steps.append(
                    _build_step(
                        stage=cross_stage,
                        description=f'Cruce seguro por VENTANA ({drone})',
                        start_positions=state,
                        end_positions=nxt,
                        v_max=v_win,
                        a_max=a_max,
                        in_formation=False,
                        enforce_min_altitude=True,
                        waypoints={drone: clean_wps},
                        min_duration=0.35,
                    )
                )
                state = nxt

        # 3. Rearmado de formación en sector destino (c_post)
        eff_post_heading = (
            self._formation_heading(float(to_sector) * wall.normal)
            if post_heading is None
            else float(post_heading)
        )
        c_post = self._staging_centroid_for_sector(
            win_center, to_sector, wall, n, r_form, heading_override=eff_post_heading
        )
        raw_offsets = formation_offsets(n, self.cfg.formation, heading_override=eff_post_heading)
        form_slots = [c_post + off for off in raw_offsets]
        post_assign, _ = optimal_slot_assignment(
            state, form_slots, min_clearance=self.cfg.formation.transit_min_clearance
        )
        reform_curved = (
            self._try_simultaneous_curved_transition(
                stage=reform_stage,
                description='Rearmado de formacion post-ventana',
                current=state,
                target=post_assign,
                axis_dir=float(to_sector) * wall.normal,
                axial_first=False,
                v_max=v_trans,
                wall=wall,
                avoid_xy_points=avoid_xy_points,
            )
            if single_file_plan is not None
            else None
        )
        if reform_curved is not None:
            steps.append(reform_curved)
        else:
            steps.extend(
                self._make_transition_steps(
                    stage=reform_stage,
                    description='Rearmado de formacion post-ventana',
                    current=state,
                    target=post_assign,
                    v_max=v_trans,
                    wall=wall,
                )
            )
        state = {k: v.copy() for k, v in post_assign.items()}
        offsets_by_drone = {k: state[k] - c_post for k in names}
        return steps, state, c_post, offsets_by_drone

    def plan(
        self,
        wall: WallWindowGeometry,
        measured_poses: Optional[Dict[str, np.ndarray]] = None,
    ) -> MissionPlan:
        """Construye el plan completo de ida y vuelta para el nivel configurado."""
        names = self.cfg.mission.active_drones
        n = len(names)
        origins = self.resolve_origins(wall, measured_poses)
        target_centroid_raw = self.resolve_target_centroid()

        # Validaciones previas de factibilidad
        for nm, orig in origins.items():
            if not is_within_environment(orig, self.cfg.environment, margin=0.0):
                raise ValueError(f'ORIGEN de {nm} fuera del ENTORNO: {orig.tolist()}')
            if wall.collides_with_wall(orig):
                raise ValueError(f'ORIGEN de {nm} colisiona con la PARED: {orig.tolist()}')

        if self.cfg.mission.progressive_join and n >= 2:
            return self._plan_progressive_join(wall, origins, target_centroid_raw)

        origin_centroid = np.mean(np.array([origins[k] for k in names]), axis=0)
        origin_sector = wall.sector(origin_centroid)
        target_sector = wall.sector(target_centroid_raw)
        crosses_wall = origin_sector != target_sector

        out_dir = (-float(origin_sector) * wall.normal) if crosses_wall else (target_centroid_raw - origin_centroid)
        ret_dir = (float(origin_sector) * wall.normal) if crosses_wall else (origin_centroid - target_centroid_raw)
        heading_out = self._formation_heading(out_dir, fallback_dir=target_centroid_raw - origin_centroid)
        heading_ret = self._formation_heading(ret_dir, fallback_dir=origin_centroid - target_centroid_raw)

        r_form = formation_circumradius(n, self.cfg.formation) if n >= 2 else 0.0
        r_form_n = (
            formation_normal_extent(n, self.cfg.formation, wall.normal, heading_override=heading_out)
            if n >= 2
            else 0.0
        )
        max_origin_z = max(float(origins[k][2]) for k in names)
        z_takeoff = max(
            self.cfg.mission.takeoff_altitude,
            max_origin_z + self.cfg.mission.min_flight_altitude,
        )
        z_takeoff = min(z_takeoff, self.cfg.environment.z_max - self.cfg.environment.planning_margin)
        z_cruise = max(self.cfg.mission.cruise_altitude, self.cfg.mission.min_flight_altitude)

        steps: List[MissionStep] = []

        # Despegue controlado a z_takeoff sobre origen (sin formación)
        start_ground = {k: origins[k].copy() for k in names}
        takeoff_hover = {
            k: np.array([origins[k][0], origins[k][1], z_takeoff], dtype=float) for k in names
        }
        steps.append(
            _build_step(
                stage=MissionStage.TAKEOFF,
                description=f'Despegue controlado a {z_takeoff:.2f} m sobre ORIGEN',
                start_positions=start_ground,
                end_positions=takeoff_hover,
                v_max=self.cfg.control.takeoff_speed,
                a_max=self.cfg.control.max_acceleration,
                in_formation=False,
                dwell_time=self.cfg.mission.takeoff_hold_time,
                enforce_min_altitude=False,
                is_takeoff=True,
                min_duration=1.0,
            )
        )
        state = {k: v.copy() for k, v in takeoff_hover.items()}

        # Armado de formación inicial en el sector de origen (N >= 2)
        c_start_desired = np.array([origin_centroid[0], origin_centroid[1], z_cruise], dtype=float)
        c_start = self._safe_formation_centroid(c_start_desired, origin_sector, wall, r_form, r_form_n=r_form_n)

        if n >= 2:
            raw_offsets = formation_offsets(n, self.cfg.formation, heading_override=heading_out)
            form_slots_start = [c_start + off for off in raw_offsets]
            start_assign, _ = optimal_slot_assignment(
                state, form_slots_start, min_clearance=self.cfg.formation.transit_min_clearance
            )
            steps.extend(
                self._make_transition_steps(
                    stage=MissionStage.FORM_UP,
                    description='Entrada a formacion horizontal en sector origen',
                    current=state,
                    target=start_assign,
                    v_max=self.cfg.control.max_velocity,
                    wall=wall,
                )
            )
            state = {k: v.copy() for k, v in start_assign.items()}
            offsets_by_drone = {k: state[k] - c_start for k in names}
        else:
            d0 = names[0]
            if float(np.linalg.norm(state[d0] - c_start)) > 1e-3:
                nxt = {d0: c_start.copy()}
                steps.append(
                    _build_step(
                        stage=MissionStage.CRUISE_OUT_1,
                        description='Ascenso a altura de crucero',
                        start_positions={d0: state[d0].copy()},
                        end_positions=nxt,
                        v_max=self.cfg.control.max_velocity,
                        a_max=self.cfg.control.max_acceleration,
                        in_formation=False,
                        enforce_min_altitude=True,
                    )
                )
                state = nxt
            offsets_by_drone = {d0: np.zeros(3, dtype=float)}

        c_goal = self._safe_formation_centroid(target_centroid_raw, target_sector, wall, r_form, r_form_n=r_form_n)

        # Tramo de ida hacia el objetivo
        if not crosses_wall:
            cruise_steps, state = self._plan_formation_cruise(
                stage=MissionStage.CRUISE_OUT_1,
                description='Trayectoria hacia OBJETIVO (mismo sector)',
                start_positions=state,
                start_centroid=c_start,
                goal_centroid=c_goal,
                offsets_by_drone=offsets_by_drone,
                wall=wall,
                r_form=r_form,
            )
            steps.extend(cruise_steps)
        else:
            win_center = wall.safe_crossing_center(self.cfg.mission.min_flight_altitude, self.cfg.environment)
            c_pre = self._staging_centroid_for_sector(
                win_center, origin_sector, wall, n, r_form, heading_override=heading_out
            )

            cruise1, state = self._plan_formation_cruise(
                stage=MissionStage.CRUISE_OUT_1,
                description='Aproximacion en formacion a la VENTANA (ida)',
                start_positions=state,
                start_centroid=c_start,
                goal_centroid=c_pre,
                offsets_by_drone=offsets_by_drone,
                wall=wall,
                r_form=r_form,
            )
            steps.extend(cruise1)

            cross_steps, state, c_post, offsets_by_drone = self._plan_window_crossing(
                unform_stage=MissionStage.UNFORM_OUT,
                cross_stage=MissionStage.WINDOW_CROSS_OUT,
                reform_stage=MissionStage.REFORM_OUT,
                current=state,
                from_sector=origin_sector,
                wall=wall,
                r_form=r_form,
                post_heading=heading_out,
            )
            steps.extend(cross_steps)

            cruise2, state = self._plan_formation_cruise(
                stage=MissionStage.CRUISE_OUT_2,
                description='Navegacion en formacion hacia OBJETIVO',
                start_positions=state,
                start_centroid=c_post,
                goal_centroid=c_goal,
                offsets_by_drone=offsets_by_drone,
                wall=wall,
                r_form=r_form,
            )
            steps.extend(cruise2)

        # Permanencia estable en objetivo (2 s)
        steps.append(
            MissionStep(
                stage=MissionStage.DWELL_TARGET,
                description=f'Permanencia estable en OBJETIVO ({self.cfg.mission.dwell_time:.1f} s)',
                start_positions={k: v.copy() for k, v in state.items()},
                end_positions={k: v.copy() for k, v in state.items()},
                duration=0.05,
                in_formation=(n >= 2),
                formation_offsets={k: v.copy() for k, v in offsets_by_drone.items()} if n >= 2 else {},
                dwell_time=float(self.cfg.mission.dwell_time),
                enforce_min_altitude=True,
            )
        )

        # Tramo de retorno hacia el origen
        if not crosses_wall:
            ret_steps, state = self._plan_formation_cruise(
                stage=MissionStage.CRUISE_RET_1,
                description='Retorno hacia ORIGEN (mismo sector)',
                start_positions=state,
                start_centroid=c_goal,
                goal_centroid=c_start,
                offsets_by_drone=offsets_by_drone,
                wall=wall,
                r_form=r_form,
            )
            steps.extend(ret_steps)
        else:
            win_center = wall.safe_crossing_center(self.cfg.mission.min_flight_altitude, self.cfg.environment)
            c_ret_pre = self._staging_centroid_for_sector(
                win_center, target_sector, wall, n, r_form, heading_override=heading_out
            )

            ret1, state = self._plan_formation_cruise(
                stage=MissionStage.CRUISE_RET_1,
                description='Aproximacion en formacion a la VENTANA (retorno)',
                start_positions=state,
                start_centroid=c_goal,
                goal_centroid=c_ret_pre,
                offsets_by_drone=offsets_by_drone,
                wall=wall,
                r_form=r_form,
            )
            steps.extend(ret1)

            ret_cross, state, c_ret_post, offsets_by_drone = self._plan_window_crossing(
                unform_stage=MissionStage.UNFORM_RET,
                cross_stage=MissionStage.WINDOW_CROSS_RET,
                reform_stage=MissionStage.REFORM_RET,
                current=state,
                from_sector=target_sector,
                wall=wall,
                r_form=r_form,
                post_heading=heading_ret,
            )
            steps.extend(ret_cross)

            r_form_n_ret = (
                formation_normal_extent(n, self.cfg.formation, wall.normal, heading_override=heading_ret)
                if n >= 2
                else 0.0
            )
            c_start_ret = self._safe_formation_centroid(
                c_start_desired, origin_sector, wall, r_form, r_form_n=r_form_n_ret
            )
            ret2, state = self._plan_formation_cruise(
                stage=MissionStage.CRUISE_RET_2,
                description='Retorno en formacion hacia sector ORIGEN',
                start_positions=state,
                start_centroid=c_ret_post,
                goal_centroid=c_start_ret,
                offsets_by_drone=offsets_by_drone,
                wall=wall,
                r_form=r_form,
            )
            steps.extend(ret2)

        # Salida de formación y posicionamiento sobre cada origen antes de aterrizar
        steps.extend(
            self._make_transition_steps(
                stage=MissionStage.BREAK_FOR_LAND,
                description=f'Posicionamiento a {z_takeoff:.2f} m sobre ORIGEN (sin formacion)',
                current=state,
                target=takeoff_hover,
                v_max=self.cfg.control.max_velocity,
                wall=wall,
                enforce_min_altitude=True,
            )
        )
        state = {k: v.copy() for k, v in takeoff_hover.items()}

        # Aterrizaje controlado en origen (sin formación)
        steps.append(
            _build_step(
                stage=MissionStage.LAND,
                description='Aterrizaje controlado en ORIGEN',
                start_positions=state,
                end_positions=start_ground,
                v_max=self.cfg.control.landing_speed,
                a_max=self.cfg.control.max_acceleration,
                in_formation=False,
                enforce_min_altitude=False,
                is_landing=True,
                min_duration=1.0,
            )
        )

        plan = MissionPlan(
            drone_names=names,
            origins=origins,
            target_centroid=c_goal,
            wall=wall,
            crosses_wall=crosses_wall,
            steps=steps,
        )
        plan.scale_to_target_duration(self.cfg.mission.target_duration)
        return plan

    def _safe_centroid_away_from_grounded(
        self,
        desired: np.ndarray,
        sector_sign: int,
        wall: WallWindowGeometry,
        r_form: float,
        grounded_positions: Sequence[np.ndarray],
        num_active: int,
        heading_override: Optional[float] = None,
    ) -> np.ndarray:
        """Ubica un centroide en el sector origen alejado en XY de los drones en tierra (cero downwash)."""
        r_form_n = formation_normal_extent(
            num_active, self.cfg.formation, wall.normal, heading_override=heading_override
        )
        base = self._safe_formation_centroid(desired, sector_sign, wall, r_form, r_form_n=r_form_n)
        if not grounded_positions:
            return base

        min_xy = self.cfg.safety.downwash_xy_radius + 0.18
        offs = formation_offsets(num_active, self.cfg.formation, heading_override=heading_override)

        def _clears_grounded(cand: np.ndarray) -> bool:
            for o in offs:
                slot = cand + o
                for gp in grounded_positions:
                    if float(np.linalg.norm(slot[:2] - gp[:2])) < min_xy:
                        return False
            return True

        if _clears_grounded(base):
            return base

        # Desplazar hacia la ventana (manteniendo standoff de pared) y/o lateralmente lejos de grounded
        toward_wall = -sector_sign * wall.normal.copy()
        toward_wall[2] = 0.0
        if np.linalg.norm(toward_wall) > 1e-6:
            toward_wall /= np.linalg.norm(toward_wall)
        else:
            toward_wall = np.array([-sector_sign, 0.0, 0.0])

        u_h = wall.tangent_u.copy()
        u_h[2] = 0.0
        u_h = u_h / np.linalg.norm(u_h) if np.linalg.norm(u_h) > 1e-6 else np.array([0.0, 1.0, 0.0])

        best = base
        best_score = -1.0
        for fwd in (0.20, 0.35, 0.50, -0.25, 0.0):
            for lat in (0.0, -0.25, 0.25, -0.45, 0.45, -0.65, 0.65):
                cand = self._safe_formation_centroid(
                    base + fwd * toward_wall + lat * u_h, sector_sign, wall, r_form, r_form_n=r_form_n
                )
                if _clears_grounded(cand):
                    return cand
                worst = min(
                    float(np.linalg.norm((cand + o)[:2] - gp[:2]))
                    for o in offs
                    for gp in grounded_positions
                )
                if worst > best_score:
                    best_score = worst
                    best = cand
        return best

    def _lift_subset_steps(
        self,
        sub_steps: List[MissionStep],
        active_names: List[str],
        grounded_state: Dict[str, np.ndarray],
        round_idx: int,
    ) -> List[MissionStep]:
        """Extiende pasos de un subconjunto activo fijando los drones en tierra en su ORIGEN."""
        lifted: List[MissionStep] = []
        for st in sub_steps:
            sp = {k: v.copy() for k, v in st.start_positions.items()}
            ep = {k: v.copy() for k, v in st.end_positions.items()}
            for gname, gpos in grounded_state.items():
                sp[gname] = gpos.copy()
                ep[gname] = gpos.copy()
            lifted.append(
                MissionStep(
                    stage=st.stage,
                    description=f'[Ronda {round_idx}] {st.description}',
                    start_positions=sp,
                    end_positions=ep,
                    duration=st.duration,
                    in_formation=st.in_formation,
                    formation_offsets={k: v.copy() for k, v in st.formation_offsets.items()},
                    dwell_time=st.dwell_time,
                    enforce_min_altitude=st.enforce_min_altitude,
                    is_takeoff=st.is_takeoff,
                    is_landing=st.is_landing,
                    active_drones=list(active_names),
                    altitude_drones=list(active_names) if st.enforce_min_altitude else [],
                    waypoints=(
                        {k: [p.copy() for p in pts] for k, pts in st.waypoints.items()}
                        if st.waypoints
                        else None
                    ),
                    blend_radius=st.blend_radius,
                    ramp_fraction=st.ramp_fraction,
                    arc_slices=dict(st.arc_slices) if st.arc_slices is not None else None,
                )
            )
        return lifted

    def _plan_progressive_join(
        self,
        wall: WallWindowGeometry,
        origins: Dict[str, np.ndarray],
        target_centroid_raw: np.ndarray,
    ) -> MissionPlan:
        """Plan progresivo balanceado de batería.

        - Para N = 3: ronda 1 (cf1, aterriza al volver), ronda 2 (cf2 + cf3 en formación,
          esperan en hover), ronda 3 (despega cf1 y vuelan los 3 en formación). Así cada
          dron ejecuta exactamente 2 rondas.
        - Para N = 2: ronda 1 (cf1), ronda 2 (cf1 + cf2).
        """
        names = self.cfg.mission.active_drones
        n = len(names)
        origin_centroid_all = np.mean(np.array([origins[k] for k in names]), axis=0)
        origin_sector = wall.sector(origin_centroid_all)
        target_sector = wall.sector(target_centroid_raw)
        crosses_wall = origin_sector != target_sector
        out_dir = (-float(origin_sector) * wall.normal) if crosses_wall else (target_centroid_raw - origin_centroid_all)
        ret_dir = (float(origin_sector) * wall.normal) if crosses_wall else (origin_centroid_all - target_centroid_raw)
        heading_out = self._formation_heading(out_dir, fallback_dir=target_centroid_raw - origin_centroid_all)
        heading_ret = self._formation_heading(ret_dir, fallback_dir=origin_centroid_all - target_centroid_raw)

        max_origin_z = max(float(origins[k][2]) for k in names)
        z_takeoff = max(
            self.cfg.mission.takeoff_altitude,
            max_origin_z + self.cfg.mission.min_flight_altitude,
        )
        z_takeoff = min(z_takeoff, self.cfg.environment.z_max - self.cfg.environment.planning_margin)
        z_cruise = max(self.cfg.mission.cruise_altitude, self.cfg.mission.min_flight_altitude)

        if n == 3:
            rounds: List[List[str]] = [
                [names[0]],
                [names[1], names[2]],
                [names[0], names[1], names[2]],
            ]
        else:
            rounds = [list(names[:k]) for k in range(1, n + 1)]

        steps: List[MissionStep] = []
        full_state: Dict[str, np.ndarray] = {k: origins[k].copy() for k in names}
        airborne: set[str] = set()
        final_c_goal = target_centroid_raw.copy()

        for round_idx, active in enumerate(rounds, start=1):
            k = len(active)
            joining = [nm for nm in active if nm not in airborne]
            prev_active = [nm for nm in active if nm in airborne]
            grounded = [nm for nm in names if nm not in active]
            grounded_state = {g: origins[g].copy() for g in grounded}
            grounded_pts = [origins[g] for g in grounded]
            next_active = set(rounds[round_idx]) if round_idx < len(rounds) else set(active)
            land_after_round = [nm for nm in active if nm not in next_active]

            # 1. Despegue controlado de los drones que se incorporan en esta ronda
            if joining:
                takeoff_start = {nm: full_state[nm].copy() for nm in names}
                takeoff_end = {nm: full_state[nm].copy() for nm in names}
                for nm in joining:
                    takeoff_end[nm] = np.array([origins[nm][0], origins[nm][1], z_takeoff], dtype=float)
                joining_lbl = '+'.join(joining)
                steps.append(
                    _build_step(
                        stage=MissionStage.TAKEOFF,
                        description=f'[Ronda {round_idx}] Despegue controlado de {joining_lbl} a {z_takeoff:.2f} m',
                        start_positions=takeoff_start,
                        end_positions=takeoff_end,
                        v_max=self.cfg.control.takeoff_speed,
                        a_max=self.cfg.control.max_acceleration,
                        in_formation=False,
                        dwell_time=self.cfg.mission.takeoff_hold_time,
                        enforce_min_altitude=(len(prev_active) > 0),
                        is_takeoff=True,
                        active_drones=list(active),
                        altitude_drones=list(prev_active),
                        min_duration=1.0,
                    )
                )
                full_state = {nm: takeoff_end[nm].copy() for nm in names}
                airborne.update(joining)

            # 2. Subestado activo para la ronda actual
            sub_state = {nm: full_state[nm].copy() for nm in active}
            r_form_k = formation_circumradius(k, self.cfg.formation) if k >= 2 else 0.0
            active_orig_centroid = np.mean(np.array([origins[nm] for nm in active]), axis=0)
            c_start_des = np.array([active_orig_centroid[0], active_orig_centroid[1], z_cruise], dtype=float)
            c_start_k = self._safe_centroid_away_from_grounded(
                c_start_des, origin_sector, wall, r_form_k, grounded_pts, k, heading_override=heading_out
            )

            sub_steps: List[MissionStep] = []
            if k == 1 and crosses_wall:
                # Vuelo continuo sin paradas intermedias para 1 CF (despegue -> ventana -> objetivo y retorno)
                d0 = active[0]
                win_c = wall.safe_crossing_center(self.cfg.mission.min_flight_altitude, self.cfg.environment)
                cross_d = self._window_crossing_standoff(win_c, wall)
                p_in = clamp_to_environment(
                    win_c + (origin_sector * cross_d) * wall.normal,
                    self.cfg.environment,
                    margin=min(self.cfg.environment.planning_margin, 0.12),
                    z_min_override=self.cfg.mission.min_flight_altitude,
                )
                p_out = clamp_to_environment(
                    win_c + (target_sector * cross_d) * wall.normal,
                    self.cfg.environment,
                    margin=min(self.cfg.environment.planning_margin, 0.12),
                    z_min_override=self.cfg.mission.min_flight_altitude,
                )
                c_goal_k = self._safe_formation_centroid(target_centroid_raw, target_sector, wall, 0.0, r_form_n=0.0)
                final_c_goal = c_goal_k
                out_wps = [sub_state[d0].copy(), c_start_k.copy(), p_in.copy(), p_out.copy(), c_goal_k.copy()]
                sub_steps.append(
                    _build_step(
                        stage=MissionStage.WINDOW_CROSS_OUT,
                        description=f'Ida continua por VENTANA ({d0})',
                        start_positions={d0: sub_state[d0].copy()},
                        end_positions={d0: c_goal_k.copy()},
                        v_max=self.cfg.control.window_max_velocity,
                        a_max=self.cfg.control.max_acceleration,
                        in_formation=False,
                        enforce_min_altitude=True,
                        waypoints={d0: out_wps},
                    )
                )
                sub_steps.append(
                    MissionStep(
                        stage=MissionStage.DWELL_TARGET,
                        description=f'Permanencia estable en OBJETIVO (1 CF, {self.cfg.mission.dwell_time:.1f} s)',
                        start_positions={d0: c_goal_k.copy()},
                        end_positions={d0: c_goal_k.copy()},
                        duration=0.05,
                        in_formation=False,
                        dwell_time=float(self.cfg.mission.dwell_time),
                        enforce_min_altitude=True,
                    )
                )
                c_hold_k = self._safe_centroid_away_from_grounded(
                    c_start_k, origin_sector, wall, 0.0, grounded_pts, 1
                )
                ret_wps = [c_goal_k.copy(), p_out.copy(), p_in.copy(), c_hold_k.copy()]
                sub_steps.append(
                    _build_step(
                        stage=MissionStage.WINDOW_CROSS_RET,
                        description=f'Retorno continuo por VENTANA ({d0})',
                        start_positions={d0: c_goal_k.copy()},
                        end_positions={d0: c_hold_k.copy()},
                        v_max=self.cfg.control.window_max_velocity,
                        a_max=self.cfg.control.max_acceleration,
                        in_formation=False,
                        enforce_min_altitude=True,
                        waypoints={d0: ret_wps},
                    )
                )
                sub_state = {d0: c_hold_k.copy()}
                if land_after_round:
                    land_hover = {d0: np.array([origins[d0][0], origins[d0][1], z_takeoff], dtype=float)}
                    sub_steps.extend(
                        self._make_transition_steps(
                            stage=MissionStage.BREAK_FOR_LAND,
                            description=f'Posicionamiento a {z_takeoff:.2f} m sobre ORIGEN ({d0})',
                            current=sub_state,
                            target=land_hover,
                            v_max=self.cfg.control.max_velocity,
                            wall=wall,
                            enforce_min_altitude=True,
                            avoid_xy_points=grounded_pts,
                        )
                    )
                    sub_steps.append(
                        _build_step(
                            stage=MissionStage.LAND,
                            description=f'Aterrizaje temporal en ORIGEN ({d0})',
                            start_positions={d0: land_hover[d0].copy()},
                            end_positions={d0: origins[d0].copy()},
                            v_max=self.cfg.control.landing_speed,
                            a_max=self.cfg.control.max_acceleration,
                            in_formation=False,
                            enforce_min_altitude=False,
                            is_landing=True,
                            active_drones=[d0],
                            altitude_drones=[],
                            min_duration=1.0,
                        )
                    )
                    sub_state = {d0: origins[d0].copy()}
                    airborne.discard(d0)
                steps.extend(self._lift_subset_steps(sub_steps, active, grounded_state, round_idx))
                full_state[d0] = sub_state[d0].copy()
                continue

            if k == 1:
                d0 = active[0]
                nxt = {d0: c_start_k.copy()}
                sub_steps.append(
                    _build_step(
                        stage=MissionStage.CRUISE_OUT_1,
                        description=f'Ascenso a crucero ({d0})',
                        start_positions={d0: sub_state[d0].copy()},
                        end_positions=nxt,
                        v_max=self.cfg.control.max_velocity,
                        a_max=self.cfg.control.max_acceleration,
                        in_formation=False,
                        enforce_min_altitude=True,
                    )
                )
                sub_state = nxt
                offsets_k = {d0: np.zeros(3, dtype=float)}
            else:
                raw_offs = formation_offsets(k, self.cfg.formation, heading_override=heading_out)
                slots_start = [c_start_k + o for o in raw_offs]
                assign_start, _ = optimal_slot_assignment(
                    sub_state, slots_start, min_clearance=self.cfg.formation.transit_min_clearance
                )
                joining_lbl = '+'.join(joining) if joining else '+'.join(active)
                sub_steps.extend(
                    self._make_transition_steps(
                        stage=MissionStage.FORM_UP,
                        description=f'Incorporacion de {joining_lbl} a formacion ({k} CFs)',
                        current=sub_state,
                        target=assign_start,
                        v_max=self.cfg.control.max_velocity,
                        wall=wall,
                        avoid_xy_points=grounded_pts,
                    )
                )
                sub_state = {nm: assign_start[nm].copy() for nm in active}
                offsets_k = {nm: sub_state[nm] - c_start_k for nm in active}

            r_form_n_k = (
                formation_normal_extent(k, self.cfg.formation, wall.normal, heading_override=heading_out)
                if k >= 2
                else 0.0
            )
            c_goal_k = self._safe_formation_centroid(
                target_centroid_raw, target_sector, wall, r_form_k, r_form_n=r_form_n_k
            )
            final_c_goal = c_goal_k

            # 3. Ida hacia OBJETIVO (cruzando ventana si corresponde)
            if not crosses_wall:
                c_out, sub_state = self._plan_formation_cruise(
                    stage=MissionStage.CRUISE_OUT_1,
                    description=f'Ida hacia OBJETIVO ({k} CF)',
                    start_positions=sub_state,
                    start_centroid=c_start_k,
                    goal_centroid=c_goal_k,
                    offsets_by_drone=offsets_k,
                    wall=wall,
                    r_form=r_form_k,
                )
                sub_steps.extend(c_out)
            else:
                win_c = wall.safe_crossing_center(self.cfg.mission.min_flight_altitude, self.cfg.environment)
                c_pre_base = self._staging_centroid_for_sector(
                    win_c, origin_sector, wall, k, r_form_k, heading_override=heading_out
                )
                c_pre_k = self._safe_centroid_away_from_grounded(
                    c_pre_base, origin_sector, wall, r_form_k, grounded_pts, k, heading_override=heading_out
                )

                c1, sub_state = self._plan_formation_cruise(
                    stage=MissionStage.CRUISE_OUT_1,
                    description=f'Aproximacion a VENTANA ida ({k} CF)',
                    start_positions=sub_state,
                    start_centroid=c_start_k,
                    goal_centroid=c_pre_k,
                    offsets_by_drone=offsets_k,
                    wall=wall,
                    r_form=r_form_k,
                )
                sub_steps.extend(c1)

                cross_out, sub_state, c_post_k, offsets_k = self._plan_window_crossing(
                    unform_stage=MissionStage.UNFORM_OUT,
                    cross_stage=MissionStage.WINDOW_CROSS_OUT,
                    reform_stage=MissionStage.REFORM_OUT,
                    current=sub_state,
                    from_sector=origin_sector,
                    wall=wall,
                    r_form=r_form_k,
                    avoid_xy_points=grounded_pts,
                    post_heading=heading_out,
                )
                sub_steps.extend(cross_out)

                c2, sub_state = self._plan_formation_cruise(
                    stage=MissionStage.CRUISE_OUT_2,
                    description=f'Navegacion hacia OBJETIVO ({k} CF)',
                    start_positions=sub_state,
                    start_centroid=c_post_k,
                    goal_centroid=c_goal_k,
                    offsets_by_drone=offsets_k,
                    wall=wall,
                    r_form=r_form_k,
                )
                sub_steps.extend(c2)

            # 4. Permanencia estable 2.0 s en OBJETIVO
            sub_steps.append(
                MissionStep(
                    stage=MissionStage.DWELL_TARGET,
                    description=f'Permanencia estable en OBJETIVO ({k} CF, {self.cfg.mission.dwell_time:.1f} s)',
                    start_positions={nm: sub_state[nm].copy() for nm in active},
                    end_positions={nm: sub_state[nm].copy() for nm in active},
                    duration=0.05,
                    in_formation=(k >= 2),
                    formation_offsets={nm: offsets_k[nm].copy() for nm in active} if k >= 2 else {},
                    dwell_time=float(self.cfg.mission.dwell_time),
                    enforce_min_altitude=True,
                )
            )

            # 5. Retorno hacia sector ORIGEN (cruzando ventana si corresponde)
            if not crosses_wall:
                r_all, sub_state = self._plan_formation_cruise(
                    stage=MissionStage.CRUISE_RET_1,
                    description=f'Retorno hacia sector ORIGEN ({k} CF)',
                    start_positions=sub_state,
                    start_centroid=c_goal_k,
                    goal_centroid=c_start_k,
                    offsets_by_drone=offsets_k,
                    wall=wall,
                    r_form=r_form_k,
                )
                sub_steps.extend(r_all)
            else:
                win_c = wall.safe_crossing_center(self.cfg.mission.min_flight_altitude, self.cfg.environment)
                c_ret_pre_k = self._staging_centroid_for_sector(
                    win_c, target_sector, wall, k, r_form_k, heading_override=heading_out
                )

                r1, sub_state = self._plan_formation_cruise(
                    stage=MissionStage.CRUISE_RET_1,
                    description=f'Aproximacion a VENTANA retorno ({k} CF)',
                    start_positions=sub_state,
                    start_centroid=c_goal_k,
                    goal_centroid=c_ret_pre_k,
                    offsets_by_drone=offsets_k,
                    wall=wall,
                    r_form=r_form_k,
                )
                sub_steps.extend(r1)

                cross_ret, sub_state, c_ret_post_k, offsets_k = self._plan_window_crossing(
                    unform_stage=MissionStage.UNFORM_RET,
                    cross_stage=MissionStage.WINDOW_CROSS_RET,
                    reform_stage=MissionStage.REFORM_RET,
                    current=sub_state,
                    from_sector=target_sector,
                    wall=wall,
                    r_form=r_form_k,
                    avoid_xy_points=grounded_pts,
                    post_heading=heading_ret,
                )
                sub_steps.extend(cross_ret)

                # Punto de espera seguro lejos del próximo dron a despegar
                c_hold_k = self._safe_centroid_away_from_grounded(
                    c_start_k, origin_sector, wall, r_form_k, grounded_pts, k, heading_override=heading_ret
                )
                r2, sub_state = self._plan_formation_cruise(
                    stage=MissionStage.CRUISE_RET_2,
                    description=f'Retorno a espera en sector ORIGEN ({k} CF)',
                    start_positions=sub_state,
                    start_centroid=c_ret_post_k,
                    goal_centroid=c_hold_k,
                    offsets_by_drone=offsets_k,
                    wall=wall,
                    r_form=r_form_k,
                )
                sub_steps.extend(r2)

            if land_after_round:
                land_hover = {
                    nm: np.array([origins[nm][0], origins[nm][1], z_takeoff], dtype=float)
                    for nm in active
                }
                sub_steps.extend(
                    self._make_transition_steps(
                        stage=MissionStage.BREAK_FOR_LAND,
                        description=f'Posicionamiento a {z_takeoff:.2f} m sobre ORIGEN ({"+".join(land_after_round)})',
                        current=sub_state,
                        target=land_hover,
                        v_max=self.cfg.control.max_velocity,
                        wall=wall,
                        enforce_min_altitude=True,
                        avoid_xy_points=grounded_pts,
                    )
                )
                sub_steps.append(
                    _build_step(
                        stage=MissionStage.LAND,
                        description=f'Aterrizaje temporal en ORIGEN ({"+".join(land_after_round)})',
                        start_positions={nm: land_hover[nm].copy() for nm in active},
                        end_positions={nm: origins[nm].copy() for nm in active},
                        v_max=self.cfg.control.landing_speed,
                        a_max=self.cfg.control.max_acceleration,
                        in_formation=False,
                        enforce_min_altitude=False,
                        is_landing=True,
                        active_drones=list(land_after_round),
                        altitude_drones=[],
                        min_duration=1.0,
                    )
                )
                for nm in land_after_round:
                    sub_state[nm] = origins[nm].copy()
                    airborne.discard(nm)

            steps.extend(self._lift_subset_steps(sub_steps, active, grounded_state, round_idx))
            for nm in active:
                full_state[nm] = sub_state[nm].copy()

        # 6. Al completar la última ronda (N drones), posicionamiento a 0.50 m sobre cada ORIGEN y aterrizaje
        takeoff_hover_all = {
            nm: np.array([origins[nm][0], origins[nm][1], z_takeoff], dtype=float) for nm in names
        }
        break_steps = self._make_transition_steps(
            stage=MissionStage.BREAK_FOR_LAND,
            description=f'Posicionamiento a {z_takeoff:.2f} m sobre ORIGEN (sin formacion)',
            current=full_state,
            target=takeoff_hover_all,
            v_max=self.cfg.control.max_velocity,
            wall=wall,
            enforce_min_altitude=True,
        )
        steps.extend(break_steps)

        steps.append(
            _build_step(
                stage=MissionStage.LAND,
                description='Aterrizaje controlado en ORIGEN',
                start_positions={nm: takeoff_hover_all[nm].copy() for nm in names},
                end_positions={nm: origins[nm].copy() for nm in names},
                v_max=self.cfg.control.landing_speed,
                a_max=self.cfg.control.max_acceleration,
                in_formation=False,
                enforce_min_altitude=False,
                is_landing=True,
                active_drones=list(names),
                altitude_drones=[],
                min_duration=1.0,
            )
        )

        plan = MissionPlan(
            drone_names=names,
            origins=origins,
            target_centroid=final_c_goal,
            wall=wall,
            crosses_wall=crosses_wall,
            steps=steps,
        )
        plan.scale_to_target_duration(self.cfg.mission.target_duration)
        return plan
