"""Planificador de misión y generador de trayectorias quínticas para 1-3 Crazyflies."""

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


def _eval_blended_polyline(
    pts: Sequence[np.ndarray],
    u: float,
    blend_radius: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evalúa posición y derivada dp/du de una polilínea 3D con esquinas suavizadas (C^1).

    Mantiene los tramos rectos exactos (p.ej. eje central de la ventana) y aplica un
    empalme cuadrático de Bézier de radio <= blend_radius en cada vértice intermedio.
    """
    if len(pts) <= 1:
        p = np.asarray(pts[0], dtype=float)
        return p.copy(), np.zeros(3, dtype=float)
    if len(pts) == 2:
        p0, p1 = np.asarray(pts[0], dtype=float), np.asarray(pts[1], dtype=float)
        dp = p1 - p0
        return p0 + float(np.clip(u, 0.0, 1.0)) * dp, dp

    # Construir lista de primitivas: ('line', a, b, length) o ('quad', a, ctrl, b, length)
    prims: List[Tuple[str, ...]] = []
    n = len(pts)
    in_pts: List[np.ndarray] = []
    out_pts: List[np.ndarray] = []
    for i in range(1, n - 1):
        p_prev = np.asarray(pts[i - 1], dtype=float)
        p_cur = np.asarray(pts[i], dtype=float)
        p_next = np.asarray(pts[i + 1], dtype=float)
        v1 = p_cur - p_prev
        v2 = p_next - p_cur
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        r = min(blend_radius, 0.28 * l1, 0.28 * l2)
        in_pts.append(p_cur - (r / max(l1, 1e-9)) * v1)
        out_pts.append(p_cur + (r / max(l2, 1e-9)) * v2)

    cur_start = np.asarray(pts[0], dtype=float)
    for i in range(1, n - 1):
        a_in = in_pts[i - 1]
        a_out = out_pts[i - 1]
        p_cur = np.asarray(pts[i], dtype=float)
        seg_len = float(np.linalg.norm(a_in - cur_start))
        if seg_len > 1e-6:
            prims.append(('line', cur_start, a_in, seg_len))
        arc_len = 0.5 * (float(np.linalg.norm(p_cur - a_in)) + float(np.linalg.norm(a_out - p_cur))) + 0.5 * float(np.linalg.norm(a_out - a_in))
        if arc_len > 1e-6:
            prims.append(('quad', a_in, p_cur, a_out, arc_len))
        cur_start = a_out

    p_end = np.asarray(pts[-1], dtype=float)
    last_len = float(np.linalg.norm(p_end - cur_start))
    if last_len > 1e-6:
        prims.append(('line', cur_start, p_end, last_len))

    total_len = sum(float(pr[-1]) for pr in prims)
    if total_len < 1e-9:
        return p_end.copy(), np.zeros(3, dtype=float)

    s_target = float(np.clip(u, 0.0, 1.0)) * total_len
    acc_len = 0.0
    for pr in prims:
        plen = float(pr[-1])
        if s_target <= acc_len + plen + 1e-9 or pr is prims[-1]:
            tau = float(np.clip((s_target - acc_len) / max(plen, 1e-9), 0.0, 1.0))
            if pr[0] == 'line':
                a, b = pr[1], pr[2]
                pos = a + tau * (b - a)
                dp_du = (b - a) * (total_len / max(plen, 1e-9))
                return pos, dp_du
            a, ctrl, b = pr[1], pr[2], pr[3]
            omt = 1.0 - tau
            pos = (omt * omt) * a + (2.0 * omt * tau) * ctrl + (tau * tau) * b
            dp_dtau = 2.0 * omt * (ctrl - a) + 2.0 * tau * (b - ctrl)
            dp_du = dp_dtau * (total_len / max(plen, 1e-9))
            return pos, dp_du
        acc_len += plen
    return p_end.copy(), np.zeros(3, dtype=float)


def _polyline_length(pts: Sequence[np.ndarray]) -> float:
    if len(pts) <= 1:
        return 0.0
    return float(sum(np.linalg.norm(np.asarray(pts[i + 1]) - np.asarray(pts[i])) for i in range(len(pts) - 1)))


@dataclass
class MissionStep:
    """Paso de misión con trayectoria suavizada (segmento recto o polilínea continua)."""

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

    def get_active_drones(self) -> List[str]:
        if self.active_drones is not None:
            return list(self.active_drones)
        return list(self.start_positions.keys())

    def get_altitude_drones(self) -> List[str]:
        if self.altitude_drones is not None:
            return list(self.altitude_drones)
        return self.get_active_drones() if self.enforce_min_altitude else []

    def evaluate(self, s: float) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Evalúa posición, velocidad y aceleración en progreso normalizado s in [0, 1]."""
        s_clamped = float(np.clip(s, 0.0, 1.0))
        s2 = s_clamped * s_clamped
        s3 = s2 * s_clamped
        s4 = s3 * s_clamped
        s5 = s4 * s_clamped

        # Perfil suave con rampa corta (C^2) que evita frenadas artificiales en el medio
        sigma = 10.0 * s3 - 15.0 * s4 + 6.0 * s5
        dsigma = 30.0 * s2 - 60.0 * s3 + 30.0 * s4
        ddsigma = 60.0 * s_clamped - 180.0 * s2 + 120.0 * s3

        T = max(self.duration, 1e-6)
        inv_T = 1.0 / T
        inv_T2 = inv_T * inv_T

        pos: Dict[str, np.ndarray] = {}
        vel: Dict[str, np.ndarray] = {}
        acc: Dict[str, np.ndarray] = {}
        u_trap, du_trap = _trapezoidal_s_curve(s_clamped, ramp=0.16)
        for name, p0 in self.start_positions.items():
            if self.waypoints and name in self.waypoints and len(self.waypoints[name]) >= 2:
                p, dp_du = _eval_blended_polyline(self.waypoints[name], u_trap, blend_radius=0.08)
                pos[name] = p
                vel[name] = dp_du * (du_trap * inv_T)
                acc[name] = np.zeros(3, dtype=float)
            elif self.is_takeoff or self.is_landing:
                dp = self.end_positions[name] - p0
                pos[name] = p0 + sigma * dp
                vel[name] = (dsigma * inv_T) * dp
                acc[name] = (ddsigma * inv_T2) * dp
            else:
                dp = self.end_positions[name] - p0
                pos[name] = p0 + u_trap * dp
                vel[name] = (du_trap * inv_T) * dp
                acc[name] = np.zeros(3, dtype=float)
        return pos, vel, acc


def _trapezoidal_s_curve(s: float, ramp: float = 0.18) -> Tuple[float, float]:
    """Mapeo s in [0,1] -> u in [0,1] con aceleración suave al inicio/fin y crucero constante."""
    r = float(np.clip(ramp, 0.05, 0.45))
    v_peak = 1.0 / (1.0 - r)
    if s <= r:
        x = s / r
        # integral de sin^2(pi/2 * x) -> aceleración C^1 suave
        u = 0.5 * v_peak * r * (x * x)
        du = v_peak * x
        return u, du
    if s >= 1.0 - r:
        x = (1.0 - s) / r
        u = 1.0 - 0.5 * v_peak * r * (x * x)
        du = v_peak * x
        return u, du
    u = 0.5 * v_peak * r + v_peak * (s - r)
    return u, v_peak


@dataclass
class MissionPlan:
    """Plan completo de misión con metadatos geométricos."""

    drone_names: List[str]
    origins: Dict[str, np.ndarray]
    target_centroid: np.ndarray
    wall: WallWindowGeometry
    crosses_wall: bool
    steps: List[MissionStep]

    def sample_paths(self, points_per_step: int = 12) -> Dict[str, List[np.ndarray]]:
        """Muestrea las trayectorias planeadas por dron (útil para RViz2 y gráficos)."""
        paths: Dict[str, List[np.ndarray]] = {n: [] for n in self.drone_names}
        for step in self.steps:
            for s in np.linspace(0.0, 1.0, points_per_step):
                p, _, _ = step.evaluate(float(s))
                for n in self.drone_names:
                    paths[n].append(p[n].copy())
        return paths


def _trapezoidal_duration(distance: float, v_max: float, ramp: float = 0.16, min_duration: float = 0.25) -> float:
    """Duración mínima T para un perfil trapezoidal con rampa dada respetando v_max."""
    if distance < 1e-6:
        return min_duration
    return max(min_duration, distance / (max(v_max, 1e-3) * (1.0 - ramp)))


def _min_jerk_duration(max_distance: float, v_max: float, a_max: float, min_duration: float = 0.25) -> float:
    """Calcula la duración mínima T para que un perfil quíntico respete v_max y a_max.

    En un polinomio quíntico:
      max |v| = 1.875 * L / T   -> T >= 1.875 * L / v_max
      max |a| = 5.7735 * L / T^2 -> T >= sqrt(5.7735 * L / a_max)
    """
    if max_distance < 1e-6:
        return min_duration
    t_vel = (1.875 * max_distance) / max(v_max, 1e-3)
    t_acc = float(np.sqrt((5.7735 * max_distance) / max(a_max, 1e-3)))
    return max(min_duration, t_vel, t_acc)


def _max_displacement(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> float:
    return max(float(np.linalg.norm(b[k] - a[k])) for k in a)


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
                p[2] = self.cfg.environment.z_min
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
    ) -> List[MissionStep]:
        """Genera 1 paso simultáneo si las trayectorias no se cruzan, o pasos secuenciales seguros."""
        names = list(current.keys())
        n = len(names)
        a_max = self.cfg.control.max_acceleration
        clearance = self.cfg.formation.transit_min_clearance

        simultaneous_ok = True
        for i in range(n):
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
            if not simultaneous_ok:
                break

        if simultaneous_ok:
            dist = _max_displacement(current, target)
            return [
                MissionStep(
                    stage=stage,
                    description=description,
                    start_positions={k: v.copy() for k, v in current.items()},
                    end_positions={k: v.copy() for k, v in target.items()},
                    duration=_trapezoidal_duration(dist, v_max),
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
                MissionStep(
                    stage=stage,
                    description=label,
                    start_positions={k: v.copy() for k, v in state.items()},
                    end_positions=nxt,
                    duration=_min_jerk_duration(_max_displacement(state, nxt), v_max, a_max),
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
                MissionStep(
                    stage=stage,
                    description=label,
                    start_positions={k: v.copy() for k, v in state.items()},
                    end_positions=nxt,
                    duration=_trapezoidal_duration(_polyline_length(clean), v_max),
                    in_formation=False,
                    enforce_min_altitude=enforce_min_altitude,
                    waypoints={drone_nm: clean} if len(clean) > 2 else None,
                )
            )
            state = nxt

        # Paso 0: igualar altura Z de todos simultáneamente al Z objetivo (evita downwash en transiciones)
        z_target_common = float(np.mean([target[nm][2] for nm in names]))
        if any(abs(state[nm][2] - z_target_common) > 1e-3 for nm in names):
            nxt_z = {nm: np.array([state[nm][0], state[nm][1], z_target_common], dtype=float) for nm in names}
            steps.append(
                MissionStep(
                    stage=stage,
                    description=f'{description} (nivelacion Z)',
                    start_positions={k: v.copy() for k, v in state.items()},
                    end_positions=nxt_z,
                    duration=_trapezoidal_duration(_max_displacement(state, nxt_z), v_max),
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
                others = [state[o] for o in names if o != cand]
                if self._is_single_drone_segment_clear(state[cand], target[cand], others, wall, clearance):
                    _append_move(cand, target[cand], f'{description} ({cand})')
                    remaining.remove(cand)
                    moved = True
                    break
            if moved:
                continue

            # 2) Intentar rodeo coplanar continuo (sin frenar en el punto intermedio)
            for cand in list(remaining):
                others = [state[o] for o in names if o != cand]
                if all(float(np.linalg.norm(target[cand] - op)) >= clearance for op in others):
                    mid = self._find_clear_waypoint(state[cand], target[cand], others, wall, clearance)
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
            avoid = [state[o] for o in names if o != mover] + [target[o] for o in names]
            park = self._find_parking_spot(state[mover], avoid, wall, clearance)
            if park is None:
                park = self._find_parking_spot(state[mover], [state[o] for o in names if o != mover], wall, clearance)
            if park is not None:
                others_m = [state[o] for o in names if o != mover]
                if self._is_single_drone_segment_clear(state[mover], park, others_m, wall, clearance):
                    _append_move(mover, park, f'{description} (espera temporal {mover})')
                else:
                    mid = self._find_clear_waypoint(state[mover], park, others_m, wall, clearance)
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

    def _staging_centroid_for_sector(
        self,
        win_center: np.ndarray,
        sector_sign: int,
        wall: WallWindowGeometry,
        num_drones: int,
        r_form: float,
    ) -> np.ndarray:
        """Centroide seguro de armado/espera de formación en un lado de la pared 3D."""
        r_form_n = formation_normal_extent(num_drones, self.cfg.formation, wall.normal)
        cross_d = self._window_crossing_standoff(win_center, wall)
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
            dist = _max_displacement(curr_pos, end_pos)
            label = description if len(waypoints) == 1 else f'{description} (tramo {idx + 1})'
            steps.append(
                MissionStep(
                    stage=stage,
                    description=label,
                    start_positions={k: v.copy() for k, v in curr_pos.items()},
                    end_positions=end_pos,
                    duration=_trapezoidal_duration(dist, v_max),
                    in_formation=in_form,
                    formation_offsets={k: v.copy() for k, v in offsets_by_drone.items()} if in_form else {},
                    enforce_min_altitude=True,
                )
            )
            curr_pos = end_pos
        return steps, curr_pos

    def _plan_window_crossing(
        self,
        unform_stage: MissionStage,
        cross_stage: MissionStage,
        reform_stage: MissionStage,
        current: Dict[str, np.ndarray],
        from_sector: int,
        wall: WallWindowGeometry,
        r_form: float,
    ) -> Tuple[List[MissionStep], Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
        """Genera la secuencia completa de cruce por la VENTANA sin formación en 3D arbitrario.

        Secuencia garantizada sin colisiones ni downwash (pared vertical, inclinada o techo):
        - N=1: cruce directo p_entry -> t_v* -> p_exit.
        - N=2 o 3:
          1. Desarmado de formación hacia cola segura q_pre.
          2. Cruce secuencial 1 a 1 por el eje central de la ventana (p_entry -> t_v* -> p_exit)
             depositando cada aeronave en su slot seguro q_post del otro sector (en semiplanos
             XY opuestos si la pared no es vertical, evitando downwash).
          3. Rearmado de formación horizontal en c_post.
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
            path_len = _polyline_length(clean_wps)
            dur = max(0.35, (path_len / max(v_win, 0.1)) / 0.82)
            steps.append(
                MissionStep(
                    stage=cross_stage,
                    description='Cruce continuo por VENTANA',
                    start_positions={d0: state[d0].copy()},
                    end_positions=nxt,
                    duration=dur,
                    in_formation=False,
                    enforce_min_altitude=True,
                    waypoints={d0: clean_wps},
                )
            )
            state = nxt
            c_post = self._staging_centroid_for_sector(win_center, to_sector, wall, n, r_form)
            return steps, state, c_post, {d0: np.zeros(3, dtype=float)}

        # N >= 2: slots pre y post ventana (laterales en pared vertical; semiplanos XY opuestos en techo/inclinada)
        q_pre_slots = self._compute_queue_slots(p_entry, from_sector, n, wall)
        q_post_slots = self._compute_queue_slots(p_exit, to_sector, n, wall)

        # 1. Desarmar formación hacia q_pre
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

        # 2. Orden de cruce seguro: primero el dron del slot central (índice 1 en N=3), luego extremos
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
            path_len = _polyline_length(clean_wps)
            dur = max(0.35, (path_len / max(v_win, 0.1)) / 0.82)
            steps.append(
                MissionStep(
                    stage=cross_stage,
                    description=f'Cruce continuo por VENTANA ({drone})',
                    start_positions={k: v.copy() for k, v in state.items()},
                    end_positions=nxt,
                    duration=dur,
                    in_formation=False,
                    enforce_min_altitude=True,
                    waypoints={drone: clean_wps},
                )
            )
            state = nxt

        # 3. Rearmado de formación en sector destino (c_post)
        c_post = self._staging_centroid_for_sector(win_center, to_sector, wall, n, r_form)
        raw_offsets = formation_offsets(n, self.cfg.formation)
        form_slots = [c_post + off for off in raw_offsets]
        post_assign, _ = optimal_slot_assignment(
            state, form_slots, min_clearance=self.cfg.formation.transit_min_clearance
        )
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

        r_form = formation_circumradius(n, self.cfg.formation) if n >= 2 else 0.0
        r_form_n = formation_normal_extent(n, self.cfg.formation, wall.normal) if n >= 2 else 0.0
        z_takeoff = max(self.cfg.mission.takeoff_altitude, self.cfg.mission.min_flight_altitude)
        z_cruise = max(self.cfg.mission.cruise_altitude, self.cfg.mission.min_flight_altitude)

        steps: List[MissionStep] = []

        # Despegue controlado a z_takeoff sobre origen (sin formación)
        start_ground = {k: origins[k].copy() for k in names}
        takeoff_hover = {
            k: np.array([origins[k][0], origins[k][1], z_takeoff], dtype=float) for k in names
        }
        steps.append(
            MissionStep(
                stage=MissionStage.TAKEOFF,
                description=f'Despegue controlado a {z_takeoff:.2f} m sobre ORIGEN',
                start_positions=start_ground,
                end_positions=takeoff_hover,
                duration=_min_jerk_duration(
                    z_takeoff, self.cfg.control.takeoff_speed, self.cfg.control.max_acceleration, min_duration=1.0
                ),
                in_formation=False,
                dwell_time=self.cfg.mission.takeoff_hold_time,
                enforce_min_altitude=False,
                is_takeoff=True,
            )
        )
        state = {k: v.copy() for k, v in takeoff_hover.items()}

        # Armado de formación inicial en el sector de origen (N >= 2)
        c_start_desired = np.array([origin_centroid[0], origin_centroid[1], z_cruise], dtype=float)
        c_start = self._safe_formation_centroid(c_start_desired, origin_sector, wall, r_form, r_form_n=r_form_n)

        if n >= 2:
            raw_offsets = formation_offsets(n, self.cfg.formation)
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
                    MissionStep(
                        stage=MissionStage.CRUISE_OUT_1,
                        description='Ascenso a altura de crucero',
                        start_positions={d0: state[d0].copy()},
                        end_positions=nxt,
                        duration=_min_jerk_duration(
                            _max_displacement(state, nxt),
                            self.cfg.control.max_velocity,
                            self.cfg.control.max_acceleration,
                        ),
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
            c_pre = self._staging_centroid_for_sector(win_center, origin_sector, wall, n, r_form)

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
            c_ret_pre = self._staging_centroid_for_sector(win_center, target_sector, wall, n, r_form)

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
            )
            steps.extend(ret_cross)

            ret2, state = self._plan_formation_cruise(
                stage=MissionStage.CRUISE_RET_2,
                description='Retorno en formacion hacia sector ORIGEN',
                start_positions=state,
                start_centroid=c_ret_post,
                goal_centroid=c_start,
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
            MissionStep(
                stage=MissionStage.LAND,
                description='Aterrizaje controlado en ORIGEN',
                start_positions=state,
                end_positions=start_ground,
                duration=_min_jerk_duration(
                    z_takeoff, self.cfg.control.landing_speed, self.cfg.control.max_acceleration, min_duration=1.0
                ),
                in_formation=False,
                enforce_min_altitude=False,
                is_landing=True,
            )
        )

        return MissionPlan(
            drone_names=names,
            origins=origins,
            target_centroid=c_goal,
            wall=wall,
            crosses_wall=crosses_wall,
            steps=steps,
        )

    def _safe_centroid_away_from_grounded(
        self,
        desired: np.ndarray,
        sector_sign: int,
        wall: WallWindowGeometry,
        r_form: float,
        grounded_positions: Sequence[np.ndarray],
        num_active: int,
    ) -> np.ndarray:
        """Ubica un centroide en el sector origen alejado en XY de los drones en tierra (cero downwash)."""
        r_form_n = formation_normal_extent(num_active, self.cfg.formation, wall.normal)
        base = self._safe_formation_centroid(desired, sector_sign, wall, r_form, r_form_n=r_form_n)
        if not grounded_positions:
            return base

        min_xy = self.cfg.safety.downwash_xy_radius + 0.18
        offs = formation_offsets(num_active, self.cfg.formation)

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
                )
            )
        return lifted

    def _plan_progressive_join(
        self,
        wall: WallWindowGeometry,
        origins: Dict[str, np.ndarray],
        target_centroid_raw: np.ndarray,
    ) -> MissionPlan:
        """Plan progresivo: ronda 1 (1 CF), ronda 2 (+2do CF en formación), ronda 3 (+3er CF en formación)."""
        names = self.cfg.mission.active_drones
        n = len(names)
        origin_centroid_all = np.mean(np.array([origins[k] for k in names]), axis=0)
        origin_sector = wall.sector(origin_centroid_all)
        target_sector = wall.sector(target_centroid_raw)
        crosses_wall = origin_sector != target_sector

        z_takeoff = max(self.cfg.mission.takeoff_altitude, self.cfg.mission.min_flight_altitude)
        z_cruise = max(self.cfg.mission.cruise_altitude, self.cfg.mission.min_flight_altitude)

        steps: List[MissionStep] = []
        full_state: Dict[str, np.ndarray] = {k: origins[k].copy() for k in names}
        final_c_goal = target_centroid_raw.copy()

        for k in range(1, n + 1):
            active = names[:k]
            prev_active = names[: k - 1]
            grounded = names[k:]
            joining = names[k - 1]
            grounded_state = {g: origins[g].copy() for g in grounded}
            grounded_pts = [origins[g] for g in grounded]

            # 1. Despegue individual del dron que se incorpora (los ya en vuelo mantienen hover seguro)
            takeoff_start = {nm: full_state[nm].copy() for nm in names}
            takeoff_end = {nm: full_state[nm].copy() for nm in names}
            takeoff_end[joining] = np.array([origins[joining][0], origins[joining][1], z_takeoff], dtype=float)
            steps.append(
                MissionStep(
                    stage=MissionStage.TAKEOFF,
                    description=f'[Ronda {k}] Despegue controlado de {joining} a {z_takeoff:.2f} m',
                    start_positions=takeoff_start,
                    end_positions=takeoff_end,
                    duration=_min_jerk_duration(
                        z_takeoff,
                        self.cfg.control.takeoff_speed,
                        self.cfg.control.max_acceleration,
                        min_duration=1.0,
                    ),
                    in_formation=False,
                    dwell_time=self.cfg.mission.takeoff_hold_time,
                    enforce_min_altitude=(len(prev_active) > 0),
                    is_takeoff=True,
                    active_drones=list(active),
                    altitude_drones=list(prev_active),
                )
            )
            full_state = {nm: takeoff_end[nm].copy() for nm in names}

            # 2. Subestado activo para la ronda k
            sub_state = {nm: full_state[nm].copy() for nm in active}
            r_form_k = formation_circumradius(k, self.cfg.formation) if k >= 2 else 0.0
            active_orig_centroid = np.mean(np.array([origins[nm] for nm in active]), axis=0)
            c_start_des = np.array([active_orig_centroid[0], active_orig_centroid[1], z_cruise], dtype=float)
            c_start_k = self._safe_centroid_away_from_grounded(
                c_start_des, origin_sector, wall, r_form_k, grounded_pts, k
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
                    MissionStep(
                        stage=MissionStage.WINDOW_CROSS_OUT,
                        description=f'Ida continua por VENTANA ({d0})',
                        start_positions={d0: sub_state[d0].copy()},
                        end_positions={d0: c_goal_k.copy()},
                        duration=_trapezoidal_duration(_polyline_length(out_wps), self.cfg.control.window_max_velocity),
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
                    MissionStep(
                        stage=MissionStage.WINDOW_CROSS_RET,
                        description=f'Retorno continuo por VENTANA ({d0})',
                        start_positions={d0: c_goal_k.copy()},
                        end_positions={d0: c_hold_k.copy()},
                        duration=_trapezoidal_duration(_polyline_length(ret_wps), self.cfg.control.window_max_velocity),
                        in_formation=False,
                        enforce_min_altitude=True,
                        waypoints={d0: ret_wps},
                    )
                )
                sub_state = {d0: c_hold_k.copy()}
                steps.extend(self._lift_subset_steps(sub_steps, active, grounded_state, k))
                full_state[d0] = c_hold_k.copy()
                continue

            if k == 1:
                d0 = active[0]
                nxt = {d0: c_start_k.copy()}
                sub_steps.append(
                    MissionStep(
                        stage=MissionStage.CRUISE_OUT_1,
                        description=f'Ascenso a crucero ({d0})',
                        start_positions={d0: sub_state[d0].copy()},
                        end_positions=nxt,
                        duration=_min_jerk_duration(
                            _max_displacement(sub_state, nxt),
                            self.cfg.control.max_velocity,
                            self.cfg.control.max_acceleration,
                        ),
                        in_formation=False,
                        enforce_min_altitude=True,
                    )
                )
                sub_state = nxt
                offsets_k = {d0: np.zeros(3, dtype=float)}
            else:
                raw_offs = formation_offsets(k, self.cfg.formation)
                slots_start = [c_start_k + o for o in raw_offs]
                assign_start, _ = optimal_slot_assignment(
                    sub_state, slots_start, min_clearance=self.cfg.formation.transit_min_clearance
                )
                sub_steps.extend(
                    self._make_transition_steps(
                        stage=MissionStage.FORM_UP,
                        description=f'Incorporacion de {joining} a formacion ({k} CFs)',
                        current=sub_state,
                        target=assign_start,
                        v_max=self.cfg.control.max_velocity,
                        wall=wall,
                    )
                )
                sub_state = {nm: assign_start[nm].copy() for nm in active}
                offsets_k = {nm: sub_state[nm] - c_start_k for nm in active}

            r_form_n_k = formation_normal_extent(k, self.cfg.formation, wall.normal) if k >= 2 else 0.0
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
                c_pre_base = self._staging_centroid_for_sector(win_c, origin_sector, wall, k, r_form_k)
                c_pre_k = self._safe_centroid_away_from_grounded(
                    c_pre_base, origin_sector, wall, r_form_k, grounded_pts, k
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
                c_ret_pre_k = self._staging_centroid_for_sector(win_c, target_sector, wall, k, r_form_k)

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
                )
                sub_steps.extend(cross_ret)

                # Punto de espera seguro lejos del próximo dron a despegar
                c_hold_k = self._safe_centroid_away_from_grounded(
                    c_start_k, origin_sector, wall, r_form_k, grounded_pts, k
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

            steps.extend(self._lift_subset_steps(sub_steps, active, grounded_state, k))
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
            MissionStep(
                stage=MissionStage.LAND,
                description='Aterrizaje controlado en ORIGEN',
                start_positions={nm: takeoff_hover_all[nm].copy() for nm in names},
                end_positions={nm: origins[nm].copy() for nm in names},
                duration=_min_jerk_duration(
                    z_takeoff,
                    self.cfg.control.landing_speed,
                    self.cfg.control.max_acceleration,
                    min_duration=1.0,
                ),
                in_formation=False,
                enforce_min_altitude=False,
                is_landing=True,
                active_drones=list(names),
                altitude_drones=[],
            )
        )

        return MissionPlan(
            drone_names=names,
            origins=origins,
            target_centroid=final_c_goal,
            wall=wall,
            crosses_wall=crosses_wall,
            steps=steps,
        )
