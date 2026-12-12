"""Geometría SE(3) de la pared/ventana, límites del entorno, formación y downwash."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config_model import EnvironmentConfig, FormationConfig, WallWindowConfig


def quat_xyzw_to_rot_matrix(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Convierte un cuaternión (x, y, z, w) en una matriz de rotación R in SO(3)."""
    q = np.asarray(quat_xyzw, dtype=float)
    if q.shape != (4,):
        raise ValueError(f'Cuaternión inválido: {quat_xyzw}')
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rot_matrix_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convierte una matriz R in SO(3) a cuaternión unitario (x, y, z, w)."""
    m = np.asarray(rot, dtype=float)
    tr = float(np.trace(m))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    return q / np.linalg.norm(q)


def yaw_to_quat_xyzw(yaw: float) -> Tuple[float, float, float, float]:
    """Cuaternión de rotación pura alrededor del eje Z."""
    half = 0.5 * float(yaw)
    return (0.0, 0.0, float(np.sin(half)), float(np.cos(half)))


@dataclass(frozen=True)
class WallWindowGeometry:
    """Representación geométrica en SE(3) de la PARED y la VENTANA."""

    center: np.ndarray            # t_v = [x_v, y_v, z_v]
    rotation: np.ndarray          # R_v in SO(3)
    normal: np.ndarray            # Vector normal unitario al plano de la pared
    tangent_u: np.ndarray         # Eje tangente horizontal preferente en el plano de la pared
    tangent_w: np.ndarray         # Eje tangente complementario (n x u, con w_z >= 0)
    thickness: float              # Delta_P
    clearance_dp: float           # D_P
    window_radius: float          # r_v
    window_safety_margin: float   # Margen radial para planificación
    cf_collision_radius: float    # Radio físico de colisión del dron

    @classmethod
    def from_pose(
        cls,
        xyz: Sequence[float],
        quat_xyzw: Sequence[float],
        cfg: WallWindowConfig,
    ) -> 'WallWindowGeometry':
        center = np.asarray(xyz, dtype=float).reshape(3)
        rot = quat_xyzw_to_rot_matrix(quat_xyzw)
        axis_idx = {'x': 0, 'y': 1, 'z': 2}.get(cfg.wall_normal_axis.lower())
        if axis_idx is None:
            raise ValueError(f'wall_normal_axis inválido: {cfg.wall_normal_axis}')
        normal = rot[:, axis_idx]
        normal = normal / np.linalg.norm(normal)

        # Construimos base ortonormal (u, w) con u horizontal si la pared es vertical/inclinada
        ref = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        tangent_u = np.cross(ref, normal)
        tangent_u = tangent_u / np.linalg.norm(tangent_u)
        tangent_w = np.cross(normal, tangent_u)
        tangent_w = tangent_w / np.linalg.norm(tangent_w)
        if tangent_w[2] < 0.0:
            tangent_w = -tangent_w
            tangent_u = -tangent_u

        return cls(
            center=center,
            rotation=rot,
            normal=normal,
            tangent_u=tangent_u,
            tangent_w=tangent_w,
            thickness=float(cfg.wall_thickness),
            clearance_dp=float(cfg.wall_clearance),
            window_radius=float(cfg.window_radius),
            window_safety_margin=float(cfg.window_safety_margin),
            cf_collision_radius=float(cfg.cf_collision_radius),
        )

    @property
    def transform_se3(self) -> np.ndarray:
        """Matriz homogénea T_v en SE(3) (4x4)."""
        t = np.eye(4, dtype=float)
        t[:3, :3] = self.rotation
        t[:3, 3] = self.center
        return t

    @property
    def half_thickness(self) -> float:
        return 0.5 * self.thickness

    @property
    def planning_standoff(self) -> float:
        """Distancia mínima al plano medio usada por el planificador.

        Usa Delta_P/2 + D_P para satisfacer tanto D_P respecto del plano medio
        como respecto de la cara de la pared.
        """
        return self.half_thickness + self.clearance_dp

    @property
    def safe_window_radius(self) -> float:
        return max(0.0, self.window_radius - self.window_safety_margin)

    def signed_distance(self, point: Sequence[float]) -> float:
        """Distancia firmada al plano de la pared: s(p) = (p - t_v) · n."""
        p = np.asarray(point, dtype=float).reshape(3)
        return float(np.dot(p - self.center, self.normal))

    def sector(self, point: Sequence[float]) -> int:
        """Devuelve +1 o -1 según el lado de la pared en el que se encuentra el punto."""
        return 1 if self.signed_distance(point) >= 0.0 else -1

    def radial_distance_to_window(self, point: Sequence[float]) -> float:
        """Distancia perpendicular desde el punto al eje central de la VENTANA."""
        p = np.asarray(point, dtype=float).reshape(3)
        rel = p - self.center
        axial = float(np.dot(rel, self.normal))
        in_plane = rel - axial * self.normal
        return float(np.linalg.norm(in_plane))

    def is_inside_window_cylinder(self, point: Sequence[float], radius_margin: float = 0.0) -> bool:
        """Indica si la proyección en el plano de la pared cae dentro de la VENTANA."""
        effective_r = max(0.0, self.window_radius - radius_margin)
        return self.radial_distance_to_window(point) <= effective_r

    def collides_with_wall(self, point: Sequence[float], extra_margin: float = 0.0) -> bool:
        """True si el punto colisiona con la PARED (fuera del cilindro de la VENTANA)."""
        s = abs(self.signed_distance(point))
        slab_limit = self.half_thickness + self.cf_collision_radius + extra_margin
        if s > slab_limit:
            return False
        # Dentro del espesor de la pared: solo está libre si pasa dentro del cilindro de la ventana
        return not self.is_inside_window_cylinder(point, radius_margin=self.cf_collision_radius + extra_margin)

    def violates_clearance_dp(self, point: Sequence[float]) -> bool:
        """True si el punto está a menos de D_P del plano de la pared fuera de la ventana."""
        s = abs(self.signed_distance(point))
        if s >= self.clearance_dp:
            return False
        return not self.is_inside_window_cylinder(point, radius_margin=self.cf_collision_radius)

    def safe_crossing_center(self, min_flight_altitude: float, env: EnvironmentConfig) -> np.ndarray:
        """Punto óptimo sobre el plano de la ventana respetando Z >= min_flight_altitude."""
        c = self.center.copy()
        z_lo = max(env.z_min + env.planning_margin, min_flight_altitude)
        z_hi = env.z_max - env.planning_margin
        if z_lo <= c[2] <= z_hi:
            return c
        # Desplazamos a lo largo de la componente vertical en el plano de la pared (tangent_w)
        z_target = float(np.clip(c[2], z_lo, z_hi))
        if abs(self.tangent_w[2]) > 1e-6:
            shift = (z_target - c[2]) / self.tangent_w[2]
            candidate = c + shift * self.tangent_w
            if self.radial_distance_to_window(candidate) <= self.safe_window_radius:
                return candidate
        raise ValueError(
            f'No es factible cruzar la ventana a Z >= {min_flight_altitude:.2f} m: '
            f'centro={c.tolist()}, r_v={self.window_radius:.2f}'
        )


def is_within_environment(
    point: Sequence[float],
    env: EnvironmentConfig,
    margin: float = 0.0,
) -> bool:
    """True si el punto pertenece al volumen ENTORNO (opcionalmente con margen interno)."""
    p = np.asarray(point, dtype=float).reshape(3)
    return bool(
        (env.x_min + margin) <= p[0] <= (env.x_max - margin)
        and (env.y_min + margin) <= p[1] <= (env.y_max - margin)
        and (env.z_min + (margin if margin > 0.0 else 0.0)) <= p[2] <= (env.z_max - margin)
    )


def clamp_to_environment(
    point: Sequence[float],
    env: EnvironmentConfig,
    margin: float = 0.0,
    z_min_override: float | None = None,
) -> np.ndarray:
    """Proyecta un punto dentro del ENTORNO respetando margen y altura mínima."""
    p = np.asarray(point, dtype=float).reshape(3).copy()
    p[0] = float(np.clip(p[0], env.x_min + margin, env.x_max - margin))
    p[1] = float(np.clip(p[1], env.y_min + margin, env.y_max - margin))
    z_lo = env.z_min if z_min_override is None else max(env.z_min, z_min_override)
    p[2] = float(np.clip(p[2], z_lo, env.z_max - margin))
    return p


def formation_offsets(
    num_drones: int,
    cfg: FormationConfig,
    heading_override: float | None = None,
) -> List[np.ndarray]:
    """Devuelve offsets horizontales (dz = 0) que cumplen d_ij = d_nom in [0.25, 0.30] m.

    - N = 1: origen [0, 0, 0].
    - N = 2: segmento horizontal de longitud nominal_distance.
    - N = 3: triángulo equilátero horizontal de lado nominal_distance (todos los pares
      equidistantes a d_nom y coplanares en Z para evitar downwash), con el vértice
      líder (k = 0) apuntando en dirección `heading`.
    """
    d = float(cfg.nominal_distance)
    heading = float(cfg.heading_rad) if heading_override is None else float(heading_override)
    if num_drones == 1:
        return [np.zeros(3, dtype=float)]
    if num_drones == 2:
        half = 0.5 * d
        c, s = float(np.cos(heading)), float(np.sin(heading))
        v = np.array([c, s, 0.0], dtype=float)
        return [-half * v, half * v]
    if num_drones == 3:
        radius = d / float(np.sqrt(3.0))
        offsets: List[np.ndarray] = []
        for k in range(3):
            angle = heading + (2.0 * np.pi * k) / 3.0
            offsets.append(
                np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0], dtype=float)
            )
        return offsets
    raise ValueError(f'Nivel de formación no soportado (N={num_drones}). Debe ser 1, 2 o 3.')


def formation_circumradius(num_drones: int, cfg: FormationConfig) -> float:
    """Radio circunscrito horizontal de la formación."""
    offsets = formation_offsets(num_drones, cfg)
    return max(float(np.linalg.norm(o[:2])) for o in offsets)


def formation_normal_extent(
    num_drones: int,
    cfg: FormationConfig,
    normal: Sequence[float],
    heading_override: float | None = None,
) -> float:
    """Proyección máxima de los offsets horizontales de formación sobre la normal de la pared.

    Para pared vertical vale ~R_form; para pared horizontal (techo, n=[0,0,1]) vale 0.0 m.
    """
    if num_drones <= 1:
        return 0.0
    n = np.asarray(normal, dtype=float).reshape(3)
    norm_n = float(np.linalg.norm(n))
    if norm_n < 1e-9:
        return 0.0
    n = n / norm_n
    return max(
        abs(float(np.dot(o, n)))
        for o in formation_offsets(num_drones, cfg, heading_override=heading_override)
    )


def pairwise_distances(positions: Dict[str, np.ndarray]) -> List[Tuple[str, str, float]]:
    """Calcula las distancias euclídeas 3D entre todos los pares de aeronaves."""
    names = sorted(positions.keys())
    out: List[Tuple[str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            dist = float(np.linalg.norm(positions[ni] - positions[nj]))
            out.append((ni, nj, dist))
    return out


def check_downwash_violation(
    positions: Dict[str, np.ndarray],
    xy_radius: float,
    z_delta: float,
) -> List[Tuple[str, str, float, float]]:
    """Detecta pares donde un dron está directamente debajo de otro (efecto estela).

    Retorna lista de (upper_name, lower_name, d_xy, d_z).
    """
    names = sorted(positions.keys())
    violations: List[Tuple[str, str, float, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            pi, pj = positions[ni], positions[nj]
            dz = abs(float(pi[2] - pj[2]))
            dxy = float(np.linalg.norm(pi[:2] - pj[:2]))
            if dz > z_delta and dxy < xy_radius:
                if pi[2] >= pj[2]:
                    violations.append((ni, nj, dxy, dz))
                else:
                    violations.append((nj, ni, dxy, dz))
    return violations


def segment_to_segment_min_distance(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    samples: int = 41,
) -> float:
    """Distancia mínima sincronizada en t in [0, 1] entre dos trayectorias lineales."""
    ts = np.linspace(0.0, 1.0, samples)
    pa = a0[None, :] + ts[:, None] * (a1 - a0)[None, :]
    pb = b0[None, :] + ts[:, None] * (b1 - b0)[None, :]
    dists = np.linalg.norm(pa - pb, axis=1)
    return float(np.min(dists))


def optimal_slot_assignment(
    current_positions: Dict[str, np.ndarray],
    slots: Sequence[np.ndarray],
    min_clearance: float = 0.24,
) -> Tuple[Dict[str, np.ndarray], bool]:
    """Asigna N drones a N slots minimizando distancia y evitando cruces.

    Retorna (asignación {name: slot}, simultaneous_safe).
    """
    names = list(current_positions.keys())
    n = len(names)
    if n != len(slots):
        raise ValueError(f'Cantidad de drones ({n}) != cantidad de slots ({len(slots)})')
    if n == 1:
        return {names[0]: np.asarray(slots[0], dtype=float).copy()}, True

    best_safe_cost = float('inf')
    best_safe_perm: Tuple[int, ...] | None = None
    best_any_cost = float('inf')
    best_any_perm: Tuple[int, ...] = tuple(range(n))

    for perm in permutations(range(n)):
        cost = sum(
            float(np.linalg.norm(current_positions[names[i]] - slots[perm[i]]))
            for i in range(n)
        )
        if cost < best_any_cost:
            best_any_cost = cost
            best_any_perm = perm

        min_pair = float('inf')
        for i in range(n):
            for j in range(i + 1, n):
                d = segment_to_segment_min_distance(
                    current_positions[names[i]],
                    slots[perm[i]],
                    current_positions[names[j]],
                    slots[perm[j]],
                )
                if d < min_pair:
                    min_pair = d
        if min_pair >= min_clearance and cost < best_safe_cost:
            best_safe_cost = cost
            best_safe_perm = perm

    if best_safe_perm is not None:
        return {names[i]: np.asarray(slots[best_safe_perm[i]], dtype=float).copy() for i in range(n)}, True
    return {names[i]: np.asarray(slots[best_any_perm[i]], dtype=float).copy() for i in range(n)}, False


def check_segment_wall_clearance(
    p0: np.ndarray,
    p1: np.ndarray,
    wall: WallWindowGeometry,
    standoff: float,
    samples: int = 25,
) -> bool:
    """True si todo el segmento [p0, p1] mantiene |s(p)| >= standoff (mismo sector)."""
    ts = np.linspace(0.0, 1.0, samples)
    pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
    signed = (pts - wall.center[None, :]) @ wall.normal
    if np.min(signed) < 0.0 < np.max(signed):
        return False
    return bool(np.min(np.abs(signed)) >= standoff - 1e-6)


def default_ground_origins(
    drone_names: Sequence[str],
    centroid: Sequence[float],
    spacing: float,
    wall: WallWindowGeometry,
    env: EnvironmentConfig,
) -> Dict[str, np.ndarray]:
    """Genera posiciones de ORIGEN en el piso (Z=0) alrededor de un centroide.

    Las ubicaciones se distribuyen a lo largo de la tangente horizontal de la pared
    para que queden en el mismo sector, fuera de formación (> 0.30 m) y sin downwash.
    """
    n = len(drone_names)
    c = np.asarray(centroid, dtype=float).reshape(3).copy()
    c[2] = env.z_min
    if n == 1:
        p = clamp_to_environment(c, env, margin=env.planning_margin, z_min_override=env.z_min)
        p[2] = env.z_min
        return {drone_names[0]: p}

    # Dirección horizontal paralela a la pared
    u_horiz = wall.tangent_u.copy()
    u_horiz[2] = 0.0
    u_norm = float(np.linalg.norm(u_horiz))
    if u_norm < 1e-6:
        u_horiz = np.array([0.0, 1.0, 0.0])
    else:
        u_horiz /= u_norm

    offsets_scalar = [(i - 0.5 * (n - 1)) * spacing for i in range(n)]
    out: Dict[str, np.ndarray] = {}
    for name, off in zip(drone_names, offsets_scalar):
        p = c + off * u_horiz
        p = clamp_to_environment(p, env, margin=env.planning_margin, z_min_override=env.z_min)
        p[2] = env.z_min
        out[name] = p
    return out
