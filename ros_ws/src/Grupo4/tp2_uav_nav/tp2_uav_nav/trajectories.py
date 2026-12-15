"""Trayectorias 3D parametrizadas por longitud de arco y perfil temporal C^2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_RAMP_FRACTION: float = 0.25


def smooth_s_curve(s: float, ramp: float = DEFAULT_RAMP_FRACTION) -> Tuple[float, float, float]:
    """Perfil temporal C^2 en s in [0, 1] con velocidad y aceleración nulas en extremos.
    Retorna (sigma, dsigma_ds, d2sigma_ds2)."""
    sc = float(np.clip(s, 0.0, 1.0))
    r = float(np.clip(ramp, 0.05, 0.5))
    v_peak = 1.0 / (1.0 - r)

    if sc <= r:
        tau = sc / r
        tau2 = tau * tau
        sigma = v_peak * r * (tau2 * tau - 0.5 * tau2 * tau2)
        dsigma = v_peak * (3.0 * tau2 - 2.0 * tau2 * tau)
        d2sigma = (v_peak / r) * (6.0 * tau * (1.0 - tau))
        return sigma, dsigma, d2sigma

    if sc >= 1.0 - r:
        tau = (1.0 - sc) / r
        tau2 = tau * tau
        sigma = 1.0 - v_peak * r * (tau2 * tau - 0.5 * tau2 * tau2)
        dsigma = v_peak * (3.0 * tau2 - 2.0 * tau2 * tau)
        d2sigma = -(v_peak / r) * (6.0 * tau * (1.0 - tau))
        return sigma, dsigma, d2sigma

    sigma = 0.5 * v_peak * r + v_peak * (sc - r)
    return sigma, v_peak, 0.0


@dataclass(frozen=True)
class _LineSegment:
    start: np.ndarray
    direction: np.ndarray
    length: float

    def evaluate(self, local_u: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self.start + local_u * self.direction
        return pos, self.direction.copy(), np.zeros(3, dtype=float)


@dataclass(frozen=True)
class _ArcSegment:
    center: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    radius: float
    angle: float
    length: float

    def evaluate(self, local_u: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = local_u / self.radius
        ct = float(np.cos(theta))
        st = float(np.sin(theta))
        radial = ct * self.e1 + st * self.e2
        pos = self.center + self.radius * radial
        tangent = -st * self.e1 + ct * self.e2
        curvature_vec = -(1.0 / self.radius) * radial
        return pos, tangent, curvature_vec


def _deduplicate_waypoints(waypoints: Sequence[np.ndarray], tol: float = 1e-6) -> List[np.ndarray]:
    cleaned: List[np.ndarray] = []
    for pt in waypoints:
        p = np.asarray(pt, dtype=float).reshape(3).copy()
        if not cleaned or float(np.linalg.norm(p - cleaned[-1])) > tol:
            cleaned.append(p)
    return cleaned


class ArcLengthPath:
    """Polilínea 3D suavizada con arcos circulares y parametrizada por longitud de arco.
    Devuelve posición, tangente unitaria y vector de curvatura en cualquier u in [0, L]."""

    def __init__(self, waypoints: Sequence[np.ndarray], blend_radius: float = 0.18) -> None:
        pts = _deduplicate_waypoints(waypoints)
        if not pts:
            raise ValueError('ArcLengthPath requiere al menos un punto.')

        self.waypoints: List[np.ndarray] = pts
        self.blend_radius: float = max(0.0, float(blend_radius))
        self._primitives: List[_LineSegment | _ArcSegment] = []
        self._cum_lengths: List[float] = [0.0]
        self._max_curvature: float = 0.0

        self._build_primitives(pts, self.blend_radius)
        self.total_length: float = self._cum_lengths[-1]

    def _build_primitives(self, pts: List[np.ndarray], blend_radius: float) -> None:
        n = len(pts)
        if n == 1:
            return
        if n == 2:
            delta = pts[1] - pts[0]
            length = float(np.linalg.norm(delta))
            if length > 1e-9:
                self._append_primitive(_LineSegment(pts[0], delta / length, length))
            return

        seg_dirs: List[np.ndarray] = []
        seg_lens: List[float] = []
        for i in range(n - 1):
            d = pts[i + 1] - pts[i]
            length = float(np.linalg.norm(d))
            seg_lens.append(length)
            seg_dirs.append(d / max(length, 1e-12))

        n_corners = n - 2
        d_offsets = [0.0] * n_corners
        turn_angles = [0.0] * n_corners
        for c_idx in range(n_corners):
            u1 = seg_dirs[c_idx]
            u2 = seg_dirs[c_idx + 1]
            cos_th = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
            theta = float(np.arccos(cos_th))
            turn_angles[c_idx] = theta
            if blend_radius <= 1e-6 or theta < 1e-3 or theta > np.pi - 1e-3:
                d_offsets[c_idx] = 0.0
                continue
            tan_half = float(np.tan(0.5 * theta))
            d_req = blend_radius * tan_half
            d_offsets[c_idx] = min(d_req, 0.45 * seg_lens[c_idx], 0.45 * seg_lens[c_idx + 1])

        for seg_idx in range(1, n - 2):
            d_left = d_offsets[seg_idx - 1]
            d_right = d_offsets[seg_idx]
            cap = 0.90 * seg_lens[seg_idx]
            if d_left + d_right > cap and (d_left + d_right) > 1e-9:
                scale = cap / (d_left + d_right)
                d_offsets[seg_idx - 1] *= scale
                d_offsets[seg_idx] *= scale

        cur = pts[0].copy()
        for c_idx in range(n_corners):
            vertex = pts[c_idx + 1]
            u1 = seg_dirs[c_idx]
            u2 = seg_dirs[c_idx + 1]
            d_off = d_offsets[c_idx]
            theta = turn_angles[c_idx]

            p_in = vertex - d_off * u1
            p_out = vertex + d_off * u2

            line_vec = p_in - cur
            line_len = float(np.linalg.norm(line_vec))
            if line_len > 1e-9:
                self._append_primitive(_LineSegment(cur, line_vec / line_len, line_len))

            if d_off > 1e-7 and theta > 1e-3:
                radius = d_off / float(np.tan(0.5 * theta))
                n_in = u2 - float(np.dot(u2, u1)) * u1
                n_norm = float(np.linalg.norm(n_in))
                if n_norm > 1e-9 and radius > 1e-6:
                    n_in = n_in / n_norm
                    center = p_in + radius * n_in
                    e1 = -n_in
                    e2 = u1
                    arc_len = radius * theta
                    self._append_primitive(_ArcSegment(center, e1, e2, radius, theta, arc_len))
                    self._max_curvature = max(self._max_curvature, 1.0 / radius)
                    cur = p_out
                else:
                    cur = p_in
            else:
                cur = vertex

        last_vec = pts[-1] - cur
        last_len = float(np.linalg.norm(last_vec))
        if last_len > 1e-9:
            self._append_primitive(_LineSegment(cur, last_vec / last_len, last_len))

    def _append_primitive(self, prim: _LineSegment | _ArcSegment) -> None:
        self._primitives.append(prim)
        self._cum_lengths.append(self._cum_lengths[-1] + prim.length)

    @property
    def max_curvature(self) -> float:
        """Curvatura máxima kappa_max = 1 / R_min a lo largo del camino [1/m]."""
        return self._max_curvature

    @property
    def min_turn_radius(self) -> float:
        """Radio de giro mínimo a lo largo del camino [m] (inf si es recto)."""
        return float('inf') if self._max_curvature <= 1e-9 else (1.0 / self._max_curvature)

    def evaluate(self, u: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evalúa (gamma(u), gamma'(u), gamma''(u)) para longitud de arco u in [0, L]."""
        if not self._primitives or self.total_length <= 1e-9:
            return self.waypoints[0].copy(), np.zeros(3, dtype=float), np.zeros(3, dtype=float)

        uc = float(np.clip(u, 0.0, self.total_length))
        for idx, prim in enumerate(self._primitives):
            u0 = self._cum_lengths[idx]
            u1 = self._cum_lengths[idx + 1]
            if uc <= u1 + 1e-12 or idx == len(self._primitives) - 1:
                local_u = float(np.clip(uc - u0, 0.0, prim.length))
                return prim.evaluate(local_u)
        return self.waypoints[-1].copy(), np.zeros(3, dtype=float), np.zeros(3, dtype=float)


def evaluate_path_at_progress(
    path: ArcLengthPath,
    s: float,
    duration: float,
    ramp: float = DEFAULT_RAMP_FRACTION,
    arc_slice: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evalúa (pos, vel, acc) en s in [0, 1] usando el perfil C^2.
    Admite un sub-intervalo arc_slice=(u_start, u_end) sobre caminos compartidos."""
    u_start = 0.0 if arc_slice is None else float(arc_slice[0])
    u_end = path.total_length if arc_slice is None else float(arc_slice[1])
    span = u_end - u_start

    sigma, dsigma, d2sigma = smooth_s_curve(s, ramp=ramp)
    u = u_start + span * sigma
    pos, tangent, curv = path.evaluate(u)

    T = max(float(duration), 1e-6)
    du_dt = (span * dsigma) / T
    d2u_dt2 = (span * d2sigma) / (T * T)

    vel = tangent * du_dt
    acc = tangent * d2u_dt2 + curv * (du_dt * du_dt)
    return pos, vel, acc


def recommended_blend_radius(
    v_max: float,
    a_max: float,
    max_radius: float = 0.30,
    min_radius: float = 0.08,
) -> float:
    """Radio de giro objetivo R ~ v_max^2 / (0.85 * a_max), acotado a [min_radius, max_radius]."""
    if a_max <= 1e-6:
        return min_radius
    r_ideal = (float(v_max) ** 2) / (0.85 * float(a_max))
    return float(np.clip(r_ideal, min_radius, max_radius))


def compute_min_duration(
    paths: Dict[str, ArcLengthPath],
    v_max: float,
    a_max: float,
    ramp: float = DEFAULT_RAMP_FRACTION,
    arc_slices: Optional[Dict[str, Tuple[float, float]]] = None,
    min_duration: float = 0.25,
    target_duration: Optional[float] = None,
    samples: int = 81,
) -> float:
    """Calcula la duración mínima T que respeta v_max y a_max (incluyendo aceleración centrípeta).
    Si target_duration >= T_min, escala al tiempo pedido."""
    v_peak_unit = 0.0
    a_peak_unit = 0.0

    ts = np.linspace(0.0, 1.0, samples)
    for name, path in paths.items():
        sl = arc_slices.get(name) if arc_slices else None
        span = path.total_length if sl is None else abs(sl[1] - sl[0])
        if span <= 1e-9:
            continue
        for s in ts:
            _, v1, a1 = evaluate_path_at_progress(path, float(s), duration=1.0, ramp=ramp, arc_slice=sl)
            v_norm = float(np.linalg.norm(v1))
            a_norm = float(np.linalg.norm(a1))
            if v_norm > v_peak_unit:
                v_peak_unit = v_norm
            if a_norm > a_peak_unit:
                a_peak_unit = a_norm

    t_req = float(min_duration)
    if v_peak_unit > 1e-9:
        t_req = max(t_req, v_peak_unit / max(float(v_max), 1e-3))
    if a_peak_unit > 1e-9:
        t_req = max(t_req, float(np.sqrt(a_peak_unit / max(float(a_max), 1e-3))))
    if target_duration is not None and target_duration > t_req:
        t_req = float(target_duration)
    return t_req


def compute_step_dynamics(
    paths: Dict[str, ArcLengthPath],
    duration: float,
    ramp: float = DEFAULT_RAMP_FRACTION,
    arc_slices: Optional[Dict[str, Tuple[float, float]]] = None,
    samples: int = 81,
) -> Tuple[float, float]:
    """Devuelve (max_speed [m/s], max_accel [m/s^2]) reales de un paso."""
    max_v = 0.0
    max_a = 0.0
    ts = np.linspace(0.0, 1.0, samples)
    for name, path in paths.items():
        sl = arc_slices.get(name) if arc_slices else None
        for s in ts:
            _, v, a = evaluate_path_at_progress(path, float(s), duration=duration, ramp=ramp, arc_slice=sl)
            max_v = max(max_v, float(np.linalg.norm(v)))
            max_a = max(max_a, float(np.linalg.norm(a)))
    return max_v, max_a
