"""Tests unitarios de la formulación unificada Path-Velocity C^2 (trajectories.py)."""

import numpy as np

from tp2_uav_nav.trajectories import (
    ArcLengthPath,
    compute_min_duration,
    compute_step_dynamics,
    evaluate_path_at_progress,
    smooth_s_curve,
)


def test_smooth_s_curve_boundary_conditions_and_c2_continuity():
    s0, v0, a0 = smooth_s_curve(0.0)
    s1, v1, a1 = smooth_s_curve(1.0)
    assert np.isclose(s0, 0.0, atol=1e-12)
    assert np.isclose(s1, 1.0, atol=1e-12)
    assert np.isclose(v0, 0.0, atol=1e-12)
    assert np.isclose(v1, 0.0, atol=1e-12)
    assert np.isclose(a0, 0.0, atol=1e-12)
    assert np.isclose(a1, 0.0, atol=1e-12)

    # Verificar derivadas numéricas vs analíticas en todo [0, 1]
    eps = 1e-6
    for s in np.linspace(0.02, 0.98, 49):
        sig, dsig, d2sig = smooth_s_curve(float(s))
        sig_p, dsig_p, _ = smooth_s_curve(float(s + eps))
        sig_m, dsig_m, _ = smooth_s_curve(float(s - eps))
        assert np.isclose(dsig, (sig_p - sig_m) / (2.0 * eps), atol=1e-4)
        assert np.isclose(d2sig, (dsig_p - dsig_m) / (2.0 * eps), atol=1e-3)


def test_arc_length_path_exact_unit_tangent_and_curvature_in_turn():
    # Giro de 90 grados con radio de empalme R = 0.25 m
    pts = [
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 1.0]),
    ]
    path = ArcLengthPath(pts, blend_radius=0.25)

    # Longitud exacta: 2*(1 - 0.25) + (pi/2)*0.25
    expected_len = 1.5 + 0.5 * np.pi * 0.25
    assert np.isclose(path.total_length, expected_len, atol=1e-6)
    assert np.isclose(path.min_turn_radius, 0.25, atol=1e-6)

    # Tangente unitaria en todo el camino y curvatura 1/R en el centro del arco
    for u in np.linspace(0.0, path.total_length, 41):
        _, tang, _ = path.evaluate(float(u))
        assert np.isclose(np.linalg.norm(tang), 1.0, atol=1e-6)

    _, _, curv_mid = path.evaluate(0.5 * path.total_length)
    assert np.isclose(np.linalg.norm(curv_mid), 1.0 / 0.25, atol=1e-6)


def test_compute_min_duration_enforces_velocity_and_centripetal_acceleration():
    # Camino con esquina cerrada: la aceleración centrípeta limita la velocidad en la curva
    pts = [
        np.array([0.0, 0.0, 1.0]),
        np.array([0.6, 0.0, 1.0]),
        np.array([0.6, 0.6, 1.0]),
    ]
    path = ArcLengthPath(pts, blend_radius=0.12)
    v_max = 1.0
    a_max = 1.5

    t_min = compute_min_duration({'cf1': path}, v_max=v_max, a_max=a_max)
    peak_v, peak_a = compute_step_dynamics({'cf1': path}, duration=t_min)
    assert peak_v <= v_max + 1e-3
    assert peak_a <= a_max + 1e-2

    # Pedir una duración objetivo mayor se respeta exactamente y reduce picos
    t_target = t_min + 2.0
    t_used = compute_min_duration({'cf1': path}, v_max=v_max, a_max=a_max, target_duration=t_target)
    assert np.isclose(t_used, t_target, atol=1e-6)
    peak_v2, peak_a2 = compute_step_dynamics({'cf1': path}, duration=t_used)
    assert peak_v2 < peak_v
    assert peak_a2 < peak_a


def test_shared_rail_arc_slices_keep_constant_spacing():
    # Tres drones compartiendo el mismo riel recto con separación exacta de 0.40 m
    pts = [np.array([-1.2, 0.0, 1.0]), np.array([1.2, 0.0, 1.0])]
    rail = ArcLengthPath(pts, blend_radius=0.20)
    d_sf = 0.40
    slices = {
        'cf1': (0.80, rail.total_length),
        'cf2': (0.40, rail.total_length - 0.40),
        'cf3': (0.00, rail.total_length - 0.80),
    }

    for s in np.linspace(0.0, 1.0, 25):
        p1, v1, a1 = evaluate_path_at_progress(rail, float(s), duration=2.5, arc_slice=slices['cf1'])
        p2, v2, a2 = evaluate_path_at_progress(rail, float(s), duration=2.5, arc_slice=slices['cf2'])
        p3, v3, a3 = evaluate_path_at_progress(rail, float(s), duration=2.5, arc_slice=slices['cf3'])
        assert np.isclose(np.linalg.norm(p1 - p2), d_sf, atol=1e-6)
        assert np.isclose(np.linalg.norm(p2 - p3), d_sf, atol=1e-6)
        assert np.allclose(v1, v2, atol=1e-6)
        assert np.allclose(a1, a3, atol=1e-6)
