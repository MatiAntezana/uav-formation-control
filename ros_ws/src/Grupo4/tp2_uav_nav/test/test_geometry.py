"""Tests unitarios de geometría SE(3), pared, ventana, entorno, formación y downwash."""

import numpy as np
import pytest

from tp2_uav_nav.config_model import EnvironmentConfig, FormationConfig, WallWindowConfig
from tp2_uav_nav.geometry import (
    WallWindowGeometry,
    check_downwash_violation,
    formation_offsets,
    is_within_environment,
    optimal_slot_assignment,
    pairwise_distances,
    quat_xyzw_to_rot_matrix,
    rot_matrix_to_quat_xyzw,
    yaw_to_quat_xyzw,
)


def test_se3_wall_aligned_and_rotated():
    cfg = WallWindowConfig(wall_thickness=0.10, wall_clearance=0.25, window_radius=0.35, wall_normal_axis='x')
    # Pared rotada 45 grados alrededor de Z
    q = yaw_to_quat_xyzw(np.pi / 4.0)
    w = WallWindowGeometry.from_pose((0.2, -0.1, 1.0), q, cfg)

    expected_n = np.array([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0), 0.0])
    assert np.allclose(w.normal, expected_n, atol=1e-6)
    # Base ortonormal
    assert abs(float(np.dot(w.normal, w.tangent_u))) < 1e-6
    assert abs(float(np.dot(w.normal, w.tangent_w))) < 1e-6
    assert abs(float(np.dot(w.tangent_u, w.tangent_w))) < 1e-6

    # Round-trip SO(3) <-> quaternion
    q_back = rot_matrix_to_quat_xyzw(w.rotation)
    assert np.allclose(quat_xyzw_to_rot_matrix(q_back), w.rotation, atol=1e-6)

    # Sectores opuestos a lo largo de la normal
    p_pos = w.center + 0.8 * w.normal
    p_neg = w.center - 0.8 * w.normal
    assert w.sector(p_pos) == 1
    assert w.sector(p_neg) == -1
    assert np.isclose(w.signed_distance(p_pos), 0.8, atol=1e-6)
    assert np.isclose(w.radial_distance_to_window(p_pos), 0.0, atol=1e-6)


def test_wall_normal_axis_parameterization():
    q_id = (0.0, 0.0, 0.0, 1.0)
    for axis, expected in [('x', [1, 0, 0]), ('y', [0, 1, 0]), ('z', [0, 0, 1])]:
        cfg = WallWindowConfig(wall_normal_axis=axis)
        w = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), q_id, cfg)
        assert np.allclose(w.normal, expected, atol=1e-6)


def test_wall_collision_vs_window_passage():
    cfg = WallWindowConfig(
        wall_thickness=0.10,
        wall_clearance=0.25,
        window_radius=0.35,
        cf_collision_radius=0.05,
        wall_normal_axis='x',
    )
    w = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg)

    # Centro de la ventana: libre de colisión
    assert not w.collides_with_wall((0.0, 0.0, 1.0))
    # Dentro de la ventana pero tocando el borde (r = 0.32 > 0.35 - 0.05 = 0.30): colisión
    assert w.collides_with_wall((0.0, 0.32, 1.0))
    # Fuera de la ventana sobre la pared: colisión
    assert w.collides_with_wall((0.02, 0.80, 1.0))
    # Lejos de la pared: libre
    assert not w.collides_with_wall((0.50, 0.80, 1.0))
    # Entre espesor y D_P: viola clearance D_P pero no colisiona todavía
    assert not w.collides_with_wall((0.18, 0.80, 1.0))
    assert w.violates_clearance_dp((0.18, 0.80, 1.0))


def test_formation_geometry_all_levels_respect_band_and_coplanarity():
    fcfg = FormationConfig(min_distance=0.25, max_distance=0.30, nominal_distance=0.275)
    for n in (1, 2, 3):
        offs = formation_offsets(n, fcfg)
        assert len(offs) == n
        # Todos coplanares (dz == 0) para eliminar downwash
        for o in offs:
            assert abs(float(o[2])) < 1e-9
        positions = {f'cf{i + 1}': o for i, o in enumerate(offs)}
        for _, _, dist in pairwise_distances(positions):
            assert fcfg.min_distance <= dist <= fcfg.max_distance
            assert np.isclose(dist, fcfg.nominal_distance, atol=1e-6)


def test_environment_bounds_and_downwash():
    env = EnvironmentConfig()
    assert is_within_environment((0.0, 0.0, 1.0), env)
    assert not is_within_environment((2.05, 0.0, 1.0), env)
    assert not is_within_environment((0.0, 0.0, -0.01), env)

    # Apilamiento vertical -> viola downwash
    stacked = {'cf1': np.array([0.0, 0.0, 1.0]), 'cf2': np.array([0.05, 0.0, 0.6])}
    dw = check_downwash_violation(stacked, xy_radius=0.18, z_delta=0.08)
    assert len(dw) == 1
    assert dw[0][0] == 'cf1' and dw[0][1] == 'cf2'

    # Coplanares a 0.275 m -> sin downwash
    coplanar = {'cf1': np.array([0.0, 0.0, 1.0]), 'cf2': np.array([0.275, 0.0, 1.0])}
    assert check_downwash_violation(coplanar, xy_radius=0.18, z_delta=0.08) == []


def test_optimal_slot_assignment_avoids_crossing():
    current = {
        'cf1': np.array([-1.0, -0.4, 0.8]),
        'cf2': np.array([-1.0, 0.0, 0.8]),
        'cf3': np.array([-1.0, 0.4, 0.8]),
    }
    slots = [
        np.array([-0.8, 0.4, 0.8]),
        np.array([-0.8, -0.4, 0.8]),
        np.array([-0.8, 0.0, 0.8]),
    ]
    assign, safe = optimal_slot_assignment(current, slots, min_clearance=0.25)
    assert safe
    assert np.allclose(assign['cf1'], [-0.8, -0.4, 0.8])
    assert np.allclose(assign['cf2'], [-0.8, 0.0, 0.8])
    assert np.allclose(assign['cf3'], [-0.8, 0.4, 0.8])
