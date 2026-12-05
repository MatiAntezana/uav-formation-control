"""Tests del generador de trayectorias para Niveles 1, 2 y 3, pared rotada y mismo sector."""

import numpy as np
import pytest

from tp2_uav_nav.config_model import TP2Config
from tp2_uav_nav.geometry import (
    WallWindowGeometry,
    check_downwash_violation,
    is_within_environment,
    pairwise_distances,
    yaw_to_quat_xyzw,
)
from tp2_uav_nav.planner import MissionPlanner, MissionStage


@pytest.mark.parametrize('level', [1, 2, 3])
def test_planner_generates_valid_round_trip_crossing_wall(level: int):
    cfg = TP2Config()
    cfg.mission.level = level
    cfg.mission.origin_centroid = (-1.2, 0.0, 0.0)
    cfg.mission.target_centroid = (1.2, 0.0, 1.0)
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    plan = MissionPlanner(cfg).plan(wall)
    assert plan.crosses_wall
    assert plan.steps[0].stage == MissionStage.TAKEOFF
    assert plan.steps[-1].stage == MissionStage.LAND
    assert any(st.stage == MissionStage.DWELL_TARGET and st.dwell_time == 2.0 for st in plan.steps)
    assert any(st.stage == MissionStage.WINDOW_CROSS_OUT for st in plan.steps)
    assert any(st.stage == MissionStage.WINDOW_CROSS_RET for st in plan.steps)

    # Verificar restricciones sobre TODA la trayectoria planeada
    for st in plan.steps:
        # No debe volar en formación durante despegue, aterrizaje ni cruce por ventana
        if st.stage in (
            MissionStage.TAKEOFF,
            MissionStage.LAND,
            MissionStage.WINDOW_CROSS_OUT,
            MissionStage.WINDOW_CROSS_RET,
        ):
            assert not st.in_formation

        for s in np.linspace(0.0, 1.0, 21):
            pos, _, _ = st.evaluate(float(s))
            for nm, p in pos.items():
                assert is_within_environment(p, cfg.environment), f'{nm} fuera de entorno en {st.stage}: {p}'
                assert not wall.collides_with_wall(p), f'{nm} colisiona pared en {st.stage}: {p}'
                if st.enforce_min_altitude:
                    assert p[2] >= cfg.mission.min_flight_altitude - 1e-6

            # Nunca violar distancia de emergencia ni downwash
            for a, b, d in pairwise_distances(pos):
                assert d >= cfg.safety.min_inter_cf_distance + 0.05, (
                    f'Distancia baja en {st.stage} ({st.description}): {a}-{b}={d:.3f} m'
                )
                if st.in_formation:
                    assert cfg.formation.min_distance <= d <= cfg.formation.max_distance, (
                        f'Formacion violada en {st.stage}: {a}-{b}={d:.3f} m'
                    )
            assert check_downwash_violation(pos, cfg.safety.downwash_xy_radius, cfg.safety.downwash_z_delta) == []


def test_planner_same_sector_skips_window():
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.origin_centroid = (-1.3, -0.8, 0.0)
    cfg.mission.target_centroid = (-1.1, 0.9, 0.9)
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    plan = MissionPlanner(cfg).plan(wall)
    assert not plan.crosses_wall
    assert not any(st.stage == MissionStage.WINDOW_CROSS_OUT for st in plan.steps)
    assert any(st.stage == MissionStage.DWELL_TARGET for st in plan.steps)


def test_planner_rotated_wall_se3():
    cfg = TP2Config()
    cfg.mission.level = 3
    q = yaw_to_quat_xyzw(np.deg2rad(35.0))
    wall = WallWindowGeometry.from_pose((0.1, -0.1, 0.95), q, cfg.wall_window)
    cfg.mission.origin_centroid = (-1.1, -0.7, 0.0)
    cfg.mission.target_centroid = (1.1, 0.7, 0.95)

    plan = MissionPlanner(cfg).plan(wall)
    assert plan.crosses_wall
    for st in plan.steps:
        for s in np.linspace(0.0, 1.0, 15):
            pos, _, _ = st.evaluate(float(s))
            for p in pos.values():
                assert is_within_environment(p, cfg.environment)
                assert not wall.collides_with_wall(p)
            for _, _, d in pairwise_distances(pos):
                assert d >= cfg.safety.min_inter_cf_distance + 0.05
                if st.in_formation:
                    assert cfg.formation.min_distance <= d <= cfg.formation.max_distance


def test_planner_progressive_join_1_to_2_to_3():
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.progressive_join = True
    cfg.mission.origin_centroid = (-1.2, 0.0, 0.0)
    cfg.mission.target_centroid = (1.2, 0.0, 1.0)
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    plan = MissionPlanner(cfg).plan(wall)
    assert plan.crosses_wall

    # Debe haber 3 despegues (1 por ronda) y 3 permanencias en OBJETIVO (1, 2 y 3 CFs)
    takeoffs = [st for st in plan.steps if st.stage == MissionStage.TAKEOFF]
    dwells = [st for st in plan.steps if st.stage == MissionStage.DWELL_TARGET]
    assert [len(st.get_active_drones()) for st in takeoffs] == [1, 2, 3]
    assert [len(st.get_active_drones()) for st in dwells] == [1, 2, 3]
    assert plan.steps[-1].stage == MissionStage.LAND

    for st in plan.steps:
        active = st.get_active_drones()
        alt_drones = st.get_altitude_drones()
        for s in np.linspace(0.0, 1.0, 15):
            pos, _, _ = st.evaluate(float(s))
            for nm, p in pos.items():
                assert is_within_environment(p, cfg.environment)
                assert not wall.collides_with_wall(p)
                if nm in alt_drones:
                    assert p[2] >= cfg.mission.min_flight_altitude - 1e-6

            # Nunca colisión ni downwash (ni siquiera sobre drones en tierra)
            for a, b, d in pairwise_distances(pos):
                assert d >= cfg.safety.min_inter_cf_distance + 0.05
            assert check_downwash_violation(pos, cfg.safety.downwash_xy_radius, cfg.safety.downwash_z_delta) == []

            # En formación, los drones activos respetan [0.25, 0.30] m
            if st.in_formation:
                active_pos = {nm: pos[nm] for nm in active}
                for _, _, d in pairwise_distances(active_pos):
                    assert cfg.formation.min_distance <= d <= cfg.formation.max_distance


def test_planner_horizontal_ceiling_wall_no_downwash():
    """Pared horizontal tipo techo (normal = [0, 0, 1]) con 3 CFs y cero downwash."""
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.cruise_altitude = 0.75
    cfg.mission.origin_centroid = (-1.0, 0.0, 0.0)
    cfg.mission.target_centroid = (1.0, 0.0, 1.65)
    cfg.wall_window.wall_normal_axis = 'z'
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.15), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)
    assert np.allclose(wall.normal, [0.0, 0.0, 1.0], atol=1e-6)

    plan = MissionPlanner(cfg).plan(wall)
    assert plan.crosses_wall
    for st in plan.steps:
        for s in np.linspace(0.0, 1.0, 15):
            pos, _, _ = st.evaluate(float(s))
            for nm, p in pos.items():
                assert is_within_environment(p, cfg.environment), f'{nm} fuera de entorno en {st.stage}: {p}'
                assert not wall.collides_with_wall(p), f'{nm} colisiona techo en {st.stage}: {p}'
                if st.enforce_min_altitude:
                    assert p[2] >= cfg.mission.min_flight_altitude - 1e-6
            for a, b, d in pairwise_distances(pos):
                assert d >= cfg.safety.min_inter_cf_distance + 0.05
                if st.in_formation:
                    assert cfg.formation.min_distance <= d <= cfg.formation.max_distance
            dw = check_downwash_violation(pos, cfg.safety.downwash_xy_radius, cfg.safety.downwash_z_delta)
            assert dw == [], f'Downwash detectado en techo ({st.stage}, {st.description}): {dw}'


def test_planner_tilted_45deg_wall_3d_no_downwash():
    """Pared inclinada 45° en 3D (pitch sobre eje Y) con 3 CFs y cero downwash."""
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.cruise_altitude = 0.75
    cfg.mission.origin_centroid = (-1.1, 0.0, 0.0)
    cfg.mission.target_centroid = (1.1, 0.0, 1.55)
    cfg.wall_window.wall_normal_axis = 'x'
    # Rotación de -45° alrededor de Y -> normal = [cos(45), 0, sin(45)]
    half = -0.5 * np.deg2rad(45.0)
    q_pitch = (0.0, float(np.sin(half)), 0.0, float(np.cos(half)))
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.10), q_pitch, cfg.wall_window)
    assert abs(wall.normal[2]) > 0.65

    plan = MissionPlanner(cfg).plan(wall)
    assert plan.crosses_wall
    for st in plan.steps:
        for s in np.linspace(0.0, 1.0, 15):
            pos, _, _ = st.evaluate(float(s))
            for p in pos.values():
                assert is_within_environment(p, cfg.environment)
                assert not wall.collides_with_wall(p)
            for _, _, d in pairwise_distances(pos):
                assert d >= cfg.safety.min_inter_cf_distance + 0.05
                if st.in_formation:
                    assert cfg.formation.min_distance <= d <= cfg.formation.max_distance
            assert check_downwash_violation(pos, cfg.safety.downwash_xy_radius, cfg.safety.downwash_z_delta) == []
