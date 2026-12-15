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

    # Debe haber 3 despegues (1 por ronda) y 3 permanencias en OBJETIVO balanceadas:
    # Ronda 1: [cf1] (y aterriza), Ronda 2: [cf2, cf3], Ronda 3: [cf1, cf2, cf3] -> 2 rondas por dron
    takeoffs = [st for st in plan.steps if st.stage == MissionStage.TAKEOFF]
    dwells = [st for st in plan.steps if st.stage == MissionStage.DWELL_TARGET]
    assert [st.get_active_drones() for st in takeoffs] == [['cf1'], ['cf2', 'cf3'], ['cf1', 'cf2', 'cf3']]
    assert [st.get_active_drones() for st in dwells] == [['cf1'], ['cf2', 'cf3'], ['cf1', 'cf2', 'cf3']]
    # Cada dron participa exactamente en 2 rondas de misión
    for nm in ('cf1', 'cf2', 'cf3'):
        assert sum(1 for st in dwells if nm in st.get_active_drones()) == 2
    lands = [st for st in plan.steps if st.stage == MissionStage.LAND]
    assert [st.get_active_drones() for st in lands] == [['cf1'], ['cf1', 'cf2', 'cf3']]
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


def test_planner_single_file_window_crossing_moves_all_drones_simultaneously():
    """En pared vertical/rotada, los 3 CFs cruzan la ventana en un solo paso en fila india."""
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.origin_centroid = (-1.2, 0.0, 0.0)
    cfg.mission.target_centroid = (1.2, 0.0, 1.0)
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    plan = MissionPlanner(cfg).plan(wall)
    cross_out = [st for st in plan.steps if st.stage == MissionStage.WINDOW_CROSS_OUT]
    cross_ret = [st for st in plan.steps if st.stage == MissionStage.WINDOW_CROSS_RET]

    # Un único paso simultáneo de ida y uno de vuelta (en lugar de 3 pasos 1 a 1)
    assert len(cross_out) == 1
    assert len(cross_ret) == 1

    for st in (cross_out[0], cross_ret[0]):
        assert not st.in_formation
        for s in np.linspace(0.1, 0.9, 17):
            pos, vel, acc = st.evaluate(float(s))
            # Todos los drones se mueven en simultáneo durante el cruce en fila india
            for nm, v in vel.items():
                assert np.linalg.norm(v) > 0.05, f'{nm} detenido durante cruce single_file en s={s}'
            for nm, a in acc.items():
                assert np.linalg.norm(a) <= cfg.control.max_acceleration + 0.02
            # Fuera de banda de formación ([0.25, 0.30] m): separación >= 0.35 m
            for _, _, d in pairwise_distances(pos):
                assert d >= cfg.formation.max_distance + 0.05


def test_planner_respects_dynamic_limits_and_target_duration():
    """Verifica ||v|| <= v_max, ||a|| <= a_max y escalado exacto a target_duration."""
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.origin_centroid = (-1.2, 0.0, 0.0)
    cfg.mission.target_centroid = (1.2, 0.0, 1.0)
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    plan_fast = MissionPlanner(cfg).plan(wall)
    v_peak, a_peak = plan_fast.max_dynamics()
    v_cap = max(
        cfg.control.max_velocity,
        cfg.control.formation_max_velocity,
        cfg.control.window_max_velocity,
        cfg.control.takeoff_speed,
        cfg.control.landing_speed,
    )
    assert v_peak <= v_cap + 0.02
    assert a_peak <= cfg.control.max_acceleration + 0.05

    # Escalar a un tiempo objetivo mayor mantiene la factibilidad y cumple el tiempo pedido
    requested_t = plan_fast.total_duration + 8.0
    cfg.mission.target_duration = requested_t
    plan_timed = MissionPlanner(cfg).plan(wall)
    assert np.isclose(plan_timed.total_duration, requested_t, atol=1e-2)
    v_peak2, a_peak2 = plan_timed.max_dynamics()
    assert v_peak2 < v_peak
    assert a_peak2 < a_peak
