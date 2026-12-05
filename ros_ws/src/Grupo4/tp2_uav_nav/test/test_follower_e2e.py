"""Tests de simulación cerrada end-to-end (Simulador 3D + Planner + Follower + Safety).

Valida en lazo cerrado con inercia de velocidad y ruido de medición:
- Nivel 1 (1 CF), Nivel 2 (2 CFs en formación) y Nivel 3 (3 CFs en formación).
- Banda estricta de formación [0.25, 0.30] m durante todo tramo de formación.
- Cero colisiones con pared, cero salidas del entorno, cero violaciones de downwash.
- Permanencia >= 2.0 s en OBJETIVO y aterrizaje final en ORIGEN.
- Respuesta ante inyección de las 4 fallas obligatorias de E-stop.
"""

import numpy as np
import pytest

from tp2_uav_nav.config_model import TP2Config
from tp2_uav_nav.follower import FormationFollower
from tp2_uav_nav.geometry import WallWindowGeometry, pairwise_distances, yaw_to_quat_xyzw
from tp2_uav_nav.planner import MissionPlanner, MissionStage
from tp2_uav_nav.safety import EmergencyCode, SafetyMonitor
from tp2_uav_nav.sim_node import MultiCrazyflieSim


def run_closed_loop_sim(
    cfg: TP2Config,
    wall: WallWindowGeometry,
    fault_at_sec: float | None = None,
    fault_spec: str = '',
    max_time: float = 120.0,
):
    sim = MultiCrazyflieSim(cfg, wall)
    plan = MissionPlanner(cfg).plan(wall)
    follower = FormationFollower(cfg, plan)
    safety = SafetyMonitor(cfg)

    dt = 1.0 / cfg.control.rate_hz
    t = 0.0
    safety.arm(0.0, plan.drone_names)

    formation_dists = []
    all_pair_dists = []
    dwell_max = 0.0
    visited_stages = set()
    fault_injected = False

    while t < max_time:
        t += dt
        if fault_at_sec is not None and not fault_injected and t >= fault_at_sec:
            sim.inject_fault(fault_spec)
            fault_injected = True

        measured = sim.measured_positions(add_noise=True)
        for nm in measured:
            safety.register_pose(nm, t)

        cur_step = follower.current_step
        enforce_alt = cur_step.enforce_min_altitude if cur_step is not None else False
        alt_drones = cur_step.get_altitude_drones() if cur_step is not None else []
        ev = safety.check(
            t,
            measured,
            wall,
            enforce_min_altitude=enforce_alt,
            expected_drones=plan.drone_names,
            altitude_drones=alt_drones,
        )
        if ev.triggered:
            follower.trigger_emergency()

        out = follower.step(dt, measured)
        visited_stages.add(out.stage)
        if out.stage == MissionStage.DWELL_TARGET:
            dwell_max = max(dwell_max, out.dwell_elapsed)

        # Registrar métricas reales (ground truth del simulador)
        gt = {nm: sim.states[nm].position.copy() for nm in plan.drone_names}
        for _, _, d in pairwise_distances(gt):
            all_pair_dists.append(d)
        if out.in_formation:
            active_gt = {nm: gt[nm] for nm in out.active_drones}
            for _, _, d in pairwise_distances(active_gt):
                formation_dists.append(d)

        for nm, cmd in out.commands.items():
            if cmd.action in ('emergency_land', 'land') and nm not in out.active_drones:
                sim.set_land_cmd(nm, cfg.environment.z_min)
            elif cmd.action == 'emergency_land':
                sim.set_land_cmd(nm, cfg.environment.z_min)
            elif cfg.control.control_mode == 'position':
                sim.set_position_cmd(nm, cmd.position)
            else:
                sim.set_velocity_cmd(nm, cmd.velocity)

        sim.step(dt)
        if out.completed:
            break
        if ev.triggered and all(sim.states[nm].position[2] <= 0.03 for nm in plan.drone_names):
            break

    return {
        'completed': follower.completed,
        'time': t,
        'emergency': safety.event,
        'visited_stages': visited_stages,
        'dwell_max': dwell_max,
        'formation_min': min(formation_dists) if formation_dists else None,
        'formation_max': max(formation_dists) if formation_dists else None,
        'global_min_dist': min(all_pair_dists) if all_pair_dists else None,
        'final_positions': {nm: sim.states[nm].position.copy() for nm in plan.drone_names},
        'origins': plan.origins,
    }


@pytest.mark.parametrize('level', [1, 2, 3])
def test_e2e_levels_1_2_3_complete_without_violations(level: int):
    cfg = TP2Config()
    cfg.mission.level = level
    cfg.mission.origin_centroid = (-1.2, 0.0, 0.0)
    cfg.mission.target_centroid = (1.2, 0.0, 1.0)
    cfg.sim.position_noise_std = 0.0015
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    res = run_closed_loop_sim(cfg, wall)
    assert res['completed'], f'Nivel {level} no completo en tiempo limite; estop={res["emergency"]}'
    assert not res['emergency'].triggered, f'E-stop inesperado: {res["emergency"].reason}'
    assert res['dwell_max'] >= 1.98
    assert MissionStage.TAKEOFF in res['visited_stages']
    assert MissionStage.WINDOW_CROSS_OUT in res['visited_stages']
    assert MissionStage.DWELL_TARGET in res['visited_stages']
    assert MissionStage.WINDOW_CROSS_RET in res['visited_stages']
    assert MissionStage.LAND in res['visited_stages']

    # Todos aterrizaron en sus orígenes
    for nm, orig in res['origins'].items():
        final_p = res['final_positions'][nm]
        assert final_p[2] <= 0.05
        assert np.linalg.norm(final_p[:2] - orig[:2]) < 0.06

    if level >= 2:
        assert res['formation_min'] is not None
        assert res['formation_min'] >= cfg.formation.min_distance, (
            f'Min dist en formacion violada: {res["formation_min"]:.4f} m'
        )
        assert res['formation_max'] <= cfg.formation.max_distance, (
            f'Max dist en formacion violada: {res["formation_max"]:.4f} m'
        )
        assert res['global_min_dist'] >= cfg.safety.min_inter_cf_distance + 0.05


def test_e2e_rotated_wall_level_3():
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.origin_centroid = (-1.1, -0.6, 0.0)
    cfg.mission.target_centroid = (1.1, 0.6, 0.95)
    q = yaw_to_quat_xyzw(np.deg2rad(30.0))
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 0.95), q, cfg.wall_window)

    res = run_closed_loop_sim(cfg, wall)
    assert res['completed']
    assert not res['emergency'].triggered
    assert cfg.formation.min_distance <= res['formation_min'] <= res['formation_max'] <= cfg.formation.max_distance


@pytest.mark.parametrize(
    'fault_spec,expected_code',
    [
        ('wall_hit:cf1', EmergencyCode.WALL_COLLISION),
        ('out_of_bounds:cf1', EmergencyCode.OUT_OF_BOUNDS),
        ('pose_drop:cf2', EmergencyCode.POSE_TIMEOUT),
        ('inter_cf', EmergencyCode.INTER_CF_COLLISION),
    ],
)
def test_e2e_emergency_stop_triggers_land_all(fault_spec: str, expected_code: EmergencyCode):
    cfg = TP2Config()
    cfg.mission.level = 2
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    res = run_closed_loop_sim(cfg, wall, fault_at_sec=3.0, fault_spec=fault_spec, max_time=25.0)
    assert res['emergency'].triggered
    assert res['emergency'].code == expected_code
    # Todas las aeronaves aterrizaron tras el E-stop
    for nm, p in res['final_positions'].items():
        assert p[2] <= 0.05, f'{nm} no aterrizo tras E-stop ({expected_code}): z={p[2]}'


def test_e2e_progressive_join_1_to_2_to_3():
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.progressive_join = True
    cfg.mission.origin_centroid = (-1.2, 0.0, 0.0)
    cfg.mission.target_centroid = (1.2, 0.0, 1.0)
    cfg.sim.position_noise_std = 0.0015
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    res = run_closed_loop_sim(cfg, wall, max_time=260.0)
    assert res['completed'], f'Modo progresivo no completo; estop={res["emergency"]}'
    assert not res['emergency'].triggered, f'E-stop inesperado: {res["emergency"].reason}'
    assert res['dwell_max'] >= 1.98
    assert cfg.formation.min_distance <= res['formation_min'] <= res['formation_max'] <= cfg.formation.max_distance
    assert res['global_min_dist'] >= cfg.safety.min_inter_cf_distance + 0.05
    for nm, orig in res['origins'].items():
        final_p = res['final_positions'][nm]
        assert final_p[2] <= 0.05
        assert np.linalg.norm(final_p[:2] - orig[:2]) < 0.06


def test_e2e_horizontal_ceiling_wall_level_3():
    """Simulación cerrada 3 CFs atravesando ventana horizontal en techo (normal = [0, 0, 1])."""
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.cruise_altitude = 0.75
    cfg.mission.origin_centroid = (-1.0, 0.0, 0.0)
    cfg.mission.target_centroid = (1.0, 0.0, 1.65)
    cfg.wall_window.wall_normal_axis = 'z'
    cfg.wall_window.window_radius = 0.38
    cfg.environment.planning_margin = 0.16
    cfg.formation.window_standoff_extra = 0.10
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.15), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    res = run_closed_loop_sim(cfg, wall, max_time=140.0)
    assert res['completed'], f'Techo horizontal no completo; estop={res["emergency"]}'
    assert not res['emergency'].triggered, f'E-stop inesperado en techo: {res["emergency"].reason}'
    assert res['dwell_max'] >= 1.98
    assert cfg.formation.min_distance <= res['formation_min'] <= res['formation_max'] <= cfg.formation.max_distance
    assert res['global_min_dist'] >= cfg.safety.min_inter_cf_distance + 0.05


def test_e2e_tilted_45deg_wall_level_3():
    """Simulación cerrada 3 CFs atravesando pared inclinada 45° en 3D."""
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.cruise_altitude = 0.75
    cfg.mission.origin_centroid = (-1.1, 0.0, 0.0)
    cfg.mission.target_centroid = (1.1, 0.0, 1.55)
    cfg.wall_window.wall_normal_axis = 'x'
    half = -0.5 * np.deg2rad(45.0)
    q_pitch = (0.0, float(np.sin(half)), 0.0, float(np.cos(half)))
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.10), q_pitch, cfg.wall_window)

    res = run_closed_loop_sim(cfg, wall, max_time=140.0)
    assert res['completed'], f'Pared inclinada no completo; estop={res["emergency"]}'
    assert not res['emergency'].triggered, f'E-stop inesperado en pared inclinada: {res["emergency"].reason}'
    assert res['dwell_max'] >= 1.98
    assert cfg.formation.min_distance <= res['formation_min'] <= res['formation_max'] <= cfg.formation.max_distance


@pytest.mark.parametrize('progressive', [False, True])
def test_e2e_open_loop_1ms_level_3(progressive: bool):
    """Simulacion en lazo abierto (referencias por tiempo a ~1 m/s) con 3 CFs."""
    cfg = TP2Config()
    cfg.mission.level = 3
    cfg.mission.progressive_join = progressive
    cfg.mission.origin_centroid = (-1.2, 0.0, 0.0)
    cfg.mission.target_centroid = (1.2, 0.0, 1.0)
    cfg.control.open_loop = True
    cfg.control.control_mode = 'position'
    cfg.control.max_velocity = 1.0
    cfg.control.formation_max_velocity = 0.90
    cfg.control.window_max_velocity = 0.95
    cfg.control.takeoff_speed = 0.70
    cfg.control.landing_speed = 0.65
    cfg.control.max_acceleration = 1.80
    cfg.sim.max_speed = 1.8
    cfg.sim.position_noise_std = 0.002
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    res = run_closed_loop_sim(cfg, wall, max_time=120.0)
    assert res['completed'], f'Lazo abierto (progressive={progressive}) no completo; estop={res["emergency"]}'
    assert not res['emergency'].triggered, f'E-stop inesperado en lazo abierto: {res["emergency"].reason}'
    assert res['dwell_max'] >= 1.98
    assert cfg.formation.min_distance <= res['formation_min'] <= res['formation_max'] <= cfg.formation.max_distance
    assert res['global_min_dist'] >= cfg.safety.min_inter_cf_distance + 0.04
    for nm, orig in res['origins'].items():
        final_p = res['final_positions'][nm]
        assert final_p[2] <= 0.06
        assert np.linalg.norm(final_p[:2] - orig[:2]) < 0.08
