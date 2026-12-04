"""Tests unitarios de los 4 disparadores obligatorios de parada de emergencia y checks extra."""

import numpy as np

from tp2_uav_nav.config_model import TP2Config
from tp2_uav_nav.geometry import WallWindowGeometry
from tp2_uav_nav.safety import EmergencyCode, SafetyMonitor


def _make_wall(cfg: TP2Config) -> WallWindowGeometry:
    return WallWindowGeometry.from_pose(
        cfg.wall_window.default_window_xyz,
        cfg.wall_window.default_window_quat_xyzw,
        cfg.wall_window,
    )


def test_estop_wall_collision():
    cfg = TP2Config()
    cfg.mission.level = 1
    wall = _make_wall(cfg)
    mon = SafetyMonitor(cfg)
    mon.register_pose('cf1', 1.0)
    mon.arm(1.0, ['cf1'])

    # Dron colisiona con la pared fuera de la ventana
    ev = mon.check(1.02, {'cf1': np.array([0.02, 1.0, 1.0])}, wall)
    assert ev.triggered
    assert ev.code == EmergencyCode.WALL_COLLISION
    assert 'PARED' in ev.reason
    assert 'PARADA DE EMERGENCIA' in ev.format_banner()


def test_estop_out_of_bounds():
    cfg = TP2Config()
    cfg.mission.level = 1
    wall = _make_wall(cfg)
    mon = SafetyMonitor(cfg)
    mon.register_pose('cf1', 1.0)
    mon.arm(1.0, ['cf1'])

    ev = mon.check(1.02, {'cf1': np.array([2.05, 0.0, 1.0])}, wall)
    assert ev.triggered
    assert ev.code == EmergencyCode.OUT_OF_BOUNDS
    assert 'ENTORNO' in ev.reason


def test_estop_pose_timeout_over_0_2_sec():
    cfg = TP2Config()
    cfg.mission.level = 2
    wall = _make_wall(cfg)
    mon = SafetyMonitor(cfg)
    mon.register_pose('cf1', 10.0)
    mon.register_pose('cf2', 10.0)
    mon.arm(10.0, ['cf1', 'cf2'])

    positions = {
        'cf1': np.array([-1.0, -0.3, 0.8]),
        'cf2': np.array([-1.0, 0.3, 0.8]),
    }
    # Dentro del límite (0.15 s): sin emergencia
    assert not mon.check(10.15, positions, wall).triggered

    # cf1 se actualiza pero cf2 supera 0.20 s -> E-STOP
    mon.register_pose('cf1', 10.22)
    ev = mon.check(10.22, positions, wall)
    assert ev.triggered
    assert ev.code == EmergencyCode.POSE_TIMEOUT
    assert 'cf2' in ev.drones


def test_estop_inter_cf_distance_under_0_15m():
    cfg = TP2Config()
    cfg.mission.level = 2
    wall = _make_wall(cfg)
    mon = SafetyMonitor(cfg)
    mon.register_pose('cf1', 1.0)
    mon.register_pose('cf2', 1.0)
    mon.arm(1.0, ['cf1', 'cf2'])

    positions = {
        'cf1': np.array([-1.0, 0.0, 0.8]),
        'cf2': np.array([-1.0, 0.14, 0.8]),
    }
    ev = mon.check(1.05, positions, wall)
    assert ev.triggered
    assert ev.code == EmergencyCode.INTER_CF_COLLISION
    assert set(ev.drones) == {'cf1', 'cf2'}


def test_estop_downwash_and_min_altitude_and_latching():
    cfg = TP2Config()
    cfg.mission.level = 2
    wall = _make_wall(cfg)
    mon = SafetyMonitor(cfg)
    mon.register_pose('cf1', 1.0)
    mon.register_pose('cf2', 1.0)
    mon.arm(1.0, ['cf1', 'cf2'])

    # Apilamiento vertical (downwash)
    ev = mon.check(
        1.05,
        {'cf1': np.array([-1.0, 0.0, 1.1]), 'cf2': np.array([-1.0, 0.02, 0.7])},
        wall,
    )
    assert ev.triggered
    assert ev.code == EmergencyCode.DOWNWASH_VIOLATION

    # Debe permanecer enclavado incluso si vuelven a posiciones seguras hasta reset()
    ev_after = mon.check(
        1.08,
        {'cf1': np.array([-1.0, -0.3, 1.0]), 'cf2': np.array([-1.0, 0.3, 1.0])},
        wall,
    )
    assert ev_after.triggered
    assert ev_after.code == EmergencyCode.DOWNWASH_VIOLATION

    # Tras reset(), valida altura mínima en crucero
    mon.reset()
    mon.register_pose('cf1', 2.0)
    mon.register_pose('cf2', 2.0)
    mon.arm(2.0, ['cf1', 'cf2'])
    ev_alt = mon.check(
        2.02,
        {'cf1': np.array([-1.0, -0.3, 0.40]), 'cf2': np.array([-1.0, 0.3, 0.40])},
        wall,
        enforce_min_altitude=True,
    )
    assert ev_alt.triggered
    assert ev_alt.code == EmergencyCode.MIN_ALTITUDE_VIOLATION
