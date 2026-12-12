"""Tests unitarios de las adaptaciones para vuelo real (Crazyswarm2Backend, pad z0 y Mocap)."""

import time

import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor

from tp2_uav_nav.cf_interface import Crazyswarm2Backend
from tp2_uav_nav.config_model import TP2Config, load_config
from tp2_uav_nav.follower import DroneCommand
from tp2_uav_nav.geometry import WallWindowGeometry
from tp2_uav_nav.planner import MissionPlanner, MissionStage
from tp2_uav_nav.safety import EmergencyCode, SafetyMonitor


def _spin_for(executor: SingleThreadedExecutor, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.01)


def test_safety_ground_z_tolerance_allows_mocap_floor_noise():
    cfg = TP2Config()
    cfg.mission.level = 1
    cfg.safety.ground_z_tolerance = 0.05
    wall = WallWindowGeometry.from_pose(
        cfg.wall_window.default_window_xyz,
        cfg.wall_window.default_window_quat_xyzw,
        cfg.wall_window,
    )
    mon = SafetyMonitor(cfg)
    mon.register_pose('cf1', 1.0)
    mon.arm(1.0, ['cf1'])

    # Ruido Mocap en piso (-0.02 m) dentro de la tolerancia: sin E-stop
    ev_ok = mon.check(1.02, {'cf1': np.array([-1.0, 0.0, -0.02])}, wall)
    assert not ev_ok.triggered

    # Debajo de z_min - ground_z_tolerance (-0.06 m): dispara OUT_OF_BOUNDS
    ev_bad = mon.check(1.04, {'cf1': np.array([-1.0, 0.0, -0.06])}, wall)
    assert ev_bad.triggered
    assert ev_bad.code == EmergencyCode.OUT_OF_BOUNDS


def test_planner_preserves_real_pad_z0_and_takeoff_above_origin():
    cfg = load_config('ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml')
    cfg.mission.level = 1
    cfg.mission.use_initial_pose_as_origin = True
    cfg.mission.target_centroid = (-1.10, 0.0, 0.90)
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 0.90), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)

    measured = {'cf1': np.array([0.60, -0.35, 0.063], dtype=float)}
    plan = MissionPlanner(cfg).plan(wall, measured_poses=measured)

    assert np.isclose(plan.origins['cf1'][2], 0.063, atol=1e-6)
    takeoff_step = plan.steps[0]
    land_step = plan.steps[-1]
    assert takeoff_step.is_takeoff
    assert np.isclose(takeoff_step.start_positions['cf1'][2], 0.063, atol=1e-6)
    assert takeoff_step.end_positions['cf1'][2] >= 0.063 + cfg.mission.min_flight_altitude - 1e-6
    assert land_step.is_landing
    assert np.isclose(land_step.end_positions['cf1'][2], 0.063, atol=1e-6)


def test_crazyswarm2_backend_high_level_lifecycle_and_estop_one_shot():
    crazyflie_interfaces = pytest.importorskip('crazyflie_interfaces')
    from crazyflie_interfaces.msg import FullState, Position
    from crazyflie_interfaces.srv import Land, NotifySetpointsStop, Takeoff

    _ = crazyflie_interfaces
    rclpy.init()
    node = rclpy.create_node('test_cs2_client_node')
    server = rclpy.create_node('test_cs2_mock_server')
    exe = SingleThreadedExecutor()
    exe.add_node(node)
    exe.add_node(server)

    events = []
    pos_msgs = []
    full_msgs = []

    def on_takeoff(req, res):
        events.append(('takeoff', round(float(req.height), 3)))
        return res

    def on_land(req, res):
        events.append(('land', round(float(req.height), 3)))
        return res

    def on_stop(req, res):
        events.append(('notify_stop', int(req.remain_valid_millisecs)))
        return res

    server.create_service(Takeoff, '/cf1/takeoff', on_takeoff)
    server.create_service(Land, '/cf1/land', on_land)
    server.create_service(NotifySetpointsStop, '/cf1/notify_setpoints_stop', on_stop)
    server.create_subscription(Position, '/cf1/cmd_position', lambda m: pos_msgs.append(m), 10)
    server.create_subscription(FullState, '/cf1/cmd_full_state', lambda m: full_msgs.append(m), 10)

    try:
        cfg = load_config('ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml')
        cfg.mission.level = 1
        cfg.control.use_high_level_takeoff_land = True
        cfg.control.control_mode = 'position'
        backend = Crazyswarm2Backend(node, cfg, ['cf1'])
        assert backend._has_cs2
        _spin_for(exe, 0.15)

        # 1. Takeoff llama al servicio una vez; takeoff_wait no publica setpoints
        backend.send_command(
            DroneCommand(
                name='cf1',
                position=np.array([0.0, 0.0, 0.58]),
                velocity=np.zeros(3),
                acceleration=np.zeros(3),
                action='takeoff',
                step_duration=2.5,
                target_z=0.58,
                active=True,
            )
        )
        backend.send_command(
            DroneCommand(
                name='cf1',
                position=np.array([0.0, 0.0, 0.30]),
                velocity=np.zeros(3),
                acceleration=np.zeros(3),
                action='takeoff_wait',
                step_duration=2.5,
                target_z=0.58,
                active=True,
            )
        )
        _spin_for(exe, 0.15)
        assert events == [('takeoff', 0.58)]
        assert len(pos_msgs) == 0

        # 2. Crucero publica cmd_position
        backend.send_command(
            DroneCommand(
                name='cf1',
                position=np.array([0.2, 0.0, 0.85]),
                velocity=np.zeros(3),
                acceleration=np.zeros(3),
                action='setpoint',
                active=True,
            )
        )
        _spin_for(exe, 0.10)
        assert len(pos_msgs) == 1

        # 3. Aterrizaje llama notify_setpoints_stop(0) ANTES de land y una sola vez; DONE no spamea
        backend.send_command(
            DroneCommand(
                name='cf1',
                position=np.array([0.0, 0.0, 0.06]),
                velocity=np.zeros(3),
                acceleration=np.zeros(3),
                action='land',
                step_duration=3.0,
                target_z=0.06,
                active=True,
            )
        )
        backend.send_command(
            DroneCommand(
                name='cf1',
                position=np.array([0.0, 0.0, 0.06]),
                velocity=np.zeros(3),
                acceleration=np.zeros(3),
                action='land_wait',
                step_duration=3.0,
                target_z=0.06,
                active=True,
            )
        )
        backend.send_command(
            DroneCommand(
                name='cf1',
                position=np.array([0.0, 0.0, 0.06]),
                velocity=np.zeros(3),
                acceleration=np.zeros(3),
                action='land',
                active=False,
            )
        )
        _spin_for(exe, 0.20)
        assert events == [('takeoff', 0.58), ('notify_stop', 0), ('land', 0.02)]
        assert len(pos_msgs) == 1

        # 4. E-stop desde un backend sin streaming previo (caso SafetyNode):
        #    siempre envía notify_stop(0) + land UNA sola vez aunque se invoque repetidas veces.
        events.clear()
        safety_backend = Crazyswarm2Backend(node, cfg, ['cf1'])
        _spin_for(exe, 0.10)
        for _ in range(5):
            safety_backend.emergency_land_all(['cf1'], duration=1.5)
        _spin_for(exe, 0.20)
        assert events == [('notify_stop', 0), ('land', 0.02)]

        # 5. FullState incluye cuaternión unitario válido tras reset()
        safety_backend.reset()
        cfg.control.control_mode = 'full_state'
        safety_backend.send_command(
            DroneCommand(
                name='cf1',
                position=np.array([0.1, 0.2, 0.8]),
                velocity=np.array([0.1, 0.0, 0.0]),
                acceleration=np.zeros(3),
                yaw=0.0,
                action='setpoint',
                active=True,
            )
        )
        _spin_for(exe, 0.10)
        assert len(full_msgs) == 1
        q = full_msgs[0].pose.orientation
        assert np.isclose(q.w, 1.0, atol=1e-6)
        assert np.isclose(np.linalg.norm([q.x, q.y, q.z, q.w]), 1.0, atol=1e-6)
    finally:
        exe.remove_node(node)
        exe.remove_node(server)
        node.destroy_node()
        server.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_triangle_formation_points_forward_outbound_and_return():
    """El triángulo equilátero de 3 CFs debe apuntar su vértice líder hacia el avance en ida y vuelta."""
    cfg = load_config('ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml')
    cfg.mission.level = 3
    cfg.mission.use_initial_pose_as_origin = True
    cfg.formation.heading_rad = 0.0
    wall = WallWindowGeometry.from_pose((-0.77, -0.38, 1.14), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)
    measured = {
        'cf1': np.array([1.10, -0.44, 0.069], dtype=float),
        'cf2': np.array([1.07, -1.51, 0.075], dtype=float),
        'cf3': np.array([1.18, 0.60, 0.066], dtype=float),
    }

    plan = MissionPlanner(cfg).plan(wall, measured_poses=measured)
    r_nom = cfg.formation.nominal_distance / float(np.sqrt(3.0))

    def _assert_arrow_along(stage: MissionStage, direction_xy: np.ndarray) -> None:
        d = direction_xy / float(np.linalg.norm(direction_xy))
        step = next(st for st in plan.steps if st.stage == stage and st.in_formation)
        pts = np.array(list(step.end_positions.values()), dtype=float)
        centroid = np.mean(pts, axis=0)
        projs = sorted(float(np.dot((p - centroid)[:2], d)) for p in pts)
        # Dos escoltas atrás (-R/2) y un líder adelante (+R)
        assert np.isclose(projs[0], -0.5 * r_nom, atol=1e-3), f'{stage}: {projs}'
        assert np.isclose(projs[1], -0.5 * r_nom, atol=1e-3), f'{stage}: {projs}'
        assert np.isclose(projs[2], +1.0 * r_nom, atol=1e-3), f'{stage}: {projs}'

    # Ida hacia -X (hacia Ventana1 y OBJETIVO)
    _assert_arrow_along(MissionStage.CRUISE_OUT_1, np.array([-1.0, 0.0]))
    _assert_arrow_along(MissionStage.CRUISE_OUT_2, np.array([-1.0, 0.0]))
    # Vuelta hacia +X (desde Ventana1 hacia ORIGEN)
    _assert_arrow_along(MissionStage.CRUISE_RET_2, np.array([+1.0, 0.0]))


def test_balanced_progressive_join_real_lab_cf1_in_middle():
    """Rondas balanceadas (cf1 -> cf2+cf3 -> todos) en geometría real con cf1 en el medio."""
    from tp2_uav_nav.geometry import check_downwash_violation, is_within_environment, pairwise_distances

    cfg = load_config('ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml')
    cfg.mission.level = 3
    cfg.mission.progressive_join = True
    cfg.mission.use_initial_pose_as_origin = True
    wall = WallWindowGeometry.from_pose((-0.77, -0.38, 1.14), (0.0, 0.0, 0.0, 1.0), cfg.wall_window)
    measured = {
        'cf1': np.array([1.10, -0.44, 0.069], dtype=float),
        'cf2': np.array([1.07, -1.51, 0.075], dtype=float),
        'cf3': np.array([1.18, 0.60, 0.066], dtype=float),
    }
    plan = MissionPlanner(cfg).plan(wall, measured_poses=measured)
    dwells = [st for st in plan.steps if st.stage == MissionStage.DWELL_TARGET]
    assert [st.get_active_drones() for st in dwells] == [['cf1'], ['cf2', 'cf3'], ['cf1', 'cf2', 'cf3']]

    for st in plan.steps:
        alt_drones = st.get_altitude_drones()
        for s in np.linspace(0.0, 1.0, 15):
            pos, _, _ = st.evaluate(float(s))
            for nm, p in pos.items():
                assert is_within_environment(p, cfg.environment)
                assert not wall.collides_with_wall(p)
                if nm in alt_drones:
                    assert p[2] >= cfg.mission.min_flight_altitude - 1e-6
            for a, b, d in pairwise_distances(pos):
                assert d >= cfg.safety.min_inter_cf_distance + 0.05, f'{st.description}: {a}-{b}={d:.3f}'
            assert check_downwash_violation(pos, cfg.safety.downwash_xy_radius, cfg.safety.downwash_z_delta) == [], (
                f'Downwash en {st.description}: {pos}'
            )


def test_planner_node_replans_on_rviz_goal_pose_and_ignores_in_flight():
    """Publicar /goal_pose (2D Goal Pose de RViz2) replanifica en IDLE y se ignora en vuelo."""
    import json
    from geometry_msgs.msg import PoseStamped
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from tp2_uav_nav.planner_node import PlannerNode

    rclpy.init()
    planner = PlannerNode()
    helper = rclpy.create_node('test_goal_pose_helper')
    exe = SingleThreadedExecutor()
    exe.add_node(planner)
    exe.add_node(helper)

    plans = []
    latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    helper.create_subscription(String, '/tp2/plan_json', lambda m: plans.append(json.loads(m.data)), latched)
    wall_pub = helper.create_publisher(PoseStamped, planner.cfg.topics.wall_transform_topic, 10)
    goal_pub = helper.create_publisher(PoseStamped, '/goal_pose', 10)
    status_pub = helper.create_publisher(String, planner.cfg.topics.mission_status_topic, 10)

    try:
        # 1. Publicar pose de pared para generar plan inicial
        wmsg = PoseStamped()
        wmsg.pose.position.x = 0.0
        wmsg.pose.position.y = 0.0
        wmsg.pose.position.z = 1.0
        wmsg.pose.orientation.w = 1.0
        wall_pub.publish(wmsg)
        _spin_for(exe, 0.25)
        assert len(plans) == 1

        # 2. Enviar nuevo objetivo vía /goal_pose (como RViz2 2D Goal Pose, con z=0 en la grilla)
        gmsg = PoseStamped()
        gmsg.pose.position.x = 1.35
        gmsg.pose.position.y = -0.55
        gmsg.pose.position.z = 0.0
        gmsg.pose.orientation.w = 1.0
        goal_pub.publish(gmsg)
        _spin_for(exe, 0.30)
        assert len(plans) == 2
        tc = plans[-1]['target_centroid']
        assert np.isclose(tc[0], 1.35, atol=0.05)
        assert np.isclose(tc[1], -0.55, atol=0.05)
        assert tc[2] >= planner.cfg.mission.min_flight_altitude

        # 3. En vuelo (stage != IDLE) debe ignorar clics accidentales en RViz2
        smsg = String()
        smsg.data = json.dumps({'stage': 'CRUISE_OUT_1'})
        status_pub.publish(smsg)
        _spin_for(exe, 0.15)
        gmsg.pose.position.x = -1.4
        gmsg.pose.position.y = 0.8
        goal_pub.publish(gmsg)
        _spin_for(exe, 0.25)
        assert len(plans) == 2
    finally:
        exe.remove_node(planner)
        exe.remove_node(helper)
        planner.destroy_node()
        helper.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()



