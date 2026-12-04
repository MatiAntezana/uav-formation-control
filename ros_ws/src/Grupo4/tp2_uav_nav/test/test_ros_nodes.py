"""Tests de integración ROS 2 real (rclpy) para planner_node, safety_node y follower_node."""

import json
import time

import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from tp2_uav_nav.follower_node import FollowerNode
from tp2_uav_nav.planner_node import PlannerNode
from tp2_uav_nav.safety_node import SafetyNode
from tp2_uav_nav.sim_node import SimNode


def _spin_until(executor: SingleThreadedExecutor, predicate, timeout_sec: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
        if predicate():
            return True
    return False


@pytest.fixture
def ros_context():
    rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


def test_ros_planner_publishes_plan_and_follower_starts(ros_context):
    sim = SimNode()
    planner = PlannerNode()
    follower = FollowerNode()
    safety = SafetyNode()

    probe = rclpy.create_node('test_probe_mission')
    latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    received = {'plan': None, 'status': None, 'estop': False}
    probe.create_subscription(String, '/tp2/plan_json', lambda m: received.__setitem__('plan', m.data), latched)
    probe.create_subscription(String, '/tp2/mission_status', lambda m: received.__setitem__('status', m.data), 10)
    probe.create_subscription(Bool, '/tp2/emergency_stop', lambda m: received.__setitem__('estop', m.data), latched)

    exe = SingleThreadedExecutor()
    for n in (sim, planner, follower, safety, probe):
        exe.add_node(n)

    try:
        ok = _spin_until(
            exe,
            lambda: received['plan'] is not None and received['status'] is not None,
            timeout_sec=4.0,
        )
        assert ok, 'No se recibio plan ni estado de mision desde los nodos ROS 2.'
        plan_data = json.loads(received['plan'])
        assert len(plan_data['steps']) >= 5
        status_data = json.loads(received['status'])
        assert status_data['stage'] in ('TAKEOFF', 'FORM_UP', 'CRUISE_OUT_1')
        assert not received['estop']
    finally:
        for n in (probe, safety, follower, planner, sim):
            exe.remove_node(n)
            n.destroy_node()


def test_ros_safety_node_triggers_estop_on_out_of_bounds(ros_context):
    safety = SafetyNode()
    probe = rclpy.create_node('test_probe_safety')
    latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )

    events = {'estop': False, 'reason': ''}
    probe.create_subscription(Bool, '/tp2/emergency_stop', lambda m: events.__setitem__('estop', m.data), latched)
    probe.create_subscription(String, '/tp2/emergency_reason', lambda m: events.__setitem__('reason', m.data), latched)

    pose_pub = probe.create_publisher(PoseStamped, '/cf1/pose', 10)
    wall_pub = probe.create_publisher(PoseStamped, '/wall/transform', 10)

    exe = SingleThreadedExecutor()
    exe.add_node(safety)
    exe.add_node(probe)

    try:
        # Publica T_v y una pose fuera del ENTORNO (x = 2.5 > 2.0)
        wall_msg = PoseStamped()
        wall_msg.header.frame_id = 'world'
        wall_msg.pose.position.z = 1.0
        wall_msg.pose.orientation.w = 1.0
        wall_pub.publish(wall_msg)

        pose_msg = PoseStamped()
        pose_msg.header.frame_id = 'world'
        pose_msg.pose.position.x = 2.5
        pose_msg.pose.position.y = 0.0
        pose_msg.pose.position.z = 1.0
        pose_msg.pose.orientation.w = 1.0

        def send_and_check():
            pose_pub.publish(pose_msg)
            return events['estop'] and bool(events['reason'])

        ok = _spin_until(exe, send_and_check, timeout_sec=3.0)
        assert ok, 'SafetyNode no disparo E-stop ante salida del ENTORNO.'
        assert 'OUT_OF_BOUNDS' in events['reason']
    finally:
        exe.remove_node(probe)
        exe.remove_node(safety)
        probe.destroy_node()
        safety.destroy_node()
