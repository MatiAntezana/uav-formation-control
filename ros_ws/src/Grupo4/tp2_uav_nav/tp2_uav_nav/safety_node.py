"""Nodo ROS 2 de seguridad: supervisa poses y T_v y dispara parada de emergencia global."""

from __future__ import annotations

import json
import time
from typing import Dict, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Trigger

from .cf_interface import create_backend
from .geometry import WallWindowGeometry
from .planner_node import load_node_config
from .safety import SafetyMonitor


class SafetyNode(Node):
    """Supervisor independiente de seguridad y parada de emergencia."""

    def __init__(self) -> None:
        super().__init__('safety_node')
        self.cfg = load_node_config(self)
        self.drone_names = self.cfg.mission.active_drones
        self.monitor = SafetyMonitor(self.cfg)
        self.backend = create_backend(self, self.cfg, self.drone_names)

        self._wall: Optional[WallWindowGeometry] = None
        self._poses: Dict[str, np.ndarray] = {}
        self._enforce_min_altitude: bool = False
        self._altitude_drones: Optional[list] = None
        self._mission_completed: bool = False
        self._armed: bool = False
        self._reported: bool = False
        self._last_timer_sec: Optional[float] = None

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        sensor_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        wall_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        self._estop_pub = self.create_publisher(Bool, self.cfg.topics.emergency_stop_topic, latched_qos)
        self._reason_pub = self.create_publisher(String, self.cfg.topics.emergency_reason_topic, latched_qos)
        self._lab_estop_pub = (
            self.create_publisher(Empty, self.cfg.topics.lab_estop_empty_topic, 10)
            if self.cfg.topics.lab_estop_empty_topic
            else None
        )
        init_flag = Bool()
        init_flag.data = False
        self._estop_pub.publish(init_flag)

        self.create_subscription(
            PoseStamped, self.cfg.topics.wall_transform_topic, self._on_wall_transform, wall_qos
        )
        self.create_subscription(
            String, self.cfg.topics.mission_status_topic, self._on_mission_status, 10
        )
        for name in self.drone_names:
            topic = self.cfg.topics.pose_topic_template.format(name=name)
            self.create_subscription(
                PoseStamped,
                topic,
                lambda msg, nm=name: self._on_pose(nm, msg),
                sensor_qos,
            )

        self.create_service(Trigger, '/tp2/emergency_stop', self._on_manual_estop)
        self.create_service(Trigger, '/tp2/reset_safety', self._on_reset_safety)

        dt = 1.0 / max(self.cfg.safety.rate_hz, 1.0)
        self.create_timer(dt, self._on_timer)
        self.get_logger().info(
            f'SafetyNode activo | drones={self.drone_names} | '
            f'pose_timeout={self.cfg.safety.pose_timeout_sec:.2f}s | '
            f'd_min_estop={self.cfg.safety.min_inter_cf_distance:.2f}m'
        )

    def _now_sec(self) -> float:
        return time.monotonic()

    def _on_wall_transform(self, msg: PoseStamped) -> None:
        xyz = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        q = (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        )
        self._wall = WallWindowGeometry.from_pose(xyz, q, self.cfg.wall_window)
        self.monitor.register_wall_transform(self._now_sec())

    def _on_pose(self, name: str, msg: PoseStamped) -> None:
        now = self._now_sec()
        self._poses[name] = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float
        )
        self.monitor.register_pose(name, now)
        if not self._armed and len(self._poses) == len(self.drone_names):
            self.monitor.arm(now, self.drone_names)
            self._armed = True
            self.get_logger().info('SafetyNode armado tras recibir poses de todas las aeronaves.')

    def _on_mission_status(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            self._enforce_min_altitude = bool(data.get('enforce_min_altitude', False))
            if 'altitude_drones' in data:
                self._altitude_drones = list(data['altitude_drones'])
            self._mission_completed = bool(data.get('completed', False))
        except Exception:
            pass

    def _on_manual_estop(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        ev = self.monitor.trigger_manual('Servicio /tp2/emergency_stop invocado', self._now_sec())
        self._handle_emergency(ev)
        res.success = True
        res.message = ev.reason
        return res

    def _on_reset_safety(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        self.monitor.reset()
        self.backend.reset()
        self._armed = False
        self._reported = False
        flag = Bool()
        flag.data = False
        self._estop_pub.publish(flag)
        res.success = True
        res.message = 'Monitor de seguridad reiniciado.'
        return res

    def _handle_emergency(self, event) -> None:
        if not event.triggered:
            return
        if not self._reported:
            self._reported = True
            banner = event.format_banner()
            print(banner, flush=True)
            self.get_logger().error(banner)

            flag = Bool()
            flag.data = True
            self._estop_pub.publish(flag)

            reason_msg = String()
            reason_msg.data = f'[{event.code.value}] {event.reason}'
            self._reason_pub.publish(reason_msg)

            if self._lab_estop_pub is not None:
                self._lab_estop_pub.publish(Empty())

            # Defensa en profundidad: ordena aterrizaje inmediato una sola vez (evita saturar la radio)
            self.backend.emergency_land_all(self.drone_names)

    def _on_timer(self) -> None:
        now = self._now_sec()
        prev_t = self._last_timer_sec
        self._last_timer_sec = now
        if self._mission_completed and not self.monitor.triggered:
            return
        if not self._poses:
            return
        # Si el propio timer sufrio un freno del SO (> 100 ms), ceder un ciclo para que
        # rclpy drene primero los callbacks de pose pendientes antes de evaluar el watchdog.
        if prev_t is not None and (now - prev_t) > 0.10 and not self.monitor.triggered:
            return
        ev = self.monitor.check(
            now=now,
            positions=self._poses,
            wall=self._wall,
            enforce_min_altitude=self._enforce_min_altitude,
            expected_drones=self.drone_names,
            altitude_drones=self._altitude_drones,
        )
        if ev.triggered:
            self._handle_emergency(ev)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SafetyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
