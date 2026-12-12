"""Puente liviano de /poses (NamedPoseArray del Mocap) a PoseStamped por cuerpo rígido."""

from __future__ import annotations

from typing import Dict

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from .planner_node import load_node_config


class MocapBridgeNode(Node):
    """Convierte /poses (motion_capture_tracking) en tópicos PoseStamped para drones y ventana."""

    def __init__(self) -> None:
        super().__init__('mocap_bridge_node')
        self.cfg = load_node_config(self)
        self.drone_names = self.cfg.mission.active_drones

        self.declare_parameter('poses_topic', '/poses')
        self.declare_parameter('window_body_name', 'ventana1')
        poses_topic = str(self.get_parameter('poses_topic').value)
        self._window_key = str(self.get_parameter('window_body_name').value).strip().lower()

        try:
            from motion_capture_tracking_interfaces.msg import NamedPoseArray
        except ImportError:
            self.get_logger().error(
                'motion_capture_tracking_interfaces no esta instalado '
                '(instalar con: sudo apt install -y ros-jazzy-motion-capture-tracking-interfaces).'
            )
            self._enabled = False
            return

        self._enabled = True
        self._wall_pub = self.create_publisher(PoseStamped, self.cfg.topics.wall_transform_topic, 10)
        self._drone_pubs: Dict[str, object] = {}
        for name in self.drone_names:
            topic = self.cfg.topics.pose_topic_template.format(name=name)
            self._drone_pubs[name.lower()] = self.create_publisher(PoseStamped, topic, 10)

        self._seen: set[str] = set()
        sub_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(NamedPoseArray, poses_topic, self._on_poses, sub_qos)
        self.get_logger().info(
            f'MocapBridgeNode activo | {poses_topic} -> '
            f'wall({self._window_key})={self.cfg.topics.wall_transform_topic}, '
            f'drones={self.drone_names}'
        )

    def _on_poses(self, msg) -> None:
        stamp = msg.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            stamp = self.get_clock().now().to_msg()
        frame_id = self.cfg.topics.frame_id

        for named in msg.poses:
            key = str(named.name).strip().lower()
            pub = None
            if key == self._window_key:
                pub = self._wall_pub
            elif key in self._drone_pubs:
                pub = self._drone_pubs[key]
            if pub is None:
                continue

            out = PoseStamped()
            out.header.stamp = stamp
            out.header.frame_id = frame_id
            out.pose = named.pose
            pub.publish(out)

            if key not in self._seen:
                self._seen.add(key)
                p = named.pose.position
                self.get_logger().info(
                    f'MocapBridge recibio "{named.name}": ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) m'
                )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MocapBridgeNode()
    try:
        if getattr(node, '_enabled', False):
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
