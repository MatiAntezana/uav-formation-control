"""Publicador de marcadores 3D para RViz2 (entorno, pared/ventana, drones y enlaces)."""

from __future__ import annotations

import json
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from .geometry import WallWindowGeometry, pairwise_distances
from .planner_node import load_node_config


def _pt(v: np.ndarray) -> Point:
    p = Point()
    p.x, p.y, p.z = float(v[0]), float(v[1]), float(v[2])
    return p


def _color(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


class VizNode(Node):
    """Publicador de marcadores 3D para RViz2."""

    def __init__(self) -> None:
        super().__init__('viz_node')
        self.cfg = load_node_config(self)
        self.drone_names = self.cfg.mission.active_drones

        self._wall: Optional[WallWindowGeometry] = None
        self._target_centroid: Optional[np.ndarray] = None
        self._poses: Dict[str, np.ndarray] = {}
        self._trails: Dict[str, Deque[np.ndarray]] = {
            name: deque(maxlen=400) for name in self.drone_names
        }
        self._status: Dict[str, object] = {'stage': 'IDLE', 'in_formation': False}
        self._estop: bool = False
        self._estop_reason: str = ''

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
        self._viz_tick = 0

        self._pub = self.create_publisher(MarkerArray, '/tp2/markers', 10)
        self.create_subscription(
            PoseStamped, self.cfg.topics.wall_transform_topic, self._on_wall, wall_qos
        )
        self.create_subscription(
            String, '/tp2/plan_json', self._on_plan_json, latched_qos
        )
        self.create_subscription(
            String, self.cfg.topics.mission_status_topic, self._on_status, 10
        )
        self.create_subscription(
            Bool, self.cfg.topics.emergency_stop_topic, self._on_estop, latched_qos
        )
        self.create_subscription(
            String, self.cfg.topics.emergency_reason_topic, self._on_estop_reason, latched_qos
        )
        for name in self.drone_names:
            topic = self.cfg.topics.pose_topic_template.format(name=name)
            self.create_subscription(
                PoseStamped,
                topic,
                lambda msg, nm=name: self._on_pose(nm, msg),
                sensor_qos,
            )

        self.create_timer(0.1, self._on_timer)
        self.get_logger().info('VizNode listo en /tp2/markers.')

    def _on_wall(self, msg: PoseStamped) -> None:
        xyz = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        q = (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        )
        self._wall = WallWindowGeometry.from_pose(xyz, q, self.cfg.wall_window)

    def _on_pose(self, name: str, msg: PoseStamped) -> None:
        p = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float)
        self._poses[name] = p
        trail = self._trails[name]
        if not trail or float(np.linalg.norm(trail[-1] - p)) > 0.02:
            trail.append(p)

    def _on_plan_json(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            tc = data.get('target_centroid')
            if tc is not None and len(tc) == 3:
                self._target_centroid = np.array(tc, dtype=float)
        except Exception:
            pass

    def _on_status(self, msg: String) -> None:
        try:
            self._status = json.loads(msg.data)
        except Exception:
            pass

    def _on_estop(self, msg: Bool) -> None:
        self._estop = bool(msg.data)

    def _on_estop_reason(self, msg: String) -> None:
        self._estop_reason = msg.data

    def _make_environment_box(self, stamp) -> Marker:
        env = self.cfg.environment
        m = Marker()
        m.header.frame_id = self.cfg.topics.frame_id
        m.header.stamp = stamp
        m.ns = 'environment'
        m.id = 0
        m.type = Marker.LINE_LIST
        m.action = Marker.ADD
        m.scale.x = 0.02
        m.color = _color(0.75, 0.85, 0.95, 0.8)

        xs = [env.x_min, env.x_max]
        ys = [env.y_min, env.y_max]
        zs = [env.z_min, env.z_max]
        corners = [np.array([x, y, z], dtype=float) for z in zs for y in ys for x in xs]
        edges = [
            (0, 1), (1, 3), (3, 2), (2, 0),
            (4, 5), (5, 7), (7, 6), (6, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for i, j in edges:
            m.points.append(_pt(corners[i]))
            m.points.append(_pt(corners[j]))
        return m

    def _make_wall_markers(self, stamp) -> List[Marker]:
        if self._wall is None:
            return []
        w = self._wall
        env = self.cfg.environment
        markers: List[Marker] = []

        # Anillo circular de la VENTANA en ambas caras de la PARED
        ring = Marker()
        ring.header.frame_id = self.cfg.topics.frame_id
        ring.header.stamp = stamp
        ring.ns = 'wall_window'
        ring.id = 1
        ring.type = Marker.LINE_LIST
        ring.action = Marker.ADD
        ring.scale.x = 0.03
        ring.color = _color(0.1, 0.95, 0.4, 0.95)

        n_seg = 48
        angles = np.linspace(0.0, 2.0 * np.pi, n_seg + 1)
        for sign in (-1.0, 1.0):
            face_c = w.center + sign * w.half_thickness * w.normal
            pts = [
                face_c + w.window_radius * (np.cos(a) * w.tangent_u + np.sin(a) * w.tangent_w)
                for a in angles
            ]
            for k in range(n_seg):
                ring.points.append(_pt(pts[k]))
                ring.points.append(_pt(pts[k + 1]))
        markers.append(ring)

        # Malla de la PARED con agujero circular (anillo radial recortado al ENTORNO)
        wall_mesh = Marker()
        wall_mesh.header.frame_id = self.cfg.topics.frame_id
        wall_mesh.header.stamp = stamp
        wall_mesh.ns = 'wall_window'
        wall_mesh.id = 2
        wall_mesh.type = Marker.TRIANGLE_LIST
        wall_mesh.action = Marker.ADD
        wall_mesh.scale.x = 1.0
        wall_mesh.scale.y = 1.0
        wall_mesh.scale.z = 1.0
        wall_mesh.color = _color(0.9, 0.25, 0.2, 0.35)

        outer_r = float(np.hypot(env.x_max - env.x_min, env.y_max - env.y_min))
        for sign in (-1.0, 1.0):
            face_c = w.center + sign * w.half_thickness * w.normal
            for k in range(n_seg):
                a0, a1 = angles[k], angles[k + 1]
                d0 = np.cos(a0) * w.tangent_u + np.sin(a0) * w.tangent_w
                d1 = np.cos(a1) * w.tangent_u + np.sin(a1) * w.tangent_w

                p_in0 = face_c + w.window_radius * d0
                p_in1 = face_c + w.window_radius * d1
                p_out0 = np.clip(
                    face_c + outer_r * d0,
                    [env.x_min, env.y_min, env.z_min],
                    [env.x_max, env.y_max, env.z_max],
                )
                p_out1 = np.clip(
                    face_c + outer_r * d1,
                    [env.x_min, env.y_min, env.z_min],
                    [env.x_max, env.y_max, env.z_max],
                )
                # Dos triángulos por sector anular
                wall_mesh.points.extend([_pt(p_in0), _pt(p_out0), _pt(p_out1)])
                wall_mesh.points.extend([_pt(p_in0), _pt(p_out1), _pt(p_in1)])
        markers.append(wall_mesh)
        return markers

    def _on_timer(self) -> None:
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        self._viz_tick += 1
        # Publica la caja del entorno y la malla de la pared a 1 Hz (no 10 Hz) para no sobrecargar RViz2/DDS
        if self._viz_tick == 1 or self._viz_tick % 10 == 0:
            arr.markers.append(self._make_environment_box(stamp))
            arr.markers.extend(self._make_wall_markers(stamp))

        palette: List[Tuple[float, float, float]] = [
            (0.15, 0.65, 1.0),
            (1.0, 0.65, 0.15),
            (0.75, 0.35, 1.0),
        ]

        # Drones y estelas
        for idx, name in enumerate(self.drone_names):
            r, g, b = palette[idx % len(palette)]
            if name in self._poses:
                p = self._poses[name]
                drone_m = Marker()
                drone_m.header.frame_id = self.cfg.topics.frame_id
                drone_m.header.stamp = stamp
                drone_m.ns = 'drones'
                drone_m.id = idx
                drone_m.type = Marker.CYLINDER
                drone_m.action = Marker.ADD
                drone_m.pose.position = _pt(p)
                drone_m.pose.orientation.w = 1.0
                drone_m.scale.x = 0.10
                drone_m.scale.y = 0.10
                drone_m.scale.z = 0.03
                drone_m.color = _color(1.0, 0.1, 0.1, 1.0) if self._estop else _color(r, g, b, 1.0)
                arr.markers.append(drone_m)

                lbl = Marker()
                lbl.header.frame_id = self.cfg.topics.frame_id
                lbl.header.stamp = stamp
                lbl.ns = 'drone_labels'
                lbl.id = idx
                lbl.type = Marker.TEXT_VIEW_FACING
                lbl.action = Marker.ADD
                lbl.pose.position = _pt(p + np.array([0.0, 0.0, 0.12]))
                lbl.scale.z = 0.08
                lbl.color = _color(1.0, 1.0, 1.0, 0.95)
                lbl.text = f'{name} ({p[2]:.2f}m)'
                arr.markers.append(lbl)

            trail = self._trails[name]
            if len(trail) >= 2:
                tm = Marker()
                tm.header.frame_id = self.cfg.topics.frame_id
                tm.header.stamp = stamp
                tm.ns = 'trails'
                tm.id = idx
                tm.type = Marker.LINE_STRIP
                tm.action = Marker.ADD
                tm.scale.x = 0.015
                tm.color = _color(r, g, b, 0.75)
                tm.points = [_pt(q) for q in trail]
                arr.markers.append(tm)

        # Enlaces de distancia entre CFs
        pairs = pairwise_distances(self._poses)
        fcfg = self.cfg.formation
        scfg = self.cfg.safety
        for pidx, (a, b, dist) in enumerate(pairs):
            line = Marker()
            line.header.frame_id = self.cfg.topics.frame_id
            line.header.stamp = stamp
            line.ns = 'formation_links'
            line.id = pidx
            line.type = Marker.LINE_LIST
            line.action = Marker.ADD
            line.scale.x = 0.018
            if dist < scfg.min_inter_cf_distance:
                line.color = _color(1.0, 0.1, 0.1, 1.0)
            elif dist < fcfg.min_distance:
                line.color = _color(1.0, 0.55, 0.0, 1.0)
            elif dist <= fcfg.max_distance:
                line.color = _color(0.15, 0.95, 0.25, 1.0)
            else:
                line.color = _color(0.2, 0.8, 0.95, 0.7)
            line.points = [_pt(self._poses[a]), _pt(self._poses[b])]
            arr.markers.append(line)

        # Marcador de OBJETIVO actual (se actualiza en vivo con 2D Goal Pose / Publish Point)
        if self._target_centroid is not None:
            tc = self._target_centroid
            tgt = Marker()
            tgt.header.frame_id = self.cfg.topics.frame_id
            tgt.header.stamp = stamp
            tgt.ns = 'target'
            tgt.id = 0
            tgt.type = Marker.SPHERE
            tgt.action = Marker.ADD
            tgt.pose.position = _pt(tc)
            tgt.pose.orientation.w = 1.0
            tgt.scale.x = 0.16
            tgt.scale.y = 0.16
            tgt.scale.z = 0.16
            tgt.color = _color(1.0, 0.85, 0.1, 0.85)
            arr.markers.append(tgt)

            tlbl = Marker()
            tlbl.header.frame_id = self.cfg.topics.frame_id
            tlbl.header.stamp = stamp
            tlbl.ns = 'target'
            tlbl.id = 1
            tlbl.type = Marker.TEXT_VIEW_FACING
            tlbl.action = Marker.ADD
            tlbl.pose.position = _pt(tc + np.array([0.0, 0.0, 0.16]))
            tlbl.scale.z = 0.09
            tlbl.color = _color(1.0, 0.9, 0.2, 0.95)
            tlbl.text = f'OBJETIVO ({tc[0]:.2f}, {tc[1]:.2f}, {tc[2]:.2f})'
            arr.markers.append(tlbl)

        # HUD de estado
        hud = Marker()
        hud.header.frame_id = self.cfg.topics.frame_id
        hud.header.stamp = stamp
        hud.ns = 'hud'
        hud.id = 0
        hud.type = Marker.TEXT_VIEW_FACING
        hud.action = Marker.ADD
        hud.pose.position = _pt(np.array([0.0, self.cfg.environment.y_max, self.cfg.environment.z_max + 0.15]))
        hud.scale.z = 0.12
        stage = self._status.get('stage', 'IDLE')
        in_form = self._status.get('in_formation', False)
        if self._estop:
            hud.color = _color(1.0, 0.15, 0.15, 1.0)
            hud.text = f'E-STOP: {self._estop_reason}'
        else:
            hud.color = _color(0.95, 0.95, 0.95, 1.0)
            pair_txt = ' | '.join(f'{a}-{b}:{d:.3f}m' for a, b, d in pairs)
            hud.text = f'Etapa: {stage} | Formacion: {in_form}' + (f' | {pair_txt}' if pair_txt else '')
        arr.markers.append(hud)

        self._pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VizNode()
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
