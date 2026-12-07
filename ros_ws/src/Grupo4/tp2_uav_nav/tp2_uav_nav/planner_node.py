"""Nodo ROS 2 del planificador: recibe T_v y poses iniciales y publica el plan y los Path."""

from __future__ import annotations

import json
from typing import Dict, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .config_model import TP2Config, apply_flat_overrides, load_config
from .geometry import WallWindowGeometry
from .planner import MissionPlan, MissionPlanner, MissionStage, MissionStep


def serialize_plan(plan: MissionPlan) -> str:
    """Serializa un MissionPlan a JSON para compartirlo entre nodos ROS 2."""
    payload = {
        'drone_names': plan.drone_names,
        'origins': {k: v.tolist() for k, v in plan.origins.items()},
        'target_centroid': plan.target_centroid.tolist(),
        'crosses_wall': plan.crosses_wall,
        'steps': [
            {
                'stage': st.stage.value,
                'description': st.description,
                'start_positions': {k: v.tolist() for k, v in st.start_positions.items()},
                'end_positions': {k: v.tolist() for k, v in st.end_positions.items()},
                'duration': float(st.duration),
                'in_formation': bool(st.in_formation),
                'formation_offsets': {k: v.tolist() for k, v in st.formation_offsets.items()},
                'dwell_time': float(st.dwell_time),
                'enforce_min_altitude': bool(st.enforce_min_altitude),
                'is_takeoff': bool(st.is_takeoff),
                'is_landing': bool(st.is_landing),
                'active_drones': st.get_active_drones(),
                'altitude_drones': st.get_altitude_drones(),
                'waypoints': (
                    {k: [p.tolist() for p in pts] for k, pts in st.waypoints.items()}
                    if st.waypoints
                    else None
                ),
                'blend_radius': float(st.blend_radius),
                'ramp_fraction': float(st.ramp_fraction),
                'arc_slices': (
                    {k: [float(v[0]), float(v[1])] for k, v in st.arc_slices.items()}
                    if st.arc_slices is not None
                    else None
                ),
            }
            for st in plan.steps
        ],
    }
    return json.dumps(payload)


def deserialize_plan(raw_json: str, wall: WallWindowGeometry) -> MissionPlan:
    """Reconstruye un MissionPlan desde su representación JSON."""
    data = json.loads(raw_json)
    steps = [
        MissionStep(
            stage=MissionStage(st['stage']),
            description=st['description'],
            start_positions={k: np.array(v, dtype=float) for k, v in st['start_positions'].items()},
            end_positions={k: np.array(v, dtype=float) for k, v in st['end_positions'].items()},
            duration=float(st['duration']),
            in_formation=bool(st['in_formation']),
            formation_offsets={k: np.array(v, dtype=float) for k, v in st.get('formation_offsets', {}).items()},
            dwell_time=float(st['dwell_time']),
            enforce_min_altitude=bool(st['enforce_min_altitude']),
            is_takeoff=bool(st['is_takeoff']),
            is_landing=bool(st['is_landing']),
            active_drones=list(st['active_drones']) if 'active_drones' in st else None,
            altitude_drones=list(st['altitude_drones']) if 'altitude_drones' in st else None,
            waypoints=(
                {k: [np.array(p, dtype=float) for p in pts] for k, pts in st['waypoints'].items()}
                if st.get('waypoints')
                else None
            ),
            blend_radius=float(st.get('blend_radius', 0.18)),
            ramp_fraction=float(st.get('ramp_fraction', 0.25)),
            arc_slices=(
                {k: (float(v[0]), float(v[1])) for k, v in st['arc_slices'].items()}
                if st.get('arc_slices') is not None
                else None
            ),
        )
        for st in data['steps']
    ]
    return MissionPlan(
        drone_names=list(data['drone_names']),
        origins={k: np.array(v, dtype=float) for k, v in data['origins'].items()},
        target_centroid=np.array(data['target_centroid'], dtype=float),
        wall=wall,
        crosses_wall=bool(data['crosses_wall']),
        steps=steps,
    )


def load_node_config(node: Node) -> TP2Config:
    """Carga TP2Config desde parámetro `config_file` + overrides opcionales."""
    node.declare_parameter('config_file', '')
    node.declare_parameter('level', 0)
    node.declare_parameter('backend', '')
    node.declare_parameter('wall_normal_axis', '')
    node.declare_parameter('control_mode', '')
    node.declare_parameter('open_loop', '')
    node.declare_parameter('progressive_join', False)

    cfg_file = str(node.get_parameter('config_file').value)
    cfg = load_config(cfg_file) if cfg_file else TP2Config()

    overrides = {}
    level = int(node.get_parameter('level').value)
    if level > 0:
        overrides['mission.level'] = level
    backend = str(node.get_parameter('backend').value)
    if backend:
        overrides['topics.backend'] = backend
    axis = str(node.get_parameter('wall_normal_axis').value)
    if axis:
        overrides['wall_window.wall_normal_axis'] = axis
    ctrl_mode = str(node.get_parameter('control_mode').value)
    if ctrl_mode:
        overrides['control.control_mode'] = ctrl_mode
    open_loop_str = str(node.get_parameter('open_loop').value).strip().lower()
    if open_loop_str in ('true', '1', 'yes'):
        overrides['control.open_loop'] = True
    elif open_loop_str in ('false', '0', 'no'):
        overrides['control.open_loop'] = False
    if bool(node.get_parameter('progressive_join').value):
        overrides['mission.progressive_join'] = True

    return apply_flat_overrides(cfg, overrides)


class PlannerNode(Node):
    """Nodo generador de trayectorias para TP2."""

    def __init__(self) -> None:
        super().__init__('planner_node')
        self.cfg = load_node_config(self)
        self.planner = MissionPlanner(self.cfg)
        self.drone_names = self.cfg.mission.active_drones

        self._wall: Optional[WallWindowGeometry] = None
        self._measured_poses: Dict[str, np.ndarray] = {}
        self._plan_published: bool = False

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        sensor_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        self._plan_pub = self.create_publisher(String, '/tp2/plan_json', latched_qos)
        self._path_pubs = {
            name: self.create_publisher(RosPath, f'/tp2/planned_path/{name}', latched_qos)
            for name in self.drone_names
        }

        self.create_subscription(
            PoseStamped,
            self.cfg.topics.wall_transform_topic,
            self._on_wall_transform,
            10,
        )
        for name in self.drone_names:
            topic = self.cfg.topics.pose_topic_template.format(name=name)
            self.create_subscription(
                PoseStamped,
                topic,
                lambda msg, nm=name: self._on_pose(nm, msg),
                sensor_qos,
            )

        self.create_service(Trigger, '/tp2/replan', self._on_replan)
        self.get_logger().info(
            f'PlannerNode listo | Nivel {self.cfg.mission.level} ({self.drone_names}) | '
            f'esperando T_v en {self.cfg.topics.wall_transform_topic}'
        )

    def _on_wall_transform(self, msg: PoseStamped) -> None:
        xyz = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        q = (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        )
        self._wall = WallWindowGeometry.from_pose(xyz, q, self.cfg.wall_window)
        if not self._plan_published:
            self._try_generate_and_publish()

    def _on_pose(self, name: str, msg: PoseStamped) -> None:
        self._measured_poses[name] = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float
        )
        if not self._plan_published and self._wall is not None:
            self._try_generate_and_publish()

    def _try_generate_and_publish(self) -> Tuple[bool, str]:
        if self._wall is None:
            return False, 'Todavia no se recibio T_v.'
        if self.cfg.mission.use_initial_pose_as_origin and len(self._measured_poses) < len(self.drone_names):
            return False, 'Esperando poses iniciales de todos los drones para fijar ORIGEN.'

        try:
            plan = self.planner.plan(self._wall, measured_poses=self._measured_poses or None)
        except Exception as exc:
            msg = f'Error al planificar mision: {exc}'
            self.get_logger().error(msg)
            return False, msg

        plan_msg = String()
        plan_msg.data = serialize_plan(plan)
        self._plan_pub.publish(plan_msg)

        sampled = plan.sample_paths(points_per_step=4)
        now_stamp = self.get_clock().now().to_msg()
        for name, pts in sampled.items():
            path_msg = RosPath()
            path_msg.header.stamp = now_stamp
            path_msg.header.frame_id = self.cfg.topics.frame_id
            for p in pts:
                ps = PoseStamped()
                ps.header = path_msg.header
                ps.pose.position.x = float(p[0])
                ps.pose.position.y = float(p[1])
                ps.pose.position.z = float(p[2])
                ps.pose.orientation.w = 1.0
                path_msg.poses.append(ps)
            self._path_pubs[name].publish(path_msg)

        self._plan_published = True
        summary = (
            f'Plan publicado: {len(plan.steps)} pasos | '
            f'cruza_pared={plan.crosses_wall} | drones={plan.drone_names}'
        )
        self.get_logger().info(summary)
        return True, summary

    def _on_replan(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        self._plan_published = False
        ok, message = self._try_generate_and_publish()
        res.success = ok
        res.message = message
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PlannerNode()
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
