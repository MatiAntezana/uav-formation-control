"""Nodo ROS 2 del seguidor de trayectorias en formación."""

from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Pose, PoseArray, PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from .cf_interface import create_backend
from .follower import FormationFollower
from .geometry import WallWindowGeometry, pairwise_distances
from .planner import MissionPlan, MissionStage
from .planner_node import deserialize_plan, load_node_config


class FollowerNode(Node):
    """Nodo seguidor de trayectorias sincronizado para 1–3 Crazyflies."""

    def __init__(self) -> None:
        super().__init__('follower_node')
        self.cfg = load_node_config(self)
        self.drone_names = self.cfg.mission.active_drones
        self.backend = create_backend(self, self.cfg, self.drone_names)

        self._wall: Optional[WallWindowGeometry] = None
        self._plan_raw: Optional[str] = None
        self._loaded_plan_raw: Optional[str] = None
        self._plan: Optional[MissionPlan] = None
        self._follower: Optional[FormationFollower] = None
        self._poses: Dict[str, np.ndarray] = {}
        self._mission_started: bool = False
        self._emergency_stop: bool = False
        self._estop_land_sent: bool = False
        self._done_handled: bool = False
        self._last_stage: Optional[MissionStage] = None
        self._last_tick: Optional[float] = None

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

        self._status_pub = self.create_publisher(String, self.cfg.topics.mission_status_topic, 10)
        self._ref_pub = self.create_publisher(PoseArray, self.cfg.topics.reference_topic, 10)
        self._lab_ref_pubs: Dict[str, object] = {}
        if self.cfg.topics.lab_reference_topic_template:
            for name in self.drone_names:
                ref_topic = self.cfg.topics.lab_reference_topic_template.format(name=name)
                self._lab_ref_pubs[name] = self.create_publisher(PointStamped, ref_topic, 10)

        self.create_subscription(String, '/tp2/plan_json', self._on_plan, latched_qos)
        self.create_subscription(Bool, self.cfg.topics.emergency_stop_topic, self._on_estop, latched_qos)
        self.create_subscription(
            PoseStamped, self.cfg.topics.wall_transform_topic, self._on_wall_transform, wall_qos
        )

        for name in self.drone_names:
            topic = self.cfg.topics.pose_topic_template.format(name=name)
            self.create_subscription(
                PoseStamped,
                topic,
                lambda msg, nm=name: self._on_pose(nm, msg),
                sensor_qos,
            )

        self.create_service(Trigger, '/tp2/start_mission', self._on_start_mission)
        self.create_service(Trigger, '/tp2/abort_mission', self._on_abort_mission)

        dt = 1.0 / max(self.cfg.control.rate_hz, 1.0)
        self.create_timer(dt, self._on_timer)
        lazo_str = 'abierto' if self.cfg.control.open_loop else 'cerrado'
        self.get_logger().info(
            f'FollowerNode listo | Nivel {self.cfg.mission.level} | '
            f'backend={self.cfg.topics.backend} | modo={self.cfg.control.control_mode} | '
            f'lazo={lazo_str} | {self.cfg.control.rate_hz:.0f} Hz'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_wall_transform(self, msg: PoseStamped) -> None:
        xyz = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        q = (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        )
        self._wall = WallWindowGeometry.from_pose(xyz, q, self.cfg.wall_window)
        self._try_build_follower()

    def _on_plan(self, msg: String) -> None:
        self._plan_raw = msg.data
        self._try_build_follower()

    def _try_build_follower(self) -> None:
        if self._plan_raw is None or self._wall is None:
            return
        if self._follower is not None and (
            self._mission_started or self._plan_raw == self._loaded_plan_raw
        ):
            return
        self._plan = deserialize_plan(self._plan_raw, self._wall)
        self._follower = FormationFollower(self.cfg, self._plan)
        self._loaded_plan_raw = self._plan_raw
        if self._emergency_stop:
            self._follower.trigger_emergency()
        self.get_logger().info(f'FollowerNode cargo plan con {len(self._plan.steps)} pasos.')

    def _on_pose(self, name: str, msg: PoseStamped) -> None:
        self._poses[name] = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float
        )

    def _on_estop(self, msg: Bool) -> None:
        if msg.data and not self._emergency_stop:
            self._emergency_stop = True
            if self._follower is not None:
                self._follower.trigger_emergency()
            if not self._estop_land_sent:
                self._estop_land_sent = True
                self.backend.emergency_land_all(self.drone_names)
            self.get_logger().error('FollowerNode recibio E-STOP: aterrizaje inmediato enviado.')
        elif not msg.data and self._emergency_stop:
            self._emergency_stop = False
            self._estop_land_sent = False
            self._done_handled = False
            self._mission_started = False
            self._last_stage = None
            self.backend.reset()
            self._follower = None
            self._try_build_follower()
            self.get_logger().info('FollowerNode reiniciado tras reset_safety.')

    def _on_start_mission(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        if self._emergency_stop:
            res.success = False
            res.message = 'No se puede iniciar: parada de emergencia activa.'
            return res
        if self._follower is None:
            res.success = False
            res.message = 'Plan aun no recibido.'
            return res
        self._done_handled = False
        self._mission_started = True
        res.success = True
        res.message = 'Mision iniciada.'
        return res

    def _on_abort_mission(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        self._emergency_stop = True
        if self._follower is not None:
            self._follower.trigger_emergency()
        if not self._estop_land_sent:
            self._estop_land_sent = True
            self.backend.emergency_land_all(self.drone_names)
        res.success = True
        res.message = 'Mision abortada: aterrizaje de emergencia ejecutado.'
        return res

    def _on_timer(self) -> None:
        now = self._now_sec()
        dt = 1.0 / max(self.cfg.control.rate_hz, 1.0)
        if self._last_tick is not None:
            measured_dt = now - self._last_tick
            if 0.0 < measured_dt < 0.25:
                dt = measured_dt
        self._last_tick = now

        if self._emergency_stop:
            if not self._estop_land_sent:
                self._estop_land_sent = True
                self.backend.emergency_land_all(self.drone_names)
            self._publish_status(
                stage=MissionStage.EMERGENCY_LAND,
                step_index=self._follower.step_idx if self._follower else 0,
                total_steps=len(self._plan.steps) if self._plan else 0,
                progress=0.0,
                in_formation=False,
                enforce_min_altitude=False,
                dwell_elapsed=0.0,
                completed=False,
            )
            return

        if self._follower is None or len(self._poses) < len(self.drone_names):
            return

        if not self._mission_started:
            if self.cfg.mission.auto_start:
                self._mission_started = True
                self.get_logger().info('Iniciando mision automaticamente (auto_start=True).')
            else:
                return

        out = self._follower.step(dt, self._poses)

        if out.completed:
            if not self._done_handled:
                for cmd in out.commands.values():
                    self.backend.send_command(cmd)
                self._done_handled = True
        else:
            for cmd in out.commands.values():
                self.backend.send_command(cmd)

        if out.stage != self._last_stage:
            self._last_stage = out.stage
            self.get_logger().info(
                f'[Etapa {out.stage.value}] paso {out.step_index + 1}/{out.total_steps} | '
                f'activos={out.active_drones} | formacion={out.in_formation}'
            )

        self._publish_references(out.references)
        self._publish_status(
            stage=out.stage,
            step_index=out.step_index,
            total_steps=out.total_steps,
            progress=out.step_progress,
            in_formation=out.in_formation,
            enforce_min_altitude=out.enforce_min_altitude,
            dwell_elapsed=out.dwell_elapsed,
            completed=out.completed,
            active_drones=out.active_drones,
            altitude_drones=out.altitude_drones,
        )

    def _publish_references(self, refs: Dict[str, np.ndarray]) -> None:
        stamp = self.get_clock().now().to_msg()
        arr = PoseArray()
        arr.header.stamp = stamp
        arr.header.frame_id = self.cfg.topics.frame_id
        for name in self.drone_names:
            if name not in refs:
                continue
            p = Pose()
            p.position.x, p.position.y, p.position.z = map(float, refs[name])
            p.orientation.w = 1.0
            arr.poses.append(p)
            lab_pub = self._lab_ref_pubs.get(name)
            if lab_pub is not None:
                pt = PointStamped()
                pt.header.stamp = stamp
                pt.header.frame_id = self.cfg.topics.frame_id
                pt.point.x, pt.point.y, pt.point.z = map(float, refs[name])
                lab_pub.publish(pt)
        self._ref_pub.publish(arr)

    def _publish_status(
        self,
        stage: MissionStage,
        step_index: int,
        total_steps: int,
        progress: float,
        in_formation: bool,
        enforce_min_altitude: bool,
        dwell_elapsed: float,
        completed: bool,
        active_drones=None,
        altitude_drones=None,
    ) -> None:
        active_list = list(active_drones) if active_drones is not None else list(self.drone_names)
        alt_list = list(altitude_drones) if altitude_drones is not None else (active_list if enforce_min_altitude else [])
        active_poses = {k: v for k, v in self._poses.items() if k in active_list}
        pairs = {f'{a}-{b}': round(d, 4) for a, b, d in pairwise_distances(self._poses)}
        active_pairs = {f'{a}-{b}': round(d, 4) for a, b, d in pairwise_distances(active_poses)}
        payload = {
            'stage': stage.value,
            'step_index': step_index,
            'total_steps': total_steps,
            'progress': round(float(progress), 3),
            'in_formation': bool(in_formation),
            'enforce_min_altitude': bool(enforce_min_altitude),
            'active_drones': active_list,
            'altitude_drones': alt_list,
            'dwell_elapsed': round(float(dwell_elapsed), 3),
            'completed': bool(completed),
            'open_loop': bool(self.cfg.control.open_loop),
            'emergency_stop': bool(self._emergency_stop),
            'pairwise_distances': pairs,
            'active_pairwise_distances': active_pairs,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self._status_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FollowerNode()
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
