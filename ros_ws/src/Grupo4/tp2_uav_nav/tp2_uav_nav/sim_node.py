"""Nodo simulador 3D multi-Crazyflie en ROS 2 (entorno de validación previo a vuelo real).

Simula la cinemática/dinámica de 1 a 3 aeronaves Crazyflie con:
- Inercia de velocidad de primer orden (constante de tiempo configurable `tau_velocity`).
- Soporte para comandos de velocidad (`TwistStamped`), posición (`PoseStamped`),
  `takeoff` (`Float64`) y `land` (`Float64`).
- Publicación de poses en `geometry_msgs/msg/PoseStamped` y transformación T_v en
  `geometry_msgs/msg/PoseStamped`, idénticos a la arquitectura de vuelo real.
- Inyección opcional de fallas en vivo (`/sim/inject_fault`) para validar los
  4 disparadores de parada de emergencia durante la demostración.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Set

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from rclpy.node import Node
from std_msgs.msg import Float64, String
from tf2_ros import TransformBroadcaster

from .config_model import TP2Config
from .geometry import WallWindowGeometry, default_ground_origins
from .planner_node import load_node_config


@dataclass
class SimDroneState:
    position: np.ndarray
    velocity: np.ndarray
    cmd_velocity: np.ndarray
    mode: str = 'idle'  # 'idle', 'velocity', 'position', 'takeoff', 'land'
    target_pos: Optional[np.ndarray] = None
    target_z: float = 0.0


class MultiCrazyflieSim:
    """Núcleo puro del simulador multi-UAV (reutilizable en tests headless y en ROS 2)."""

    def __init__(self, cfg: TP2Config, wall: WallWindowGeometry) -> None:
        self.cfg = cfg
        self.wall = wall
        self.drone_names = cfg.mission.active_drones
        self.rng = np.random.default_rng(cfg.sim.seed)

        if cfg.mission.origins and len(cfg.mission.origins) >= len(self.drone_names):
            origins = {
                nm: np.array([o[0], o[1], cfg.environment.z_min], dtype=float)
                for nm, o in zip(self.drone_names, cfg.mission.origins)
            }
        else:
            origins = default_ground_origins(
                drone_names=self.drone_names,
                centroid=cfg.mission.origin_centroid,
                spacing=cfg.mission.ground_spacing,
                wall=wall,
                env=cfg.environment,
            )

        self.states: Dict[str, SimDroneState] = {
            name: SimDroneState(
                position=origins[name].copy(),
                velocity=np.zeros(3, dtype=float),
                cmd_velocity=np.zeros(3, dtype=float),
            )
            for name in self.drone_names
        }
        self.dropped_pose_drones: Set[str] = set()

    def set_velocity_cmd(self, name: str, vel: np.ndarray) -> None:
        st = self.states.get(name)
        if st is None:
            return
        st.mode = 'velocity'
        st.cmd_velocity = np.asarray(vel, dtype=float).reshape(3).copy()

    def set_position_cmd(self, name: str, pos: np.ndarray) -> None:
        st = self.states.get(name)
        if st is None:
            return
        st.mode = 'position'
        st.target_pos = np.asarray(pos, dtype=float).reshape(3).copy()

    def set_takeoff_cmd(self, name: str, target_z: float) -> None:
        st = self.states.get(name)
        if st is None:
            return
        st.mode = 'takeoff'
        st.target_z = float(target_z)

    def set_land_cmd(self, name: str, target_z: float = 0.0) -> None:
        st = self.states.get(name)
        if st is None:
            return
        st.mode = 'land'
        st.target_z = float(target_z)

    def inject_fault(self, spec: str) -> str:
        """Inyecta una condición de falla controlada para pruebas de E-stop."""
        parts = spec.strip().split(':')
        kind = parts[0].lower()
        target = parts[1] if len(parts) > 1 and parts[1] in self.states else self.drone_names[0]

        if kind == 'clear':
            self.dropped_pose_drones.clear()
            return 'Fallas limpiadas.'
        if kind == 'pose_drop':
            self.dropped_pose_drones.add(target)
            return f'Publicacion de pose suspendida para {target}.'
        if kind == 'out_of_bounds':
            self.states[target].position[0] = self.cfg.environment.x_max + 0.15
            return f'{target} desplazado fuera del ENTORNO.'
        if kind == 'wall_hit':
            # Coloca el dron dentro del espesor de la pared y fuera de la ventana
            hit_pt = self.wall.center + (self.wall.window_radius + 0.30) * self.wall.tangent_u
            hit_pt[2] = max(hit_pt[2], 0.8)
            self.states[target].position = hit_pt
            return f'{target} colocado en colision con la PARED.'
        if kind == 'inter_cf' and len(self.drone_names) >= 2:
            a, b = self.drone_names[0], self.drone_names[1]
            self.states[b].position = self.states[a].position + np.array([0.08, 0.0, 0.0])
            return f'{a} y {b} acercados a 0.08 m (< 0.15 m).'
        return f'Falla desconocida o no aplicable: {spec}'

    def step(self, dt: float) -> None:
        tau = max(self.cfg.sim.tau_velocity, 1e-3)
        alpha = min(1.0, dt / tau)
        max_spd = self.cfg.sim.max_speed

        for st in self.states.values():
            if st.mode == 'velocity':
                v_des = st.cmd_velocity.copy()
            elif st.mode == 'position' and st.target_pos is not None:
                v_des = 3.0 * (st.target_pos - st.position)
            elif st.mode == 'takeoff':
                dz = st.target_z - st.position[2]
                v_des = np.array([0.0, 0.0, np.clip(2.0 * dz, -0.4, 0.45)], dtype=float)
            elif st.mode == 'land':
                if st.position[2] <= self.cfg.environment.z_min + 0.01:
                    st.position[2] = self.cfg.environment.z_min
                    st.velocity[:] = 0.0
                    v_des = np.zeros(3, dtype=float)
                else:
                    v_des = np.array([0.0, 0.0, -abs(self.cfg.control.landing_speed)], dtype=float)
            else:
                v_des = np.zeros(3, dtype=float)

            spd = float(np.linalg.norm(v_des))
            if spd > max_spd:
                v_des = v_des * (max_spd / spd)

            st.velocity = (1.0 - alpha) * st.velocity + alpha * v_des
            st.position = st.position + st.velocity * dt
            if st.position[2] < self.cfg.environment.z_min:
                st.position[2] = self.cfg.environment.z_min
                if st.velocity[2] < 0.0:
                    st.velocity[2] = 0.0

    def measured_positions(self, add_noise: bool = True) -> Dict[str, np.ndarray]:
        std = self.cfg.sim.position_noise_std if add_noise else 0.0
        out: Dict[str, np.ndarray] = {}
        for name, st in self.states.items():
            if name in self.dropped_pose_drones:
                continue
            p = st.position.copy()
            if std > 0.0:
                p = p + self.rng.normal(0.0, std, size=3)
                p[2] = max(self.cfg.environment.z_min, p[2])
            out[name] = p
        return out


class SimNode(Node):
    """Nodo ROS 2 envoltorio de MultiCrazyflieSim."""

    def __init__(self) -> None:
        super().__init__('sim_node')
        self.cfg = load_node_config(self)
        self.wall = WallWindowGeometry.from_pose(
            self.cfg.wall_window.default_window_xyz,
            self.cfg.wall_window.default_window_quat_xyzw,
            self.cfg.wall_window,
        )
        self.sim = MultiCrazyflieSim(self.cfg, self.wall)
        self.drone_names = self.sim.drone_names
        self._tf_broadcaster = TransformBroadcaster(self)

        self._wall_pub = self.create_publisher(PoseStamped, self.cfg.topics.wall_transform_topic, 10)
        self._pose_pubs = {
            name: self.create_publisher(
                PoseStamped, self.cfg.topics.pose_topic_template.format(name=name), 10
            )
            for name in self.drone_names
        }

        for name in self.drone_names:
            self.create_subscription(
                TwistStamped,
                self.cfg.topics.cmd_velocity_topic_template.format(name=name),
                lambda msg, nm=name: self.sim.set_velocity_cmd(
                    nm, np.array([msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])
                ),
                10,
            )
            self.create_subscription(
                PoseStamped,
                self.cfg.topics.cmd_position_topic_template.format(name=name),
                lambda msg, nm=name: self.sim.set_position_cmd(
                    nm, np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
                ),
                10,
            )
            self.create_subscription(
                Float64,
                self.cfg.topics.cmd_takeoff_topic_template.format(name=name),
                lambda msg, nm=name: self.sim.set_takeoff_cmd(nm, msg.data),
                10,
            )
            self.create_subscription(
                Float64,
                self.cfg.topics.cmd_land_topic_template.format(name=name),
                lambda msg, nm=name: self.sim.set_land_cmd(nm, msg.data),
                10,
            )

        self.create_subscription(String, '/sim/inject_fault', self._on_fault, 10)

        self._sim_dt = 1.0 / max(self.cfg.sim.rate_hz, 10.0)
        self._pose_tick = 0
        self.create_timer(self._sim_dt, self._on_sim_step)
        self.create_timer(1.0 / max(self.cfg.sim.pose_publish_hz, 5.0), self._on_publish_poses)
        self.create_timer(1.0 / max(self.cfg.sim.wall_publish_hz, 1.0), self._on_publish_wall)

        self.get_logger().info(
            f'SimNode iniciado | Nivel {self.cfg.mission.level} ({self.drone_names}) | '
            f'T_v={self.cfg.wall_window.default_window_xyz}'
        )

    def _on_fault(self, msg: String) -> None:
        info = self.sim.inject_fault(msg.data)
        self.get_logger().warning(f'[SimNode fault] {info}')

    def _on_sim_step(self) -> None:
        self.sim.step(self._sim_dt)

    def _on_publish_poses(self) -> None:
        now_msg = self.get_clock().now().to_msg()
        measured = self.sim.measured_positions(add_noise=True)
        self._pose_tick += 1
        publish_tf = (self._pose_tick % 2 == 0)
        for name, pos in measured.items():
            msg = PoseStamped()
            msg.header.stamp = now_msg
            msg.header.frame_id = self.cfg.topics.frame_id
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, pos)
            msg.pose.orientation.w = 1.0
            self._pose_pubs[name].publish(msg)

            if publish_tf:
                tf_msg = TransformStamped()
                tf_msg.header = msg.header
                tf_msg.child_frame_id = name
                tf_msg.transform.translation.x, tf_msg.transform.translation.y, tf_msg.transform.translation.z = (
                    map(float, pos)
                )
                tf_msg.transform.rotation.w = 1.0
                self._tf_broadcaster.sendTransform(tf_msg)

    def _on_publish_wall(self) -> None:
        now_msg = self.get_clock().now().to_msg()
        xyz = self.cfg.wall_window.default_window_xyz
        q = self.cfg.wall_window.default_window_quat_xyzw
        msg = PoseStamped()
        msg.header.stamp = now_msg
        msg.header.frame_id = self.cfg.topics.frame_id
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, xyz)
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (
            map(float, q)
        )
        self._wall_pub.publish(msg)

        tf_msg = TransformStamped()
        tf_msg.header = msg.header
        tf_msg.child_frame_id = 'wall_window'
        tf_msg.transform.translation.x, tf_msg.transform.translation.y, tf_msg.transform.translation.z = (
            map(float, xyz)
        )
        tf_msg.transform.rotation = msg.pose.orientation
        self._tf_broadcaster.sendTransform(tf_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SimNode()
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
