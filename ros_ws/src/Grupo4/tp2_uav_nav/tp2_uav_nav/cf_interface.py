"""Adaptadores de comandos Crazyflie para simulador local y crazyflie_interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Iterable, Sequence, Set

from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64

from .config_model import TP2Config
from .follower import DroneCommand
from .geometry import yaw_to_quat_xyzw


class CrazyflieBackend(ABC):
    """Interfaz común de comandos de alto nivel y setpoints para Crazyflie."""

    @abstractmethod
    def send_command(self, cmd: DroneCommand) -> None:
        """Envía una consigna de control (setpoint / takeoff / land / emergency_land)."""

    @abstractmethod
    def takeoff(self, name: str, target_height: float, duration: float) -> None:
        """Comando de despegue de alto nivel."""

    @abstractmethod
    def land(self, name: str, target_height: float, duration: float) -> None:
        """Comando de aterrizaje controlado de alto nivel."""

    @abstractmethod
    def go_to(self, name: str, position: Sequence[float], yaw: float, duration: float) -> None:
        """Comando go_to de alto nivel."""

    @abstractmethod
    def cmd_position(self, name: str, position: Sequence[float], yaw: float = 0.0) -> None:
        """Setpoint de posición en marco global."""

    @abstractmethod
    def cmd_velocity(self, name: str, velocity: Sequence[float], yaw_rate: float = 0.0) -> None:
        """Setpoint de velocidad lineal en marco global."""

    @abstractmethod
    def emergency_land_all(self, drone_names: Iterable[str], duration: float = 1.5) -> None:
        """Ordena aterrizaje inmediato de todas las aeronaves."""

    def reset(self) -> None:
        """Reinicia el estado interno de enclavamiento del backend (tras reset_safety)."""


class SimTopicBackend(CrazyflieBackend):
    """Backend ROS 2 estándar para el simulador multi-Crazyflie de TP2."""

    def __init__(self, node: Node, cfg: TP2Config, drone_names: Sequence[str]) -> None:
        self._node = node
        self._cfg = cfg
        self._vel_pubs: Dict[str, object] = {}
        self._pos_pubs: Dict[str, object] = {}
        self._takeoff_pubs: Dict[str, object] = {}
        self._land_pubs: Dict[str, object] = {}

        cmd_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name in drone_names:
            vel_topic = cfg.topics.cmd_velocity_topic_template.format(name=name)
            pos_topic = cfg.topics.cmd_position_topic_template.format(name=name)
            to_topic = cfg.topics.cmd_takeoff_topic_template.format(name=name)
            ld_topic = cfg.topics.cmd_land_topic_template.format(name=name)

            self._vel_pubs[name] = node.create_publisher(TwistStamped, vel_topic, cmd_qos)
            self._pos_pubs[name] = node.create_publisher(PoseStamped, pos_topic, cmd_qos)
            self._takeoff_pubs[name] = node.create_publisher(Float64, to_topic, 10)
            self._land_pubs[name] = node.create_publisher(Float64, ld_topic, 10)

    def send_command(self, cmd: DroneCommand) -> None:
        if cmd.action == 'emergency_land':
            self.land(cmd.name, self._cfg.environment.z_min, duration=1.5)
            return

        mode = self._cfg.control.control_mode.lower()
        if mode in ('position', 'go_to'):
            self.cmd_position(cmd.name, cmd.position, yaw=cmd.yaw)
        else:
            # 'velocity' y 'full_state' en el simulador usan velocidad en marco global
            self.cmd_velocity(cmd.name, cmd.velocity, yaw_rate=0.0)

    def takeoff(self, name: str, target_height: float, duration: float) -> None:
        pub = self._takeoff_pubs.get(name)
        if pub is not None:
            msg = Float64()
            msg.data = float(target_height)
            pub.publish(msg)

    def land(self, name: str, target_height: float, duration: float) -> None:
        pub = self._land_pubs.get(name)
        if pub is not None:
            msg = Float64()
            msg.data = float(target_height)
            pub.publish(msg)

    def go_to(self, name: str, position: Sequence[float], yaw: float, duration: float) -> None:
        self.cmd_position(name, position, yaw=yaw)

    def cmd_position(self, name: str, position: Sequence[float], yaw: float = 0.0) -> None:
        pub = self._pos_pubs.get(name)
        if pub is None:
            return
        msg = PoseStamped()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = self._cfg.topics.frame_id
        msg.pose.position.x = float(position[0])
        msg.pose.position.y = float(position[1])
        msg.pose.position.z = float(position[2])
        qx, qy, qz, qw = yaw_to_quat_xyzw(yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        pub.publish(msg)

    def cmd_velocity(self, name: str, velocity: Sequence[float], yaw_rate: float = 0.0) -> None:
        pub = self._vel_pubs.get(name)
        if pub is None:
            return
        msg = TwistStamped()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = self._cfg.topics.frame_id
        msg.twist.linear.x = float(velocity[0])
        msg.twist.linear.y = float(velocity[1])
        msg.twist.linear.z = float(velocity[2])
        msg.twist.angular.z = float(yaw_rate)
        pub.publish(msg)

    def emergency_land_all(self, drone_names: Iterable[str], duration: float = 1.5) -> None:
        for name in drone_names:
            self.land(name, self._cfg.environment.z_min, duration=duration)


class Crazyswarm2Backend(CrazyflieBackend):
    """Adaptador para Crazyswarm2 (crazyflie_interfaces / crazyflie_py en ROS 2).

    Usa los tópicos/servicios estándar de Crazyswarm2 (`/{name}/takeoff`, `/{name}/land`,
    `/{name}/go_to`, `/{name}/cmd_position`, `/{name}/cmd_velocity_world`,
    `/{name}/cmd_full_state`). Si el entorno no tiene `crazyflie_interfaces` instalado,
    degrada limpiamente a los tópicos ROS 2 estándar de `SimTopicBackend`.
    """

    def __init__(self, node: Node, cfg: TP2Config, drone_names: Sequence[str]) -> None:
        self._node = node
        self._cfg = cfg
        self._fallback: SimTopicBackend | None = None
        self._has_cs2 = False
        self._pos_pubs: Dict[str, object] = {}
        self._vel_pubs: Dict[str, object] = {}
        self._full_pubs: Dict[str, object] = {}
        self._takeoff_clients: Dict[str, object] = {}
        self._land_clients: Dict[str, object] = {}
        self._goto_clients: Dict[str, object] = {}

        try:
            from crazyflie_interfaces.msg import FullState, Position, VelocityWorld
            from crazyflie_interfaces.srv import GoTo, Land, NotifySetpointsStop, Takeoff

            self._Position = Position
            self._VelocityWorld = VelocityWorld
            self._FullState = FullState
            self._Takeoff = Takeoff
            self._Land = Land
            self._GoTo = GoTo
            self._NotifySetpointsStop = NotifySetpointsStop
            self._has_cs2 = True
            self._notify_stop_clients: Dict[str, object] = {}
            self._streaming_low_level: Dict[str, bool] = {nm: False for nm in drone_names}
            self._takeoff_sent: Dict[str, bool] = {nm: False for nm in drone_names}
            self._land_sent: Dict[str, bool] = {nm: False for nm in drone_names}
            self._estop_sent: Set[str] = set()

            for name in drone_names:
                pos_topic = cfg.topics.cmd_position_topic_template.format(name=name)
                vel_topic = cfg.topics.cmd_velocity_topic_template.format(name=name)
                full_topic = cfg.topics.cmd_full_state_topic_template.format(name=name)
                self._pos_pubs[name] = node.create_publisher(Position, pos_topic, 10)
                self._vel_pubs[name] = node.create_publisher(VelocityWorld, vel_topic, 10)
                self._full_pubs[name] = node.create_publisher(FullState, full_topic, 10)
                self._takeoff_clients[name] = node.create_client(Takeoff, f'/{name}/takeoff')
                self._land_clients[name] = node.create_client(Land, f'/{name}/land')
                self._goto_clients[name] = node.create_client(GoTo, f'/{name}/go_to')
                self._notify_stop_clients[name] = node.create_client(
                    NotifySetpointsStop, f'/{name}/notify_setpoints_stop'
                )
            node.get_logger().info('Backend Crazyswarm2 inicializado con crazyflie_interfaces.')
        except ImportError:
            self._fallback = SimTopicBackend(node, cfg, drone_names)
            self._notify_stop_clients = {}
            self._streaming_low_level = {}
            self._takeoff_sent = {}
            self._land_sent = {}
            self._estop_sent = set()
            node.get_logger().warning(
                'crazyflie_interfaces no disponible en este entorno; '
                'Crazyswarm2Backend usara los topicos ROS 2 estandar (SimTopicBackend).'
            )

    def reset(self) -> None:
        """Limpia latches de E-stop, despegue y aterrizaje para permitir una nueva mision."""
        self._estop_sent.clear()
        for nm in list(self._streaming_low_level.keys()):
            self._streaming_low_level[nm] = False
        for nm in list(self._takeoff_sent.keys()):
            self._takeoff_sent[nm] = False
        for nm in list(self._land_sent.keys()):
            self._land_sent[nm] = False

    def _call_after_stop_setpoints(
        self,
        name: str,
        callback: Callable[[], None],
        force: bool = False,
    ) -> None:
        """Devuelve el control al High-Level Commander antes de ejecutar un servicio HL.

        Envía NotifySetpointsStop(remain_valid_millisecs=0) y encadena `callback` en la
        respuesta del future con un temporizador de respaldo de 50 ms (ejecuta una sola vez)
        para evitar condiciones de carrera con el firmware del Crazyflie.
        """
        if not self._has_cs2:
            callback()
            return
        should_stop = force or self._streaming_low_level.get(name, False)
        if not should_stop:
            callback()
            return

        self._streaming_low_level[name] = False
        client = self._notify_stop_clients.get(name)
        if client is None:
            callback()
            return

        req = self._NotifySetpointsStop.Request()
        req.group_mask = 0
        req.remain_valid_millisecs = 0
        future = client.call_async(req)

        fired = [False]
        timer_holder: Dict[str, object] = {'timer': None}

        def _invoke_once(*_args) -> None:
            if fired[0]:
                return
            fired[0] = True
            t = timer_holder.get('timer')
            if t is not None:
                try:
                    t.cancel()
                    self._node.destroy_timer(t)
                except Exception:
                    pass
                timer_holder['timer'] = None
            callback()

        if hasattr(future, 'add_done_callback'):
            future.add_done_callback(_invoke_once)
        try:
            timer_holder['timer'] = self._node.create_timer(0.05, _invoke_once)
        except Exception:
            if not fired[0]:
                _invoke_once()

    def send_command(self, cmd: DroneCommand) -> None:
        if not self._has_cs2:
            self._fallback.send_command(cmd)
            return
        if cmd.action == 'emergency_land':
            self.emergency_land_all([cmd.name], duration=1.5)
            return
        if cmd.name in self._estop_sent:
            return

        # Dron inactivo (DONE o esperando en tierra en progressive_join):
        # no enviar setpoints; si estaba en streaming, aterrizar limpiamente una sola vez.
        if not cmd.active:
            if self._streaming_low_level.get(cmd.name, False) and not self._land_sent.get(cmd.name, False):
                self._land_sent[cmd.name] = True
                self.land(
                    cmd.name,
                    self._cfg.control.high_level_land_height,
                    duration=2.0,
                    force_stop=True,
                )
            return

        if self._cfg.control.use_high_level_takeoff_land:
            if cmd.action == 'takeoff':
                if not self._takeoff_sent.get(cmd.name, False):
                    self._takeoff_sent[cmd.name] = True
                    self._land_sent[cmd.name] = False
                    target_h = float(cmd.target_z) if cmd.target_z > 0.0 else float(cmd.position[2])
                    dur = max(float(cmd.step_duration), 1.5)
                    self.takeoff(cmd.name, target_h, dur)
                return
            if cmd.action == 'takeoff_wait':
                return
            if cmd.action == 'land':
                if not self._land_sent.get(cmd.name, False):
                    self._land_sent[cmd.name] = True
                    self._takeoff_sent[cmd.name] = False
                    dur = max(float(cmd.step_duration), 2.0)
                    self.land(
                        cmd.name,
                        self._cfg.control.high_level_land_height,
                        dur,
                        force_stop=True,
                    )
                return
            if cmd.action == 'land_wait':
                return

        self._takeoff_sent[cmd.name] = False
        self._land_sent[cmd.name] = False

        mode = self._cfg.control.control_mode.lower()
        if mode == 'full_state':
            msg = self._FullState()
            if hasattr(msg, 'header'):
                msg.header.stamp = self._node.get_clock().now().to_msg()
                msg.header.frame_id = self._cfg.topics.frame_id
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, cmd.position)
            qx, qy, qz, qw = yaw_to_quat_xyzw(cmd.yaw)
            msg.pose.orientation.x = qx
            msg.pose.orientation.y = qy
            msg.pose.orientation.z = qz
            msg.pose.orientation.w = qw
            msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = map(float, cmd.velocity)
            msg.acc.x, msg.acc.y, msg.acc.z = map(float, cmd.acceleration)
            self._full_pubs[cmd.name].publish(msg)
            self._streaming_low_level[cmd.name] = True
        elif mode == 'velocity':
            self.cmd_velocity(cmd.name, cmd.velocity, yaw_rate=0.0)
        else:
            self.cmd_position(cmd.name, cmd.position, yaw=cmd.yaw)

    def takeoff(self, name: str, target_height: float, duration: float) -> None:
        if not self._has_cs2:
            self._fallback.takeoff(name, target_height, duration)
            return

        def _send() -> None:
            client = self._takeoff_clients.get(name)
            if client is None:
                return
            req = self._Takeoff.Request()
            req.group_mask = 0
            req.height = float(target_height)
            req.duration.sec = int(duration)
            req.duration.nanosec = int((duration - int(duration)) * 1e9)
            client.call_async(req)

        self._call_after_stop_setpoints(name, _send, force=False)

    def land(
        self,
        name: str,
        target_height: float,
        duration: float,
        force_stop: bool = False,
    ) -> None:
        if not self._has_cs2:
            self._fallback.land(name, target_height, duration)
            return

        def _send() -> None:
            client = self._land_clients.get(name)
            if client is None:
                return
            req = self._Land.Request()
            req.group_mask = 0
            req.height = float(target_height)
            req.duration.sec = int(duration)
            req.duration.nanosec = int((duration - int(duration)) * 1e9)
            client.call_async(req)

        self._call_after_stop_setpoints(name, _send, force=force_stop)

    def go_to(self, name: str, position: Sequence[float], yaw: float, duration: float) -> None:
        if not self._has_cs2:
            self._fallback.go_to(name, position, yaw, duration)
            return

        def _send() -> None:
            client = self._goto_clients.get(name)
            if client is None:
                return
            req = self._GoTo.Request()
            req.group_mask = 0
            req.relative = False
            req.goal.x, req.goal.y, req.goal.z = map(float, position)
            req.yaw = float(yaw)
            req.duration.sec = int(duration)
            req.duration.nanosec = int((duration - int(duration)) * 1e9)
            client.call_async(req)

        self._call_after_stop_setpoints(name, _send, force=False)

    def cmd_position(self, name: str, position: Sequence[float], yaw: float = 0.0) -> None:
        if not self._has_cs2:
            self._fallback.cmd_position(name, position, yaw)
            return
        msg = self._Position()
        if hasattr(msg, 'header'):
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.header.frame_id = self._cfg.topics.frame_id
        msg.x, msg.y, msg.z = map(float, position)
        msg.yaw = float(yaw)
        self._pos_pubs[name].publish(msg)
        self._streaming_low_level[name] = True

    def cmd_velocity(self, name: str, velocity: Sequence[float], yaw_rate: float = 0.0) -> None:
        if not self._has_cs2:
            self._fallback.cmd_velocity(name, velocity, yaw_rate)
            return
        msg = self._VelocityWorld()
        if hasattr(msg, 'header'):
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.header.frame_id = self._cfg.topics.frame_id
        msg.vel.x, msg.vel.y, msg.vel.z = map(float, velocity)
        msg.yaw_rate = float(yaw_rate)
        self._vel_pubs[name].publish(msg)
        self._streaming_low_level[name] = True

    def emergency_land_all(self, drone_names: Iterable[str], duration: float = 1.5) -> None:
        if not self._has_cs2:
            self._fallback.emergency_land_all(drone_names, duration=duration)
            return
        for name in drone_names:
            if name in self._estop_sent:
                continue
            self._estop_sent.add(name)
            self._land_sent[name] = True
            self.land(
                name,
                self._cfg.control.high_level_land_height,
                duration=duration,
                force_stop=True,
            )


def create_backend(node: Node, cfg: TP2Config, drone_names: Sequence[str]) -> CrazyflieBackend:
    """Factory de backend según `topics.backend`."""
    backend = cfg.topics.backend.lower()
    if backend == 'crazyswarm2':
        return Crazyswarm2Backend(node, cfg, drone_names)
    if backend == 'sim':
        return SimTopicBackend(node, cfg, drone_names)
    node.get_logger().warning(
        f'Backend "{backend}" no reconocido localmente; usando SimTopicBackend.'
    )
    return SimTopicBackend(node, cfg, drone_names)
