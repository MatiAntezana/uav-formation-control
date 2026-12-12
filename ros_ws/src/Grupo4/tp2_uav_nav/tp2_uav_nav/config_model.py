"""Carga de parámetros YAML y overrides de ROS 2 para tp2_uav_nav."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


@dataclass
class EnvironmentConfig:
    """Límites físicos del espacio de vuelo (ENTORNO)."""

    x_min: float = -2.0
    x_max: float = 2.0
    y_min: float = -2.0
    y_max: float = 2.0
    z_min: float = 0.0
    z_max: float = 2.0
    planning_margin: float = 0.18


@dataclass
class WallWindowConfig:
    """Parámetros geométricos de la PARED virtual y la VENTANA cilíndrica."""

    wall_thickness: float = 0.10          # Delta_P [m]
    wall_clearance: float = 0.25          # D_P [m] respecto del plano de la pared
    window_radius: float = 0.35           # r_v [m]
    window_safety_margin: float = 0.08    # Margen radial interno al cruzar la ventana
    wall_normal_axis: str = 'x'           # Eje local de R_v que indica la normal ('x', 'y', 'z')
    cf_collision_radius: float = 0.05     # Radio físico aproximado de un Crazyflie (~4.6 cm)
    # Pose por defecto de T_v (usada por el simulador o si se configura estática)
    default_window_xyz: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    default_window_quat_xyzw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass
class MissionConfig:
    """Parámetros de la misión de ida y vuelta y niveles de dificultad."""

    level: int = 1                        # 1, 2 o 3 aeronaves
    drone_names: List[str] = field(default_factory=lambda: ['cf1', 'cf2', 'cf3'])
    min_flight_altitude: float = 0.50     # Altura mínima de vuelo [m]
    takeoff_altitude: float = 0.52        # Altura objetivo de despegue sobre ORIGEN (>= 0.50 m) [m]
    cruise_altitude: float = 0.90         # Altura nominal de crucero [m] (>= min_flight_altitude)
    dwell_time: float = 2.0               # Permanencia estable en OBJETIVO [s]
    takeoff_hold_time: float = 0.4        # Estabilización breve al alcanzar 0.50 m
    use_initial_pose_as_origin: bool = False
    # Soporta centroide único o lista explícita por dron
    origin_centroid: Tuple[float, float, float] = (-1.1, 0.0, 0.0)
    target_centroid: Tuple[float, float, float] = (1.1, 0.0, 0.90)
    origins: Optional[List[Tuple[float, float, float]]] = None
    targets: Optional[List[Tuple[float, float, float]]] = None
    ground_spacing: float = 0.40          # Separación inicial en piso cuando se autogeneran orígenes
    position_tolerance: float = 0.035     # Tolerancia de llegada a waypoint / objetivo [m]
    landing_z_threshold: float = 0.05     # Altura a partir de la cual se considera aterrizado [m]
    auto_start: bool = True               # Iniciar misión automáticamente al recibir poses + T_v
    progressive_join: bool = False        # Modo progresivo: 1 CF -> suma 2do -> suma 3ro en ciclos sucesivos
    target_duration: float = 0.0          # Tiempo objetivo total de misión [s] (0.0 = mínimo factible)

    @property
    def active_drones(self) -> List[str]:
        if self.level < 1:
            raise ValueError(f'Nivel inválido: {self.level}. Debe ser >= 1.')
        if len(self.drone_names) < self.level:
            return [f'cf{i + 1}' for i in range(self.level)]
        return list(self.drone_names[: self.level])


@dataclass
class FormationConfig:
    """Parámetros del vuelo en formación y maniobras de cruce."""

    min_distance: float = 0.25            # Distancia mínima exigida en formación [m]
    max_distance: float = 0.30            # Distancia máxima exigida en formación [m]
    nominal_distance: float = 0.275       # Distancia objetivo (centro de la banda [0.25, 0.30])
    heading_rad: float = 0.0              # Orientación horizontal base de la formación [rad]
    single_file_spacing: float = 0.40     # Separación en fila india al cruzar la ventana (> max_distance) [m]
    queue_lateral_spacing: float = 0.38   # Separación lateral en cola (fallback para paredes de techo/inclinadas)
    window_standoff_extra: float = 0.12   # Margen adicional de staging respecto a la pared [m]
    transit_min_clearance: float = 0.24   # Distancia mínima entre trayectorias de transición [m]


@dataclass
class ControlConfig:
    """Parámetros del generador de perfiles y seguidor de trayectorias."""

    rate_hz: float = 50.0                 # Frecuencia del lazo de control [Hz]
    control_mode: str = 'velocity'        # 'velocity', 'position', 'full_state', 'go_to'
    open_loop: bool = False               # True: referencias por tiempo sin feedback externo ni consenso
    open_loop_settle_time: float = 0.30   # Tiempo breve de asentamiento en transiciones clave [s]
    use_high_level_takeoff_land: bool = False  # True: usa servicios takeoff/land de Crazyswarm2
    high_level_land_height: float = 0.02  # Altura objetivo del servicio land en hardware real [m]
    max_velocity: float = 0.45            # Velocidad máxima en crucero [m/s]
    formation_max_velocity: float = 0.35  # Velocidad máxima en formación [m/s]
    window_max_velocity: float = 0.35     # Velocidad máxima cruzando la ventana [m/s]
    takeoff_speed: float = 0.35           # Velocidad vertical de despegue [m/s]
    landing_speed: float = 0.30           # Velocidad vertical de aterrizaje [m/s]
    max_acceleration: float = 0.60        # Aceleración máxima de perfil [m/s^2]
    kp_pos: float = 2.6                   # Ganancia proporcional de posición [1/s]
    k_formation: float = 2.2              # Ganancia de consenso entre pares en formación [1/s]
    k_sync: float = 12.0                  # Regulación de avance temporal ante rezago [1/m]
    sync_deadband: float = 0.012          # Banda muerta de error para sincronización [m]
    position_lookahead_dt: float = 0.10   # Horizonte para modo 'position' [s]


@dataclass
class SafetyConfig:
    """Parámetros del monitor de seguridad y parada de emergencia."""

    rate_hz: float = 50.0
    pose_timeout_sec: float = 0.20        # E-stop si no hay pose durante > 0.2 s
    tv_timeout_sec: float = 0.0           # Si > 0, exige actualización periódica de T_v
    min_inter_cf_distance: float = 0.15   # E-stop si distancia entre CFs < 0.15 m
    check_downwash: bool = True
    downwash_xy_radius: float = 0.18      # Radio horizontal de estela del rotor [m]
    downwash_z_delta: float = 0.08        # Diferencia mínima en Z para considerar apilamiento [m]
    check_min_altitude_in_cruise: bool = True
    min_altitude_margin: float = 0.05     # Margen de tolerancia por debajo de 0.50 m antes de E-stop
    wall_collision_margin: float = 0.0    # Margen extra sobre Delta_P/2 + cf_collision_radius
    ground_z_tolerance: float = 0.0       # Tolerancia bajo z_min en piso por ruido de Mocap [m]


@dataclass
class TopicsConfig:
    """Esquema parametrizable de tópicos ROS 2 (permite remapping en vuelo real)."""

    frame_id: str = 'world'
    pose_topic_template: str = '/{name}/pose'
    wall_transform_topic: str = '/wall/transform'
    cmd_velocity_topic_template: str = '/{name}/cmd_velocity'
    cmd_position_topic_template: str = '/{name}/cmd_position'
    cmd_full_state_topic_template: str = '/{name}/cmd_full_state'
    cmd_takeoff_topic_template: str = '/{name}/cmd_takeoff'
    cmd_land_topic_template: str = '/{name}/cmd_land'
    emergency_stop_topic: str = '/tp2/emergency_stop'
    emergency_reason_topic: str = '/tp2/emergency_reason'
    mission_status_topic: str = '/tp2/mission_status'
    reference_topic: str = '/tp2/references'
    lab_estop_empty_topic: str = ''       # Opcional: tópico std_msgs/Empty (ej. /parada_emergencia)
    lab_reference_topic_template: str = ''  # Opcional: PointStamped por dron (ej. /tp/{name}/referencia)
    backend: str = 'sim'                  # 'sim', 'crazyswarm2', 'cflib'


@dataclass
class SimConfig:
    """Parámetros del simulador 3D multi-Crazyflie."""

    rate_hz: float = 100.0
    pose_publish_hz: float = 50.0
    wall_publish_hz: float = 10.0
    tau_velocity: float = 0.10            # Constante de tiempo de primer orden de velocidad [s]
    max_speed: float = 1.2                # Límite físico del simulador [m/s]
    position_noise_std: float = 0.002     # Ruido gaussiano en pose medida [m]
    seed: int = 42


@dataclass
class TP2Config:
    """Configuración unificada completa del sistema TP2."""

    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    wall_window: WallWindowConfig = field(default_factory=WallWindowConfig)
    mission: MissionConfig = field(default_factory=MissionConfig)
    formation: FormationConfig = field(default_factory=FormationConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    topics: TopicsConfig = field(default_factory=TopicsConfig)
    sim: SimConfig = field(default_factory=SimConfig)


def _merge_dataclass(instance: Any, data: Optional[Dict[str, Any]]) -> Any:
    if not data:
        return instance
    for key, value in data.items():
        if not hasattr(instance, key):
            continue
        current = getattr(instance, key)
        if isinstance(current, tuple) and isinstance(value, list):
            value = tuple(float(v) for v in value)
        elif key in ('origins', 'targets') and isinstance(value, list):
            value = [tuple(float(v) for v in item) for item in value]
        setattr(instance, key, value)
    return instance


def config_from_dict(raw: Dict[str, Any]) -> TP2Config:
    """Construye un TP2Config desde un diccionario (YAML plano o ROS params)."""
    cfg = TP2Config()
    if not raw:
        return cfg
    # Soporta formato ROS 2 (`/**: {ros__parameters: {...}}`) o plano
    if '/**' in raw and isinstance(raw['/**'], dict):
        raw = raw['/**'].get('ros__parameters', raw)
    elif 'ros__parameters' in raw and isinstance(raw['ros__parameters'], dict):
        raw = raw['ros__parameters']

    _merge_dataclass(cfg.environment, raw.get('environment'))
    _merge_dataclass(cfg.wall_window, raw.get('wall_window'))
    _merge_dataclass(cfg.mission, raw.get('mission'))
    _merge_dataclass(cfg.formation, raw.get('formation'))
    _merge_dataclass(cfg.control, raw.get('control'))
    _merge_dataclass(cfg.safety, raw.get('safety'))
    _merge_dataclass(cfg.topics, raw.get('topics'))
    _merge_dataclass(cfg.sim, raw.get('sim'))
    return cfg


def load_config(path: str | Path) -> TP2Config:
    """Carga un archivo YAML de configuración TP2."""
    with Path(path).open('r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    return config_from_dict(raw)


def apply_flat_overrides(cfg: TP2Config, flat_params: Dict[str, Any]) -> TP2Config:
    """Aplica sobrescrituras tipo 'section.key' (como parámetros ROS 2)."""
    section_map = {
        'environment': cfg.environment,
        'wall_window': cfg.wall_window,
        'mission': cfg.mission,
        'formation': cfg.formation,
        'control': cfg.control,
        'safety': cfg.safety,
        'topics': cfg.topics,
        'sim': cfg.sim,
    }
    for dotted, value in flat_params.items():
        if value is None or '.' not in dotted:
            continue
        sec, key = dotted.split('.', 1)
        target = section_map.get(sec)
        if target is not None and hasattr(target, key):
            current = getattr(target, key)
            if isinstance(current, tuple) and isinstance(value, (list, tuple)):
                value = tuple(float(v) for v in value)
            setattr(target, key, value)
    return cfg
