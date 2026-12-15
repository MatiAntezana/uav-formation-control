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
    """Parámetros geométricos de la pared y la ventana cilíndrica."""

    wall_thickness: float = 0.10
    wall_clearance: float = 0.25
    window_radius: float = 0.35
    window_safety_margin: float = 0.08
    wall_normal_axis: str = 'x'
    cf_collision_radius: float = 0.05
    default_window_xyz: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    default_window_quat_xyzw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass
class MissionConfig:
    """Parámetros de la misión de ida y vuelta."""

    level: int = 1
    drone_names: List[str] = field(default_factory=lambda: ['cf1', 'cf2', 'cf3'])
    min_flight_altitude: float = 0.50
    takeoff_altitude: float = 0.52
    cruise_altitude: float = 0.90
    dwell_time: float = 2.0
    takeoff_hold_time: float = 0.4
    use_initial_pose_as_origin: bool = False
    origin_centroid: Tuple[float, float, float] = (-1.1, 0.0, 0.0)
    target_centroid: Tuple[float, float, float] = (1.1, 0.0, 0.90)
    origins: Optional[List[Tuple[float, float, float]]] = None
    targets: Optional[List[Tuple[float, float, float]]] = None
    ground_spacing: float = 0.40
    position_tolerance: float = 0.035
    landing_z_threshold: float = 0.05
    auto_start: bool = True
    progressive_join: bool = False
    target_duration: float = 0.0

    @property
    def active_drones(self) -> List[str]:
        if self.level < 1:
            raise ValueError(f'Nivel inválido: {self.level}. Debe ser >= 1.')
        if len(self.drone_names) < self.level:
            return [f'cf{i + 1}' for i in range(self.level)]
        return list(self.drone_names[: self.level])


@dataclass
class FormationConfig:
    """Parámetros del vuelo en formación y cruce por ventana."""

    min_distance: float = 0.25
    max_distance: float = 0.30
    nominal_distance: float = 0.275
    heading_rad: float = 0.0
    single_file_spacing: float = 0.40
    queue_lateral_spacing: float = 0.38
    window_standoff_extra: float = 0.12
    transit_min_clearance: float = 0.24


@dataclass
class ControlConfig:
    """Parámetros del seguidor y los perfiles de velocidad."""

    rate_hz: float = 50.0
    control_mode: str = 'velocity'
    open_loop: bool = False
    open_loop_settle_time: float = 0.30
    use_high_level_takeoff_land: bool = False
    high_level_land_height: float = 0.02
    max_velocity: float = 0.45
    formation_max_velocity: float = 0.35
    window_max_velocity: float = 0.35
    takeoff_speed: float = 0.35
    landing_speed: float = 0.30
    max_acceleration: float = 0.60
    kp_pos: float = 2.6
    k_formation: float = 2.2
    k_sync: float = 12.0
    sync_deadband: float = 0.012
    position_lookahead_dt: float = 0.10


@dataclass
class SafetyConfig:
    """Parámetros del monitor de seguridad y parada de emergencia."""

    rate_hz: float = 50.0
    pose_timeout_sec: float = 0.20
    tv_timeout_sec: float = 0.0
    min_inter_cf_distance: float = 0.15
    check_downwash: bool = True
    downwash_xy_radius: float = 0.18
    downwash_z_delta: float = 0.08
    check_min_altitude_in_cruise: bool = True
    min_altitude_margin: float = 0.05
    wall_collision_margin: float = 0.0
    ground_z_tolerance: float = 0.0


@dataclass
class TopicsConfig:
    """Nombres de tópicos y backend activo."""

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
    lab_estop_empty_topic: str = ''
    lab_reference_topic_template: str = ''
    backend: str = 'sim'


@dataclass
class SimConfig:
    """Parámetros del simulador 3D."""

    rate_hz: float = 100.0
    pose_publish_hz: float = 50.0
    wall_publish_hz: float = 10.0
    tau_velocity: float = 0.10
    max_speed: float = 1.2
    position_noise_std: float = 0.002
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
