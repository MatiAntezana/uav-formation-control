"""Launch del stack completo de navegación TP2 (planificador + seguidor + seguridad + viz).

Se utiliza tanto en vuelo real (apuntando a `params_real.yaml`) como junto a un
simulador externo.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory('tp2_uav_nav'))
    default_cfg = str(pkg_share / 'config' / 'params_real.yaml')

    config_file = LaunchConfiguration('config_file')
    level = LaunchConfiguration('level')
    backend = LaunchConfiguration('backend')
    wall_normal_axis = LaunchConfiguration('wall_normal_axis')
    control_mode = LaunchConfiguration('control_mode')
    open_loop = LaunchConfiguration('open_loop')
    progressive_join = LaunchConfiguration('progressive_join')
    auto_start = LaunchConfiguration('auto_start')
    use_viz = LaunchConfiguration('viz')
    use_mocap_bridge = LaunchConfiguration('mocap_bridge')

    common_params = [{
        'config_file': config_file,
        'level': level,
        'backend': backend,
        'wall_normal_axis': wall_normal_axis,
        'control_mode': control_mode,
        'open_loop': ParameterValue(open_loop, value_type=str),
        'progressive_join': progressive_join,
        'auto_start': ParameterValue(auto_start, value_type=str),
    }]

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=default_cfg),
        DeclareLaunchArgument('level', default_value='0', description='Nivel 1, 2 o 3 (0 = usar YAML)'),
        DeclareLaunchArgument('backend', default_value='', description='sim | crazyswarm2'),
        DeclareLaunchArgument('wall_normal_axis', default_value='', description='x | y | z'),
        DeclareLaunchArgument('control_mode', default_value='', description='velocity | position | full_state'),
        DeclareLaunchArgument('open_loop', default_value='', description='true | false (vacio = usar YAML)'),
        DeclareLaunchArgument('progressive_join', default_value='false', description='true | false (incorporacion 1->2->3)'),
        DeclareLaunchArgument('auto_start', default_value='', description='true | false (vacio = usar YAML)'),
        DeclareLaunchArgument('viz', default_value='true', description='Lanzar viz_node para RViz2'),
        DeclareLaunchArgument('mocap_bridge', default_value='true', description='Puente /poses -> PoseStamped (drones + Ventana1)'),
        Node(
            package='tp2_uav_nav',
            executable='mocap_bridge_node',
            name='mocap_bridge_node',
            output='screen',
            parameters=common_params,
            condition=IfCondition(use_mocap_bridge),
        ),
        Node(
            package='tp2_uav_nav',
            executable='planner_node',
            name='planner_node',
            output='screen',
            parameters=common_params,
        ),
        Node(
            package='tp2_uav_nav',
            executable='safety_node',
            name='safety_node',
            output='screen',
            parameters=common_params,
        ),
        Node(
            package='tp2_uav_nav',
            executable='follower_node',
            name='follower_node',
            output='screen',
            parameters=common_params,
        ),
        Node(
            package='tp2_uav_nav',
            executable='viz_node',
            name='viz_node',
            output='screen',
            parameters=common_params,
            condition=IfCondition(use_viz),
        ),
    ])
