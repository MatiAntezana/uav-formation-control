"""Launch de simulación completa TP2: SimNode + Planner + Follower + Safety + Viz (+ RViz2 opcional)."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory('tp2_uav_nav'))
    default_cfg = str(pkg_share / 'config' / 'params_sim.yaml')
    rviz_cfg = str(pkg_share / 'config' / 'tp2_view.rviz')

    config_file = LaunchConfiguration('config_file')
    level = LaunchConfiguration('level')
    wall_normal_axis = LaunchConfiguration('wall_normal_axis')
    control_mode = LaunchConfiguration('control_mode')
    open_loop = LaunchConfiguration('open_loop')
    progressive_join = LaunchConfiguration('progressive_join')
    auto_start = LaunchConfiguration('auto_start')
    use_rviz = LaunchConfiguration('rviz')

    common_params = [{
        'config_file': config_file,
        'level': level,
        'backend': 'sim',
        'wall_normal_axis': wall_normal_axis,
        'control_mode': control_mode,
        'open_loop': ParameterValue(open_loop, value_type=str),
        'progressive_join': progressive_join,
        'auto_start': ParameterValue(auto_start, value_type=str),
    }]

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=default_cfg),
        DeclareLaunchArgument('level', default_value='3', description='Nivel de dificultad: 1, 2 o 3'),
        DeclareLaunchArgument('wall_normal_axis', default_value='', description='x | y | z'),
        DeclareLaunchArgument('control_mode', default_value='', description='velocity | position | full_state'),
        DeclareLaunchArgument('open_loop', default_value='', description='true | false (vacio = usar YAML)'),
        DeclareLaunchArgument('progressive_join', default_value='false', description='true | false (incorporacion 1->2->3)'),
        DeclareLaunchArgument('auto_start', default_value='', description='true | false (vacio = usar YAML)'),
        DeclareLaunchArgument('rviz', default_value='false', description='Abrir RViz2 automaticamente'),
        Node(
            package='tp2_uav_nav',
            executable='sim_node',
            name='sim_node',
            output='screen',
            parameters=common_params,
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(pkg_share / 'launch' / 'mission.launch.py')),
            launch_arguments={
                'config_file': config_file,
                'level': level,
                'backend': 'sim',
                'wall_normal_axis': wall_normal_axis,
                'control_mode': control_mode,
                'open_loop': open_loop,
                'progressive_join': progressive_join,
                'auto_start': auto_start,
                'viz': 'true',
                'mocap_bridge': 'false',
            }.items(),
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_cfg],
            output='screen',
            condition=IfCondition(use_rviz),
        ),
    ])
