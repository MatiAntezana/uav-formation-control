from glob import glob
from setuptools import setup

package_name = 'tp2_uav_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),
        (f'share/{package_name}/launch', glob('launch/*.launch.py')),
        (f'share/{package_name}/config', glob('config/*')),
    ],
    install_requires=['setuptools', 'numpy', 'PyYAML'],
    zip_safe=True,
    maintainer='Grupo 4',
    maintainer_email='matycaba2016@gmail.com',
    description='Navegacion autonoma, vuelo en formacion y seguridad para UAVs Crazyflie.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'planner_node = tp2_uav_nav.planner_node:main',
            'follower_node = tp2_uav_nav.follower_node:main',
            'safety_node = tp2_uav_nav.safety_node:main',
            'sim_node = tp2_uav_nav.sim_node:main',
            'viz_node = tp2_uav_nav.viz_node:main',
            'mocap_bridge_node = tp2_uav_nav.mocap_bridge_node:main',
        ],
    },
)
