import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'welding_camera_helmet_ros'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hmarthens',
    maintainer_email='marthens@skceng.com',
    description='Welding camera helmet live video with PowerWave weld-data overlay',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'helmet_overlay_node = welding_camera_helmet_ros.helmet_overlay_node:main',
            'weld_recorder_node = welding_camera_helmet_ros.weld_recorder_node:main',
            'helmet_display_node = welding_camera_helmet_ros.helmet_display_node:main',
            'image_mjpeg_server_node = welding_camera_helmet_ros.image_mjpeg_server_node:main',
        ],
    },
)
