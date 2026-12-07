"""Weld-helmet Pi display, or the PC-side MJPEG server for it.

  # on the weld-helmet Pi (XREAL glasses)
  ros2 launch welding_camera_helmet_ros helmet_display.launch.py
  ros2 launch welding_camera_helmet_ros helmet_display.launch.py inset_cam:=side swap:=true
  # on the lab PC, next to weld_vision: HTTP fallback for the weld camera
  ros2 launch welding_camera_helmet_ros helmet_display.launch.py role:=pc_server
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('welding_camera_helmet_ros'),
                       'config', 'helmet_display.yaml')
    args = {'role': 'display', 'inset_cam': 'top', 'swap': 'false',
            'fullscreen': 'true', 'headless': 'false'}
    L = LaunchConfiguration
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()] + [
            Node(package='welding_camera_helmet_ros', executable='helmet_display_node',
                 name='helmet_display', output='screen',
                 condition=LaunchConfigurationEquals('role', 'display'),
                 parameters=[cfg, {'inset_cam': L('inset_cam'),
                                   'swap': L('swap'),
                                   'fullscreen': L('fullscreen'),
                                   'headless': L('headless')}]),
            Node(package='welding_camera_helmet_ros', executable='image_mjpeg_server_node',
                 name='image_mjpeg_server', output='screen',
                 condition=LaunchConfigurationEquals('role', 'pc_server'),
                 parameters=[cfg]),
        ])
