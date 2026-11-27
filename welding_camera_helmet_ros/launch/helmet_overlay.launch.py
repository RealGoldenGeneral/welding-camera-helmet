"""Helmet camera with PowerWave overlay.

  ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py
  ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py camera_device:=/dev/video2 fullscreen:=true
  ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py video_source:=topic image_topic:=/weld/image_raw
  ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py with_powerwave:=true
  ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py video_source:=topic screen:=DP-1-1 fullscreen:=true record:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('welding_camera_helmet_ros')
    cfg = os.path.join(share, 'config', 'helmet_overlay.yaml')

    args = {
        'video_source': 'camera',
        'camera_device': '/dev/video0',
        'image_topic': '/weld/image_raw',
        'fullscreen': 'false',
        'headless': 'false',
        'flip': '',
        'screen': '',
        'powerwave_ns': '/powerwave',
        'pc_weld_status_topic': '/pc_weld/status',
    }
    decls = [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
    decls.append(DeclareLaunchArgument(
        'record', default_value='false',
        description='Record the helmet view during PC-cell welds into the weld folder and weld DB'))
    decls.append(DeclareLaunchArgument(
        'with_powerwave', default_value='false',
        description='Also start powerwave_ros (powerwave_py.launch.py)'))

    overrides = {k: LaunchConfiguration(k) for k in args}
    node = Node(
        package='welding_camera_helmet_ros',
        executable='helmet_overlay_node',
        name='helmet_overlay',
        output='screen',
        parameters=[cfg, overrides],
    )

    recorder = Node(
        package='welding_camera_helmet_ros',
        executable='weld_recorder_node',
        name='helmet_weld_recorder',
        output='screen',
        condition=IfCondition(LaunchConfiguration('record')),
    )

    actions = decls + [node, recorder]
    try:
        pw_share = get_package_share_directory('powerwave_ros')
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pw_share, 'launch', 'powerwave_py.launch.py')),
            condition=IfCondition(LaunchConfiguration('with_powerwave'))))
    except Exception:
        pass
    return LaunchDescription(actions)
