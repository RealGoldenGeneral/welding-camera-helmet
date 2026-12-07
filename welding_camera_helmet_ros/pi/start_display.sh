#!/bin/bash
# X session for the weld-helmet display (started by weld-helmet-display.service via xinit).
xset s off -dpms s noblank 2>/dev/null
xsetroot -solid black 2>/dev/null
set -a; . /etc/default/weld-helmet; set +a
source /opt/ros/humble/setup.bash
source "$HOME/helmet_ws/install/setup.bash"
exec ros2 launch welding_camera_helmet_ros helmet_display.launch.py ${HELMET_ARGS:-}
