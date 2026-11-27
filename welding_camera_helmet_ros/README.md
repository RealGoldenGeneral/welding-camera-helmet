# welding_camera_helmet_ros

ROS 2 (Humble) wrapper for the welding camera helmet. It shows the live
camera feed with a bar along the bottom giving PowerWave **voltage**,
**current**, **wire feed speed** and the arc state (ARC ON / READY / IDLE /
FAULT / OFFLINE / NO DATA).

## Build

```bash
cd ~/ros2_humble
colcon build --packages-select welding_camera_helmet_ros
source install/setup.bash
```

## Run

```bash
# local USB camera, windowed (F11 = fullscreen, Esc = quit)
ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py camera_device:=/dev/video0

# on the helmet display
ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py fullscreen:=true

# reuse an existing image topic (e.g. weld_vision) instead of opening the camera
ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py video_source:=topic image_topic:=/weld/image_raw

# also start the PowerWave node
ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py with_powerwave:=true

# no window, only publish /helmet/image_overlay (e.g. for rqt_image_view / recording)
ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py headless:=true
```

## Topics

| Direction | Topic | Type |
|---|---|---|
| sub | `/powerwave/feedback/current` | `std_msgs/Float32` (A) |
| sub | `/powerwave/feedback/voltage` | `std_msgs/Float32` (V) |
| sub | `/powerwave/feedback/wfs` | `std_msgs/Float32` (ipm) |
| sub | `/powerwave/feedback/ready`, `/fault`, `/powerwave/connected` | `std_msgs/Bool` |
| sub | `image_topic` (topic mode) | `sensor_msgs/Image` |
| pub | `/helmet/image_overlay` | `sensor_msgs/Image` (bgr8) |
| pub | `/helmet/image_raw` (camera mode) | `sensor_msgs/Image` (bgr8) |

When a reading is older than `stale_timeout_s` it shows `--`. All parameters
are listed in `config/helmet_overlay.yaml`.
