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

# PC weld cell (pc_weld): torch camera on the XREAL glasses (2nd monitor DP-1-1),
# record the helmet view of every weld into the weld folder + weld DB
ros2 launch welding_camera_helmet_ros helmet_overlay.launch.py video_source:=topic \
    image_topic:=/weld/image_raw screen:=DP-1-1 fullscreen:=true record:=true \
    powerwave_ns:=/pc_only_unused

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

## Weld data from the PC weld cell

The PC cell's `pc_weld` drives the PowerWave over ArcLink itself, so the meters
come from `/pc_weld/status` (`meters_raw`: WC 514/515 in 0.1 A / 0.1 V, WD 514 in
ipm, used only while `state == weld`; `arc == 3` is ARC ON). In that setup
`robot_gui_listener` still publishes `/powerwave/feedback/*` from the robot's
ArcTool registers, which read 0 during PC welds: point `powerwave_ns` at an
unused namespace so they don't overwrite the real values.

## Recording welds (`record:=true`, `weld_recorder_node`)

During every weld (state `weld` on `/pc_weld/status`, plus 3 s either side) the
recorder writes `/helmet/image_overlay` to H.264. After pc_weld has uploaded the
weld, it copies the clip to `<weld folder>/helmet_view.mp4` and attaches it to the
same weld-DB experiment (`POST /api/v1/weld_experiments/<ref>/photos`, captioned).
The pass's own video slot keeps the torch-cam video. The outcome is in
`<weld folder>/helmet_upload.json`.

When a reading is older than `stale_timeout_s` it shows `--`. All parameters
are listed in `config/helmet_overlay.yaml`.
