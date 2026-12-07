#!/bin/bash
# One-time setup of the weld-helmet Pi (Pi 4, Ubuntu 22.04, user ubuntu).
#   sudo bash setup_helmet_pi.sh          # needs internet (Wi-Fi or the PC's NAT)
# Installs ROS 2 Humble (ros-base + cv_bridge + Cyclone), the vc4 KMS display
# driver for the XREAL glasses on HDMI, a bare X server, and the
# weld-helmet-display service that runs helmet_display.launch.py at boot.
# Then (as ubuntu) build ~/helmet_ws and `sudo systemctl start weld-helmet-display`.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
U=ubuntu
BOOT=/boot/firmware

export DEBIAN_FRONTEND=noninteractive
# first boot online runs unattended-upgrades: wait for its dpkg lock instead of failing
echo 'DPkg::Lock::Timeout "1800";' > /etc/apt/apt.conf.d/90-lock-wait
apt-get update
apt-get install -y curl gnupg lsb-release software-properties-common
add-apt-repository -y universe
if [ ! -f /etc/apt/sources.list.d/ros2.list ]; then
  curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
    > /etc/apt/sources.list.d/ros2.list
  apt-get update
fi
apt-get install -y ros-humble-ros-base ros-humble-cv-bridge ros-humble-rmw-cyclonedds-cpp \
  python3-colcon-common-extensions python3-opencv python3-numpy \
  xserver-xorg-core xserver-xorg-legacy xserver-xorg-video-fbdev xinit x11-xserver-utils

# Display: KMS driver, and force 1920x1080 on HDMI 0 so X starts even if the
# glasses are plugged in after boot.
grep -q '^dtoverlay=vc4-kms-v3d' $BOOT/config.txt || printf '\n[all]\ndtoverlay=vc4-kms-v3d\n' >> $BOOT/config.txt
grep -q 'video=HDMI-A-1' $BOOT/cmdline.txt || sed -i '1 s/$/ video=HDMI-A-1:1920x1080@60D/' $BOOT/cmdline.txt

# Let the ubuntu user's service start X.
printf 'allowed_users=anybody\nneeds_root_rights=yes\n' > /etc/X11/Xwrapper.config
# Pi 4 has two DRM cards (v3d render + vc4 display): use modesetting on vc4, or X
# falls back to fbdev and aborts.
install -d /etc/X11/xorg.conf.d
cat > /etc/X11/xorg.conf.d/99-vc4.conf <<'XEOF'
Section "OutputClass"
  Identifier "vc4"
  MatchDriver "vc4"
  Driver "modesetting"
  Option "PrimaryGPU" "true"
EndSection
XEOF
usermod -aG video,render,input,tty $U

# ROS environment for the service: same domain + RMW as the lab PC.
install -d -o $U -g $(id -gn $U) /home/$U/helmet_ws/src
install -m 644 "$HERE/cyclonedds_helmet.xml" /home/$U/helmet_ws/cyclonedds_helmet.xml
install -m 755 -o $U "$HERE/start_display.sh" /home/$U/helmet_ws/start_display.sh
cat > /etc/default/weld-helmet <<EOF
ROS_DOMAIN_ID=17
RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
CYCLONEDDS_URI=file:///home/$U/helmet_ws/cyclonedds_helmet.xml
# extra launch args, e.g. HELMET_ARGS="inset_cam:=side swap:=true"
HELMET_ARGS=
EOF
grep -q 'weld-helmet ROS' /home/$U/.bashrc || cat >> /home/$U/.bashrc <<'EOF'
# weld-helmet ROS
set -a; . /etc/default/weld-helmet; set +a
source /opt/ros/humble/setup.bash
[ -f ~/helmet_ws/install/setup.bash ] && source ~/helmet_ws/install/setup.bash
EOF

cat > /etc/systemd/system/weld-helmet-display.service <<EOF
[Unit]
Description=Weld-helmet display (XREAL): weld camera + weld-cam inset
After=network-online.target systemd-user-sessions.service
Wants=network-online.target

[Service]
User=$U
WorkingDirectory=/home/$U
PAMName=login
TTYPath=/dev/tty7
# X needs vt7 to be the active VT, or logind hands it a paused DRM fd
ExecStartPre=+/usr/bin/chvt 7
ExecStart=/usr/bin/xinit /home/$U/helmet_ws/start_display.sh -- :0 vt7 -nolisten tcp -nocursor -keeptty
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable weld-helmet-display
systemctl set-default multi-user.target
echo "setup done: reboot needed once for the KMS display driver"
