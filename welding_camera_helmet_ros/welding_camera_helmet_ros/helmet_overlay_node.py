#!/usr/bin/env python3
"""Welding camera helmet: live video with PowerWave weld-data overlay.

Video source (param ``video_source``):
  camera  – open a local V4L2 camera directly (``camera_device``) and also
            publish the raw frames on ``raw_topic``
  topic   – subscribe to an existing sensor_msgs/Image (``image_topic``),
            e.g. /weld/image_raw from weld_vision

Subscribes (prefix = ``powerwave_ns``, default /powerwave):
  <ns>/feedback/current   std_msgs/Float32   arc current [A]
  <ns>/feedback/voltage   std_msgs/Float32   arc voltage [V]
  <ns>/feedback/wfs       std_msgs/Float32   actual wire feed speed [ipm]
  <ns>/feedback/ready     std_msgs/Bool
  <ns>/feedback/fault     std_msgs/Bool
  <ns>/connected          std_msgs/Bool      (transient-local)
  /pc_weld/status         std_msgs/String    JSON from the PC weld cell
                                             (meters while welding, arc, state)

Publishes:
  ``overlay_topic`` (default /helmet/image_overlay)  sensor_msgs/Image, bgr8
  ``raw_topic``     (default /helmet/image_raw)      sensor_msgs/Image, bgr8
                                                     (camera mode only)

Window keys: F11 / f toggle fullscreen, Esc / q quit.
Set ``headless:=true`` to run without a window (publish only).
"""

import json
import signal
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String

from welding_camera_helmet_ros.overlay import WeldData, draw_overlay


class CameraThread(threading.Thread):
    """Grabs frames from a local camera, keeping only the newest."""

    def __init__(self, device, width, height, fps, on_frame, logger):
        super().__init__(daemon=True)
        self._device = int(device) if str(device).isdigit() else str(device)
        self._size = (width, height)
        self._fps = fps
        self._on_frame = on_frame
        self._log = logger
        self._running = True

    def _open(self):
        cap = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self._device)
        if not cap.isOpened():
            return None
        # MJPG is needed by most UVC cameras to reach 1080p at full rate.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._size[1])
        if self._fps > 0:
            cap.set(cv2.CAP_PROP_FPS, self._fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._log.info(
            f'camera {self._device} opened at '
            f'{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
            f'{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} '
            f'@ {cap.get(cv2.CAP_PROP_FPS):.0f} fps')
        return cap

    def run(self):
        cap = None
        while self._running:
            if cap is None:
                cap = self._open()
                if cap is None:
                    self._log.warn(f'cannot open camera {self._device}, retrying',
                                   throttle_duration_sec=5.0)
                    time.sleep(1.0)
                    continue
            ok, frame = cap.read()
            if not ok:
                self._log.warn('camera read failed, reopening')
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            self._on_frame(frame)
        if cap is not None:
            cap.release()

    def stop(self):
        self._running = False


class HelmetOverlayNode(Node):

    def __init__(self):
        super().__init__('helmet_overlay')
        p = self.declare_parameter
        p('video_source', 'camera')            # 'camera' | 'topic'
        p('camera_device', '/dev/video0')
        p('width', 1920)
        p('height', 1080)
        p('fps', 30.0)
        p('image_topic', '/weld/image_raw')
        p('powerwave_ns', '/powerwave')
        p('pc_weld_status_topic', '/pc_weld/status')   # '' to disable
        p('overlay_topic', '/helmet/image_overlay')
        p('raw_topic', '/helmet/image_raw')
        p('publish_overlay', True)
        p('publish_raw', True)
        p('stale_timeout_s', 1.5)             # show '--' if feedback older
        p('arc_threshold_a', 15.0)            # current above this = ARC ON
        p('wfs_units', 'ipm')
        p('bar_alpha', 0.65)
        p('headless', False)
        p('fullscreen', False)
        p('screen', '')                      # monitor name (DP-1-1) or index
        p('display_rate_hz', 30.0)
        p('flip', '')                         # '', 'h', 'v', 'hv'
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.weld = WeldData()
        self.bridge = CvBridge()
        self._frame = None
        self._frame_stamp = None
        self._frame_seq = 0
        self._rendered_seq = -1
        self._lock = threading.Lock()

        self.stale_timeout = float(g('stale_timeout_s'))
        self.arc_threshold = float(g('arc_threshold_a'))
        self.wfs_units = str(g('wfs_units'))
        self.bar_alpha = float(g('bar_alpha'))
        self.flip = str(g('flip')).lower()

        ns = str(g('powerwave_ns')).rstrip('/')
        for name in ('current', 'voltage', 'wfs'):
            self.create_subscription(
                Float32, f'{ns}/feedback/{name}',
                lambda m, n=name: self.weld.set(n, m.data), 10)
        for name in ('ready', 'fault'):
            self.create_subscription(
                Bool, f'{ns}/feedback/{name}',
                lambda m, n=name: self.weld.set(n, m.data), 10)
        latched = QoSProfile(depth=1,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Bool, f'{ns}/connected',
                                 lambda m: self.weld.set('connected', m.data),
                                 latched)

        # The PC weld cell (weld_voice_agent pc_weld) talks ArcLink itself and
        # does not run powerwave_ros: take the meters from its status instead.
        pc_topic = str(g('pc_weld_status_topic'))
        if pc_topic:
            self.create_subscription(
                String, pc_topic, self._on_pc_weld,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE))

        # where the width controller measured the bead (image px of both edges): drawn on the pool
        p('measure_topic', '/waam_width/measure')
        self._measure, self._measure_t = None, 0.0
        if str(g('measure_topic')):
            self.create_subscription(String, g('measure_topic'), self._on_measure, 10)
        # bead width from waam_width_control (shown as a 4th tile while it is armed / measuring)
        p('width_topic', '/waam_width/width_mm')
        p('width_state_topic', '/waam_width/state')
        if str(g('width_topic')):
            self.create_subscription(Float32, g('width_topic'), lambda m: self.weld.set('width', m.data), 10)
            self.create_subscription(String, g('width_state_topic'), self._on_width_state,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                                reliability=ReliabilityPolicy.RELIABLE))

        self.pub_overlay = (self.create_publisher(Image, g('overlay_topic'), 2)
                            if g('publish_overlay') else None)
        self.pub_raw = None

        self.source = str(g('video_source')).lower()
        self.camera = None
        if self.source == 'topic':
            self.create_subscription(Image, g('image_topic'), self._on_image,
                                     qos_profile_sensor_data)
            self.get_logger().info(f'video from topic {g("image_topic")}')
        elif self.source == 'camera':
            if g('publish_raw'):
                self.pub_raw = self.create_publisher(Image, g('raw_topic'), 2)
            self.camera = CameraThread(g('camera_device'), int(g('width')),
                                       int(g('height')), float(g('fps')),
                                       self._on_camera_frame, self.get_logger())
            self.camera.start()
        else:
            raise ValueError(f"video_source must be 'camera' or 'topic', "
                             f"got '{self.source}'")

        self.get_logger().info(f'weld data from {ns}/feedback/*')

    # ---------------------------------------------------------------- input
    def _on_measure(self, msg: String):
        try:
            m = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self._measure, self._measure_t = m, time.monotonic()

    def _draw_measure(self, frame):
        """The width controller's measurement on the bead: a line across it between the two edges it found and
        the width in mm next to it (green within tolerance of the target, amber outside). Only while fresh."""
        with self._lock:
            m, age = self._measure, time.monotonic() - self._measure_t
        if m is None or age > 0.6 or m.get('width_mm') is None:
            return
        p1 = np.array(m['p1'], float); p2 = np.array(m['p2'], float)
        tgt, tol = m.get('target_mm'), m.get('tol') or 0.05
        w = float(m['width_mm'])
        col = (0, 220, 0) if (tgt and abs(w - tgt) <= tol * tgt) else (0, 170, 255)
        s = frame.shape[1] / 640.0
        th = max(1, int(round(2 * s)))
        d = p2 - p1
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * 7 * s      # end ticks
        cv2.line(frame, tuple(p1.astype(int)), tuple(p2.astype(int)), col, th, cv2.LINE_AA)
        for q in (p1, p2):
            cv2.line(frame, tuple((q - n).astype(int)), tuple((q + n).astype(int)), col, th, cv2.LINE_AA)
        lab = f'{w:.1f} mm' + (f' / {tgt:.1f}' if tgt else '')
        u = d / (np.linalg.norm(d) + 1e-9)
        org = (p2 + u * 10 * s).astype(int)
        fs = 0.7 * s
        (tw, tht), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        org[0] = int(np.clip(org[0], 4, frame.shape[1] - tw - 4)); org[1] = int(np.clip(org[1], tht + 4, frame.shape[0] - 4))
        cv2.putText(frame, lab, tuple(org), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(frame, lab, tuple(org), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)

    def _on_width_state(self, msg: String):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        tgt = st.get('target_now') or st.get('target')        # the current width-profile section's target
        armed = st.get('mode') in ('armed', 'bead') and tgt
        with self.weld._lock:
            self.weld.target_w = float(tgt[0]) if armed else None

    def _on_pc_weld(self, msg: String):
        """/pc_weld/status JSON: meters_raw is WC 514/515 in 0.1 A / 0.1 V and
        WD 514 in ipm; it only updates during a weld, so it is used only then
        (otherwise the readings go stale and show '--')."""
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        state = st.get('state')
        w = self.weld
        w.set('connected', st.get('mapped'))
        w.set('fault', state == 'fault')
        w.set('ready', state == 'idle' and bool(st.get('mapped')))
        arc = st.get('arc')
        w.set('arc', None if arc is None else arc == 3)    # 3 = ARC, 1 OCV, 2 short
        if state == 'weld':
            m = st.get('meters_raw') or {}
            if m.get('current') is not None:
                w.set('current', m['current'] / 10.0)
            if m.get('voltage') is not None:
                w.set('voltage', m['voltage'] / 10.0)
            if m.get('wfs') is not None:
                w.set('wfs', m['wfs'])

    def _store(self, frame, stamp):
        with self._lock:
            self._frame = frame
            self._frame_stamp = stamp
            self._frame_seq += 1

    def _on_camera_frame(self, frame):
        stamp = self.get_clock().now().to_msg()
        if self.pub_raw is not None:
            msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
            msg.header.stamp = stamp
            msg.header.frame_id = 'helmet_camera'
            self.pub_raw.publish(msg)
        self._store(frame, stamp)

    def _on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception:  # e.g. mono16 / 32FC1 — normalise to 8-bit
            raw = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
            frame = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        self._store(frame, msg.header.stamp)

    # --------------------------------------------------------------- output
    def render(self):
        """Overlay the newest frame; returns BGR image or None if no new frame."""
        with self._lock:
            if self._frame is None or self._frame_seq == self._rendered_seq:
                return None
            frame = self._frame.copy()
            stamp = self._frame_stamp
            self._rendered_seq = self._frame_seq
        if self.flip:
            code = {'h': 1, 'v': 0, 'hv': -1, 'vh': -1}.get(self.flip)
            if code is not None:
                frame = cv2.flip(frame, code)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self._draw_measure(frame)
        frame = draw_overlay(frame, self.weld.snapshot(),
                             timeout=self.stale_timeout,
                             arc_threshold_a=self.arc_threshold,
                             wfs_units=self.wfs_units,
                             bar_alpha=self.bar_alpha)
        if self.pub_overlay is not None:
            msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
            msg.header.stamp = stamp
            msg.header.frame_id = 'helmet_camera'
            self.pub_overlay.publish(msg)
        return frame

    def shutdown(self):
        if self.camera is not None:
            self.camera.stop()
            self.camera.join(timeout=2.0)


def _run_window(node: HelmetOverlayNode):
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QImage, QPixmap
    from PyQt5.QtWidgets import QApplication, QLabel

    class Window(QLabel):
        def __init__(self):
            super().__init__()
            self.setWindowTitle('Welding Camera Helmet')
            self.setAlignment(Qt.AlignCenter)
            self.setStyleSheet('background-color: black; color: grey;')
            self.setMinimumSize(320, 180)
            self.setText('waiting for video…')
            self._last = None

        def show_frame(self, frame):
            self._last = frame
            self._paint()

        def _paint(self):
            if self._last is None:
                return
            rgb = cv2.cvtColor(self._last, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            self.setPixmap(QPixmap.fromImage(img).scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        def resizeEvent(self, e):
            self._paint()
            super().resizeEvent(e)

        def keyPressEvent(self, e):
            if e.key() in (Qt.Key_F11, Qt.Key_F):
                self.showNormal() if self.isFullScreen() else self.showFullScreen()
            elif e.key() in (Qt.Key_Escape, Qt.Key_Q):
                self.close()

    app = QApplication.instance() or QApplication(sys.argv)
    win = Window()
    win.resize(1280, 720)
    # Put the window on a chosen monitor (e.g. the XREAL glasses, DP-1-1):
    # 'screen' is an X output name or an index into QApplication.screens().
    want = str(node.get_parameter('screen').value).strip()
    if want:
        screens = app.screens()
        scr = next((s for s in screens if s.name() == want), None)
        if scr is None and want.isdigit() and int(want) < len(screens):
            scr = screens[int(want)]
        if scr is None:
            node.get_logger().warn(f"screen '{want}' not found; have "
                                   f"{[s.name() for s in screens]}")
        else:
            win.setGeometry(scr.geometry())
            win.move(scr.geometry().topLeft())
            node.get_logger().info(f'window on screen {scr.name()} '
                                   f'{scr.geometry().width()}x{scr.geometry().height()}')
    if node.get_parameter('fullscreen').value:
        win.showFullScreen()
    else:
        win.show()

    def tick():
        frame = node.render()
        if frame is not None:
            win.show_frame(frame)

    rate = max(1.0, float(node.get_parameter('display_rate_hz').value))
    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(int(1000 / rate))
    # Let Python handle Ctrl-C while Qt's loop runs.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    app.lastWindowClosed.connect(app.quit)
    app.exec_()


def main(args=None):
    rclpy.init(args=args)
    node = HelmetOverlayNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        if node.get_parameter('headless').value:
            rate = max(1.0, float(node.get_parameter('display_rate_hz').value))
            node.create_timer(1.0 / rate, node.render)
            executor.spin()
        else:
            spin = threading.Thread(target=executor.spin, daemon=True)
            spin.start()
            _run_window(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
