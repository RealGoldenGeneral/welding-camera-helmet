"""Weld-helmet display (runs on the weld-helmet Pi, XREAL glasses on HDMI).

Main view: the weld camera (CXZK-G6, weld_vision on the PC) with the weld-data
bar.  It comes from the ROS topic over the cell Ethernet when that is live and
falls back to the PC's MJPEG server (image_mjpeg_server_node) over Tailscale.
Inset: the weld-cam Pi's RealSense (top / side) over HTTP, Tailscale first.

Keys: s = swap main/inset, i = inset on/off, c = inset camera top/side,
f = fullscreen, q / Esc = quit.  The same commands come on
/helmet/display/cmd (std_msgs/String): swap | inset on | inset off |
inset top | inset side.
"""

import json
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String

from .mjpeg import MjpegReader, compose
from .overlay import WeldData, draw_overlay

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class HelmetDisplayNode(Node):

    def __init__(self):
        super().__init__('helmet_display')
        p = self.declare_parameter
        p('main_topic', '/weld/image_raw')
        p('main_topic_timeout_s', 1.0)          # older than this -> use HTTP
        p('pc_hosts', ['100.69.211.105', '192.168.2.150'])   # Tailscale, cell
        p('pc_port', 8089)
        p('weldcam_hosts', ['100.122.244.127', '192.168.2.162'])  # Tailscale, cell
        p('weldcam_port', 8088)
        p('inset_cam', 'top')                   # top | side
        p('inset_on', True)
        p('inset_frac', 0.3)
        p('inset_corner', 'tr')
        p('swap', False)
        p('width', 1280)
        p('height', 720)
        p('display_rate_hz', 30.0)
        p('fullscreen', True)
        p('headless', False)
        p('publish_topic', '/helmet/display_image')   # '' = don't publish
        p('publish_rate_hz', 2.0)
        p('flip', '')                           # weld camera only: '', h, v, hv
        p('pc_weld_status_topic', '/pc_weld/status')
        p('powerwave_ns', '')                   # e.g. /powerwave; '' = pc_weld only
        p('stale_timeout_s', 1.5)
        p('arc_threshold_a', 15.0)
        p('wfs_units', 'ipm')
        p('bar_alpha', 0.65)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.size = (int(g('width')), int(g('height')))
        self.topic_timeout = float(g('main_topic_timeout_s'))
        self.inset_on = bool(g('inset_on'))
        self.inset_frac = float(g('inset_frac'))
        self.corner = str(g('inset_corner'))
        self.swap = bool(g('swap'))
        self.flip = {'h': 1, 'v': 0, 'hv': -1, 'vh': -1}.get(str(g('flip')).lower())
        self.hud = dict(timeout=float(g('stale_timeout_s')),
                        arc_threshold_a=float(g('arc_threshold_a')),
                        wfs_units=str(g('wfs_units')), bar_alpha=float(g('bar_alpha')))

        self.bridge = CvBridge()
        self.weld = WeldData()
        self._lock = threading.Lock()
        self._ros_msg, self._ros_t = None, 0.0

        # weld camera: ROS topic + HTTP fallback (the HTTP reader always runs,
        # so the switch-over is instant when the DDS path drops)
        self.create_subscription(Image, g('main_topic'), self._on_image,
                                 qos_profile_sensor_data)
        topic = str(g('main_topic'))
        self.weld_http = MjpegReader(
            [f'http://{h}:{g("pc_port")}/stream.mjpg?topic={topic}' for h in g('pc_hosts')],
            'weld-http', logger=self.get_logger())
        self.weld_http.start()

        self.weldcam_hosts = list(g('weldcam_hosts'))
        self.weldcam_port = int(g('weldcam_port'))
        self.inset_cam = str(g('inset_cam'))
        self.cam_reader = None
        self._start_cam(self.inset_cam)

        self._decoded = {}     # key -> (seq, image)

        # weld data (same sources as helmet_overlay_node)
        pc_topic = str(g('pc_weld_status_topic'))
        if pc_topic:
            self.create_subscription(String, pc_topic, self._on_pc_weld, LATCHED)
        ns = str(g('powerwave_ns')).rstrip('/')
        if ns:
            for n in ('current', 'voltage', 'wfs'):
                self.create_subscription(Float32, f'{ns}/feedback/{n}',
                                         lambda m, n=n: self.weld.set(n, m.data), 10)
            for n in ('ready', 'fault'):
                self.create_subscription(Bool, f'{ns}/feedback/{n}',
                                         lambda m, n=n: self.weld.set(n, m.data), 10)
            self.create_subscription(Bool, f'{ns}/connected',
                                     lambda m: self.weld.set('connected', m.data), LATCHED)

        self.create_subscription(String, '/helmet/display/cmd',
                                 lambda m: self.command(m.data), 10)
        self.pub = None
        if str(g('publish_topic')):
            self.pub = self.create_publisher(Image, g('publish_topic'), 1)
            self._pub_period = 1.0 / max(0.1, float(g('publish_rate_hz')))
            self._pub_t = 0.0
        self.get_logger().info(
            f'main: {topic} (HTTP fallback {self.weld_http.urls}); '
            f'inset: weld-cam {self.inset_cam} {self.cam_reader.urls}')

    # ------------------------------------------------------------- sources
    def _start_cam(self, cam: str):
        if self.cam_reader is not None:
            self.cam_reader.stop()
        self.inset_cam = cam
        self.cam_reader = MjpegReader(
            [f'http://{h}:{self.weldcam_port}/stream.mjpg?cam={cam}' for h in self.weldcam_hosts],
            f'weld-cam {cam}', logger=self.get_logger())
        self.cam_reader.start()

    def _on_image(self, msg: Image):
        with self._lock:
            self._ros_msg, self._ros_t = msg, time.monotonic()

    def _on_pc_weld(self, msg: String):
        """/pc_weld/status JSON, as in helmet_overlay_node._on_pc_weld."""
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        state, w = st.get('state'), self.weld
        w.set('connected', st.get('mapped'))
        w.set('fault', state == 'fault')
        w.set('ready', state == 'idle' and bool(st.get('mapped')))
        arc = st.get('arc')
        w.set('arc', None if arc is None else arc == 3)
        if state == 'weld':
            m = st.get('meters_raw') or {}
            if m.get('current') is not None:
                w.set('current', m['current'] / 10.0)
            if m.get('voltage') is not None:
                w.set('voltage', m['voltage'] / 10.0)
            if m.get('wfs') is not None:
                w.set('wfs', m['wfs'])

    def command(self, cmd: str):
        cmd = cmd.strip().lower()
        if cmd == 'swap':
            self.swap = not self.swap
        elif cmd in ('inset on', 'inset off'):
            self.inset_on = cmd.endswith('on')
        elif cmd in ('inset top', 'inset side') and cmd.split()[1] != self.inset_cam:
            self._start_cam(cmd.split()[1])
        elif cmd == 'inset toggle':
            self.inset_on = not self.inset_on
        elif cmd == 'inset cycle':
            self._start_cam('side' if self.inset_cam == 'top' else 'top')
        else:
            return
        self.get_logger().info(f'display: {cmd}')

    def _decode(self, key, jpeg, seq, reduce=False):
        cached = self._decoded.get(key)
        if cached and cached[0] == seq:
            return cached[1]
        flag = cv2.IMREAD_REDUCED_COLOR_2 if reduce else cv2.IMREAD_UNCHANGED
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), flag)
        self._decoded[key] = (seq, img)
        return img

    def weld_frame(self):
        """(image, source label) for the weld camera; ROS first, HTTP second."""
        with self._lock:
            msg, t = self._ros_msg, self._ros_t
        if msg is not None and time.monotonic() - t <= self.topic_timeout:
            key = ('ros', msg.header.stamp.sec, msg.header.stamp.nanosec)
            cached = self._decoded.get('ros')
            if cached and cached[0] == key:
                img = cached[1]
            else:
                try:
                    img = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
                    if img.dtype != np.uint8:
                        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    if img.ndim == 3 and msg.encoding.lower().startswith('rgb'):
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f'bad image: {e}', throttle_duration_sec=5.0)
                    img = None
                self._decoded['ros'] = (key, img)
            src = 'ROS'
        else:
            jpeg, seq, _ = self.weld_http.latest()
            if jpeg is None or self.weld_http.age() > 2.0:
                return None, 'no signal'
            img, src = self._decode('weld', jpeg, seq), 'HTTP'
        if img is not None and self.flip is not None:
            img = cv2.flip(img, self.flip)
        return img, src

    def cam_frame(self):
        jpeg, seq, _ = self.cam_reader.latest()
        if jpeg is None or self.cam_reader.age() > 2.0:
            return None, 'no signal'
        url = self.cam_reader.url or ''
        via = 'tailscale' if '//100.' in url else 'cell'
        return self._decode(('cam', self.inset_cam), jpeg, seq, reduce=not self.swap), via

    # -------------------------------------------------------------- output
    def render(self):
        weld, wsrc = self.weld_frame()
        cam, csrc = self.cam_frame()
        wlab = f'WELD CAM  {wsrc}'
        clab = f'{self.inset_cam.upper()}  {csrc}'
        main, inset, ml, il = (cam, weld, clab, wlab) if self.swap else (weld, cam, wlab, clab)
        frame = compose(main, inset, self.size, main_label=ml, inset_label=il,
                        inset_on=self.inset_on, inset_frac=self.inset_frac, corner=self.corner)
        frame = draw_overlay(frame, self.weld.snapshot(), **self.hud)
        if self.pub is not None and time.monotonic() - self._pub_t >= self._pub_period:
            self._pub_t = time.monotonic()
            m = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = 'helmet_display'
            self.pub.publish(m)
        return frame

    def shutdown(self):
        self.weld_http.stop()
        self.cam_reader.stop()


KEYS = {ord('s'): 'swap', ord('i'): 'inset toggle', ord('c'): 'inset cycle'}


def main(args=None):
    rclpy.init(args=args)
    node = HelmetDisplayNode()
    def _spin():
        try:
            rclpy.spin(node)
        except (ExternalShutdownException, KeyboardInterrupt):
            pass

    spin = threading.Thread(target=_spin, daemon=True)
    spin.start()
    headless = bool(node.get_parameter('headless').value)
    period = 1.0 / max(1.0, float(node.get_parameter('display_rate_hz').value))
    win = 'weld helmet'
    full = bool(node.get_parameter('fullscreen').value)
    try:
        if not headless:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            if full:
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        while rclpy.ok():
            t0 = time.monotonic()
            frame = node.render()
            if headless:
                time.sleep(max(0.0, period - (time.monotonic() - t0)))
                continue
            cv2.imshow(win, frame)
            k = cv2.waitKey(max(1, int(1000 * (period - (time.monotonic() - t0))))) & 0xFF
            if k in (27, ord('q')):
                break
            if k == ord('f'):
                full = not full
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            elif k in KEYS:
                node.command(KEYS[k])
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
