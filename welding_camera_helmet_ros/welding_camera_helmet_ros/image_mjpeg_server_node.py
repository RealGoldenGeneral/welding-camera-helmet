"""Serve ROS image topics as MJPEG over HTTP (runs on the lab PC).

The weld-helmet Pi's fallback path for the weld camera when DDS over the cell
Ethernet is not available (e.g. the Pi is only on Tailscale):

    GET /stream.mjpg?topic=/weld/image_raw   multipart MJPEG
    GET /snapshot.jpg?topic=...              one JPEG
    GET /status                              JSON: topics, rates, clients

It binds only to the addresses in ``bind`` (default: this PC's Tailscale
address and the cell Ethernet address), never to all interfaces, so the
stream is not offered on BCIT Wi-Fi.  Frames are JPEG-encoded only while a
client is connected, once per frame however many clients there are.
"""

import json
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

BOUNDARY = 'weldframe'


class TopicFeed:
    def __init__(self):
        self.cond = threading.Condition()
        self.msg = None
        self.seq = 0
        self.jpeg = None
        self.jpeg_seq = -1
        self.t = 0.0
        self.clients = 0


class ImageMjpegServer(Node):

    def __init__(self):
        super().__init__('image_mjpeg_server')
        self.declare_parameter('topics', ['/weld/image_raw', '/weld/image_processed'])
        self.declare_parameter('bind', ['tailscale', '192.168.2.150'])
        self.declare_parameter('port', 8089)
        self.declare_parameter('quality', 80)
        self.declare_parameter('max_fps', 30.0)
        self.declare_parameter('max_width', 1280)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.quality = int(g('quality'))
        self.min_period = 1.0 / max(1.0, float(g('max_fps')))
        self.max_width = int(g('max_width'))
        self.bridge = CvBridge()
        self.feeds = {}
        for t in g('topics'):
            self.feeds[t] = TopicFeed()
            self.create_subscription(Image, t, lambda m, t=t: self._on_image(t, m),
                                     qos_profile_sensor_data)
        self.servers = []
        for addr in self._addresses(g('bind')):
            try:
                srv = ThreadingHTTPServer((addr, int(g('port'))), self._handler())
            except OSError as e:
                self.get_logger().warn(f'cannot bind {addr}:{g("port")}: {e}')
                continue
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.servers.append(srv)
            self.get_logger().info(f'serving {list(self.feeds)} on http://{addr}:{g("port")}/stream.mjpg?topic=')
        if not self.servers:
            self.get_logger().error('no address to serve on')

    def _addresses(self, names):
        out = []
        for n in names:
            if n == 'tailscale':
                try:
                    ip = subprocess.run(['tailscale', 'ip', '-4'], capture_output=True,
                                        text=True, timeout=3).stdout.split()
                    out += ip[:1]
                except (OSError, subprocess.SubprocessError):
                    self.get_logger().warn('tailscale ip -4 failed; not serving on Tailscale')
            else:
                out.append(n)
        return out

    def _on_image(self, topic, msg):
        f = self.feeds[topic]
        with f.cond:
            f.msg, f.t = msg, time.monotonic()
            f.seq += 1
            f.cond.notify_all()

    def jpeg(self, f: TopicFeed):
        """Encoded newest frame (cached per frame); call with f.cond held."""
        if f.jpeg_seq != f.seq and f.msg is not None:
            img = self.bridge.imgmsg_to_cv2(f.msg, 'passthrough')
            if img.dtype != np.uint8:
                img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            if img.ndim == 3 and f.msg.encoding.lower().startswith('rgb'):
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            if self.max_width and img.shape[1] > self.max_width:
                s = self.max_width / img.shape[1]
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                f.jpeg, f.jpeg_seq = buf.tobytes(), f.seq
        return f.jpeg

    def _handler(self):
        node = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _feed(self):
                q = parse_qs(urlparse(self.path).query)
                topic = q.get('topic', [next(iter(node.feeds))])[0]
                return node.feeds.get(topic)

            def do_GET(self):
                path = urlparse(self.path).path
                if path == '/status':
                    now = time.monotonic()
                    st = {t: {'age_s': round(now - f.t, 2) if f.msg else None,
                              'clients': f.clients} for t, f in node.feeds.items()}
                    body = json.dumps(st).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                f = self._feed()
                if f is None or path not in ('/stream.mjpg', '/snapshot.jpg'):
                    self.send_error(404, 'unknown path or topic')
                    return
                if path == '/snapshot.jpg':
                    with f.cond:
                        jpg = node.jpeg(f)
                    if jpg is None:
                        self.send_error(503, 'no frame yet')
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return
                self.send_response(200)
                self.send_header('Content-Type', f'multipart/x-mixed-replace; boundary={BOUNDARY}')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                with f.cond:
                    f.clients += 1
                last, sent_t = -1, 0.0
                try:
                    while True:
                        with f.cond:
                            f.cond.wait_for(lambda: f.seq != last, timeout=5.0)
                            if f.seq == last:
                                continue
                            last = f.seq
                            if time.monotonic() - f.t > 2.0:    # don't serve a frozen frame as live
                                continue
                            jpg = node.jpeg(f)
                        if jpg is None:
                            continue
                        wait = node.min_period - (time.monotonic() - sent_t)
                        if wait > 0:
                            time.sleep(wait)
                        sent_t = time.monotonic()
                        self.wfile.write(
                            f'--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n'
                            f'Content-Length: {len(jpg)}\r\n\r\n'.encode() + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError, socket.timeout):
                    pass
                finally:
                    with f.cond:
                        f.clients -= 1

        return H

    def shutdown(self):
        for s in self.servers:
            s.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = ImageMjpegServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
