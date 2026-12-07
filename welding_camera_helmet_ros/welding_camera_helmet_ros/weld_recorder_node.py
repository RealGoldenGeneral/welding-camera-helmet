#!/usr/bin/env python3
"""Record the helmet view during every PC-cell weld and add it to the weld DB.

Watches /pc_weld/status. While the cell is in state 'weld' (plus ``pre_s`` of
buffered frames before and ``post_s`` after) it writes ``image_topic``
(default /helmet/image_overlay: the video the helmet shows, with the weld
data bar) to an mp4.  After the weld, it waits for pc_weld to finish its own
upload (``<weld folder>/db.json`` with the experiment reference), copies the
video into the weld folder as ``helmet_view.mp4`` and attaches it to that
experiment through ``POST /api/v1/weld_experiments/<ref>/photos`` (the
experiment's attachments; the pass's single video slot keeps the torch-cam
video).  The result is written to ``<weld folder>/helmet_upload.json``.

Nothing here commands the cell: it only reads topics and files.
"""

import collections
import json
import os
import shutil
import threading
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String


def _to_h264(src, dst, fps):
    cap = cv2.VideoCapture(src)
    vw = None
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if vw is None:
            h, w = img.shape[:2]
            vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*'avc1'), float(fps), (w, h))
            if not vw.isOpened():
                raise RuntimeError('no H.264 (avc1) encoder in this OpenCV')
        vw.write(img)
        n += 1
    cap.release()
    if vw is None or n == 0:
        raise RuntimeError(f'no frames in {src}')
    vw.release()


class WeldRecorder(Node):

    def __init__(self):
        super().__init__('helmet_weld_recorder')
        p = self.declare_parameter
        p('image_topic', '/helmet/image_overlay')
        p('status_topic', '/pc_weld/status')
        p('weld_root', os.path.expanduser('~/weld_experiments/pc_weld'))
        p('tmp_dir', os.path.expanduser('~/weld_experiments/helmet_video'))
        p('pre_s', 3.0)
        p('post_s', 3.0)
        p('upload', True)
        p('api_url', os.environ.get('WELD_API_URL', 'https://weld-lab.fly.dev'))
        p('token_file', os.path.expanduser('~/weld_experiments/.weld_api_token'))
        p('db_wait_s', 900.0)
        p('out_name', 'helmet_view')               # <weld folder>/<out_name>.mp4, <out_name>_upload.json
        p('caption', 'Helmet view during the weld: torch camera with live PowerWave voltage / current / WFS overlay')
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.pre_s, self.post_s = float(g('pre_s')), float(g('post_s'))
        self.weld_root, self.tmp_dir = str(g('weld_root')), str(g('tmp_dir'))
        os.makedirs(self.tmp_dir, exist_ok=True)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.ring = collections.deque()          # (t, frame) pre-roll
        self.rec = None                          # dict while recording
        self.welding = False
        self.weld_off_t = None

        # Reliable: ~1 MB frames are often lost whole over best-effort UDP.
        self.create_subscription(Image, g('image_topic'), self.on_image, 5)
        self.create_subscription(
            String, g('status_topic'), self.on_status,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(0.2, self.tick)
        self.get_logger().info(f'recording {g("image_topic")} during welds '
                               f'(pre {self.pre_s:.0f} s, post {self.post_s:.0f} s)')

    # ------------------------------------------------------------------
    def on_status(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        welding = st.get('state') == 'weld'
        with self.lock:
            if welding and not self.welding:
                self._start()
            if not welding and self.welding:
                self.weld_off_t = time.monotonic()
            if welding:
                self.weld_off_t = None
            self.welding = welding

    def on_image(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        now = time.monotonic()
        with self.lock:
            if self.rec is not None:
                self._write(frame, now)
            else:
                self.ring.append((now, frame))
                while self.ring and now - self.ring[0][0] > self.pre_s:
                    self.ring.popleft()

    def tick(self):
        with self.lock:
            if (self.rec is not None and not self.welding and self.weld_off_t
                    and time.monotonic() - self.weld_off_t >= self.post_s):
                rec, self.rec = self.rec, None
            else:
                return
        threading.Thread(target=self._finish, args=(rec,), daemon=True).start()

    # ------------------------------------------------------------------
    def _start(self):
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.rec = {'stamp': stamp, 'unix': time.time(), 'writer': None,
                    'path': os.path.join(self.tmp_dir, f'{self.get_parameter("out_name").value}_{stamp}_raw.avi'),
                    'frames': [], 'n': 0, 't0': None, 't1': None}
        for t, f in self.ring:
            self._write(f, t)
        self.ring.clear()
        self.get_logger().info(f'weld started: recording helmet view ({stamp})')

    def _write(self, frame, t):
        r = self.rec
        if r['writer'] is None:
            h, w = frame.shape[:2]
            # MJPG in AVI while recording (robust to a crash); fps is fixed up
            # from the real timestamps when the mp4 is made.
            r['writer'] = cv2.VideoWriter(r['path'], cv2.VideoWriter_fourcc(*'MJPG'),
                                          30.0, (w, h))
            r['size'] = (w, h)
            r['t0'] = t
        if (frame.shape[1], frame.shape[0]) != r['size']:
            frame = cv2.resize(frame, r['size'])
        r['writer'].write(frame)
        r['n'] += 1
        r['t1'] = t

    def _finish(self, r):
        log = self.get_logger()
        if r['writer'] is None or r['n'] < 2:
            log.warn('weld ended but no helmet frames were recorded')
            return
        r['writer'].release()
        dur = max(1e-3, r['t1'] - r['t0'])
        fps = (r['n'] - 1) / dur
        mp4 = os.path.join(self.tmp_dir, f'{self.get_parameter("out_name").value}_{r["stamp"]}.mp4')
        try:      # H.264 at the measured frame rate so browsers can play it
            _to_h264(r['path'], mp4, fps)       # same route as torch_record.make_mp4
            os.remove(r['path'])
        except Exception as e:
            log.error(f'mp4 conversion failed ({e}); keeping {r["path"]}')
            mp4 = r['path']
        info = {'file': os.path.basename(mp4), 'frames': r['n'],
                'seconds': round(dur, 2), 'fps': round(fps, 2),
                'size': list(r['size']), 'started': r['stamp'],
                'source': self.get_parameter('image_topic').value}
        log.info(f'helmet video {mp4}: {r["n"]} frames, {dur:.1f} s, {fps:.1f} fps')

        folder = self._weld_folder(r['unix'])
        if folder is None:
            log.warn('no pc_weld folder found for this weld; video stays in '
                     f'{self.tmp_dir}')
            return
        name = str(self.get_parameter('out_name').value)
        dst = os.path.join(folder, f'{name}.mp4' if mp4.endswith('.mp4') else f'{name}.avi')
        shutil.copy2(mp4, dst)
        info['file'] = os.path.basename(dst)
        out = {'video': info}
        if self.get_parameter('upload').value:
            out.update(self._upload(folder, dst, info))
        json.dump(out, open(os.path.join(folder, f'{name}_upload.json'), 'w'), indent=1)
        log.info(f'helmet video saved to {dst}: {out.get("upload", "not uploaded")}')

    def _weld_folder(self, t_start, wait_s=120.0):
        """pc_weld names each weld folder YYYYmmdd_HHMMSS when it saves it (after the arc)."""
        t_end = time.time() + wait_s
        while time.time() < t_end:
            try:
                names = sorted(n for n in os.listdir(self.weld_root)
                               if os.path.isfile(os.path.join(self.weld_root, n, 'weld.json')))
            except FileNotFoundError:
                names = []
            for n in reversed(names):
                try:
                    t = time.mktime(time.strptime(n, '%Y%m%d_%H%M%S'))
                except ValueError:
                    continue
                if t >= t_start - 30:
                    return os.path.join(self.weld_root, n)
                break
            time.sleep(2.0)
        return None

    def _upload(self, folder, path, info):
        import requests
        dbj = os.path.join(folder, 'db.json')
        t_end = time.time() + float(self.get_parameter('db_wait_s').value)
        while not os.path.isfile(dbj) and time.time() < t_end:
            time.sleep(3.0)
        try:
            ref = json.load(open(dbj)).get('reference')
        except Exception:
            ref = None
        if not ref:
            return {'upload': 'skipped: pc_weld wrote no DB reference (db.json)'}
        try:
            tok = open(self.get_parameter('token_file').value).read().strip()
            url = f'{self.get_parameter("api_url").value}/api/v1/weld_experiments/{ref}/photos'
            name = f'{os.path.basename(os.path.normpath(folder))}_{self.get_parameter("out_name").value}.mp4'
            cap = f'{self.get_parameter("caption").value} ({info["seconds"]} s, {info["fps"]} fps)'
            with open(path, 'rb') as fh:
                r = requests.post(url, timeout=600,
                                  headers={'Authorization': f'Bearer {tok}',
                                           'Accept': 'application/json'},
                                  files=[('photos[]', (name, fh, 'video/mp4'))],
                                  data=[('captions[]', cap)])
            ok = r.ok
            return {'reference': ref, 'upload': 'ok' if ok else f'{r.status_code} {r.text[:200]}',
                    'response': r.json() if ok else None,
                    'uploaded': time.strftime('%Y-%m-%d %H:%M:%S')}
        except Exception as e:
            return {'reference': ref, 'upload': f'error: {e}'[:300]}


def main(args=None):
    rclpy.init(args=args)
    node = WeldRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
