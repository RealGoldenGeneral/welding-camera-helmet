"""MJPEG-over-HTTP client plus the helmet display's frame composition.

ROS-free so it can be unit-tested.  ``MjpegReader`` keeps only the newest
JPEG (decoding is left to the consumer, so dropped frames cost nothing) and
fails over between a list of URLs, e.g. the Tailscale address of a camera Pi
first and its cell-Ethernet address second.
"""

import threading
import time
import urllib.request
from typing import List, Optional, Tuple

import cv2
import numpy as np

SOI, EOI = b'\xff\xd8', b'\xff\xd9'
MAX_BUF = 8 * 1024 * 1024


def split_jpegs(buf: bytearray) -> Tuple[List[bytes], bytearray]:
    """Pull every complete JPEG (SOI..EOI) out of an MJPEG byte stream.

    Returns (jpegs, remainder); the remainder starts at an unfinished SOI or is
    empty.  Multipart headers between parts are skipped implicitly.
    """
    out = []
    while True:
        s = buf.find(SOI)
        if s < 0:
            return out, bytearray()
        e = buf.find(EOI, s + 2)
        if e < 0:
            return out, buf[s:]
        out.append(bytes(buf[s:e + 2]))
        buf = buf[e + 2:]


class MjpegReader(threading.Thread):
    """Background reader of an MJPEG stream with URL fail-over."""

    def __init__(self, urls: List[str], name: str = 'mjpeg', timeout: float = 3.0,
                 logger=None):
        super().__init__(daemon=True, name=f'mjpeg-{name}')
        self.urls = list(urls)
        self.label = name
        self.timeout = timeout
        self.log = logger
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._stamp = 0.0
        self.url: Optional[str] = None      # URL currently delivering frames
        self._halt = threading.Event()

    # ------------------------------------------------------------ consumer
    def latest(self) -> Tuple[Optional[bytes], int, float]:
        with self._lock:
            return self._jpeg, self._seq, self._stamp

    def age(self) -> float:
        with self._lock:
            return time.monotonic() - self._stamp if self._jpeg else float('inf')

    def stop(self):
        self._halt.set()

    # ------------------------------------------------------------- thread
    def _info(self, msg):
        if self.log:
            self.log.info(f'[{self.label}] {msg}')

    def _read(self, url: str) -> bool:
        """Stream from one URL until it fails; True if any frame arrived."""
        got = False
        req = urllib.request.Request(url, headers={'User-Agent': 'weld-helmet'})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            buf = bytearray()
            while not self._halt.is_set():
                chunk = r.read1(65536) if hasattr(r, 'read1') else r.read(65536)
                if not chunk:
                    break
                buf += chunk
                jpegs, buf = split_jpegs(buf)
                if jpegs:
                    if not got:
                        self.url = url
                        self._info(f'streaming from {url}')
                    got = True
                    with self._lock:
                        self._jpeg = jpegs[-1]
                        self._seq += 1
                        self._stamp = time.monotonic()
                if len(buf) > MAX_BUF:
                    buf = bytearray()
        return got

    def run(self):
        backoff = 0.5
        while not self._halt.is_set():
            for url in self.urls:
                if self._halt.is_set():
                    return
                try:
                    if self._read(url):
                        backoff = 0.5
                except Exception as e:  # noqa: BLE001 - network errors of every kind
                    if self.url == url:
                        self._info(f'lost {url}: {e}')
                    self.url = None
            self._halt.wait(backoff)
            backoff = min(backoff * 2, 5.0)


# ---------------------------------------------------------------- layout
def fit_into(img: np.ndarray, w: int, h: int) -> Tuple[np.ndarray, int, int]:
    """Resize keeping aspect so it fits w x h; returns (img, x_off, y_off)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp), (w - nw) // 2, (h - nh) // 2


def to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def label(img: np.ndarray, text: str, org: Tuple[int, int], scale: float,
          colour=(255, 255, 255)):
    th = max(1, int(round(2 * scale)))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, th, cv2.LINE_AA)


def compose(main: Optional[np.ndarray], inset: Optional[np.ndarray], size: Tuple[int, int], *,
            main_label: str = '', inset_label: str = '', inset_on: bool = True,
            inset_frac: float = 0.3, corner: str = 'tr',
            reserve_bottom: float = 110 / 1080) -> np.ndarray:
    """Main feed letterboxed on a black canvas, inset in a corner above the HUD bar."""
    w, h = size
    canvas = np.zeros((h, w, 3), np.uint8)
    s = h / 1080
    if main is not None:
        img, x, y = fit_into(to_bgr(main), w, h)
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    else:
        label(canvas, 'NO SIGNAL', (int(w * 0.38), h // 2), 2.0 * s, (0, 170, 255))
    if main_label:
        label(canvas, main_label, (int(20 * s), int(44 * s)), 1.0 * s)

    if inset_on:
        iw, ih = int(w * inset_frac), int(w * inset_frac * 9 / 16)
        m = int(16 * s)
        x0 = w - iw - m if 'r' in corner else m
        y0 = m if 't' in corner else h - int(reserve_bottom * h) - ih - m
        box = np.zeros((ih, iw, 3), np.uint8)
        if inset is not None:
            img, x, y = fit_into(to_bgr(inset), iw, ih)
            box[y:y + img.shape[0], x:x + img.shape[1]] = img
        else:
            label(box, 'NO SIGNAL', (int(iw * 0.25), ih // 2), 1.0 * s, (0, 170, 255))
        canvas[y0:y0 + ih, x0:x0 + iw] = box
        cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (200, 200, 200), max(1, int(2 * s)))
        if inset_label:
            label(canvas, inset_label, (x0 + int(10 * s), y0 + ih - int(12 * s)), 0.7 * s)
    return canvas
