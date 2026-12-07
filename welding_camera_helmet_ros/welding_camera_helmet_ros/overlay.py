"""Weld-data HUD drawn onto camera frames with OpenCV.

Kept free of ROS and Qt so it can be unit-tested and reused.  Layout is
defined against a 1920x1080 reference frame (the original helmet script's
resolution) and scaled to whatever the camera actually delivers.
"""

from dataclasses import dataclass, field
import threading
import time
from typing import Optional

import cv2
import numpy as np

REF_W, REF_H = 1920, 1080
BAR_H = 110                    # bottom bar height at reference resolution
FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREY = (140, 140, 140)
GREEN = (0, 200, 0)
AMBER = (0, 170, 255)
RED = (0, 0, 230)
BLUE = (230, 140, 0)


@dataclass
class Reading:
    value: Optional[float] = None
    stamp: float = 0.0          # time.monotonic() of last update

    def fresh(self, now: float, timeout: float) -> bool:
        return self.value is not None and (now - self.stamp) <= timeout


@dataclass
class WeldData:
    """Thread-safe latest-value store for PowerWave feedback."""

    current: Reading = field(default_factory=Reading)
    voltage: Reading = field(default_factory=Reading)
    wfs: Reading = field(default_factory=Reading)
    connected: Optional[bool] = None
    ready: Optional[bool] = None
    fault: Optional[bool] = None
    arc: Optional[bool] = None          # explicit arc flag (pc_weld); None = infer from current
    width: Reading = field(default_factory=Reading)   # bead width from waam_width_control [mm]
    target_w: Optional[float] = None    # its target [mm] while the controller is armed
    width_tol: float = 0.05             # relative tolerance for the colour
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set(self, name: str, value, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        with self._lock:
            attr = getattr(self, name)
            if value is None:
                if not isinstance(attr, Reading):
                    setattr(self, name, None)
            elif isinstance(attr, Reading):
                attr.value = float(value)
                attr.stamp = now
            elif name in ('target_w', 'width_tol'):
                setattr(self, name, float(value))
            else:
                setattr(self, name, bool(value))

    def snapshot(self) -> 'WeldData':
        with self._lock:
            return WeldData(
                current=Reading(self.current.value, self.current.stamp),
                voltage=Reading(self.voltage.value, self.voltage.stamp),
                wfs=Reading(self.wfs.value, self.wfs.stamp),
                connected=self.connected, ready=self.ready, fault=self.fault,
                arc=self.arc, width=Reading(self.width.value, self.width.stamp),
                target_w=self.target_w, width_tol=self.width_tol)


def weld_state(d: WeldData, now: float, timeout: float,
               arc_threshold_a: float):
    """Return (label, colour) for the status tile."""
    if d.connected is False:
        return 'OFFLINE', GREY
    if d.fault:
        return 'FAULT', RED
    if d.arc is not None:
        if d.arc:
            return 'ARC ON', AMBER
        return ('READY', GREEN) if d.ready else ('IDLE', BLUE)
    if d.current.fresh(now, timeout) and d.current.value >= arc_threshold_a:
        return 'ARC ON', AMBER
    if not d.current.fresh(now, timeout):
        return 'NO DATA', GREY
    if d.ready:
        return 'READY', GREEN
    return 'IDLE', BLUE


def _fmt(r: Reading, now: float, timeout: float, fmt: str) -> str:
    return fmt.format(r.value) if r.fresh(now, timeout) else '--'


def draw_overlay(frame: np.ndarray, d: WeldData, *, now: Optional[float] = None,
                 timeout: float = 1.5, arc_threshold_a: float = 15.0,
                 wfs_units: str = 'ipm', bar_alpha: float = 0.65) -> np.ndarray:
    """Draw the HUD in place on a BGR (or grayscale) frame and return it."""
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    now = time.monotonic() if now is None else now
    h, w = frame.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    s = min(sx, sy)

    bar_h = max(1, int(BAR_H * sy))
    y0 = h - bar_h

    # Translucent black bar so the weld pool behind it stays visible.
    roi = frame[y0:h, :]
    roi[:] = cv2.addWeighted(roi, 1.0 - bar_alpha,
                             np.zeros_like(roi), bar_alpha, 0)

    wfs_fmt = '{:.0f}' if wfs_units == 'ipm' else '{:.1f}'
    tiles = [
        ('VOLTAGE', _fmt(d.voltage, now, timeout, '{:.1f}'), 'V', BLUE),
        ('CURRENT', _fmt(d.current, now, timeout, '{:.0f}'), 'A', RED),
        ('WFS', _fmt(d.wfs, now, timeout, wfs_fmt), wfs_units, GREEN),
    ]
    if d.target_w is not None or d.width.value is not None:   # bead width from the width controller
        fresh = d.width.fresh(now, timeout)
        col = GREY
        if fresh and d.target_w:
            col = GREEN if abs(d.width.value - d.target_w) <= d.width_tol * d.target_w else AMBER
        unit = 'mm' + (f' /{d.target_w:.1f}' if d.target_w else '')
        tiles.append(('WIDTH', f'{d.width.value:.2f}' if fresh else '--', unit, col))

    margin = int(20 * sx)
    tile_w = int((430 if len(tiles) <= 3 else 365) * sx)
    pad_y = int(14 * sy)
    label_scale = 0.8 * s
    value_scale = 2.0 * s
    unit_scale = 1.0 * s
    thick_v = max(1, int(round(4 * s)))
    thick_l = max(1, int(round(2 * s)))

    x = margin
    for label, value, unit, colour in tiles:
        # Coloured accent strip on the left of each tile (as in the original).
        cv2.rectangle(frame, (x, y0 + pad_y), (x + max(2, int(10 * sx)), h - pad_y),
                      colour, -1)
        tx = x + int(26 * sx)
        cv2.putText(frame, label, (tx, y0 + pad_y + int(26 * sy)), FONT,
                    label_scale, GREY, thick_l, cv2.LINE_AA)
        val_org = (tx, h - pad_y - int(6 * sy))
        cv2.putText(frame, value, val_org, FONT, value_scale, WHITE, thick_v,
                    cv2.LINE_AA)
        (vw, _), _ = cv2.getTextSize(value, FONT, value_scale, thick_v)
        cv2.putText(frame, unit, (tx + vw + int(12 * sx), val_org[1]), FONT,
                    unit_scale, WHITE, thick_l, cv2.LINE_AA)
        x += tile_w

    # Status tile on the right.
    state, colour = weld_state(d, now, timeout, arc_threshold_a)
    st_w = int(330 * sx)
    sx0 = w - margin - st_w
    cv2.rectangle(frame, (sx0, y0 + pad_y), (w - margin, h - pad_y), colour, -1)
    st_scale = 1.4 * s
    (tw, th), _ = cv2.getTextSize(state, FONT, st_scale, thick_v)
    cv2.putText(frame, state,
                (sx0 + (st_w - tw) // 2, y0 + (bar_h + th) // 2),
                FONT, st_scale, BLACK if colour in (AMBER, GREEN) else WHITE,
                thick_v, cv2.LINE_AA)
    return frame
