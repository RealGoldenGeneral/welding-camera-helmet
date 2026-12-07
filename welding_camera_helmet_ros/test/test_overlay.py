import numpy as np

from welding_camera_helmet_ros.overlay import (AMBER, GREY, RED, WeldData,
                                               draw_overlay, weld_state)


def _data(now, current=None, connected=True, fault=False, ready=True):
    d = WeldData()
    d.set('connected', connected, now)
    d.set('fault', fault, now)
    d.set('ready', ready, now)
    if current is not None:
        d.set('current', current, now)
        d.set('voltage', 24.5, now)
        d.set('wfs', 300, now)
    return d


def test_states():
    now = 100.0
    assert weld_state(_data(now, 200.0), now, 1.5, 15.0)[0] == 'ARC ON'
    assert weld_state(_data(now, 0.0), now, 1.5, 15.0)[0] == 'READY'
    assert weld_state(_data(now, 200.0, fault=True), now, 1.5, 15.0)[1] == RED
    assert weld_state(_data(now, 200.0, connected=False), now, 1.5, 15.0)[1] == GREY
    # stale feedback is not reported as an arc
    assert weld_state(_data(now, 200.0), now + 5, 1.5, 15.0)[0] == 'NO DATA'
    assert AMBER != GREY


def test_draw_sizes_and_gray():
    now = 10.0
    for shape in [(1080, 1920, 3), (480, 640, 3), (720, 1280)]:
        img = np.full(shape, 255, np.uint8)
        out = draw_overlay(img, _data(now, 180.0), now=now)
        assert out.shape[:2] == shape[:2] and out.ndim == 3
        # bottom bar darkened, top untouched
        assert out[-2, shape[1] // 2].mean() < 200
        assert out[0, 0].mean() == 255


def test_explicit_arc_flag():
    now = 5.0
    d = _data(now, 0.0)
    d.set('arc', True, now)
    assert weld_state(d, now, 1.5, 15.0)[0] == 'ARC ON'
    d.set('arc', False, now)
    assert weld_state(d, now, 1.5, 15.0)[0] == 'READY'
    d.set('arc', None, now)
    assert d.arc is None


def test_width_tile():
    now = 3.0
    d = _data(now, 150.0)
    d.set('target_w', 8.0, now)
    d.set('width', 8.2, now)
    img = np.full((480, 640, 3), 255, np.uint8)
    out = draw_overlay(img, d, now=now)
    assert out.shape == (480, 640, 3)
    d.set('width', 9.5, now)
    draw_overlay(img, d, now=now)
