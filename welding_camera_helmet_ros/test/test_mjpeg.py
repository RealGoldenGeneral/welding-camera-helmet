import cv2
import numpy as np

from welding_camera_helmet_ros.mjpeg import compose, split_jpegs


def _jpeg(v):
    ok, b = cv2.imencode('.jpg', np.full((8, 8, 3), v, np.uint8))
    assert ok
    return b.tobytes()


def test_split_jpegs_multipart_and_partial():
    a, b = _jpeg(10), _jpeg(200)
    part = lambda j: b'--f\r\nContent-Type: image/jpeg\r\n\r\n' + j + b'\r\n'  # noqa: E731
    stream = part(a) + part(b) + b'--f\r\n\r\n' + b[:20]
    jpegs, rest = split_jpegs(bytearray(stream))
    assert jpegs == [a, b]
    assert bytes(rest) == b[:20]
    jpegs, rest = split_jpegs(rest + b[20:])
    assert jpegs == [b] and rest == bytearray()


def test_split_jpegs_no_soi_drops_garbage():
    jpegs, rest = split_jpegs(bytearray(b'--boundary\r\n'))
    assert jpegs == [] and rest == bytearray()


def test_compose_sizes_and_inset():
    main = np.full((512, 640), 100, np.uint8)          # mono weld camera, 5:4
    inset = np.full((720, 1280, 3), 250, np.uint8)
    out = compose(main, inset, (1280, 720), inset_frac=0.3, corner='tr')
    assert out.shape == (720, 1280, 3)
    iw = int(1280 * 0.3)
    m = int(16 * 720 / 1080)
    assert (out[m + 20, 1280 - m - iw // 2] == 250).all()   # inside the inset
    assert (out[360, 640] == 100).all()                        # main centre
    assert (out[360, 5] == 0).all()                            # letterbox bar


def test_compose_no_signal_and_inset_off():
    out = compose(None, None, (640, 360), inset_on=False)
    assert out.shape == (360, 640, 3) and out.any()           # 'NO SIGNAL' text drawn
