"""Exercise the actual delayed JPEG path with synthetic capture pixels only."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from a2a_runtime.video.capture import DelayedCapture


def test_delayed_picture_preserves_red_green_and_blue(monkeypatch):
    pytest.importorskip("cv2")
    handlers = {}
    control = SimpleNamespace(stop=lambda: None, wait=lambda: None)

    class Capture:
        def __init__(self, **kwargs):
            pass

        def event(self, callback):
            handlers[callback.__name__] = callback
            return callback

        def start_free_threaded(self):
            return control

    monkeypatch.setitem(sys.modules, "windows_capture", SimpleNamespace(WindowsCapture=Capture))
    now = [1_000_000_000]
    capture = DelayedCapture(hwnd=1, delay_ms=200, clock=lambda: now[0])
    # BGRA, as delivered by Windows Graphics Capture. Wide patches avoid JPEG
    # chroma bleed at edges while testing the encoder, delay queue, and decoder.
    pixels = np.zeros((96, 288, 4), dtype=np.uint8)
    pixels[:, :96] = (0, 0, 255, 255)
    pixels[:, 96:192] = (0, 255, 0, 255)
    pixels[:, 192:] = (255, 0, 0, 255)
    capture.start()
    try:
        handlers["on_frame_arrived"](SimpleNamespace(frame_buffer=pixels), control)
        assert capture.error is None
        assert capture.take_due() is None
        now[0] += 200_000_000
        rgb = capture.take_due()
        assert rgb is not None and rgb.shape == (96, 288, 3)
        expected = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
        for x, color in zip((48, 144, 240), expected):
            assert np.allclose(rgb[48, x], color, atol=5), (rgb[48, x], color)
        assert capture.stats["frames"] == 0
    finally:
        capture.stop()
