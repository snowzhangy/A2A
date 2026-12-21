"""Portable driver lifecycle and live metering. No capture devices or network."""

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from a2a_runtime import driver
from a2a_runtime.core.direction import TranslationLanguage
from a2a_runtime.models.base import AdapterError
from a2a_runtime.workers import lid, separator


@pytest.mark.parametrize("pending", [True, False])
def test_paused_system_mix_cannot_extend_a_timed_session_forever(monkeypatch, pending):
    host = driver.Driver.__new__(driver.Driver)
    host.runtime_failed = False
    host.o = SimpleNamespace(tail_seconds=1)
    host.recognizer = SimpleNamespace(pending=pending, request_finalize=lambda: None)
    elapsed = [0.0]
    monkeypatch.setattr(driver, "time", SimpleNamespace(monotonic=lambda: elapsed[0]))

    def idle(_):
        elapsed[0] += 0.25
        assert elapsed[0] <= 1

    host.idle_step = idle
    source = SimpleNamespace(stop_requested=threading.Event(), failure=None,
                             next_live=lambda until_stop: np.empty(0, np.float32))
    assert host.finish_live(source, driver.CANONICAL) == 0
    assert elapsed[0] == 1 and host.runtime_failed == pending


def test_stop_takes_priority_over_capture_already_buffered():
    source = driver.Source(SimpleNamespace(), live=SimpleNamespace(channels=2, sample_rate=48_000))
    source._pending = np.ones(source.chunk * 2, np.float32)
    source.stop_requested.set()
    assert source.next_live(until_stop=True) is None
    assert source.next_live(until_stop=False) is None


def test_meter_reports_window_peaks_and_resets_on_pause_only_to_live_ui():
    host = driver.Driver.__new__(driver.Driver)
    host.o = SimpleNamespace(events_stdout=False)
    host.live = object()
    host.now = host.next_level_ns = 0
    host.input_peak = 0.0
    reports = []
    host._stdout = lambda line: reports.append(json.loads(line))
    host.publish_input_level(np.ones(10))
    host.o.events_stdout = True
    host.publish_input_level(np.array([-0.5, 0.01]))
    host.now = 100_000_000
    host.publish_input_level(np.ones(10))
    host.now = 250_000_000
    host.publish_input_level(np.zeros(10))
    host.now = 500_000_000
    host.publish_input_level(None)
    host.live = None
    host.now = 750_000_000
    host.publish_input_level(np.ones(10))
    assert reports == [{"ev": "input.level", "peak_dbfs": value} for value in (-6, 0, None)]


@pytest.mark.parametrize("module", [lid, separator])
def test_auxiliary_startup_cancels_and_closes_worker(monkeypatch, module):
    closed = []
    stop = threading.Event()

    def worker(*_):
        stop.set()
        return SimpleNamespace(shutdown=lambda: closed.append(True))

    monkeypatch.setattr(module, "WorkerProcess", worker)
    monkeypatch.setattr(lid, "installed_model", lambda *_: "fake")
    with pytest.raises(AdapterError, match="canceled"):
        if module is lid:
            lid.WhisperLanguageIdentifier(TranslationLanguage.ENGLISH, stop_event=stop)
        else:
            separator.RNNoiseSeparator(["fake"], stop_event=stop)
    assert closed == [True]


def test_separator_handles_early_ready_and_discards_late_replies_after_reset(monkeypatch):
    sent = []

    def worker(argv, on_event, on_exit):
        on_event({"ev": "ready"}, b"")
        return SimpleNamespace(shutdown=lambda: None, send=lambda header, *_: sent.append(header) or True)

    monkeypatch.setattr(separator, "WorkerProcess", worker)
    adapter = separator.RNNoiseSeparator(["fake"])
    assert adapter.failure is None
    adapter.separate(np.zeros(480, np.float32))
    adapter.reset()
    adapter.separate(np.ones(480, np.float32))
    stale = sent[0]["id"]
    current = sent[-1]["id"]
    assert stale != current
    adapter._on_event({"ev": "separated", "id": stale}, np.zeros(960, np.float32).tobytes())
    adapter._on_event({"ev": "separated", "id": current}, np.ones(960, np.float32).tobytes())
    blocks = adapter.drain()
    assert len(blocks) == 1 and np.all(blocks[0][0] == 1)
    adapter.shutdown()
