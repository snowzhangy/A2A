"""Host adapter for the isolated RNNoise separator worker."""

from __future__ import annotations

import queue
import threading

import numpy as np

from ..models.base import AdapterError
from .protocol import WorkerProcess, wait_for_ready


class RNNoiseSeparator:
    name = "rnnoise"
    latency_seconds = 0.02  # replaced by what the worker reports

    def __init__(self, argv: list[str], stop_event=None) -> None:
        self._failure = None
        self._events: queue.Queue = queue.Queue(maxsize=256)
        self._generation = 0
        self._ready = threading.Event()
        self._worker = WorkerProcess(argv, self._on_event, self._on_exit)
        try:
            wait_for_ready(self._ready, stop_event, 30, "separator worker")
            if self._failure:
                raise AdapterError(self._failure)
        except AdapterError:
            self.shutdown()
            raise

    @property
    def failure(self):
        return self._failure

    def describe(self):
        return "rnnoise (experimental voice enhancement; bed quality unqualified)"

    def separate(self, samples) -> None:
        pcm = np.asarray(samples, dtype="<f4")
        if len(pcm) % 480:
            raise AdapterError("separator needs whole 10 ms frames")
        if not self._worker.send({"op": "separate", "id": self._generation}, pcm.tobytes()):
            raise AdapterError(self._failure or "separator input closed")

    def drain(self) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        while True:
            try:
                generation, voice, bed = self._events.get_nowait()
            except queue.Empty:
                return out
            if generation == self._generation:
                out.append((voice, bed))

    def reset(self) -> None:
        # Replies to the old device may still be in the pipe after this call.
        self._generation += 1
        if not self._worker.send({"op": "reset"}):
            raise AdapterError(self._failure or "separator input closed")
        self.drain()

    def _on_event(self, event, payload):
        kind = event.get("ev")
        if kind == "ready":
            self.latency_seconds = event.get("latency_samples", 960) / 48_000
            self._ready.set()
        elif kind == "separated":
            pcm = np.frombuffer(payload, dtype="<f4")
            try:
                self._events.put_nowait((event["id"], pcm[0::2].copy(), pcm[1::2].copy()))
            except queue.Full:
                self._fail("separator output queue full")
        elif kind == "error":
            self._fail(str(event.get("message", "separator failed")))

    def _on_exit(self, message):
        self._fail(message)

    def _fail(self, message):
        self._failure = message
        self._ready.set()

    def shutdown(self):
        self._worker.shutdown()
