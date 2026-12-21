"""Recent mono PCM for translation and speaker references on the driver thread."""

import numpy as np

from ..core.types import CANONICAL_SAMPLE_RATE, SourceSpan


class SampleHistory:
    """Retain the last 30 s when crossing 40 s, just like the original linear buffer.

    Writes copy only the new samples. Reads own their memory because a worker or
    reference collector may still hold a returned slice when the ring wraps.
    """

    def __init__(self, capacity: int = 40 * CANONICAL_SAMPLE_RATE, keep: int = 30 * CANONICAL_SAMPLE_RATE):
        if not 0 < keep <= capacity:
            raise ValueError("history requires 0 < keep <= capacity")
        self.capacity = capacity
        self.keep = keep
        self.reset(0)

    def __len__(self) -> int:
        return self.end - self.start

    def reset(self, start: int) -> None:
        self.start = self.end = start
        self._pcm = None

    def append(self, samples: np.ndarray) -> None:
        if not len(samples):
            return
        if self._pcm is None:
            self._pcm = np.empty(self.capacity, np.float32)
        end = self.end + len(samples)
        if end - self.start > self.capacity:
            self.start = end - self.keep
            samples = samples[-self.keep:]
        pos = (end - len(samples)) % self.capacity
        first = min(len(samples), self.capacity - pos)
        self._pcm[pos:pos + first] = samples[:first]
        if first < len(samples):
            self._pcm[:len(samples) - first] = samples[first:]
        self.end = end

    def read(self, span: SourceSpan, *, complete: bool = False) -> np.ndarray | None:
        if span.start < self.start or (complete and span.end > self.end):
            return None
        count = min(span.end, self.end) - span.start
        if count <= 0:
            return None
        pos = span.start % self.capacity
        first = min(count, self.capacity - pos)
        if first == count:
            return self._pcm[pos:pos + count].copy()
        return np.concatenate((self._pcm[pos:], self._pcm[:count - first]))
