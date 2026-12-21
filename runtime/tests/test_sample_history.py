"""Compare the rolling buffer against the former linear history across many wraps."""

import numpy as np
import pytest

from a2a_runtime.core.types import SourceSpan
from a2a_runtime.media.history import SampleHistory


@pytest.mark.parametrize("capacity,keep", [(40, 30), (40, 40), (41, 1)])
def test_variable_blocks_match_linear_history_and_return_independent_slices(capacity, keep):
    history = SampleHistory(capacity, keep)
    rng = np.random.default_rng(820)
    reference = np.empty(0, np.float32)
    end = 0
    held = []
    for n in rng.integers(0, 17, size=250).tolist() + [capacity * 2]:
        data = rng.standard_normal(n).astype(np.float32)
        reference = np.concatenate([reference, data])
        if len(reference) > capacity:
            reference = reference[-keep:]
        end += n
        history.append(data)
        start = end - len(reference)
        assert (history.start, history.end, len(history)) == (start, end, len(reference))
        if len(reference):
            whole = history.read(SourceSpan(start, end), complete=True)
            held.append((whole, reference.copy()))
            assert np.array_equal(whole, reference)
            assert np.array_equal(history.read(SourceSpan(end - 1, end + 5)), reference[-1:])
            assert history.read(SourceSpan(end - 1, end + 1), complete=True) is None
        assert history.read(SourceSpan(start - 1, end)) is None
        assert history.read(SourceSpan(end, end)) is None
    for actual, expected in held:
        assert np.array_equal(actual, expected)


def test_history_resets_at_absolute_source_time():
    history = SampleHistory(10, 7)
    history.append(np.ones(10, np.float32))
    history.reset(98)
    assert history.read(SourceSpan(0, 5)) is None
    history.append(np.arange(7, dtype=np.float32))
    assert np.array_equal(history.read(SourceSpan(99, 103)), [1, 2, 3, 4])
    assert history.read(SourceSpan(97, 103)) is None
