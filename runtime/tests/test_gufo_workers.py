"""Gufo worker scheduling contracts, without models or participant audio."""

import queue

import pytest

from a2a_runtime.workers.gufo_worker import GufoRequests


def frame(job, op="translate"):
    return ({"op": op, "id": job}, b"")


def test_canceling_queued_work_preserves_the_next_live_request():
    requests = GufoRequests()
    requests.put(frame(1))
    assert requests.get() == frame(1)  # GPU is busy with the first unit.
    requests.put(frame(2))
    requests.put(frame(3))
    requests.put(frame(2, "cancel"))
    requests.finish(1)
    assert requests.get() == frame(3)  # The abandoned unit must never run inference.
    requests.finish(3)


def test_cancel_remains_visible_during_streaming_but_not_after_completion():
    requests = GufoRequests()
    requests.put(frame(1, "synth"))
    requests.get()
    requests.put(frame(1, "cancel"))
    assert requests.canceled(1)
    requests.finish(1)
    requests.put(frame(1, "cancel"))  # A late cancellation must not accumulate state.
    assert not requests.canceled(1)


def test_work_queue_overload_does_not_block_canceling_active_audio():
    requests = GufoRequests(limit=1)
    requests.put(frame(1, "synth"))
    requests.get()
    requests.put(frame(2, "synth"))
    with pytest.raises(queue.Full):
        requests.put(frame(3, "synth"))
    requests.put(frame(1, "cancel"))
    assert requests.canceled(1)
    requests.finish(1)
    assert requests.get() == frame(2, "synth")


def test_load_and_voice_preparation_can_precede_numbered_requests():
    requests = GufoRequests()
    load = ({"op": "load"}, b"")
    prepare = ({"op": "prepare", "voice": "S1/1"}, b"reference")
    requests.put(load)
    requests.put(prepare)
    requests.put(frame(1, "synth"))
    assert requests.get() == load
    assert requests.get() == prepare
    assert requests.get() == frame(1, "synth")
