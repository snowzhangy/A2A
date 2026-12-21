import json

import pytest

from a2a_harness.session_check import inspect, synthetic


def event(kind, ms, epoch=1, unit="u1", **fields):
    return dict(v=0, t_ns=ms * 1_000_000, session="private-id", epoch=epoch, gen=1, ev=kind, unit=unit, **fields)


def translated():
    return [
        event("commit.source", 0, span=[0, 480], spk="S1", reason="sentence_end", timing_estimated=False,
              wait_ms=0, text="private source"),
        event("mt.request", 10),
        event("mt.result", 30, ok=True),
        event("commit.target", 30, span=[0, 480], spk="S1", text="private translation"),
    ]


def test_no_playback_is_a_failure_unless_captions_were_expected():
    report = inspect(translated())
    assert report["failures"] == ["no translated phrase completed playback"]
    assert "private" not in json.dumps(report)
    assert report["stage_ms"]["translation"] == {"n": 1, "median": 20, "p95": 20}
    assert inspect(translated(), captions_only=True)["output_check_passed"]
    assert not inspect([], captions_only=True)["output_check_passed"]


def test_playback_must_finish_in_the_same_epoch():
    events = translated() + [event("play.start", 210, out_sample=0)]
    assert not inspect(events + [event("play.end", 600, epoch=2, out_sample=480)])["output_check_passed"]
    events.append(event("play.end", 600, out_sample=480))
    report = inspect(events)
    assert report["output_check_passed"] and report["stage_ms"]["commit_to_play"]["p95"] == 210
    assert not inspect(events, captions_only=True)["output_check_passed"]
    fault = event("error", 620, where="worker", message="private error")
    failed = inspect(events + [fault])
    assert not failed["output_check_passed"] and "private" not in json.dumps(failed)


def test_one_success_cannot_hide_a_source_that_expired_waiting_for_translation():
    events = translated() + [event("play.start", 60, out_sample=0), event("play.end", 120, out_sample=480)]
    events.append(dict(translated()[0], unit="u2", t_ns=200_000_000, span=[480, 960]))
    events.append(dict(event("unit.cancel", 4200, reason="source_expired"), unit="u2"))
    report = inspect(events)
    assert report["completed_units"] == 1
    assert report["failures"] == ["incomplete output for one or more source units"]
    assert not inspect(events, captions_only=True)["output_check_passed"]


def test_fully_played_lines_still_fail_if_the_first_waited_for_its_voice_and_played_last():
    events = translated() + [dict(e, unit="u2", t_ns=e["t_ns"] + 40_000_000) for e in translated()]
    for i, unit in enumerate(("u2", "u1")):
        events.append(event("play.start", 100 + i * 20, unit=unit, out_sample=480 * i))
        events.append(event("play.end", 110 + i * 20, unit=unit, out_sample=480 * (i + 1)))
    report = inspect(events)
    assert report["completed_units"] == 2
    assert report["failures"] == ["duplicate, unexpected or reordered output"]


@pytest.mark.parametrize("captions_only", [False, True])
def test_synthetic_check_uses_the_real_pipeline(pipeline_binary, tmp_path, captions_only):
    report = synthetic(pipeline_binary, tmp_path, captions_only)
    assert report["output_check_passed"], report
    assert report["counts"]["play.end"] == (0 if captions_only else 4)
