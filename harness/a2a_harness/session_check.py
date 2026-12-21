"""Check for translated output and profile a session without printing any content.

With no trace, replay a short synthetic fixture on the portable pipeline. With
--trace, inspect a single existing trace offline. Only use speech runs expected
to produce translation. These diagnostics do not qualify latency or identity.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np

from . import REPO_ROOT, trace
from .runner import RunConfig, run
from .synth import SynthConfig, generate


STAGES = {
    "translation": ("mt.request", "mt.result"),
    "voice_wait": ("commit.target", "tts.request"),
    "synthesis_to_first_audio": ("tts.request", "tts.first_chunk"),
    "commit_to_play": ("commit.source", "play.start"),
}
COUNTS = ("commit.source", "mt.request", "mt.result", "commit.target", "tts.request", "tts.first_chunk",
          "play.start", "play.end", "unit.cancel", "fallback.enter", "error", "trace.drop")


def inspect(events: Iterable[dict], *, captions_only: bool = False) -> dict:
    units = {}
    zero_spans = 0
    expected = ["commit.source", "commit.target"]
    if not captions_only:
        expected.extend(["play.start", "play.end"])
    order = {kind: [] for kind in expected}

    def observe():
        nonlocal zero_spans
        for event in events:
            yield event
            kind = event["ev"]
            if kind not in COUNTS or "unit" not in event:
                continue
            if kind == "commit.source" and event["span"][0] == event["span"][1]:
                zero_spans += 1
            if kind == "mt.result" and not event.get("ok"):
                continue
            key = (event["epoch"], event["unit"])
            if kind in order:
                order[kind].append(key)
            times = units.setdefault(key, {})
            times.setdefault(kind, event["t_ns"])

    validation = trace.validate(observe())
    counts = {kind: validation.kinds.get(kind, 0) for kind in COUNTS}
    stages = {}
    failures = []
    if not validation.ok:
        failures.append("invalid trace schema")
    if counts["error"] or counts["trace.drop"]:
        failures.append("runtime errors or dropped trace events")
    for stage, (start, end) in STAGES.items():
        ms = [(u[end] - u[start]) / 1e6 for u in units.values() if start in u and end in u]
        if any(value < 0 for value in ms):
            failures.append(f"invalid timing for {stage}")
        stages[stage] = {"n": len(ms)}
        if ms:
            median, p95 = np.percentile(ms, [50, 95])
            stages[stage].update(median=round(float(median), 2), p95=round(float(p95), 2))
    sources = [u for u in units.values() if "commit.source" in u]
    completed = 0
    for unit in sources:
        if all(k in unit for k in expected):
            times = [unit[k] for k in expected]
            if times == sorted(times):
                completed += 1
    if not sources:
        failures.append("no source committed")
    elif not counts["commit.target"]:
        failures.append("no translation committed")
    elif completed != len(sources):
        if not captions_only and not completed:
            failures.append("no translated phrase completed playback")
        else:
            failures.append("incomplete output for one or more source units")
    elif len(order["commit.source"]) != len(sources) or any(ids != order["commit.source"] for ids in order.values()):
        failures.append("duplicate, unexpected or reordered output")
    if zero_spans:
        failures.append("zero-duration source units")
    if captions_only:
        if counts["tts.request"] or counts["play.start"]:
            failures.append("unexpected speech in captions mode")
    return {"counts": counts, "completed_units": completed, "zero_duration_sources": zero_spans, "stage_ms": stages,
            "failures": failures, "output_check_passed": not failures}


def synthetic(pipeline: Path, directory: Path, captions_only: bool) -> dict:
    fixture = generate(directory / "input", SynthConfig(sentences=4, utterance_sentences=2))
    out = directory / "replay"
    flags = ["--captions-only", "--events-stdout"] if captions_only else ["--translation-only", "--fluent"]
    run(RunConfig(fixture, pipeline, out, research_text=False, extra_args=flags))
    report = inspect(trace.iter_jsonl(out / "trace.jsonl"), captions_only=captions_only)
    counts = report["counts"]
    expected = ["commit.source", "commit.target"] + ([] if captions_only else ["play.start", "play.end"])
    if any(counts[kind] != 4 for kind in expected):
        report["failures"].append("expected four complete synthetic phrases")
        report["output_check_passed"] = False
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="inspect a completed trace instead of running a synthetic replay")
    parser.add_argument("--captions-only", action="store_true", help="expect translated captions with no synthesized speech")
    args = parser.parse_args()
    try:
        if args.trace:
            report = inspect(trace.iter_jsonl(args.trace), captions_only=args.captions_only)
        else:
            binary = "Scripts/a2a-pipeline-portable.exe" if os.name == "nt" else "bin/a2a-pipeline-portable"
            pipeline = REPO_ROOT / "runtime" / ".venv" / binary
            if not pipeline.is_file():
                parser.error("Install the runtime with uv sync --project runtime --locked and build the native shim.")
            local = REPO_ROOT / ".local"
            local.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=local, prefix="session-check-") as tmp:
                report = synthetic(pipeline, Path(tmp), args.captions_only)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError, subprocess.SubprocessError):
        # Parser and validation errors can contain raw input, paths or transcripts.
        parser.error("Cannot read this trace. Check the path and JSONL format." if args.trace else
                     "Synthetic replay failed. Check the native build with python scripts/check.py.")
    report["mode"] = "trace" if args.trace else "synthetic virtual clock"
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["output_check_passed"] else 1)


if __name__ == "__main__":
    main()
