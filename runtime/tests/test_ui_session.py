"""The desktop client must control the real pipeline without persisting captions."""

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from a2a_runtime import REPO_ROOT
from a2a_runtime.core.direction import TranslationLanguage
from a2a_runtime.models.base import AdapterError
from a2a_runtime.ui_session import (SessionOptions, choices_from_sessions, diagnostic_message, pipeline_command,
                                    voice_progress_text)
from a2a_runtime.workers import speech
from a2a_runtime.workers.model_paths import ModelNotInstalled


def test_audio_sessions_resolve_to_browser_root_and_are_deduplicated():
    processes = [SimpleNamespace(pid=1, ppid=0, exe="chrome.exe"),
                 SimpleNamespace(pid=2, ppid=1, exe="chrome.exe"),
                 SimpleNamespace(pid=3, ppid=0, exe="player.exe"),
                 SimpleNamespace(pid=8, ppid=0, exe="python.exe")]
    sessions = [SimpleNamespace(pid=2, state="active"), SimpleNamespace(pid=1, state="inactive"),
                SimpleNamespace(pid=3, state="inactive"), SimpleNamespace(pid=8, state="active")]
    sources = choices_from_sessions(sessions, processes, own_pid=8)
    assert [(s.pid, s.name, s.active) for s in sources] == [(1, "chrome.exe", True), (3, "player.exe", False)]


def test_preflight_downloads_only_models_needed_for_selected_voice(monkeypatch):
    from a2a_runtime import ui_session

    monkeypatch.setattr(ui_session.sys, "platform", "win32")
    monkeypatch.setattr(ui_session.native, "library_path", lambda: Path(__file__))
    monkeypatch.setattr(ui_session.importlib.util, "find_spec", lambda _: object())
    seen = []

    def model(model_id, stage):
        seen.append(model_id)
        if stage != "asr":
            raise ModelNotInstalled(model_id)

    monkeypatch.setattr(ui_session, "installed_model", model)
    assert ui_session.preflight(False, "system") == ["qwen3-4b-instruct-2507"]
    assert "omnivoice-0.6b-torch" not in seen
    assert ui_session.preflight(False, "clone") == ["qwen3-4b-instruct-2507", "omnivoice-0.6b-torch"]
    assert ui_session.preflight(True, "clone") == ["qwen3-4b-instruct-2507"]

    def invalid(*_):
        raise AdapterError("invalid manifest entry")

    monkeypatch.setattr(ui_session, "installed_model", invalid)
    with pytest.raises(RuntimeError, match="invalid manifest entry"):
        ui_session.preflight(False, "system")


def test_model_setup_runs_selected_fetch_and_reports_failure(monkeypatch, tmp_path):
    from a2a_runtime import ui_session

    script = tmp_path / "scripts" / "fetch_models.py"
    script.parent.mkdir()
    script.write_text("import sys\nprint('fetching ' + sys.argv[-1], flush=True)\n"
                      "print('network unavailable', flush=True)\nsys.exit(1)\n", encoding="utf-8")
    monkeypatch.setattr(ui_session, "REPO_ROOT", tmp_path)
    setup = ui_session.ModelSetupProcess(["speech", "translation"])
    events = []
    while not events or events[-1][0] != "done":
        events.append(setup.events.get(timeout=10))
    assert ("status", "fetching speech,translation") in events
    assert events[-1] == ("done", (1, "network unavailable"))


@pytest.mark.parametrize("code,stopping,expected", [(0, False, "started"), (1, False, "failed"), (1, True, "stopped")])
def test_ui_only_starts_session_after_successful_model_setup(monkeypatch, code, stopping, expected):
    from a2a_runtime import ui

    class Status:
        def set(self, text):
            self.text = text

    class Progress(dict):
        def stop(self):
            pass

    window = ui.A2AWindow.__new__(ui.A2AWindow)
    events = queue.Queue()
    events.put(("done", (code, "network unavailable")))
    window.setup = SimpleNamespace(events=events)
    window.pending_options = None if stopping else SessionOptions(1, voice="system")
    window.session = None
    window.discovery = queue.Queue()
    window.progress = Progress()
    window.status = Status()
    window.root = SimpleNamespace(after=lambda *_: None)
    window.closing = False
    window.stopping = stopping
    window._update_controls = lambda: None
    started = []
    window._start_session = started.append
    monkeypatch.setattr(ui, "preflight", lambda *args, **kwargs: [])
    monkeypatch.setattr(ui.messagebox, "showerror", lambda *args, **kwargs: None)
    window._poll()
    assert bool(started) == (expected == "started")
    if expected != "started":
        assert expected in window.status.text.lower()


def test_caption_and_voice_session_commands_preserve_control_and_privacy(tmp_path):
    from a2a_runtime.cli import parse

    voice = pipeline_command(SessionOptions(123, direction="en-zh", output_id="device-id", device="cpu"),
                             tmp_path / "voice.jsonl", parent_pid=999)
    assert voice[voice.index("--parent-pid") + 1] == "999"
    assert voice[voice.index("--direction") + 1] == "en-zh"
    assert voice[voice.index("--output-device") + 1] == "device-id"
    assert voice[voice.index("--tts") + 1] == "clone"
    assert "--translation-only" in voice and "--no-shorten" in voice
    assert "--control-stdin" in voice and "--events-stdout" in voice and "--research-text" not in voice
    captions = pipeline_command(SessionOptions(123, captions_only=True), tmp_path / "captions.jsonl")
    assert "--captions-only" in captions and captions[captions.index("--tts") + 1] == "tone"
    assert "--translation-only" not in captions
    assert "--output-device" not in captions
    options = parse(captions[4:])
    assert options.captions_only and options.control_stdin
    with pytest.raises(ValueError):
        pipeline_command(SessionOptions(0), tmp_path / "bad.jsonl")


def test_system_audio_session_matches_the_mac_app(tmp_path):
    from a2a_runtime.cli import parse

    mix = pipeline_command(SessionOptions(0, global_mix=True), tmp_path / "mix.jsonl")
    assert mix[4] == "--tap-global" and "--tap-pid" not in mix
    assert "--fluent" in mix and mix[mix.index("--speakers") + 1] == "auto"
    assert "--adaptive-prebuffer" in mix and mix[mix.index("--max-source-lag-seconds") + 1] == "20"
    options = parse(mix[4:])
    assert options.tap_global and options.is_tap and options.fluent
    system = pipeline_command(SessionOptions(0, global_mix=True, voice="system", quality_first=True),
                              tmp_path / "system.jsonl")
    assert system[system.index("--tts") + 1] == "system" and "--clone-model" not in system
    assert "--quality-first" in system and "--adaptive-prebuffer" not in system
    assert parse(system[4:]).fluent
    with pytest.raises(ValueError):
        pipeline_command(SessionOptions(0, global_mix=True, voice="robot"), tmp_path / "bad.jsonl")


def test_amd_gufo_session_selects_gpu_workers_and_speaker_only_cloning(tmp_path):
    from a2a_runtime.cli import parse

    cmd = pipeline_command(SessionOptions(0, global_mix=True, device="gufo"), tmp_path / "gufo.jsonl")
    options = parse(cmd[4:])
    assert options.asr_device == options.mt_device == options.tts_device == "gufo"
    assert options.asr_model == "qwen3-asr-1.7b-gufo" and options.mt_model == "qwen3.8-27b-gufo-q4"
    assert options.clone_mode == "xvector" and options.clone_model == "qwen"
    captions = parse(pipeline_command(SessionOptions(0, global_mix=True, device="gufo", captions_only=True),
                                      tmp_path / "captions.jsonl")[4:])
    assert captions.asr_device == captions.mt_device == "gufo" and captions.captions_only


def test_delayed_picture_session_uses_slots_and_requires_a_window(tmp_path):
    from a2a_runtime.cli import parse

    command = pipeline_command(SessionOptions(0, global_mix=True, picture_delay_ms=8_000, video_hwnd=42),
                               tmp_path / "picture.jsonl")
    assert command[command.index("--presentation-delay-ms") + 1] == "8000"
    options = parse(command[4:])
    assert options.presentation_delay_ms == 8_000 and options.fluent
    with_background = pipeline_command(SessionOptions(0, global_mix=True, background=True), tmp_path / "bed.jsonl")
    assert "--background" in with_background and parse(with_background[4:]).background
    with pytest.raises(ValueError, match="source window"):
        pipeline_command(SessionOptions(0, global_mix=True, picture_delay_ms=8_000), tmp_path / "bad.jsonl")
    with pytest.raises(ValueError, match="source window"):
        pipeline_command(SessionOptions(0, global_mix=True, captions_only=True,
                                        picture_delay_ms=8_000, video_hwnd=42), tmp_path / "bad.jsonl")


def test_caption_controls_allow_stop_but_ignore_playback_changes():
    from a2a_runtime.driver import PlaybackControls

    controls = PlaybackControls.__new__(PlaybackControls)
    controls._stop = threading.Event()
    controls._lock = threading.Lock()
    controls._latest = None
    controls._allow_playback = False
    controls._apply("original")
    assert controls.take_latest() is None
    controls._apply("stop")
    assert controls._stop.is_set()


def test_voice_progress_explains_why_audio_is_waiting():
    assert "1.5 / 3.0" in voice_progress_text({"voice_status": "collecting", "seconds": 1.5, "required_seconds": 3})
    assert "one speaker" in voice_progress_text({"voice_status": "collecting", "reason": "mixed_speakers"})
    assert "Keep music and effects" in voice_progress_text({"voice_status": "collecting", "reason": "not_voice"})
    assert "Preparing" in voice_progress_text({"voice_status": "preparing"})


def test_worker_failure_explains_gpu_memory_without_echoing_model_output():
    assert "GPU memory exhausted" in diagnostic_message("RuntimeError: CUDA out of memory. private input")
    assert "recognition stopped" in diagnostic_message("a2a-pipeline: recognition stopped")
    assert diagnostic_message("arbitrary model output") is None


def test_stop_cancels_a_speech_worker_still_loading(monkeypatch):
    monkeypatch.setattr(speech, "installed_model", lambda *args: "model")
    instances = []

    class WaitingWorker:
        def __init__(self, *args):
            self.closed = False
            instances.append(self)

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(speech, "WorkerProcess", WaitingWorker)
    stop = threading.Event()
    stop.set()
    with pytest.raises(AdapterError, match="canceled"):
        speech.WhisperRecognizer("model", TranslationLanguage.MANDARIN, stop_event=stop)
    assert instances[0].closed


def test_pipeline_stop_while_voice_worker_loads(tmp_path):
    # A worker that never sends `ready` makes cancellation independent of GPUs and models.
    worker = tmp_path / "waiting.py"
    worker.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    script = tmp_path / "asr.json"  # recognition loads (cheaply) before the voice worker
    script.write_text('{"hypotheses": []}', encoding="utf-8")
    cmd = [sys.executable, "-u", "-m", "a2a_runtime.cli", "--input", "unused.wav", "--clock", "host",
           "--asr-script", str(script), "--tts", "clone", "--clone-fake", "--clone-worker", str(worker),
           "--control-stdin", "--trace", str(tmp_path / "trace.jsonl")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=REPO_ROOT, creationflags=0x08000000 if os.name == "nt" else 0)
    try:
        time.sleep(1.0)
        stdout, stderr = proc.communicate(input=b"stop\n", timeout=12)
        assert proc.returncode == 0, stderr.decode("utf-8", "replace")
        assert not (tmp_path / "trace.jsonl").exists(), "capture must not start after cancellation"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_ui_process_reads_captions_and_sends_playback_and_stop(monkeypatch, tmp_path):
    from a2a_runtime import ui_session

    fake = tmp_path / "fake_pipeline.py"
    fake.write_text(
        "import json, sys\n"
        "print(json.dumps({'ev':'commit.target','caption':'target.final','text':'Hello'}), flush=True)\n"
        "print('loading model 100%\\ra2a-pipeline: translator ready', file=sys.stderr, flush=True)\n"
        "print('Loading weights: 46%| 144/313 [00:00<00:00]a2a-pipeline: recognizer ready', file=sys.stderr, flush=True)\n"
        "for line in sys.stdin:\n"
        "    print('a2a-pipeline: command ' + line.strip(), file=sys.stderr, flush=True)\n"
        "    if line.strip() == 'stop': break\n", encoding="utf-8")
    monkeypatch.setattr(ui_session, "pipeline_command", lambda *_: [sys.executable, "-u", str(fake)])
    monkeypatch.setattr(ui_session, "trace_path", lambda: tmp_path / "unused.jsonl")
    session = ui_session.PipelineProcess(SessionOptions(1))
    events = []
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not any(kind == "event" for kind, _ in events):
            try:
                events.append(session.events.get(timeout=.1))
            except queue.Empty:
                pass
        assert any(kind == "event" and value.get("text") == "Hello" for kind, value in events)
        assert session.send("original")
        session.stop()
        assert session.process.wait(timeout=8) == 0
        deadline = time.monotonic() + 2
        while ("status", "command original") not in events and time.monotonic() < deadline:
            try:
                events.append(session.events.get(timeout=.1))
            except queue.Empty:
                pass
        assert ("status", "command original") in events
        assert ("status", "translator ready") in events
        assert ("status", "recognizer ready") in events
        assert not (tmp_path / "unused.jsonl").exists()
    finally:
        if session.poll() is None:
            session.process.kill()
            session.process.wait()


def test_loading_status_names_every_stage_still_loading():
    from a2a_runtime.ui_session import LoadingStages

    stages = LoadingStages()
    assert stages.text == "Loading local models"
    for line in ("starting the speech recognition worker (faster-whisper-large-v3, device auto)",
                 "starting the translation worker (qwen3-4b-instruct-2507, device auto)",
                 "starting the omnivoice voice worker (torch, icl)"):
        assert stages.update(line)
    assert stages.text == "Loading speech recognition, translation, and voice models"
    assert stages.update("translator ready: cuda (ctranslate2 int8_bfloat16 stored)")
    assert stages.text == "Loading speech recognition and voice models"
    stages.update("recognizer ready: cuda (int8_float16)")
    assert stages.text == "Loading voice model"
    stages.update("voice worker ready: omnivoice-0.6b-torch@c5fdb5ccb189, load 9.1 s, warm-up 1.3 s")
    assert stages.text == "Starting audio"
    assert not stages.update("tapping System audio, output SPDIF")
    assert stages.warning is None
    busy = LoadingStages()
    busy.update("translator ready: cpu (insufficient free GPU memory for translation; use --mt-device cuda "
                "to override; ctranslate2 int8)")
    assert busy.warning.startswith("GPU busy: translation running on the CPU")
    system = LoadingStages()
    system.update("starting the Windows system voice (plumbing; speaker identity is not preserved)")
    assert system.text == "Loading voice model"
    system.update("system voice ready: 3 voices")
    assert system.text == "Starting audio"
