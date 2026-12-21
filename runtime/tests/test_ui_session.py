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


@pytest.mark.parametrize("code,stopping,expected", [(0, False, "installed"), (1, False, "failed"), (1, True, "stopped")])
def test_model_setup_never_starts_capture(monkeypatch, code, stopping, expected):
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
    assert started == []
    assert expected in window.status.text.lower()


def test_desktop_start_is_offline_and_setup_requires_confirmation(monkeypatch):
    from a2a_runtime import ui

    window = ui.A2AWindow.__new__(ui.A2AWindow)
    window.setup = window.session = None
    window.discovering = window.closing = False
    window.source_box = SimpleNamespace(current=lambda: 0)
    window.sources = [object()]
    window._options = lambda *_: SessionOptions(1)
    models = ["omnivoice-0.6b-torch"]
    window._missing = lambda _: models
    window._update_controls = lambda: None
    window.progress = SimpleNamespace(start=lambda *_: None)
    statuses = []
    window.status = SimpleNamespace(set=statuses.append)
    window.root = None
    prompts, fetches, captures = [], [], []
    window._start_session = captures.append
    monkeypatch.setattr(ui, "ModelSetupProcess", fetches.append)
    monkeypatch.setattr(ui.messagebox, "showerror", lambda *a, **k: pytest.fail(str(a)))
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda title, text, **kwargs: prompts.append(text))
    window.start()
    assert not prompts and not fetches and not captures and "Set up models" in statuses[-1]
    window.setup_models()
    assert models[0] in prompts[0] and "GB" in prompts[0] and "research only" in prompts[0]
    assert not fetches and not captures
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda *a, **k: True)
    window.setup_models()
    assert fetches == [models] and not captures


@pytest.mark.parametrize("mix,captions,voice", [(True, True, "clone"), (True, False, "system"),
                                               (False, False, "clone"), (True, False, "clone")])
def test_desktop_confirms_system_mix_and_cloning_before_launch(monkeypatch, mix, captions, voice):
    from a2a_runtime import ui

    window = ui.A2AWindow.__new__(ui.A2AWindow)
    window.setup = window.session = window.root = None
    window.discovering = window.closing = False
    window.source_box = SimpleNamespace(current=lambda: 0)
    window.sources = [object()]
    options = SessionOptions(0 if mix else 42, global_mix=mix, voice=voice, captions_only=captions)
    window._options = lambda *_: options
    window._missing = lambda _: []
    statuses, prompts, starts = [], [], []
    window.status = SimpleNamespace(set=statuses.append)
    window._start_session = starts.append
    monkeypatch.setattr(ui.messagebox, "showerror", lambda *a, **k: pytest.fail(str(a)))
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda _, text, **kw: prompts.append((text, kw["default"])))
    window.start()
    assert not starts and "Capture is off" in statuses[-1]
    assert len(prompts) == 1 and prompts[0][1] == "no"
    text = prompts[0][0]
    assert ("every app" in text) == mix
    assert ("lower the volume" in text) == (mix and not captions)
    assert ("voice cloning" in text) == (voice == "clone" and not captions)
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda *a, **kw: True)
    window.start()
    assert starts == [options]


def test_source_refresh_never_broadens_the_selection_or_reuses_a_pid(tmp_path):
    from a2a_runtime.cli import parse
    from a2a_runtime.ui_session import SYSTEM_AUDIO, SourceChoice, retained_source

    app = SourceChoice(9, "player.exe", True, start_100ns=123)
    restarted = SourceChoice(9, "player.exe", True, start_100ns=456)
    assert retained_source(None, [SYSTEM_AUDIO, app]) is None
    assert retained_source(app, [SYSTEM_AUDIO]) is None
    assert retained_source(app, [SYSTEM_AUDIO, restarted]) is None
    assert retained_source(app, [SYSTEM_AUDIO, app]) == 1
    assert retained_source(SYSTEM_AUDIO, [SYSTEM_AUDIO, app]) == 0
    command = pipeline_command(SessionOptions(9, source_start_100ns=123), tmp_path / "trace.jsonl")
    assert parse(command[4:]).tap_start_100ns == 123
    with pytest.raises(SystemExit):
        parse(["--tap-global", "--tap-start-100ns", "123"])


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
    assert "--fluent" in mix and mix[mix.index("--speakers") + 1] == "single"
    assert "--adaptive-prebuffer" in mix and mix[mix.index("--max-source-lag-seconds") + 1] == "20"
    options = parse(mix[4:])
    assert options.tap_global and options.is_tap and options.fluent
    dialogue = parse(pipeline_command(SessionOptions(0, global_mix=True, multiple_speakers=True),
                                      tmp_path / "dialogue.jsonl")[4:])
    assert dialogue.speakers == "auto"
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


def test_amd_timed_recognition_keeps_translation_and_cloning_on_gpu(tmp_path):
    from a2a_runtime.cli import parse

    command = pipeline_command(SessionOptions(0, global_mix=True, device="gufo", timed_asr=True),
                               tmp_path / "timed.jsonl")
    options = parse(command[4:])
    assert options.asr_device == "cpu" and options.asr_model == "faster-whisper-large-v3"
    assert options.mt_device == options.tts_device == "gufo"
    assert options.mt_model == "qwen3.8-27b-gufo-q4" and options.clone_mode == "xvector"
    assert options.speakers == "single" and not options.background


def test_amd_timed_preflight_selects_only_its_models(monkeypatch):
    from a2a_runtime import ui_session

    monkeypatch.setattr(ui_session.sys, "platform", "win32")
    monkeypatch.setattr(ui_session.native, "library_path", lambda: Path(__file__))
    monkeypatch.setattr(ui_session.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(speech, "gufo_executable", lambda: "gufo.exe")
    seen = []
    monkeypatch.setattr(ui_session, "installed_model", lambda model, stage: seen.append(model))
    assert ui_session.preflight(False, "clone", device="gufo", timed_asr=True) == []
    assert seen == ["faster-whisper-large-v3", "qwen3.8-27b-gufo-q4", "qwen3-tts-12hz-1.7b-gufo"]
    assert "qwen3-asr-1.7b-gufo" not in seen


def test_hy_desktop_routes_audio_directly_and_keeps_gufo_cloning(monkeypatch, tmp_path):
    from a2a_runtime import ui_session
    from a2a_runtime.cli import parse

    paths = SimpleNamespace(worker=tmp_path / "hy-worker.exe", model=tmp_path / "model.gguf")
    monkeypatch.setattr(ui_session, "hy_local_setup", lambda: paths)
    command = pipeline_command(SessionOptions(0, global_mix=True, device="gufo", translator="hy-local",
                                              timed_asr=True), tmp_path / "hy.jsonl")
    options = parse(command[4:])
    assert options.asr == "audio" and options.mt == "hy-local"
    assert options.hy_worker == str(paths.worker) and options.hy_model == str(paths.model)
    assert "--asr-model" not in command and "--mt-model" not in command
    assert options.tts_device == "gufo" and options.clone_mode == "xvector"
    captions = parse(pipeline_command(SessionOptions(0, global_mix=True, device="gufo", translator="hy-local",
                                                     captions_only=True), tmp_path / "hy-captions.jsonl")[4:])
    assert captions.asr == "audio" and captions.mt == "hy-local" and captions.captions_only


def test_hy_preflight_does_not_request_asr_or_text_translation_models(monkeypatch):
    from a2a_runtime import ui_session

    monkeypatch.setattr(ui_session.sys, "platform", "win32")
    monkeypatch.setattr(ui_session.native, "library_path", lambda: Path(__file__))
    monkeypatch.setattr(ui_session.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(ui_session, "hy_local_setup", lambda: object())
    monkeypatch.setattr(speech, "gufo_executable", lambda: "gufo.exe")
    seen = []
    monkeypatch.setattr(ui_session, "installed_model", lambda model, stage: seen.append((model, stage)))
    assert ui_session.preflight(False, "clone", device="gufo", translator="hy-local") == []
    assert seen == [("qwen3-tts-12hz-1.7b-gufo", "tts")]
    seen.clear()
    assert ui_session.preflight(True, device="gufo", translator="hy-local") == []
    assert not seen
    assert ui_session.preflight(False, device="gufo", translator="hy-local", picture=True, background=True) == []
    assert seen == [("qwen3-tts-12hz-1.7b-gufo", "tts"), ("faster-whisper-large-v3", "asr")]
    with pytest.raises(ValueError, match=r"Set Compute to AMD GPU \(Gufo\)"):
        ui_session.preflight(False, device="auto", translator="hy-local")
    with pytest.raises(ValueError, match=r"Set Compute to AMD GPU \(Gufo\)"):
        pipeline_command(SessionOptions(5, translator="hy-local"), Path("unused"))
    assert ui_session.preflight(False, "system", device="auto", translator="hy-local") == []


def test_remembered_choices_ignore_damaged_or_unknown_values(tmp_path):
    from a2a_runtime.ui_session import load_choices, save_choices

    path = tmp_path / "state" / "desktop.json"
    assert load_choices(path) == {}
    choices = {"mode": "captions", "background": True, "direction": "English \u2192 Mandarin"}
    save_choices(path, choices)
    assert load_choices(path) == choices
    assert [p.name for p in path.parent.iterdir()] == ["desktop.json"]
    path.write_text('{"mode": "shout", "background": 1, "device": ["CPU"], "timed_asr": false, "pid": 4}',
                    encoding="utf-8")
    assert load_choices(path) == {"timed_asr": False}
    for damaged in ("", "[1]", "{"):
        path.write_text(damaged, encoding="utf-8")
        assert load_choices(path) == {}
    save_choices(path / "desktop.json", {"mode": "voice"})  # a file is in the way: nothing to stop for


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop interface")
def test_the_window_opens_with_matched_voices_and_then_with_the_last_choices(tmp_path):
    import tkinter as tk

    from a2a_runtime.ui import A2AWindow

    path = tmp_path / "desktop.json"

    def opened():
        try:
            root = tk.Tk()
        except tk.TclError:
            pytest.skip("no display")
        root.withdraw()
        return A2AWindow(root, enumerate_on_start=False, choices_file=path)

    window = opened()
    assert window.mode.get() == "voice" and window.multiple_speakers.get()
    window.mode.set("captions")
    window.multiple_speakers.set(False)
    window.background.set(True)
    window.device.set("CPU")
    window.close()
    window = opened()
    try:
        assert window.mode.get() == "captions" and not window.multiple_speakers.get()
        assert window.background.get() and window.device.get() == "CPU"
        assert str(window.speakers_check["state"]) == "disabled"
        assert window.source_box.current() == -1  # what to capture is chosen every time
    finally:
        window.root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop interface")
def test_automatic_compute_uses_a_supported_amd_gpu(monkeypatch, tmp_path):
    import tkinter as tk

    from a2a_runtime import ui_session
    from a2a_runtime.ui import A2AWindow
    from a2a_runtime.ui_session import SYSTEM_AUDIO

    monkeypatch.setattr(ui_session, "hy_local_setup",
                        lambda: SimpleNamespace(worker=tmp_path / "hy-worker.exe", model=tmp_path / "model.gguf"))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        window = A2AWindow(root, enumerate_on_start=False)
        window.translator.set("Hy-SimulMT (direct audio)")
        window.device.set("Automatic")
        window.mode.set("voice")
        window.multiple_speakers.set(True)
        # Without a supported AMD GPU the start check explains what to choose.
        with pytest.raises(ValueError, match="Set Compute"):
            pipeline_command(window._options(SYSTEM_AUDIO), tmp_path / "t.jsonl")
        window.gufo_available = True
        command = pipeline_command(window._options(SYSTEM_AUDIO), tmp_path / "t.jsonl")
        assert command[command.index("--tts") + 1] == "clone"
        assert command[command.index("--tts-device") + 1] == "gufo"
        assert command[command.index("--speakers") + 1] == "auto"
        window._update_controls()
        assert str(window.timed_asr_check["state"]) == "disabled"
        window.translator.set("Qwen (text translation)")
        window._update_controls()
        assert str(window.timed_asr_check["state"]) == "normal"
        assert window._options(SYSTEM_AUDIO).device == "gufo"
        for name, device in (("CPU", "cpu"), ("NVIDIA GPU", "cuda")):  # an explicit choice is kept
            window.device.set(name)
            assert window._options(SYSTEM_AUDIO).device == device
    finally:
        root.destroy()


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
    assert "Voice prepared" in voice_progress_text({"voice_status": "ready", "seconds": 3})


def test_worker_failure_explains_gpu_memory_without_echoing_model_output():
    assert "GPU memory exhausted" in diagnostic_message("RuntimeError: CUDA out of memory. private input")
    assert "recognition stopped" in diagnostic_message("a2a-pipeline: recognition stopped")
    assert diagnostic_message("arbitrary model output") is None
    assert "Refresh" in diagnostic_message("a2a-pipeline: selected app changed")
    assert "Captions only" in diagnostic_message("a2a-pipeline: no Windows voice for zh-CN is installed")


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


def test_slow_cpu_recognition_is_named_for_the_whole_session():
    from a2a_runtime.ui_session import LoadingStages

    stages = LoadingStages()
    stages.update("recognizer ready: cpu (int8; slow recognition, 6.4 s per decode)")
    assert "about 6 s per phrase" in stages.warning and "lag" in stages.warning
    stages.update("translator ready: cpu (insufficient free GPU memory for translation)")
    assert stages.warning.startswith("GPU busy")
    fast = LoadingStages()
    fast.update("recognizer ready: cuda (int8_float16)")
    assert fast.warning is None


def test_the_fast_manifest_loader_reads_exactly_what_the_safe_loader_does():
    import yaml

    from a2a_runtime.models.manifest import load_manifest

    text = (REPO_ROOT / "models" / "manifest.yaml").read_text(encoding="utf-8")
    assert load_manifest(REPO_ROOT) == yaml.safe_load(text)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")
def test_a_closed_picture_window_is_refused_before_any_model_loads(monkeypatch):
    from types import SimpleNamespace

    from a2a_runtime import ui
    from a2a_runtime.video import windows

    open_windows = [windows.WindowChoice(7, "Player", 70)]
    monkeypatch.setattr(windows, "enumerate_windows", lambda: list(open_windows))
    launched, errors = [], []
    monkeypatch.setattr(ui, "PipelineProcess", lambda options: launched.append(options))
    monkeypatch.setattr(ui.messagebox, "showerror", lambda title, text, parent: errors.append(text))
    window = ui.A2AWindow.__new__(ui.A2AWindow)
    window.session = window.setup = window.root = None
    window.discovering = window.closing = False
    window.sources = [object()]
    window.source_box = SimpleNamespace(current=lambda: 0)
    window.status = SimpleNamespace(set=lambda text: None)
    selected = []
    window.video_box, window.video_var = {}, SimpleNamespace(set=selected.append)
    options = SessionOptions(5, video_hwnd=7, video_pid=70, picture_delay_ms=4000, voice="system")
    window._options = lambda source: options
    window._missing = lambda _: []
    started = []
    window._start_session = started.append
    window.start()
    assert started == [options] and not errors
    open_windows[:] = [windows.WindowChoice(8, "Player", 71)]  # the player was reopened
    window.start()
    assert started == [options] and not launched and "Select it again" in errors[0]
    assert window.video_box["values"] == [open_windows[0].label] and selected == [""]
