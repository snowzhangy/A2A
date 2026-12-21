"""Windows desktop session control. The audio and policy remain in the pipeline process."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from . import REPO_ROOT, native
from .models.base import AdapterError
from .models.hy_local import load_setup as hy_local_setup
from .models.manifest import load_manifest
from .workers.model_paths import ModelNotInstalled, installed_model


@dataclass(frozen=True)
class SourceChoice:
    pid: int
    name: str
    active: bool
    # The whole output mix except A2A itself: the Mac app's only source (`--tap-global`).
    global_mix: bool = False
    start_100ns: int | None = None

    @property
    def label(self) -> str:
        if self.global_mix:
            return "System audio  ·  everything this PC plays except A2A"
        return f"{self.name}  ·  PID {self.pid}" + ("  ·  active" if self.active else "")


SYSTEM_AUDIO = SourceChoice(0, "System audio", True, global_mix=True)

# The listener's settings on this PC. The source, its picture window and the output device are
# chosen each time; confirmations are never stored.
CHOICES_FILE = REPO_ROOT / ".local" / "state" / "desktop.json"
CHOICES = {
    "mode": ("voice", "system", "captions"),
    "direction": ("Mandarin → English", "English → Mandarin"),
    "translator": ("Hy-SimulMT (direct audio)", "Qwen (text translation)"),
    "device": ("Automatic", "AMD GPU (Gufo)", "NVIDIA GPU", "CPU"),
    "timed_asr": (True, False),
    "multiple_speakers": (True, False),
    "quality_first": (True, False),
    "background": (True, False),
}


def load_choices(path: Path) -> dict:
    """The remembered settings that are still valid; a missing or damaged file means none."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(saved, dict):
        return {}
    return {name: saved[name] for name, allowed in CHOICES.items()
            if any(type(saved.get(name)) is type(value) and saved[name] == value for value in allowed)}


def save_choices(path: Path, choices: dict) -> None:
    """Settings are a convenience: a read-only folder must not stop a session or closing."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        partial.write_text(json.dumps(choices, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        pass


@dataclass(frozen=True)
class OutputChoice:
    id: str
    name: str


@dataclass(frozen=True)
class SessionOptions:
    pid: int
    direction: str = "zh-en"
    captions_only: bool = False
    output_id: str = ""
    playback: str = "translated"
    device: str = "auto"
    global_mix: bool = False
    # "clone": each speaker's own voice (research-only model); "system": a Windows voice per speaker.
    voice: str = "clone"
    # Whole phrases before playback, with a 20 s debt and lag budget (the Mac app's toggle).
    quality_first: bool = False
    # Delayed Windows Graphics Capture, in milliseconds; 0 disables the picture window.
    picture_delay_ms: int = 0
    video_hwnd: int | None = None
    background: bool = False
    # Untimed Gufo ASR remains available; timed recognition can run on CPU while
    # translation and synthesis use Gufo on the AMD GPU.
    timed_asr: bool = False
    multiple_speakers: bool = False
    translator: str = "llm"
    source_start_100ns: int | None = None
    video_pid: int | None = None


def choices_from_sessions(sessions, processes, own_pid: int) -> list[SourceChoice]:
    """Group audio sessions under the topmost same-executable process (e.g. browsers)."""
    by_pid = {p.pid: p for p in processes}
    grouped: dict[int, SourceChoice] = {}
    for session in sessions:
        p = by_pid.get(session.pid)
        if not p or p.pid == own_pid or not p.exe or session.state == "expired":
            continue
        visited = set()
        while p.ppid in by_pid and p.pid not in visited:
            visited.add(p.pid)
            parent = by_pid[p.ppid]
            if parent.pid == own_pid or parent.exe.lower() != p.exe.lower():
                break
            p = parent
        if p.pid == own_pid:
            continue
        old = grouped.get(p.pid)
        grouped[p.pid] = SourceChoice(p.pid, p.exe, session.state == "active" or bool(old and old.active))
    return sorted(grouped.values(), key=lambda p: (not p.active, p.name.lower(), p.pid))


def enumerate_devices() -> tuple[list[SourceChoice], list[OutputChoice]]:
    from .audio import windows as win

    sessions, processes = win.audio_sessions(), win.processes()
    sources = [SYSTEM_AUDIO]
    for choice in choices_from_sessions(sessions, processes, os.getpid()):
        sources.append(replace(choice, start_100ns=win.process_start_100ns(choice.pid)))
    outputs = [OutputChoice("", "System default")]
    endpoints = win.endpoints()
    for e in endpoints:
        duplicate = sum(other.name == e.name for other in endpoints) > 1
        name = f"{e.name} · {e.id[-9:-1]}" if duplicate else e.name
        outputs.append(OutputChoice(e.id, name))
    return sources, outputs


def retained_source(previous: SourceChoice | None, sources: list[SourceChoice]) -> int | None:
    """A missing, restarted or unverifiable app must never widen the tap to System audio."""
    if previous is None or (not previous.global_mix and previous.start_100ns is None):
        return None
    return next((i for i, s in enumerate(sources)
                 if (s.global_mix, s.pid, s.name, s.start_100ns) ==
                    (previous.global_mix, previous.pid, previous.name, previous.start_100ns)), None)


def validate_voice_backend(translator: str, device: str, clone: bool) -> None:
    if translator == "hy-local" and clone and device != "gufo":
        raise ValueError("Original voices with Hy-SimulMT needs a supported AMD GPU. Set Compute to AMD GPU (Gufo), "
                         "or choose System voice, Captions only, or Qwen (text translation).")


def download_prompt(model_ids: list[str]) -> str:
    """Show the full manifest size. A resumed download may transfer fewer bytes."""
    manifest = load_manifest(REPO_ROOT)
    entries = {e["id"]: e for e in manifest["entries"]}
    lines = []
    total = 0
    for model_id in model_ids:
        entry = entries[model_id]
        size = sum(f["size"] for f in entry["files"])
        total += size
        note = " · research only" if entry.get("research_only") else ""
        lines.append(f"{model_id}   {size / 1e9:.2f} GB{note}")
    return (f"Download these models for local use (up to {total / 1e9:.2f} GB)?\n\n"
            + "\n".join(lines) + "\n\nSetup leaves audio and picture capture off.")


def gufo_supported() -> bool:
    """Only select Gufo automatically when its own hardware diagnostic passes."""
    if sys.platform != "win32":
        return False
    try:
        from .workers.speech import gufo_executable

        result = subprocess.run([gufo_executable(), "diagnose", "--json", "--section", "gpu"],
                                capture_output=True, text=True, encoding="utf-8", timeout=10,
                                creationflags=0x08000000)
        doc = json.loads(result.stdout)
        return result.returncode == 0 and doc.get("compatibility", {}).get("overallVerdict") == "supported"
    except (AdapterError, OSError, ValueError, subprocess.TimeoutExpired):
        return False


def preflight(captions_only: bool, voice: str = "clone", picture: bool = False, background: bool = False,
              device: str = "auto", timed_asr: bool = False, translator: str = "llm") -> list[str]:
    if sys.platform != "win32":
        raise RuntimeError("This desktop interface requires Windows. On macOS, use the A2A app.")
    if not native.library_path().exists():
        raise RuntimeError("The Windows audio engine is not built. Run: uv run --project runtime python runtime/native/build.py")
    if picture:
        missing_video = [name for name in ("windows_capture", "cv2", "PIL") if importlib.util.find_spec(name) is None]
        if missing_video:
            raise RuntimeError("Missing delayed-picture dependencies: " + ", ".join(missing_video)
                               + ". Run: uv sync --project runtime --locked --extra video")
    if background and not (REPO_ROOT / "runtime" / "separator" / ".venv" / "Scripts" / "python.exe").is_file():
        raise RuntimeError("Background audio needs: uv sync --project runtime/separator --locked")
    clone = not captions_only and voice == "clone"
    if translator not in ("llm", "hy-local"):
        raise RuntimeError("Choose a supported translation backend")
    validate_voice_backend(translator, device, clone)
    if translator == "hy-local":
        hy_local_setup()
        dependencies, models = [], []
        if clone:
            from .workers.speech import gufo_executable

            gufo_executable()
            models.append(("qwen3-tts-12hz-1.7b-gufo", "tts"))
            # All desktop picture delays are >= 4 s. With a bed the driver then
            # starts Whisper for language identification (ADR-0018).
            if picture and background:
                dependencies.extend(["faster_whisper", "ctranslate2"])
                models.append(("faster-whisper-large-v3", "asr"))
    elif device == "gufo":
        from .workers.speech import gufo_executable

        gufo_executable()
        dependencies = ["faster_whisper", "ctranslate2"] if timed_asr else []
        models = [("faster-whisper-large-v3" if timed_asr else "qwen3-asr-1.7b-gufo", "asr"),
                  ("qwen3.8-27b-gufo-q4", "mt")]
        if clone:
            models.append(("qwen3-tts-12hz-1.7b-gufo", "tts"))
    else:
        dependencies = ["torch", "faster_whisper", "ctranslate2", "transformers"]
        if clone:
            dependencies.append("omnivoice")
        models = [("faster-whisper-large-v3", "asr"), ("qwen3-4b-instruct-2507", "mt")]
        if clone:
            models.append(("omnivoice-0.6b-torch", "tts"))
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Missing inference dependencies: " + ", ".join(missing)
                           + ". Run: uv sync --project runtime --locked --extra gpu")
    missing_models = []
    for model_id, stage in models:
        try:
            installed_model(model_id, stage)
        except ModelNotInstalled:
            missing_models.append(model_id)
        except AdapterError as error:
            raise RuntimeError(str(error)) from error
    return missing_models


class ModelSetupProcess:
    """Download explicitly selected manifest models independently of capture."""

    def __init__(self, models: list[str]) -> None:
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(REPO_ROOT / "scripts" / "fetch_models.py"), "--models", ",".join(models)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT),
            creationflags=0x08000000 if sys.platform == "win32" else 0,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        last_line = ""
        for raw in iter(self.process.stdout.readline, b""):
            last_line = raw.decode("utf-8", "replace").strip()
            if last_line:
                self.events.put(("status", last_line))
        self.events.put(("done", (self.process.wait(), last_line)))

    def stop(self) -> None:
        if self.process.poll() is None:
            if sys.platform == "win32":
                # A venv pythonw.exe is a launcher with a separate Python child. Terminating
                # the launcher alone leaves the actual download writing to the partial files.
                try:
                    result = subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                            timeout=5, creationflags=0x08000000)
                    if result.returncode == 0 or self.process.poll() is not None:
                        return
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self.process.terminate()


def pipeline_command(options: SessionOptions, trace_path: Path, parent_pid: int | None = None) -> list[str]:
    if (not options.global_mix and options.pid <= 0) or options.direction not in ("zh-en", "en-zh"):
        raise ValueError("Select a valid audio source and translation direction")
    if options.device not in ("auto", "cuda", "cpu", "gufo") or options.playback not in ("translated", "original"):
        raise ValueError("Invalid device or playback selection")
    if options.voice not in ("clone", "system"):
        raise ValueError("Invalid voice selection")
    if options.translator not in ("llm", "hy-local"):
        raise ValueError("Invalid translation backend")
    validate_voice_backend(options.translator, options.device, options.voice == "clone" and not options.captions_only)
    if options.picture_delay_ms and (options.captions_only or not options.video_hwnd
                                     or not 1_000 <= options.picture_delay_ms <= 30_000):
        raise ValueError("Delayed picture needs a source window and a 1–30 second delay")
    source = ["--tap-global"] if options.global_mix else ["--tap-pid", str(options.pid)]
    if not options.global_mix and options.source_start_100ns is not None:
        source += ["--tap-start-100ns", str(options.source_start_100ns)]
    hy = options.translator == "hy-local"
    cmd = [sys.executable, "-u", "-m", "a2a_runtime.cli", *source,
           "--direction", options.direction, "--asr", "audio" if hy else "whisper", "--mt", options.translator, "--device",
           "auto" if options.device == "gufo" else options.device,
           "--events-stdout", "--control-stdin", "--trace", str(trace_path), "--tail-seconds", "3",
           "--parent-pid", str(parent_pid if parent_pid is not None else os.getpid())]
    if hy:
        setup = hy_local_setup()
        cmd += ["--hy-worker", str(setup.worker), "--hy-model", str(setup.model)]
    elif options.device == "gufo":
        cmd += ["--asr-device", "cpu" if options.timed_asr else "gufo",
                "--asr-model", "faster-whisper-large-v3" if options.timed_asr else "qwen3-asr-1.7b-gufo",
                "--mt-device", "gufo", "--mt-model", "qwen3.8-27b-gufo-q4"]
    if options.captions_only:
        cmd += ["--captions-only", "--tts", "tone"]
        return cmd
    return cmd + voice_playback_arguments(options)


def voice_playback_arguments(options: SessionOptions) -> list[str]:
    """Shared by the desktop and the paced file acceptance test. No capture flags."""
    clone = options.voice == "clone"
    # The Mac app's session (SessionModel.pipelineArguments), with this host's models.
    cmd = (["--tts", "clone", "--clone-model", "qwen" if options.device == "gufo" else "omnivoice",
            "--clone-backend", "torch"] if clone else ["--tts", "system"])
    if clone and options.device == "gufo":
        cmd += ["--tts-device", "gufo", "--clone-mode", "xvector"]
    cmd += ["--translation-only", "--fluent", "--no-shorten", "--speakers",
            "auto" if options.multiple_speakers or not clone else "single", "--playback", options.playback]
    if options.picture_delay_ms:
        cmd += ["--presentation-delay-ms", str(options.picture_delay_ms)]
    if options.background:
        cmd.append("--background")
    if options.quality_first:
        cmd.append("--quality-first")
    else:
        cmd += ["--adaptive-prebuffer", "--max-debt-seconds", "8", "--max-source-lag-seconds", "20" if clone else "8"]
    if options.output_id:
        cmd += ["--output-device", options.output_id]
    return cmd


def trace_path() -> Path:
    path = REPO_ROOT / ".local" / "runs" / "windows-ui"
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{uuid.uuid4().hex}.jsonl"


class LoadingStages:
    """Which models are still loading, from the pipeline's fixed start-up lines. The stages
    load together, so the status names every stage still pending rather than the last one
    that started."""

    ORDER = ("speech recognition", "translation", "voice")
    STARTS = (("starting the speech recognition worker", "speech recognition"),
              ("starting the translation worker", "translation"), ("starting Hy-SimulMT worker", "translation"),
              ("starting the Windows system voice", "voice"))
    READY = (("recognizer ready", "speech recognition"), ("translator ready", "translation"),
             ("Hy-SimulMT worker ready", "translation"), ("voice worker ready", "voice"),
             ("system voice ready", "voice"))

    def __init__(self) -> None:
        self.pending: set[str] = set()
        self.started = False
        # Stages that Automatic put on the CPU because other applications held the GPU.
        self.on_cpu: list[str] = []
        # Seconds one recognition takes, when the worker measured it as too slow for live speech.
        self.slow_recognition: float | None = None

    def update(self, message: str) -> bool:
        """True when `message` was a start-up line."""
        for prefix, stage in self.STARTS:
            if message.startswith(prefix):
                self.pending.add(stage)
                self.started = True
                return True
        if message.startswith("starting the") and "voice worker" in message:
            self.pending.add("voice")
            self.started = True
            return True
        for prefix, stage in self.READY:
            if message.startswith(prefix):
                self.pending.discard(stage)
                if "insufficient free GPU memory" in message and stage not in self.on_cpu:
                    self.on_cpu.append(stage)
                slow = re.search(r"slow recognition, ([0-9.]+) s per decode", message)
                if slow:
                    self.slow_recognition = float(slow.group(1))
                return True
        return False

    @property
    def warning(self) -> str | None:
        """Why a session that started may still lag. The ready line names the CPU fallback, but
        the live status replaced it at once, so a session fell behind with no visible reason."""
        names = [stage for stage in self.ORDER if stage in self.on_cpu]
        if not names:
            if self.slow_recognition is None:
                return None
            return (f"Speech recognition takes about {self.slow_recognition:.0f} s per phrase on this CPU, "
                    "so lines will lag or be skipped. Hy-SimulMT avoids this step")
        return (f"GPU busy: {' and '.join(names)} running on the CPU, so lines will lag. "
                "Close GPU-heavy apps or choose System voice, then restart")

    @property
    def text(self) -> str:
        names = [stage for stage in self.ORDER if stage in self.pending]
        if not names:
            return "Starting audio" if self.started else "Loading local models"
        if len(names) == 1:
            return f"Loading {names[0]} model"
        return "Loading " + ", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1] + " models"


def voice_progress_text(event: dict) -> str:
    if event.get("voice_status") == "ready":
        return "Voice prepared · Translation is running."
    if event.get("voice_status") == "preparing":
        return "Preparing the speaker's voice…"
    try:
        seconds = max(0.0, float(event.get("seconds", 0)))
        required = max(0.0, float(event.get("required_seconds", 3)))
    except (TypeError, ValueError):
        return "Waiting for clear speech to prepare a voice."
    reason = {
        "no_timing": "waiting for timed speech",
        "mixed_speakers": "waiting for one speaker at a time",
        "unlabeled": "waiting for a clear speaker match",
        "expired": "recognition is behind; waiting for a newer phrase",
        "not_voice": "isolated speech is unavailable; try turning off Keep music and effects",
        "quiet": "waiting for clearer audio",
        "clipped": "audio is clipped; lower the source volume",
        "too_long": "waiting for a shorter phrase",
        "too_short": "waiting for a longer phrase",
    }.get(event.get("reason"))
    status = f"Collecting voice sample: {seconds:.1f} / {required:.1f} seconds"
    return status + (f" · {reason}" if reason else "")


def diagnostic_message(line: str) -> str | None:
    """Recognize fixed diagnostics without displaying arbitrary model output or transcripts."""
    lower = line.lower()
    if any(s in lower for s in ("cuda out of memory", "cuda_error_out_of_memory", "cublas_status_alloc_failed")):
        return "GPU memory exhausted. Stop other GPU applications or select Automatic."
    if any(s in lower for s in ("could not load library cudnn", "cudnn_status", "cublas64_")):
        return "NVIDIA inference libraries failed to load. Check the CUDA runtime installation."
    if line.startswith("a2a-pipeline:"):
        message = line.removeprefix("a2a-pipeline:").strip()
        if message.startswith(("selected app changed", "RuntimeError: selected app changed", "source app exited")):
            return "The selected app closed or restarted. Press Refresh and choose the app again."
        if message.startswith(("no Windows voice for", "AdapterError: Windows speech")):
            return ("Windows speech is unavailable. Check the target voice in Settings > Time & language > "
                    "Speech or select Captions only.")
        if message.startswith(("capture stalled", "audio engine stopped", "no output device", "output device changed and")):
            return "Audio stopped. Check the playback device and source volume, then press Refresh and restart."
        for label in ("recognition", "translation", "voice worker", "separator", "language identifier"):
            if line.removeprefix("a2a-pipeline:").strip().startswith(label + " stopped"):
                return f"The {label} stopped unexpectedly. Try Automatic compute and check GPU memory."
    return None


class PipelineProcess:
    """Readers drain both pipes away from Tk. Events are bounded and carry no disk output."""

    def __init__(self, options: SessionOptions) -> None:
        self.events: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=512)
        self.last_failure: str | None = None
        self.process = subprocess.Popen(pipeline_command(options, trace_path()), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(REPO_ROOT),
                                        creationflags=0x08000000 if sys.platform == "win32" else 0)
        self._lock = threading.Lock()
        for stream, kind in ((self.process.stdout, "stdout"), (self.process.stderr, "stderr")):
            threading.Thread(target=self._read, args=(stream, kind), daemon=True).start()

    def _offer(self, kind: str, item: object) -> None:
        try:
            self.events.put_nowait((kind, item))
        except queue.Full:
            pass

    def _read(self, stream, kind: str) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if kind == "stdout":
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(event, dict) and (event.get("caption") or event.get("voice_status") or event.get("ev") in
                                                ("state.change", "fallback.enter", "fallback.exit", "error",
                                                 "input.level", "play.start")):
                    self._offer("event", event)
            else:
                # Model libraries print progress with carriage returns, sometimes sharing
                # a line with a later pipeline status, and a worker's partial progress line can
                # run straight into the pipeline's own ("...it/s]a2a-pipeline: translator
                # ready"). Do not lose the status in that output.
                for part in line.split("\r"):
                    status = part.find("a2a-pipeline:")
                    if status > 0:
                        part = part[status:]
                    diagnostic = diagnostic_message(part)
                    if diagnostic and (self.last_failure is None or diagnostic.startswith(("GPU memory", "NVIDIA"))):
                        self.last_failure = diagnostic
                    if part.startswith("a2a-pipeline:"):
                        self._offer("status", part.removeprefix("a2a-pipeline:").strip())

    def send(self, command: str) -> bool:
        if command not in ("stop", "original", "translated"):
            raise ValueError("unknown session control")
        with self._lock:
            if self.process.poll() is not None:
                return False
            try:
                self.process.stdin.write((command + "\n").encode("ascii"))
                self.process.stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                return False

    def stop(self) -> None:
        self.send("stop")

    def poll(self) -> int | None:
        return self.process.poll()
