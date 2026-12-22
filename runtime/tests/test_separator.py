"""RNNoise worker and delayed-bed integration, using only synthetic audio."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from a2a_runtime import REPO_ROOT
from a2a_runtime.core.types import SourceSpan
from a2a_runtime.media.background_bed import BackgroundBed

PYTHON = REPO_ROOT / "runtime" / "separator" / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
WORKER = REPO_ROOT / "runtime" / "a2a_runtime" / "workers" / "separator_worker.py"


def test_driver_restores_actor_into_held_bed(tmp_path):
    from types import SimpleNamespace

    from a2a_runtime.cli import parse
    from a2a_runtime.core import pipeline as p
    from a2a_runtime.driver import Driver
    from a2a_runtime.models.fixtures import DictionaryTranslator, NullRecognizer, ToneSynthesizer

    options = parse(["--input", "unused.wav", "--clock", "host", "--asr", "audio", "--mt", "hy-local",
                     "--tts", "clone", "--clone-fake", "--clone-mode", "xvector", "--background",
                     "--fluent", "--presentation-delay-ms", "4000", "--trace", str(tmp_path / "trace.jsonl")])
    driver = Driver(options, NullRecognizer(), DictionaryTranslator({}), ToneSynthesizer(),
                    separator=SimpleNamespace(latency_seconds=0.01))
    span = SourceSpan(0, 480)
    driver.voice_history.append(np.ones(480, dtype=np.float32) * 0.3)
    driver.bed.push(np.zeros(480, dtype=np.float32))
    driver.execute([p.RestoreOriginalVoice(span)])
    restored = driver.bed.drain(4 * 48_000)
    assert np.allclose(restored, 0.3) and driver.stats["voice_restored_units"] == 1
    driver.trace.close()


def test_bed_delay_and_original_voice_replacement():
    bed = BackgroundBed(delay_frames=960, max_hold_frames=2_000)
    bed.push(np.ones(960, dtype=np.float32) * 0.2)
    assert len(bed.drain(960)) == 0
    assert bed.replace(SourceSpan(0, 480), np.ones(480, dtype=np.float32)) == 480
    out = bed.drain(1_920)
    assert len(out) == 960
    assert np.allclose(out[:480], 1.0) and np.allclose(out[480:], 0.2)
    assert bed.replace(SourceSpan(0, 480), np.ones(480, dtype=np.float32)) == 0


def test_late_restoration_puts_the_rest_of_the_line_at_its_own_source_time():
    # The stall rule restores a long line after its start has left the bed. The voice is the
    # whole line's; the part that goes back must be the part that belongs there, not its start.
    bed = BackgroundBed(delay_frames=0, max_hold_frames=4_000)
    bed.push(np.zeros(960, dtype=np.float32))
    assert len(bed.drain(300)) == 300
    voice = np.arange(960, dtype=np.float32) / 960
    assert bed.replace(SourceSpan(0, 960), voice) == 660
    assert np.allclose(bed.drain(960), voice[300:])
    # A span that starts inside the bed and a voice shorter than its span are still bounded.
    bed.push(np.zeros(960, dtype=np.float32))
    assert bed.replace(SourceSpan(1_200, 1_800), np.ones(300, dtype=np.float32)) == 300
    out = bed.drain(1_920)
    assert np.allclose(out[240:540], 1.0) and np.allclose(out[:240], 0) and np.allclose(out[540:], 0)


def test_whisper_path_feeds_separator_and_buffers_partial_frames(tmp_path):
    from a2a_runtime.cli import parse
    from a2a_runtime.driver import Driver
    from a2a_runtime.models.fixtures import DictionaryTranslator, NullRecognizer, ToneSynthesizer

    class Separator:
        latency_seconds = 0
        failure = None

        def __init__(self):
            self.inputs = []

        def separate(self, samples):
            self.inputs.append(samples.copy())

        def drain(self):
            if not self.inputs:
                return []
            data, self.inputs = self.inputs, []
            return [(block, np.zeros_like(block)) for block in data]

    options = parse(["--input", "unused.wav", "--clock", "host", "--asr", "whisper", "--background",
                     "--trace", str(tmp_path / "trace.jsonl")])
    separator = Separator()
    driver = Driver(options, NullRecognizer(), DictionaryTranslator({}), ToneSynthesizer(), separator=separator)
    try:
        driver.step(np.full(240, 0.1, dtype=np.float32), 240)
        assert len(driver.voice_history) == 0
        driver.step(np.full(240, 0.2, dtype=np.float32), 240)
        voice = driver.voice_history_slice(SourceSpan(0, 480))
        assert voice is not None and np.allclose(voice[:240], 0.1) and np.allclose(voice[240:], 0.2)
        assert not driver.background_failed
    finally:
        driver.trace.close()


def test_gufo_reference_waits_for_the_separator_instead_of_losing_the_speaker(tmp_path):
    from types import SimpleNamespace

    from a2a_runtime.cli import parse
    from a2a_runtime.core import pipeline as p
    from a2a_runtime.core.types import SpeakerAssign, SpeakerID
    from a2a_runtime.driver import Driver
    from a2a_runtime.models.fixtures import DictionaryTranslator, NullRecognizer, ToneSynthesizer

    options = parse(["--input", "unused.wav", "--clock", "host", "--asr", "whisper", "--asr-device", "gufo",
                     "--tts", "clone", "--clone-fake", "--clone-mode", "xvector", "--background",
                     "--speakers", "auto", "--trace", str(tmp_path / "trace.jsonl")])
    output = []
    separator = SimpleNamespace(latency_seconds=0, separate=lambda _: None,
                                drain=lambda: [output.pop(0)] if output else [])
    driver = Driver(options, NullRecognizer(), DictionaryTranslator({}), ToneSynthesizer(),
                    separator=separator)
    plans = []
    driver.prepare_reference = plans.append
    span = SourceSpan(0, 3 * 48_000)
    speaker = SpeakerID("S1")
    label = SpeakerAssign(speaker, span)
    driver.history.append(np.full(span.count, 0.1, np.float32))
    try:
        driver.send(p.Arm())
        driver.send(p.ArmSucceeded())
        driver.send(p.Speaker(label))
        driver.note_speaker(label)
        driver.note_speaker(label)  # The same label cannot collect the reference twice.
        assert len(driver.isolated_references) == 1 and not plans
        assert not driver.stats.get("reference_rejected_not_voice")
        # A later driver iteration receives the separator's asynchronous output.
        driver.src_frames = span.end
        output.append((driver.history_slice(span), np.zeros(span.count, np.float32)))
        driver.step(np.zeros(480, np.float32), 480)
        assert not driver.isolated_references
        assert len(plans) == 1 and plans[0].speaker == speaker and plans[0].seconds == 3
        assert len(driver.reference_audio[speaker][span]) == span.count
    finally:
        driver.trace.close()


def test_isolated_reference_wait_is_bounded_and_expires(tmp_path):
    from types import SimpleNamespace

    from a2a_runtime.cli import parse
    from a2a_runtime.core.types import ASRHypothesis, SpeakerID
    from a2a_runtime.driver import Driver
    from a2a_runtime.models.fixtures import DictionaryTranslator, NullRecognizer, ToneSynthesizer

    options = parse(["--input", "unused.wav", "--clock", "host", "--asr", "audio", "--mt", "hy-local", "--tts", "clone",
                     "--clone-fake", "--clone-mode", "xvector", "--background",
                     "--trace", str(tmp_path / "trace.jsonl")])
    driver = Driver(options, NullRecognizer(), DictionaryTranslator({}), ToneSynthesizer(),
                    separator=SimpleNamespace(latency_seconds=0.01))
    speaker = SpeakerID("S1")
    try:
        h = ASRHypothesis(1, (), True, 48_000)
        for i in range(65):
            driver.offer_reference(h, SourceSpan(i * 480, i * 480 + 48_000), speaker)
        assert len(driver.isolated_references) == 64
        driver.now += 3_000_000_000
        driver.offer_isolated_references()
        assert not driver.isolated_references
        assert driver.stats["reference_rejected_not_voice"] == 65
    finally:
        driver.trace.close()


@pytest.mark.skipif(not PYTHON.exists(), reason="separator worker environment not installed")
def test_rnnoise_worker_streams_aligned_voice_and_bed():
    from a2a_runtime.workers.separator import RNNoiseSeparator

    separator = RNNoiseSeparator([str(PYTHON), str(WORKER)])
    try:
        t = np.arange(1_920, dtype=np.float32) / 48_000
        source = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        separator.separate(source)
        blocks = []
        for _ in range(100):
            blocks += separator.drain()
            if len(blocks) >= 4:
                break
            time.sleep(0.005)
        assert separator.failure is None
        assert len(blocks) == 4
        for voice, bed in blocks:
            assert voice.shape == bed.shape == (480,)
            assert np.isfinite(voice).all() and np.isfinite(bed).all()
            assert np.max(np.abs(voice)) <= 1 and np.max(np.abs(bed)) <= 1
        assert np.max(np.abs(blocks[0][0])) == 0
        # The voice and residual must reconstruct the same delayed source frame.
        # Comparing against the current frame masks a one-frame subtraction error.
        lag = round(separator.latency_seconds * 48_000)
        delayed = np.concatenate([np.zeros(lag, dtype=np.float32), source])
        for index, (voice, bed) in enumerate(blocks):
            assert np.allclose(voice + bed, delayed[index * 480:(index + 1) * 480], atol=1e-6)
        separator.reset()
    finally:
        separator.shutdown()


@pytest.mark.skipif(not PYTHON.exists(), reason="separator worker environment not installed")
def test_the_separator_starts_when_the_host_exports_its_own_python_home(tmp_path, monkeypatch):
    from a2a_runtime.workers.separator import RNNoiseSeparator

    monkeypatch.setenv("PYTHONHOME", str(tmp_path))
    separator = RNNoiseSeparator([str(PYTHON), str(WORKER)])
    try:
        assert separator.failure is None
    finally:
        separator.shutdown()


def synthetic_voice(seconds: float) -> np.ndarray:
    """Harmonics of a gliding pitch under two moving formants, in syllables."""
    t = np.arange(int(seconds * 48_000)) / 48_000
    pitch = 130 + 25 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / 48_000
    first, second = 550 + 200 * np.sin(2 * np.pi * 1.9 * t), 1_500 + 500 * np.sin(2 * np.pi * 1.3 * t)
    voice = np.zeros_like(t)
    for k in range(1, 30):
        f = k * pitch
        voice += (np.exp(-((f - first) / 200) ** 2) + 0.5 * np.exp(-((f - second) / 250) ** 2) + 0.05) * np.sin(k * phase)
    voice *= np.clip(np.sin(2 * np.pi * 3.5 * t) + 0.4, 0, 1)
    return (0.1 * voice / np.sqrt(np.mean(voice ** 2))).astype(np.float32)


@pytest.mark.skipif(not PYTHON.exists(), reason="separator worker environment not installed")
def test_the_voice_is_subtracted_at_the_delay_the_model_really_has():
    # A sum that reconstructs the source holds for any delay. Subtracting the voice at the
    # wrong time leaves it in the bed, louder than it was, under the translated speech.
    from a2a_runtime.workers.separator import RNNoiseSeparator

    source = synthetic_voice(4)
    separator = RNNoiseSeparator([str(PYTHON), str(WORKER)])
    try:
        for attempt in range(2):  # again after a device change resets the worker
            blocks = []
            for i in range(0, len(source), 960):
                separator.separate(source[i:i + 960])
                blocks += separator.drain()
                time.sleep(0.001)
            deadline = time.monotonic() + 10
            while len(blocks) < len(source) // 480 and time.monotonic() < deadline:
                blocks += separator.drain()
                time.sleep(0.005)
            assert separator.failure is None and len(blocks) == len(source) // 480
            voice = np.concatenate([block[0] for block in blocks])
            size = 2 * len(source)
            match = np.fft.irfft(np.fft.rfft(voice, size) * np.conj(np.fft.rfft(source, size)), size)
            measured = int(np.argmax(match[:4_800]))
            assert measured == round(separator.latency_seconds * 48_000), f"attempt {attempt}"
            separator.reset()
    finally:
        separator.shutdown()
