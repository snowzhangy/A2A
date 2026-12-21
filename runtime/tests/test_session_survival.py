"""One failure or one passing character must not cost the session or a lead's voice.
Fakes and the dependency-free voice worker; no devices, models or participant audio."""

import queue
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from a2a_runtime import REPO_ROOT
from a2a_runtime.core.types import PreparedVoice, ReferenceQuality, SourceSpan, SpeakerID, VoiceProfile
from a2a_runtime.models.base import AdapterError
from a2a_runtime.workers.clone import CloneVoiceSynthesizer
from a2a_runtime.workers.dual_clone import DualCloneVoiceSynthesizer
from a2a_runtime.workers.gufo_tts_worker import VoiceCache

VOICE_WORKER = [sys.executable, str(REPO_ROOT / "research" / "tts_worker.py"), "--fake", "--model", "omnivoice"]


def profile(name: str) -> VoiceProfile:
    t = np.arange(24_000 * 2, dtype=np.float32) / 24_000
    return VoiceProfile(SpeakerID(name), 1, (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), "reference",
                        24_000, 1, ReferenceQuality(2.0, float("nan"), 0, False))


def host(tmp_path, *flags, synthesizer=None, separator=None, lid=None):
    from a2a_runtime.cli import parse
    from a2a_runtime.driver import Driver
    from a2a_runtime.models.fixtures import DictionaryTranslator, NullRecognizer, ToneSynthesizer

    options = parse(["--input", "unused.wav", "--clock", "host", "--tts", "clone", "--clone-fake",
                     "--clone-mode", "xvector", "--trace", str(tmp_path / "trace.jsonl"), *flags])
    return Driver(options, NullRecognizer(), DictionaryTranslator({}), synthesizer or ToneSynthesizer(),
                  separator=separator, lid=lid)


@pytest.fixture(scope="module")
def voices():
    synthesizer = CloneVoiceSynthesizer(VOICE_WORKER, ready_timeout=30)
    yield synthesizer
    synthesizer.shutdown()


def speak(synthesizer, unit: int, voice: PreparedVoice) -> int:
    return sum(chunk.frames for chunk in synthesizer.synthesize(unit, "Hello there.", voice))


def test_a_lead_in_use_outlives_more_passing_voices_than_the_worker_keeps(voices):
    lead = voices.prepare(profile("lead"))
    for i in range(12):
        voices.prepare(profile(f"passing{i}"))
        assert speak(voices, i, lead) > 0


def test_released_voices_free_their_place_for_a_lead_who_stays_silent(voices):
    assert voices.info.releases_voices
    lead = voices.prepare(profile("silent-lead"))
    for i in range(12):
        passing = voices.prepare(profile(f"extra{i}"))
        stream = voices.synthesize(100 + i, "Bye.", passing)
        voices.release(passing)  # a line already sent still speaks
        assert sum(chunk.frames for chunk in stream) > 0
    assert speak(voices, 200, lead) > 0
    with pytest.raises(AdapterError):
        speak(voices, 201, passing)


def test_a_worker_without_release_support_never_receives_one():
    sent = []
    old = CloneVoiceSynthesizer.__new__(CloneVoiceSynthesizer)
    old._worker = SimpleNamespace(send=lambda header, *_: sent.append(header) or True)
    old.info = SimpleNamespace(releases_voices=False)
    old.release(PreparedVoice(SpeakerID("S2"), 1, 1))
    assert sent == []
    old.info = SimpleNamespace(releases_voices=True)
    pair = DualCloneVoiceSynthesizer.__new__(DualCloneVoiceSynthesizer)
    pair._workers = [old, old]
    pair.release(PreparedVoice(SpeakerID("S2"), 1, 1))
    assert sent == [{"op": "release", "voice": "S2/1"}] * 2


def test_gufo_voices_evict_the_least_recently_used_instead_of_refusing_new_ones():
    cache = VoiceCache(limit=2)
    cache.put("S1/1", ("a", "English"))
    cache.put("S2/1", ("b", "English"))
    assert cache.get("S1/1") == ("a", "English")
    cache.put("S3/1", ("c", "English"))
    assert cache.get("S1/1")[0] == "a" and cache.get("S3/1")[0] == "c"
    with pytest.raises(KeyError):
        cache.get("S2/1")
    cache.release("S3/1")
    cache.release("S3/1")
    cache.put("S4/1", ("d", "English"))
    assert cache.get("S1/1")[0] == "a"


def fake_voice():
    synthesizer = CloneVoiceSynthesizer.__new__(CloneVoiceSynthesizer)
    synthesizer._failure, synthesizer._next_id = None, 0
    synthesizer._lock = threading.Lock()
    synthesizer._streams, synthesizer._units, synthesizer._stats = {}, {}, {}
    synthesizer._prepares, synthesizer._ready = {}, threading.Event()
    sent = []
    synthesizer._worker = SimpleNamespace(send=lambda header, *_: sent.append(header["op"]) or True)
    return synthesizer, sent


def test_cancel_wakes_the_waiting_consumer_and_forgets_the_unit():
    synthesizer, sent = fake_voice()
    stream = synthesizer.synthesize(7, "Hello", PreparedVoice(SpeakerID("S1"), 1, 1))
    consumer = threading.Thread(target=lambda: list(stream), daemon=True)
    consumer.start()
    stream.cancel()
    consumer.join(2)
    assert not consumer.is_alive()
    stream.cancel()
    assert sent == ["synth", "cancel"] and not synthesizer._units and not synthesizer._streams
    # The worker can finish a take before it reads the cancel. That is not a completed unit.
    synthesizer._on_event({"ev": "done", "id": stream.id, "canceled": False}, b"")
    assert synthesizer.take_stats(7) is None


@pytest.mark.parametrize("terminal", ["cancel", "done", "overflow", "error", "exit"])
def test_full_voice_stream_cannot_block_the_worker_reader_or_leak_audio(terminal):
    synthesizer, _ = fake_voice()
    stream = synthesizer.synthesize(7, "Hello", PreparedVoice(SpeakerID("S1"), 1, 1))
    chunk = {"ev": "chunk", "id": stream.id}
    audio = np.zeros(24, np.float32).tobytes()
    for _ in range(512):
        synthesizer._on_event(chunk, audio)

    def finish():
        if terminal == "cancel":
            stream.cancel()
        elif terminal == "overflow":
            synthesizer._on_event(chunk, audio)
        elif terminal == "exit":
            synthesizer._on_exit("worker died")
        else:
            synthesizer._on_event({"ev": terminal, "id": stream.id}, b"")

    reader = threading.Thread(target=finish, daemon=True)
    reader.start()
    reader.join(1)
    assert not reader.is_alive() and not synthesizer._units and not synthesizer._streams
    if terminal == "cancel":
        assert next(iter(stream), None) is None
    elif terminal == "done":
        assert len(list(stream)) == 512
    else:
        with pytest.raises(AdapterError):
            list(stream)
    assert (synthesizer.take_stats(7) is not None) == (terminal == "done")


def test_second_lane_startup_failure_shuts_down_the_first(monkeypatch):
    from a2a_runtime.workers import dual_clone

    started, stopped = [], []

    def start(*args, **kwargs):
        if started:
            raise AdapterError("startup canceled")
        started.append(1)
        return SimpleNamespace(shutdown=lambda: stopped.append(1))

    monkeypatch.setattr(dual_clone, "CloneVoiceSynthesizer", start)
    with pytest.raises(AdapterError, match="startup canceled"):
        DualCloneVoiceSynthesizer(["fake"])
    assert stopped == started == [1]


def test_recycled_speakers_release_their_voice_but_the_default_speaker_stays(tmp_path):
    released = []
    synthesizer = SimpleNamespace(release=lambda voice: released.append(voice.speaker_id.raw_value))
    driver = host(tmp_path, "--asr", "whisper", "--speakers", "auto", synthesizer=synthesizer)
    try:
        for name in ("S1", "S2", "S3"):
            voice = PreparedVoice(SpeakerID(name), 1, 1)
            driver.prepared_voices[f"{name}/1"] = voice
            driver.prepared_lane_voices[f"{name}/1"] = [voice]
            driver.reference_audio[SpeakerID(name)] = {}
        driver.release_voice(SpeakerID("S1"))
        driver.release_voice(SpeakerID("S3"))
        assert released == ["S3"] and sorted(driver.prepared_voices) == ["S1/1", "S2/1"]
        assert sorted(driver.prepared_lane_voices) == ["S1/1", "S2/1"] and SpeakerID("S3") not in driver.reference_audio
        # A voice that was still being prepared when its speaker was recycled goes as soon as it is ready.
        driver.preparing_reference = True
        late = PreparedVoice(SpeakerID("S3"), 1, 1)
        driver.deliver(("prepared", late, 3.0, 1_000_000, [late]))
        assert released == ["S3", "S3"] and "S3/1" not in driver.prepared_voices and not driver.preparing_reference
        assert driver.pipeline.profile_version(late.speaker_id) is None and not driver.profile_log
        driver.memory_preparing.add(late.speaker_id)
        driver.deliver(("remembered_ready", late, 3.0, 1_000_000, [late]))
        assert released == ["S3"] * 3 and not driver.memory_preparing and not driver.memory_reused
        driver.deliver(("prepare_failed", late.speaker_id, 1, "failure"))
        assert late.speaker_id not in driver.reference_policies
    finally:
        driver.trace.close()


def test_the_tracker_reports_each_recycled_speaker_once():
    from a2a_runtime.models.speaker_tracking import TrackerConfig, VoiceprintSpeakerTracker

    class Print:
        voiced_frames = 200

        def copy(self):
            return self

        def cap(self, _):
            pass

    second = 48_000
    tracker = VoiceprintSpeakerTracker(TrackerConfig(max_speakers=2))
    tracker._add(Print(), 3 * second)
    tracker._add(Print(), 6 * second)
    assert tracker.take_recycled() == []
    assert tracker._add(Print(), 40 * second) == SpeakerID("S3")
    assert tracker.take_recycled() == [SpeakerID("S1")] and tracker.take_recycled() == []


@pytest.mark.parametrize("failing", [True, False])
def test_language_identification_falling_behind_costs_the_check_not_the_session(tmp_path, failing):
    asked = []

    def identify(span, _voice):
        asked.append(span)
        if failing:
            raise AdapterError("language identification queue is full")

    separator = SimpleNamespace(latency_seconds=0, separate=lambda _: None, drain=lambda: [])
    driver = host(tmp_path, "--asr", "audio", "--mt", "hy-local", "--background", "--fluent",
                  "--presentation-delay-ms", "4000", separator=separator,
                  lid=SimpleNamespace(identify=identify, drain=lambda: []))
    try:
        assert driver.restores_voice
        span = SourceSpan(0, 480)
        driver.voice_history.append(np.zeros(480, np.float32))
        driver.process_separation = lambda _: [span]
        driver.feed_hy = lambda _: None
        driver.step(np.zeros(480, np.float32), 480)
        assert asked == [span] and driver.stats.get("lid_failed", 0) == int(failing)
        assert not driver.runtime_failed and not driver.background_failed
    finally:
        driver.trace.close()


def test_a_device_change_after_the_separator_died_ends_the_session_cleanly(tmp_path):
    def reset():
        raise AdapterError("separator input closed")

    separator = SimpleNamespace(latency_seconds=0, reset=reset, separate=lambda _: None, drain=lambda: [],
                                failure="worker exited")
    driver = host(tmp_path, "--asr", "whisper", "--background", separator=separator)
    reasons = queue.SimpleQueue()
    reasons.put("output device changed")
    driver.live = SimpleNamespace(take_discontinuity=lambda: None if reasons.empty() else reasons.get())
    try:
        driver.step(np.zeros(480, np.float32), 480)
        assert driver.background_failed and driver.runtime_failed
    finally:
        driver.live = None
        driver.trace.close()


def test_pause_drains_late_recognition_without_fabricating_more_audio(tmp_path):
    from a2a_runtime.core import pipeline as p
    from a2a_runtime.core.types import ASRHypothesis, ASRToken, SpeechStart

    driver = host(tmp_path, "--asr", "whisper")
    try:
        driver.pause_flushed = True
        driver.src_frames = 48_000
        driver.speech_evidence.process(SpeechStart(0))
        driver.speech_evidence.advance(driver.src_frames)
        final = ASRHypothesis(1, (ASRToken("好", SourceSpan(0, 24_000)),), True, 48_000)
        ready = [final]
        driver.recognizer.drain_hypotheses = lambda: [ready.pop()] if ready else []
        driver.recognizer.accept = lambda _: pytest.fail("pause fed new audio")
        sent = []
        driver.send = sent.append
        driver.idle_step(960)
        driver.recognizer.failure = "exited"
        driver.idle_step(960)
        assert [e for e in sent if isinstance(e, p.Hypothesis)] == [p.Hypothesis(final)]
        assert driver.src_frames == 48_000 and driver.runtime_failed
    finally:
        driver.trace.close()


def test_pause_drains_delayed_voice_and_language_results(tmp_path):
    from a2a_runtime.core import pipeline as p

    span = SourceSpan(0, 480)
    block = np.ones(span.count, np.float32)
    separator = SimpleNamespace(latency_seconds=0, drain=lambda: [(block, block * 0)])
    driver = host(tmp_path, "--asr", "audio", "--mt", "hy-local", "--background", "--fluent",
                  "--presentation-delay-ms", "4000", separator=separator,
                  lid=SimpleNamespace(drain=lambda: [(span, True)]))
    try:
        driver.src_frames = span.end
        driver.pause_flushed = True
        sent = []
        driver.send = sent.append
        driver.idle_step(960)
        assert np.array_equal(driver.voice_history_slice(span), block)
        assert p.SourceLanguage(span, True) in sent
        assert driver.src_frames == span.end and not driver.background_failed
    finally:
        driver.trace.close()


def test_output_change_rearms_existing_voices_and_aligns_the_first_new_block(tmp_path):
    from a2a_runtime.core import pipeline as p

    output = []
    separator = SimpleNamespace(latency_seconds=0.01, reset=output.clear,
                                separate=lambda audio: output.append((audio, audio * 0)),
                                drain=lambda: [output.pop()] if output else [])
    driver = host(tmp_path, "--asr", "whisper", "--background", "--speakers", "auto", separator=separator)
    try:
        driver.send(p.Arm())
        driver.send(p.ArmSucceeded())
        driver.src_frames = 48_000
        for name in ("S1", "S2"):
            speaker = SpeakerID(name)
            driver.known_speakers.add(speaker)
            driver.deliver(("prepared", PreparedVoice(speaker, 1, 1), 3.0, 100))
        driver.live = SimpleNamespace(take_discontinuity=lambda: "output device changed")
        first = np.concatenate((np.zeros(480, np.float32), np.full(480, 0.2, np.float32)))
        driver.step(first, len(first))
        assert all(driver.pipeline.profile_version(s) == 1 for s in driver.known_speakers)
        assert np.array_equal(driver.voice_history_slice(SourceSpan(48_000, 48_480)), first[480:])
        assert driver.bed.received == driver.voice_history.end == 48_480
    finally:
        driver.trace.close()
