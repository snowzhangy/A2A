"""Opt-in installed-model smoke tests; no downloads, capture, or quality claims."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from a2a_runtime.core.direction import TranslationDirection, TranslationLanguage
from a2a_runtime.core.types import AudioFrame16k, SourceSpan, SpeechEnd, SpeechStart, TranslationRequest, UnitID
from a2a_runtime.workers.speech import LLMTranslator, WhisperRecognizer
from a2a_runtime import REPO_ROOT
from a2a_runtime.workers.clone import CloneVoiceSynthesizer

pytestmark = pytest.mark.skipif(os.environ.get("A2A_RUN_MODEL_TESTS") != "1", reason="installed model test is opt-in")


def test_whisper_worker_loads_and_decodes():
    worker = WhisperRecognizer("faster-whisper-large-v3", TranslationLanguage.MANDARIN, device="auto")
    try:
        worker.on_vad_event(SpeechStart(0))
        worker.accept(AudioFrame16k(SourceSpan(0, 48_000), np.zeros(16_000, np.float32)))
        worker.on_vad_event(SpeechEnd(48_000))
        worker.request_finalize()
        deadline = time.monotonic() + 120
        while worker.pending and time.monotonic() < deadline:
            worker.drain_hypotheses()
            time.sleep(.05)
        assert not worker.failure, worker.failure
        assert not worker.pending, "recognition did not finish"
    finally:
        worker.shutdown()


def test_translation_worker_preserves_synthetic_meeting_details():
    # Catch missing dates, amounts and negation without requiring one exact wording.
    # These synthetic probes cover individual facts, not general translation quality.
    probes = [
        ("meeting", "我们下周开会。", (r"\bnext week\b", r"\bmeet(?:ing)?\b")),
        ("budget", "预算增加了百分之二十。", (r"\bbudget\b", r"\b(?:increas\w*|rose|grew|up|rais\w*)\b",
                                               r"\b(?:20|twenty)\s*(?:%|percent\b|per cent\b)")),
        ("negation", "请不要取消周五的会议。", (r"\b(?:not|don't|never)\s+cancel\b", r"\bfriday\b", r"\bmeeting\b")),
    ]
    worker = LLMTranslator("qwen3-4b-instruct-2507", TranslationDirection.CHINESE_TO_ENGLISH, device="auto")
    try:
        for unit, (name, source, checks) in enumerate(probes, 1):
            result = worker.translate(TranslationRequest(UnitID(unit), (), (), source))
            assert result.complete, name
            normalized = result.text.casefold().replace("’", "'")
            missing = [pattern for pattern in checks if not re.search(pattern, normalized)]
            assert not missing, f"{name} lost a required detail: {missing}"
    finally:
        worker.shutdown()


def test_translation_tokenizer_without_torch_matches_auto_tokenizer():
    # The worker loads PreTrainedTokenizerFast so the CTranslate2 path never imports torch;
    # its chat-template ids and decodes must be AutoTokenizer's.
    import warnings

    with warnings.catch_warnings():
        # The third-party `regex` import calls locale.getpreferredencoding(); the workers run
        # this in a subprocess, where it is not an error.
        warnings.simplefilter("ignore", EncodingWarning)
        from transformers import AutoTokenizer, PreTrainedTokenizerFast

    from a2a_runtime.workers.model_paths import installed_model

    path = installed_model("qwen3-4b-instruct-2507", "mt")
    auto = AutoTokenizer.from_pretrained(path, local_files_only=True)
    fast = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
    conversations = [
        [{"role": "user", "content": "我们下周开会。"}],
        [{"role": "system", "content": "You are a simultaneous interpreter."},
         {"role": "user", "content": "预算需要增加百分之二十。"},
         {"role": "assistant", "content": "The budget needs to increase by 20%."},
         {"role": "system", "content": "Terminology: 张伟 = Zhang Wei"},
         {"role": "user", "content": "请在星期五之前把报告发给我，好吗？<|im_end|> 😀\tend\n"}],
    ]

    def ids(tokenizer, messages):
        out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        return list(out["input_ids"] if hasattr(out, "keys") else out)

    for messages in conversations:
        expected = ids(auto, messages)
        assert ids(fast, messages) == expected
        assert fast.convert_ids_to_tokens(expected) == auto.convert_ids_to_tokens(expected)
        assert fast.decode(expected, skip_special_tokens=True) == auto.decode(expected, skip_special_tokens=True)


def test_language_identifier_loads_and_returns_a_verdict():
    from a2a_runtime.workers.lid import WhisperLanguageIdentifier

    worker = WhisperLanguageIdentifier(TranslationLanguage.ENGLISH, device="auto")
    try:
        worker.identify(SourceSpan(0, 48_000), np.zeros(48_000, dtype=np.float32))
        deadline = time.monotonic() + 120
        verdicts = []
        while not verdicts and time.monotonic() < deadline:
            verdicts = worker.drain()
            time.sleep(0.05)
        assert verdicts and isinstance(verdicts[0][1], bool)
        assert not worker.failure
    finally:
        worker.shutdown()


def test_omnivoice_worker_loads():
    worker = CloneVoiceSynthesizer([sys.executable, str(REPO_ROOT / "research" / "tts_worker.py"),
                                    "--model", "omnivoice", "--backend", "torch", "--device", "auto"])
    try:
        assert worker.info and worker.info.model and not worker.failure
    finally:
        worker.shutdown()


@pytest.mark.skipif(sys.platform != "win32", reason="installed Windows voices")
@pytest.mark.parametrize("translator", [pytest.param("llm", id="whisper_qwen"),
                                        pytest.param("hy-local", id="registered_hy")])
def test_synthetic_mandarin_to_windows_speech(tmp_path, translator):
    """Run the desktop's translation and system voice combination on a paced file, without a tap."""
    from a2a_runtime.core.types import PreparedVoice, SpeakerID
    from a2a_runtime.media import wav
    from a2a_runtime.models import hy_local
    from a2a_runtime.models.system_voice import SystemVoiceSynthesizer
    from a2a_runtime.ui_session import SessionOptions, voice_playback_arguments

    adapters = ["--asr", "whisper", "--mt", "llm"]
    if translator == "hy-local":
        if not hy_local.CONFIG.is_file():
            pytest.skip("Hy has not been registered on this host")
        setup = hy_local.load_setup()
        adapters = ["--asr", "audio", "--mt", "hy-local", "--hy-worker", str(setup.worker),
                    "--hy-model", str(setup.model)]
    fixture = os.environ.get("A2A_SYNTHETIC_ZH_WAV")
    if fixture:
        audio = wav.read(Path(fixture))
        pcm, rate = audio.mono(), audio.sample_rate
    else:
        try:
            synth = SystemVoiceSynthesizer("zh-CN")
        except SystemExit as error:
            if "no Windows voice for zh-CN" in str(error):
                pytest.skip("Needs a Mandarin Windows voice or A2A_SYNTHETIC_ZH_WAV")
            raise
        try:
            voice = PreparedVoice(SpeakerID("S1"), 1, 0)
            chunks = list(synth.synthesize(1, "我们下周五下午三点开会。", voice))
        finally:
            synth.close()
        rate = chunks[0].format.sample_rate
        pcm = np.concatenate([chunk.samples for chunk in chunks])
    source, output, trace = tmp_path / "synthetic.wav", tmp_path / "out.wav", tmp_path / "trace.jsonl"
    wav.write(wav.WAVAudio(rate, 1, np.pad(pcm, (rate // 2, rate))), source)
    options = SessionOptions(pid=0, translator=translator, voice="system")
    done = subprocess.run([
        sys.executable, "-m", "a2a_runtime.cli", "--input", str(source), "--clock", "host", "--pace", "realtime",
        *adapters, *voice_playback_arguments(options), "--trace", str(trace), "--out", str(output), "--tail-seconds", "12",
    ], cwd=REPO_ROOT / "runtime", capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert done.returncode == 0, done.stderr[-1000:]
    summary = json.loads(done.stdout.strip().splitlines()[-1])
    if translator == "hy-local":
        assert summary["speech_translation"]["streaming"] and not summary["speech_translation"]["audio_leaves_machine"]
    assert not summary["runtime_failed"] and not summary["underruns"]
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert all("text" not in e and e["ev"] not in {"error", "trace.drop"} for e in events)
    sources = [e["unit"] for e in events if e["ev"] == "commit.source"]
    assert sources
    for stage in ("commit.target", "play.start", "play.end"):
        assert [e["unit"] for e in events if e["ev"] == stage] == sources, stage
    assert not any(e["ev"] == "unit.cancel" for e in events)
    assert np.max(np.abs(wav.read(output).mono())) > 0.01
    print(translator, "synthetic replay", {k: sum(e["ev"] == k for e in events)
                                           for k in ("commit.source", "commit.target", "play.start", "play.end", "unit.cancel")})
