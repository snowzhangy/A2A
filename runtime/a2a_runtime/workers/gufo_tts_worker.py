"""Resident Gufo voice adapter; reference audio remains in memory."""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import threading
import time
import urllib.request

import numpy as np

from .gufo_worker import GufoRequests, GufoServer, wav_bytes
from .protocol import WorkerChannel


class VoiceCache:
    """Prepared references by voice key. The host releases a voice once its speaker is gone;
    past `limit` the least recently used one goes, so a new speaker is never refused."""

    def __init__(self, limit: int = 16) -> None:
        self.limit = limit
        self._voices: dict[str, tuple[str, str]] = {}

    def put(self, key: str, voice: tuple[str, str]) -> None:
        self._voices.pop(key, None)
        self._voices[key] = voice
        while len(self._voices) > self.limit:
            self._voices.pop(next(iter(self._voices)))

    def get(self, key: str) -> tuple[str, str]:
        voice = self._voices[key] = self._voices.pop(key)  # KeyError: not prepared
        return voice

    def release(self, key: str) -> None:
        self._voices.pop(key, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    parser.add_argument("--path", required=True)
    parser.add_argument("--wait-load", action="store_true")
    args = parser.parse_args()
    channel = WorkerChannel()
    pending = GufoRequests()
    server = None

    def read():
        while (frame := channel.receive()) is not None:
            try:
                pending.put(frame)
            except queue.Full:
                channel.send({"ev": "error", "id": frame[0].get("id"),
                              "voice": frame[0].get("voice"), "message": "Gufo request queue full"})
        if server is not None:
            server.close()
        os._exit(0)

    threading.Thread(target=read, daemon=True).start()
    try:
        if args.wait_load:
            while True:
                frame, _ = pending.get()
                if frame.get("op") == "load":
                    break
        start = time.monotonic()
        server = GufoServer(args.exe, "tts", args.path)
        server.ready()
        channel.send({"ev": "ready", "model": "qwen3-tts-12hz-1.7b-gufo", "load_s": time.monotonic() - start,
                      "warmup_s": 0, "streaming": True, "device": "gufo-gpu", "releases_voices": True})
        voices = VoiceCache()
        while True:
            request, payload = pending.get()
            op = request.get("op")
            if op == "prepare":
                voice = str(request["voice"])
                audio = base64.b64encode(wav_bytes(payload, 24000)).decode("ascii")
                voices.put(voice, ("data:audio/wav;base64," + audio, str(request.get("language", "English"))))
                channel.send({"ev": "prepared", "voice": voice})
            elif op == "release":
                voices.release(str(request["voice"]))
            elif op == "synth":
                job = int(request["id"])
                try:
                    audio, language = voices.get(str(request["voice"]))
                    body = json.dumps({"model": "a2a-tts", "voice": "voice-clone", "input": request["text"],
                                       "language": language, "response_format": "pcm", "reference_audio": audio,
                                       "voice_clone_mode": "speaker_embedding_only", "max_new_tokens": 300},
                                      ensure_ascii=False).encode("utf-8")
                    req = urllib.request.Request(server.url + "/v1/audio/speech", data=body,
                                                 headers={"Content-Type": "application/json"})
                    sample_count = 0
                    carry = b""
                    with server.opener.open(req, timeout=120) as response:
                        while block := response.read(8192):
                            if pending.canceled(job):
                                break
                            block = carry + block
                            if len(block) % 2:
                                block, carry = block[:-1], block[-1:]
                            else:
                                carry = b""
                            samples = np.frombuffer(block, dtype="<i2").astype("<f4") / 32768.0
                            sample_count += len(samples)
                            if len(samples):
                                channel.send({"ev": "chunk", "id": job}, samples.tobytes())
                    canceled = pending.canceled(job)
                    channel.send({"ev": "done", "id": job, "canceled": canceled,
                                  "native_s": sample_count / 24000, "audio_s": sample_count / 24000, "pace": 1,
                                  "delivery": "failed" if request.get("delivery") else "absent"})
                except Exception as error:
                    channel.send({"ev": "error", "id": job, "message": type(error).__name__})
                finally:
                    pending.finish(job)
    except Exception as error:
        channel.send({"ev": "error", "message": type(error).__name__ + ": " + str(error)})
    finally:
        if server is not None:
            server.close()


if __name__ == "__main__":
    main()
