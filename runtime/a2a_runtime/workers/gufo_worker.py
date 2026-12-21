"""Private Gufo-backed recognition/translation worker for AMD Strix Halo.

The host communicates over the usual bounded framed protocol. Gufo only listens on
loopback; captured audio and text are never written to files by this adapter.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np

from .protocol import WorkerChannel, WorkerRequests as GufoRequests


def wav_bytes(payload: bytes, rate: int = 16000) -> bytes:
    samples = np.frombuffer(payload, dtype="<f4")
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return out.getvalue()


def multipart(audio: bytes, language: str) -> tuple[bytes, str]:
    boundary = "a2a-" + uuid.uuid4().hex
    parts = []
    for name, value in (("model", "a2a-asr"), ("language", language), ("response_format", "json")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("ascii"))
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                 'Content-Type: audio/wav\r\n\r\n'.encode("ascii") + audio + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def instruction(source: str, target: str, request: dict) -> list[dict]:
    text = (f"You are a simultaneous interpreter. Translate the user's {source} speech into natural spoken {target}. "
            "Return only the translation of the final message: no notes, quotes, or explanations. "
            "Preserve meaning, negation, names, and numbers exactly. Earlier turns are context; never repeat them.")
    glossary = request.get("glossary", [])
    if glossary:
        text += " Terminology: " + "; ".join(f"{a} = {b}" for a, b in glossary)
    messages = [{"role": "system", "content": text}]
    for pair in request.get("context", [])[-4:]:
        messages.extend([{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}])
    messages.append({"role": "user", "content": request["text"]})
    return messages


class GufoServer:
    def __init__(self, exe: str, stage: str, path: str):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if stage == "asr":
            options = ["--served-model-name", "a2a-asr"]
        elif stage == "tts":
            options = ["--served-model-name", "a2a-tts", "--context", "2048"]
        else:
            options = ["--served-model-name", "a2a-mt", "--context", "2048", "--cache-ram-bytes", "off",
                       "--think", "off"]
        self.process = subprocess.Popen([exe, "serve", "--host", "127.0.0.1", "--port", str(port),
                                         "--log-level", "error", {"asr": "asr", "tts": "tts", "mt": "llm"}[stage],
                                         "--model", path, *options], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                        creationflags=0x08000000 if sys.platform == "win32" else 0)

    def ready(self, deadline: float = 300) -> None:
        end = time.monotonic() + deadline
        while time.monotonic() < end:
            if self.process.poll() is not None:
                raise RuntimeError("Gufo exited during model loading")
            try:
                with self.opener.open(self.url + "/health", timeout=1) as response:
                    if response.status == 200:
                        return
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.2)
        raise RuntimeError("Gufo model loading timed out")

    def post(self, path: str, data: bytes, content_type: str) -> dict:
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": content_type})
        with self.opener.open(req, timeout=120) as response:
            return json.loads(response.read(4 * 1024 * 1024))

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("asr", "mt"))
    parser.add_argument("--path", required=True)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--wait-load", action="store_true")
    args = parser.parse_args()
    channel = WorkerChannel()
    pending = GufoRequests()
    stopped = threading.Event()
    server = None

    def read():
        while (frame := channel.receive()) is not None:
            try:
                pending.put(frame)
            except queue.Full:
                channel.send({"ev": "error", "id": frame[0].get("id"), "message": "Gufo request queue full"})
        stopped.set()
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
        server = GufoServer(args.exe, args.stage, args.path)
        server.ready()
        if stopped.is_set():
            return
        if args.wait_load:
            channel.send({"ev": "sized"})
        channel.send({"ev": "ready", "device": "gufo-gpu", "note": "no word timestamps" if args.stage == "asr" else "Qwen3.8"})
        while True:
            request, payload = pending.get()
            if request.get("op") == "cancel":
                continue
            try:
                if args.stage == "asr":
                    body, content_type = multipart(wav_bytes(payload), args.source)
                    result = server.post("/v1/audio/transcriptions", body, content_type)
                    text = result.get("text", "").strip()
                    # Gufo does not expose word timestamps. The reducer marks this estimate.
                    channel.send({"ev": "result", "id": request["id"], "words": [{"text": text}] if text else []})
                else:
                    body = json.dumps({"model": "a2a-mt", "messages": instruction(args.source, args.target, request),
                                       "temperature": 0, "max_tokens": 128, "reasoning_effort": "none"},
                                      ensure_ascii=False).encode("utf-8")
                    result = server.post("/v1/chat/completions", body, "application/json")
                    choice = result["choices"][0]
                    channel.send({"ev": "result", "id": request["id"], "text": choice["message"]["content"],
                                  "complete": choice.get("finish_reason") != "length"})
            except Exception as error:
                channel.send({"ev": "error", "id": request.get("id"), "message": type(error).__name__})
            finally:
                pending.finish(request.get("id"))
    except Exception as error:
        channel.send({"ev": "error", "message": type(error).__name__ + ": " + str(error)})
    finally:
        if server is not None:
            server.close()


if __name__ == "__main__":
    main()
