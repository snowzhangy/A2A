"""Explicitly register an existing, manifest-verified Hy model without copying it."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from .. import REPO_ROOT
from .base import AdapterError
from .manifest import load_manifest

MODEL_ID = "hy-simulmt-30b-a3b-q4km-gguf"
CONFIG = REPO_ROOT / ".local" / "hy-local.json"


@dataclass(frozen=True)
class HyLocalPaths:
    worker: Path
    model: Path


def _entry():
    doc = load_manifest(REPO_ROOT)
    entry = next((e for e in doc["entries"] if e["id"] == MODEL_ID), None)
    if not entry or not entry.get("enabled") or entry.get("status") not in ("verified", "qualified"):
        raise AdapterError("Hy-SimulMT is not enabled and verified in the manifest")
    artifact = next(f for f in entry["files"] if f["path"].endswith(".gguf"))
    return entry, artifact


def configure(model: Path, worker: Path, config: Path | None = None) -> HyLocalPaths:
    model, worker = model.resolve(), worker.resolve()
    if not model.is_file() or not worker.is_file():
        raise AdapterError("Hy-SimulMT needs an existing model and A2A protocol worker")
    entry, artifact = _entry()
    before = model.stat()
    if before.st_size != artifact["size"]:
        raise AdapterError("Hy-SimulMT model size does not match the manifest")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = model.stat()
    if digest != artifact["sha256"] or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise AdapterError("Hy-SimulMT model SHA-256 does not match the manifest or the file changed during verification")
    record = {"model_id": MODEL_ID, "revision": entry["upstream"]["revision"], "sha256": digest,
              "model": str(model), "worker": str(worker), "size": after.st_size, "mtime_ns": after.st_mtime_ns}
    config = config or CONFIG
    config.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=config.parent,
                                     prefix="hy-local-", suffix=".tmp", delete=False) as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(config)
    return HyLocalPaths(worker, model)


def load_setup(config: Path | None = None) -> HyLocalPaths:
    try:
        record = json.loads((config or CONFIG).read_text(encoding="utf-8"))
        entry, artifact = _entry()
        paths = HyLocalPaths(Path(record["worker"]), Path(record["model"]))
        stat = paths.model.stat()
        if (record["model_id"] != MODEL_ID or record["revision"] != entry["upstream"]["revision"]
                or record["sha256"] != artifact["sha256"] or record["size"] != artifact["size"]
                or stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]
                or not paths.worker.is_file()):
            raise ValueError("setup changed")
        return paths
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise AdapterError("Hy-SimulMT setup is missing or changed; register the model with "
                           "python -m a2a_runtime.models.hy_local --model GGUF --worker A2A_WORKER") from error


def available() -> bool:
    try:
        load_setup()
        return True
    except AdapterError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--worker", type=Path, default=REPO_ROOT / ".local/hy-simulmt/bin" /
                        ("hy-worker.exe" if sys.platform == "win32" else "hy-worker"))
    args = parser.parse_args()
    paths = configure(args.model, args.worker)
    print(f"Hy-SimulMT verified and configured: {paths.model}")


if __name__ == "__main__":
    main()
