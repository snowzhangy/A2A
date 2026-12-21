"""External Hy installations require explicit verification and no model copies."""

import hashlib
import os

import pytest

from a2a_runtime.models import hy_local
from a2a_runtime.models.base import AdapterError


@pytest.fixture
def installation(monkeypatch, tmp_path):
    payload = b"synthetic GGUF fixture"
    model = tmp_path / "existing models" / "model.gguf"
    model.parent.mkdir()
    model.write_bytes(payload)
    worker = tmp_path / "hy-worker.exe"
    worker.write_bytes(b"synthetic worker; never executed")
    entry = {"upstream": {"revision": "synthetic-fixture"}}
    artifact = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    monkeypatch.setattr(hy_local, "_entry", lambda: (entry, artifact))
    return model, worker, tmp_path / "setup.json", entry


def test_external_model_is_reused_after_explicit_sha_verification(installation):
    model, worker, config, _ = installation
    paths = hy_local.configure(model, worker, config)
    assert paths.model == model and paths.worker == worker
    assert hy_local.load_setup(config) == paths
    assert list(model.parent.iterdir()) == [model]


def test_wrong_hash_never_registers_the_model(installation):
    model, worker, config, _ = installation
    model.write_bytes(b"X" * model.stat().st_size)
    with pytest.raises(AdapterError, match="SHA-256"):
        hy_local.configure(model, worker, config)
    assert not config.exists()


def test_modified_model_must_be_reverified(installation):
    model, worker, config, _ = installation
    hy_local.configure(model, worker, config)
    stat = model.stat()
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    with pytest.raises(AdapterError, match="missing or changed"):
        hy_local.load_setup(config)


def test_changed_provenance_or_missing_worker_blocks_capture(installation):
    model, worker, config, entry = installation
    hy_local.configure(model, worker, config)
    entry["upstream"]["revision"] = "different-synthetic-fixture"
    with pytest.raises(AdapterError, match="missing or changed"):
        hy_local.load_setup(config)
    entry["upstream"]["revision"] = "synthetic-fixture"
    worker.unlink()
    with pytest.raises(AdapterError, match="missing or changed"):
        hy_local.load_setup(config)
