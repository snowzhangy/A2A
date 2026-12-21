"""Read models/manifest.yaml with the C parser when PyYAML has it: about 10x faster than the
pure Python one, which held the desktop's UI thread for ~70 ms at every check."""

from __future__ import annotations

from pathlib import Path

import yaml

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_manifest(root: Path) -> dict:
    return yaml.load((root / "models" / "manifest.yaml").read_text(encoding="utf-8"), Loader=_LOADER)
