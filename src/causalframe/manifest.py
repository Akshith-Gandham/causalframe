"""Run manifests: git SHA, dirty flag, data checksums, seeds."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


def file_sha256(path: str | Path) -> str:
    """SHA256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_result(
    path: str | Path,
    metrics: Mapping[str, Any],
    *,
    seeds: Iterable[int] = (),
    data_files: Iterable[str | Path] = (),
    config: Mapping[str, Any] | None = None,
    started: float | None = None,
) -> None:
    """Write `{manifest, metrics}` JSON. `dirty` ignores untracked files under results/."""
    status = [ln for ln in _git("status", "--porcelain").splitlines() if " results/" not in ln]
    manifest = {
        "git_sha": _git("rev-parse", "--short", "HEAD"),
        "dirty": bool(status),
        "config": dict(config or {}),
        "data_sha256": {str(f): file_sha256(f) for f in data_files},
        "seeds": list(seeds),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "wall_seconds": round(time.time() - started, 1) if started else None,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"manifest": manifest, "metrics": dict(metrics)}, f, indent=1)
