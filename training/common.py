"""Shared helpers for training scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"


def load_params(path: Path = ROOT / "params.yaml") -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def git_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        import subprocess

        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def dvc_data_hash(path: Path = ROOT / "dvc.lock", stage: str = "prepare") -> str | None:
    """Hash of the prepared dataset from dvc.lock, so every MLflow run links to exact data."""
    if not path.exists():
        return None
    lock = yaml.safe_load(path.read_text())
    for out in lock.get("stages", {}).get(stage, {}).get("outs", []):
        return out.get("md5")
    return None
