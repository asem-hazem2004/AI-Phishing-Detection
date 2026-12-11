"""Resolve and publish the latest completed experiment."""

import json
import re
from pathlib import Path

from src.config import RESULTS_DIR

LOCAL_POINTER_NAME = "latest.local.json"


def read_latest_run(results_dir: Path = RESULTS_DIR) -> str:
    """Prefer the local experiment pointer, with the archived pointer as a fallback."""
    try:
        source = (results_dir / LOCAL_POINTER_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        source = (results_dir / "latest.json").read_text(encoding="utf-8")
    pointer = json.loads(source)
    if not isinstance(pointer, dict):
        raise ValueError("The experiment pointer is invalid.")
    run_id = pointer.get("run_id")
    if not isinstance(run_id, str) or re.fullmatch(r"[a-zA-Z0-9_-]+", run_id) is None:
        raise ValueError("The experiment identifier is invalid.")
    return run_id


def publish_latest_run(results_dir: Path, run_id: str) -> None:
    """Atomically point readers to a run after all of its outputs are written."""
    temporary_pointer = results_dir / f".latest-{run_id}.tmp"
    try:
        temporary_pointer.write_text(
            json.dumps({"run_id": run_id}, indent=2) + "\n", encoding="utf-8"
        )
        temporary_pointer.replace(results_dir / LOCAL_POINTER_NAME)
    finally:
        temporary_pointer.unlink(missing_ok=True)
