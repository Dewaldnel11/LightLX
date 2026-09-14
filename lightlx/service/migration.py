"""Idempotent migration from the terminal-era ~/.lightlx state root."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path


def _validate_migrated(dst: Path) -> dict:
    validation = {"state": False, "sessions": 0, "invalid_sessions": 0, "missing_model_paths": []}
    state_file = dst / "state.json"
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            validation["state"] = isinstance(state, dict)
            for path in (state.get("recent_models") or []):
                if not Path(str(path)).expanduser().exists():
                    validation["missing_model_paths"].append(str(path))
        except (OSError, json.JSONDecodeError):
            validation["state"] = False
    sessions = dst / "sessions"
    if sessions.is_dir():
        for record in sessions.glob("*.json"):
            try:
                value = json.loads(record.read_text(encoding="utf-8"))
                if not isinstance(value, dict):
                    raise ValueError("session is not an object")
                validation["sessions"] += 1
            except (OSError, json.JSONDecodeError, ValueError):
                validation["invalid_sessions"] += 1
    return validation


def inspect_legacy_state(source: str | os.PathLike | None = None, destination: str | os.PathLike | None = None) -> dict:
    """Describe whether legacy state can be migrated without changing either root."""
    from ..paths import get_state_dir

    src = Path(source or Path.home() / ".lightlx").expanduser().resolve()
    dst = Path(destination or get_state_dir()).expanduser().resolve()
    marker = dst / "migration.json"
    if not src.exists() or src == dst:
        return {"status": "not_needed", "source": str(src), "destination": str(dst)}
    if marker.exists():
        try:
            return {**json.loads(marker.read_text(encoding="utf-8")), "status": "already_migrated"}
        except (OSError, json.JSONDecodeError):
            return {"status": "already_migrated", "source": str(src), "destination": str(dst)}
    return {
        "status": "available",
        "source": str(src),
        "destination": str(dst),
        "items": [name for name in ("state.json", "trust.json", "sessions", "memory", "brain", "skills", "mcp.json") if (src / name).exists()],
    }


def migrate_legacy_state(source: str | os.PathLike | None = None, destination: str | os.PathLike | None = None) -> dict:
    from ..paths import get_state_dir

    src = Path(source or Path.home() / ".lightlx").expanduser().resolve()
    dst = Path(destination or get_state_dir()).expanduser().resolve()
    marker = dst / "migration.json"
    if not src.exists() or src == dst:
        return {"status": "not_needed", "source": str(src), "destination": str(dst)}
    if marker.exists():
        try:
            return {**json.loads(marker.read_text(encoding="utf-8")), "status": "already_migrated"}
        except (OSError, json.JSONDecodeError):
            return {"status": "already_migrated", "source": str(src), "destination": str(dst)}

    dst.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = src.parent / f"{src.name}.backup-{stamp}"
    shutil.copytree(src, backup, dirs_exist_ok=False)
    copied: list[str] = []
    # Sessions are deliberately copied as a directory so the Workbench can
    # restore the last conversation without importing terminal UI code.
    for name in ("state.json", "trust.json", "sessions", "memory", "brain", "skills", "mcp.json"):
        source_path = src / name
        if not source_path.exists():
            continue
        target = dst / name
        if source_path.is_dir():
            shutil.copytree(source_path, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source_path, target)
        copied.append(name)
    result = {"status": "migrated", "source": str(src), "destination": str(dst), "backup": str(backup), "copied": copied, "validation": _validate_migrated(dst)}
    marker.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
