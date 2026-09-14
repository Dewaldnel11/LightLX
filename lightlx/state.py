# Persistent state for LightLX — remembers recent models and preferences across
# sessions. Stored at ~/.lightlx/state.json (survives repo moves / reinstalls).

import json
import os
import tempfile

from .paths import get_state_dir

# Module globals — reassigned by lightlx.paths.configure().
STATE_DIR = get_state_dir()
STATE_FILE = os.path.join(STATE_DIR, "state.json")

DEFAULTS = {
    "recent_models": [],
    "recent_sources": [],
    "downloads": [],
    "prefs": {
        "think": False,
        "max_tokens": 512,
        "agent_max_tokens": 0,
        "temperature": 0.2,
        "ollama_url": "",
        "lmstudio_url": "",
        "lmstudio_api_key": "",
        "workspace": "",
        "brain.enabled": False,
        "brain.idle_seconds": 900,
        "brain.extract_model": "",
    },
}


def load_state() -> dict:
    try:
        with open(STATE_FILE) as f:
            s = json.load(f)
        return {
            "recent_models": list(s.get("recent_models", [])),
            "recent_sources": list(s.get("recent_sources", [])),
            "downloads": list(s.get("downloads", [])),
            "prefs": {**DEFAULTS["prefs"], **s.get("prefs", {})},
        }
    except Exception:
        return {
            "recent_models": [],
            "recent_sources": [],
            "downloads": [],
            "prefs": dict(DEFAULTS["prefs"]),
        }


def save_state(state: dict) -> None:
    """Atomic write: serialize to a temp file in STATE_DIR, fsync, then
    os.replace() over state.json so a crash mid-write can never leave a
    truncated file behind. Never raises — a failed save must not interrupt the user."""
    temp_path = None
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=STATE_DIR, prefix=".state.", suffix=".tmp",
            delete=False, encoding="utf-8",
        ) as tf:
            temp_path = tf.name
            json.dump(state, tf, indent=2)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(temp_path, STATE_FILE)
        temp_path = None
    except Exception:
        pass
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def add_recent(state: dict, path: str, keep: int = 6) -> None:
    rec = [p for p in state.get("recent_models", []) if p != path]
    rec.insert(0, path)
    state["recent_models"] = rec[:keep]


def add_recent_source(state: dict, kind: str, key: str, label: str = None, url: str = None, keep: int = 8) -> None:
    item = {"kind": kind, "key": key, "label": label or key}
    if url:
        item["url"] = url
    rec = [s for s in state.get("recent_sources", [])
           if not (s.get("kind") == kind and s.get("key") == key)]
    rec.insert(0, item)
    state["recent_sources"] = rec[:keep]
    if kind == "mlx":
        add_recent(state, key)
