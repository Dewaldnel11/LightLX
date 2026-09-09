# Configurable LightLX state root (default ~/.lightlx).

import os

_DEFAULT = os.path.expanduser("~/.lightlx")
_state_dir = _DEFAULT


def get_state_dir() -> str:
    return _state_dir


def configure(state_dir: str | None = None) -> None:
    global _state_dir
    _state_dir = os.path.expanduser(state_dir) if state_dir else _DEFAULT
    # refresh dependents
    from . import state
    from .agent import sessions
    from . import hub
    state.STATE_DIR = _state_dir
    state.STATE_FILE = os.path.join(_state_dir, "state.json")
    sessions.SESS_DIR = os.path.join(_state_dir, "sessions")
    hub.MODELS_DIR = os.path.join(_state_dir, "models")
