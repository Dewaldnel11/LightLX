"""Per-workspace Ask/Auto trust policy for the workbench agent service."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Literal

TrustMode = Literal["ask", "auto"]
Decision = Literal["allow", "deny", "confirm"]

READ_TOOLS = frozenset({
    "read_file",
    "list_dir",
    "glob",
    "grep",
    "fetch_url",
    "docs",
    "web_search",
    "brain_search",
})

MUTATING_TOOLS = frozenset({
    "write_file",
    "edit_file",
    "bash",
    "brain_write",
})

_DESTRUCTIVE_BASH = re.compile(
    r"(?:^|[;&|]\s*)(?:"
    r"sudo\b|"
    r"rm\s+-[^\s]*[rf]|"
    r"mkfs\b|"
    r"dd\s+if=|"
    r"git\s+reset\s+--hard\b|"
    r"git\s+clean\s+-[^\s]*[fd]|"
    r"git\s+push\b[^\n;&|]*(?:--force|-f)\b|"
    r"git\s+checkout\s+--\b|"
    r"find\b[^\n;&|]*\s-delete\b|"
    r"chmod\s+-[^\s]*R|"
    r"chown\b|"
    r"diskutil\b|"
    r"launchctl\b"
    r")|"
    r"(?:curl|wget)\b[^|;\n]*\|\s*(?:sudo\s+)?(?:sh|bash|zsh|python\d*)\b|"
    r">{1,2}\s*/(?!(?:tmp|private/tmp|dev/null)(?:/|$|\s))",
    re.I,
)

_SENSITIVE_PARTS = {".ssh", ".gnupg", ".aws", ".kube"}
_SENSITIVE_NAMES = {
    ".env",
    "credentials",
    "credentials.json",
    "id_rsa",
    "id_ed25519",
    "secrets.yaml",
    "secrets.yml",
}


def _canon_workspace(workspace) -> str:
    return str(Path(workspace or os.getcwd()).expanduser().resolve())


def _trust_path() -> str:
    from ..paths import get_state_dir

    return os.path.join(get_state_dir(), "trust.json")


def _load_store() -> dict:
    path = _trust_path()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_store(data: dict) -> None:
    path = _trust_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def get_trust(workspace) -> TrustMode:
    """Return persisted trust mode for a workspace (default ask)."""
    key = _canon_workspace(workspace)
    mode = (_load_store().get("workspaces") or {}).get(key, "ask")
    return "auto" if mode == "auto" else "ask"


def set_trust(workspace, mode: TrustMode) -> TrustMode:
    """Persist Ask/Auto trust for a canonical workspace path under the state root."""
    if mode not in ("ask", "auto"):
        raise ValueError(f"invalid trust mode: {mode!r}")
    key = _canon_workspace(workspace)
    store = _load_store()
    workspaces = dict(store.get("workspaces") or {})
    workspaces[key] = mode
    store["workspaces"] = workspaces
    _save_store(store)
    return mode


def _resolve_path(path, workspace) -> Path:
    p = Path(path or "").expanduser()
    if not p.is_absolute():
        p = Path(workspace) / p
    try:
        return p.resolve()
    except OSError:
        return p


def _in_workspace(path: Path, workspace: str) -> bool:
    ws = Path(workspace).expanduser().resolve()
    try:
        path.resolve().relative_to(ws)
        return True
    except (ValueError, OSError):
        return False


def _is_sensitive(path: Path) -> bool:
    parts = set(path.parts)
    if parts & _SENSITIVE_PARTS:
        return True
    name = path.name.lower()
    if name in _SENSITIVE_NAMES or name.endswith(".pem"):
        return True
    return False


def _target_path(tool_name: str, args: dict | None, workspace: str) -> Path | None:
    args = args or {}
    if tool_name == "bash":
        wd = args.get("workdir")
        if wd:
            return _resolve_path(wd, workspace)
        return Path(workspace).expanduser().resolve()
    for key in ("path", "file", "filename", "workdir", "dir", "directory", "destination", "target"):
        if args.get(key):
            return _resolve_path(args[key], workspace)
    return None


class TrustPolicy:
    """Canonical workspace-scoped Ask/Auto permission decisions."""

    def __init__(self, workspace, mode: TrustMode = "ask"):
        self.workspace = _canon_workspace(workspace)
        self.mode: TrustMode = "auto" if mode == "auto" else "ask"

    def decide(self, tool_name, args=None, *, workspace=None, mode=None) -> Decision:
        """Return allow | deny | confirm for a tool invocation."""
        ws = _canon_workspace(workspace) if workspace else self.workspace
        trust: TrustMode = mode if mode in ("ask", "auto") else self.mode
        name = (tool_name or "").strip()
        args = args or {}

        if name == "memory":
            action = (args.get("action") or "read").lower()
            if action in ("read", "list"):
                return "allow"
            name = "write_file"  # treat write like a mutation against memory path
            if not args.get("path"):
                args = {**args, "path": "MEMORY.md"}

        if name in READ_TOOLS:
            target = _target_path(name, args, ws)
            if target is None or _in_workspace(target, ws):
                return "allow"
            return "confirm" if trust == "auto" else "confirm"

        mutating = name in MUTATING_TOOLS or name in ("task",)
        if name.startswith("mcp_") or (name and name not in READ_TOOLS | MUTATING_TOOLS | {"task", "skill", "memory"}):
            # External / MCP / unknown: Ask always confirms mutations; Auto confirms sensitive.
            if trust == "ask":
                return "confirm"
            target = _target_path(name, args, ws)
            if target is not None and (not _in_workspace(target, ws) or _is_sensitive(target)):
                return "confirm"
            # Unknown MCP mutation surface — confirm purchases/deploy-like names.
            lower = name.lower()
            if any(s in lower for s in ("delete", "purchase", "deploy", "dns", "payment", "write", "update", "create")):
                return "confirm"
            return "allow"

        if name == "skill":
            return "allow"

        if not mutating:
            return "allow"

        target = _target_path(name, args, ws)
        if trust == "ask":
            return "confirm"

        # Auto
        if name == "bash":
            cmd = args.get("command") or ""
            if _DESTRUCTIVE_BASH.search(cmd):
                return "confirm"
            if target is not None and not _in_workspace(target, ws):
                return "confirm"
            return "allow"

        if target is None:
            return "confirm"
        if not _in_workspace(target, ws):
            return "confirm"
        if _is_sensitive(target):
            return "confirm"
        return "allow"
