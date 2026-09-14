"""Non-interactive model/session catalog for the workbench worker."""

import json
import os
import shutil
from pathlib import Path

from ..agent import sessions as session_store
from ..agent.discover import iter_recents, list_connect_kinds, remote_ui_enabled
from ..agent.providers import (
    DEFAULT_LMSTUDIO,
    DEFAULT_OLLAMA,
    probe_lmstudio,
    probe_ollama,
)
from ..inference.model_dir import is_model_dir


def list_model_sources(state, *, remote=None):
    """Return connect kinds and recent sources as structured rows (no prompts)."""
    state = state or {}
    if remote is None:
        remote = remote_ui_enabled()
    rows = []
    for s in iter_recents(state, is_model_dir, remote=remote):
        row = dict(s)
        row.setdefault("role", "recent")
        rows.append(row)
    for kind in list_connect_kinds(remote=remote):
        rows.append({"kind": kind, "role": "connect"})
    return rows


def list_sessions(*, limit=20, one_per_project=True):
    """List saved sessions as plain dicts."""
    return session_store.list_sessions(limit, one_per_project=one_per_project)


def probe_source(kind, **opts):
    """Probe a remote backend without prompting. Returns a JSON-friendly dict."""
    kind = (kind or "").strip().lower()
    if kind == "ollama":
        url = opts.get("url") or DEFAULT_OLLAMA
        info = probe_ollama(url)
        if not info:
            return {"kind": "ollama", "ok": False, "url": url, "models": [], "loaded": []}
        return {
            "kind": "ollama",
            "ok": True,
            "url": info.get("url") or url,
            "models": list(info.get("models") or []),
            "listed": list(info.get("listed") or []),
            "loaded": list(info.get("loaded") or []),
        }
    if kind in ("lmstudio", "lm_studio", "lms"):
        url = opts.get("url") or DEFAULT_LMSTUDIO
        key = opts.get("api_key")
        info = probe_lmstudio(url, api_key=key)
        if not info:
            return {"kind": "lmstudio", "ok": False, "url": url, "models": [], "loaded": []}
        return {
            "kind": "lmstudio",
            "ok": True,
            "url": info.get("url") or url,
            "models": list(info.get("models") or []),
            "listed": list(info.get("listed") or []),
            "loaded": list(info.get("loaded") or []),
            "auth_required": bool(info.get("auth_required")),
        }
    if kind in ("openai", "custom", "openai_compatible"):
        url = (opts.get("url") or "").rstrip("/")
        from ..agent.providers import probe

        if not url:
            return {"kind": "openai", "ok": False, "url": "", "models": []}
        if "://" not in url:
            url = "http://" + url
        r = probe(url.rstrip("/") + "/v1/models", api_key=opts.get("api_key"))
        models = []
        if r.get("ok"):
            for m in ((r.get("data") or {}).get("data") or []):
                mid = m.get("id") if isinstance(m, dict) else None
                if mid:
                    models.append(mid)
        return {
            "kind": "openai",
            "ok": bool(r.get("ok")),
            "url": url,
            "models": models,
            "auth_required": bool(r.get("auth_required")),
        }
    if kind == "mlx":
        raw_path = opts.get("path") or opts.get("url")
        if not raw_path:
            return {"kind": "mlx", "ok": True, "status": "needs_setup", "models": []}
        path = Path(str(raw_path)).expanduser().resolve()
        if not is_model_dir(str(path)):
            return {
                "kind": "mlx",
                "ok": False,
                "status": "incompatible",
                "path": str(path),
                "error": "Choose a folder containing config.json and safetensors weights.",
            }
        try:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {
                "kind": "mlx",
                "ok": False,
                "status": "incompatible",
                "path": str(path),
                "error": f"Could not read config.json: {exc}",
            }
        weight_bytes = sum(file.stat().st_size for file in path.glob("*.safetensors"))
        from ..hub import FIT_RATIO, total_ram_bytes

        memory_bytes = total_ram_bytes()
        memory_fit = bool(weight_bytes and weight_bytes < FIT_RATIO * memory_bytes)
        architecture = config.get("model_type") or (config.get("architectures") or ["unknown"])[0]
        if memory_fit:
            mode = "resident"
        elif architecture == "glm_moe_dsa":
            mode = "glm_streaming"
        else:
            mode = "generic_streaming"
        quantization = config.get("quantization") or config.get("quantization_config") or {}
        bits = quantization.get("bits") if isinstance(quantization, dict) else None
        generation = {}
        generation_path = path / "generation_config.json"
        if generation_path.exists():
            try:
                generation = json.loads(generation_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                generation = {}
        try:
            disk_available = shutil.disk_usage(path).free
        except OSError:
            disk_available = 0
        return {
            "kind": "mlx",
            "ok": True,
            "status": "ready",
            "path": str(path),
            "architecture": str(architecture),
            "weightBytes": weight_bytes,
            "memoryBytes": memory_bytes,
            "memoryFit": memory_fit,
            "mode": mode,
            "contextLength": int(config.get("max_position_embeddings") or config.get("model_max_length") or 0),
            "quantization": f"{bits}-bit" if bits else "unquantized",
            "sampling": generation,
            "diskRequiredBytes": weight_bytes,
            "diskAvailableBytes": disk_available,
        }
    if kind in ("huggingface", "hub"):
        repo = (opts.get("repo") or opts.get("path") or opts.get("query") or "").strip()
        if not repo:
            return {"kind": "huggingface", "ok": True, "status": "needs_setup", "models": []}
        from ..hub import HubError, normalize_repo_id, preflight, search_models

        if not normalize_repo_id(repo):
            return {"kind": "huggingface", "ok": True, "status": "search",
                    "models": search_models(repo)}
        try:
            pf = preflight(repo)
        except HubError as e:
            return {"kind": "huggingface", "ok": False, "status": "error",
                    "repo": repo, "error": str(e)}
        return {"kind": "huggingface", "ok": pf.get("action") != "too_big",
                "status": "preflight", **pf}
    return {"kind": kind or "unknown", "ok": False, "error": f"unsupported kind: {kind!r}"}
