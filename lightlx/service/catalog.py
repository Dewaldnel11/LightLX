"""Non-interactive model/session catalog for the workbench worker."""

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
    if kind in ("mlx", "huggingface", "hub"):
        return {"kind": kind if kind != "hub" else "huggingface", "ok": True, "models": []}
    return {"kind": kind or "unknown", "ok": False, "error": f"unsupported kind: {kind!r}"}
