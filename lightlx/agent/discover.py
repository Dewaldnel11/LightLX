import os

from .providers import (
    DEFAULT_LMSTUDIO,
    DEFAULT_OLLAMA,
    CustomOpenAI,
    LMStudio,
    Ollama,
    probe_lmstudio,
    probe_ollama,
)
from .sessions import age, list_sessions, project_name


def remote_ui_enabled():
    v = os.environ.get("LIGHTLX_REMOTE", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def list_connect_kinds(remote=None):
    """Default picker is MLX + Hub. Ollama / LM Studio / custom need LIGHTLX_REMOTE=1."""
    if remote is None:
        remote = remote_ui_enabled()
    kinds = ["mlx", "huggingface"]
    if remote:
        kinds.extend(["ollama", "lmstudio", "openai"])
    return kinds


def _dim(s):
    return f"\033[2m{s}\033[0m"


def _bold(s):
    return f"\033[1m{s}\033[0m"


def _ask(label="›"):
    return input("\n" + _bold(label) + " ").strip()


def _clean(p):
    p = p.strip()
    if p.startswith("@"):
        p = p[1:].strip()
    p = p.strip("'\"").strip().replace("\\ ", " ")
    return os.path.expanduser(p)


def pick_remote_model(title, models, url):
    print(f"\n{title}")
    models = [m for m in (models or []) if m]
    if len(models) == 1:
        print(_dim(f"  using {models[0]}"))
        return models[0]
    if not models:
        print(_dim(f"  no loaded model at {url}"))
        print(_dim("  load a model in the app, then pick this again — or type a name"))
        try:
            raw = _ask()
        except (EOFError, KeyboardInterrupt):
            return None
        return raw or None
    for i, name in enumerate(models, 1):
        print(f"  {i}  {name}")
    print(_dim("\nPick a number or type a model name.  (q to go back)"))
    while True:
        try:
            raw = _ask()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.lower() in ("q", "quit", "back", ""):
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(models):
            return models[int(raw) - 1]
        return raw


def _loaded_names(info):
    if not info:
        return []
    return list(info.get("loaded") or []) or list(info.get("models") or [])


def _backend_status(info, down):
    if not info:
        return down
    if info.get("auth_required") and not _loaded_names(info):
        return "running · needs API token"
    loaded = list(info.get("loaded") or [])
    if loaded:
        return loaded[0] if len(loaded) == 1 else f"{len(loaded)} loaded"
    if info.get("listed") or info.get("models"):
        return "running · nothing loaded"
    return "running"


def pick_custom():
    print(_dim("\nOpenAI-compatible server (vLLM, llama.cpp, …)"))
    try:
        url = _ask("base url ›")
    except (EOFError, KeyboardInterrupt):
        return None
    if not url or url.lower() in ("q", "quit"):
        return None
    if "://" not in url:
        url = "http://" + url
    try:
        model = _ask("model  ›")
        key = _ask("api key (Enter to skip) ›")
    except (EOFError, KeyboardInterrupt):
        return None
    if not model:
        return None
    return {"kind": "openai", "model": model, "url": url.rstrip("/"), "api_key": key or None}


def iter_recents(state, is_model_dir, remote=None, ollama=None, lmstudio=None):
    if remote is None:
        remote = remote_ui_enabled()
    recents = []
    loaded_ids = set()
    if remote:
        loaded_ids = set(_loaded_names(ollama) + _loaded_names(lmstudio))
    for s in state.get("recent_sources", []):
        if not s.get("kind") or not s.get("key"):
            continue
        if not remote and s["kind"] != "mlx":
            continue
        if s["kind"] == "mlx" and not is_model_dir(s["key"]):
            continue
        if remote and s["kind"] in ("lmstudio", "ollama") and loaded_ids:
            key = s.get("key") or ""
            if not any(key == n or key.endswith(n) or n.endswith(key) for n in loaded_ids):
                continue
        recents.append(s)
    if not recents:
        recents = [{"kind": "mlx", "key": p, "label": os.path.basename(p.rstrip("/"))}
                   for p in state.get("recent_models", []) if is_model_dir(p)]
    return recents


def pick_huggingface(is_model_dir):
    from ..hub import CURATED, HubError, acquire, normalize_repo_id, preflight, search_models

    def _preview(raw):
        try:
            pf = preflight(raw)
        except HubError as e:
            print(_dim(f"  {e}"))
            return None
        size_gb = (pf.get("weight_bytes") or 0) / 1e9
        fit = "fits RAM ✓" if pf.get("fits_ram") else "over RAM budget"
        disk = "" if pf.get("disk_ok", True) else " · low disk!"
        sug = pf.get("suggested") or raw
        if pf.get("action") == "too_big":
            print(_dim(f"  ~{size_gb:.1f} GB · {fit}{disk}"))
            print(_dim(f"  {pf.get('reason')}"))
            return None
        if sug != (normalize_repo_id(raw) or raw):
            print(_dim(f"  ~{size_gb:.1f} GB · {fit}{disk} → will fetch {sug}"))
            print(_dim(f"  {pf.get('reason') or ''}"))
        else:
            print(_dim(f"  ~{size_gb:.1f} GB · {fit}{disk}"))
        try:
            ok = _ask("download? [Y/n] ›").lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if ok in ("", "y", "yes"):
            return sug
        return None

    print(_dim("\nDownload a Hugging Face model into ~/.lightlx/models"))
    for i, rid in enumerate(CURATED, 1):
        print(f"  {i}  {rid}")
    print(_dim("\nPick a number, paste org/name, or 's <words>' to search.  (q to go back)"))
    while True:
        try:
            raw = _ask()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.lower() in ("q", "quit", "back", ""):
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(CURATED):
            raw = CURATED[int(raw) - 1]
        elif raw.lower().startswith("s ") or raw.lower() == "s":
            hits = search_models(raw[1:].strip())
            if not hits:
                print(_dim("  no matches — try different words"))
                continue
            for j, hid in enumerate(hits, 1):
                print(f"  {j}  {hid}")
            print(_dim("Pick a number, or Enter to go back."))
            try:
                sel = _ask()
            except (EOFError, KeyboardInterrupt):
                continue
            if not sel.isdigit() or not 1 <= int(sel) <= len(hits):
                continue
            raw = hits[int(sel) - 1]
        elif normalize_repo_id(raw) is None and not raw.lower().endswith(".gguf"):
            print(_dim("  expected org/name  (example: mlx-community/Qwen3-8B-4bit)"))
            continue
        picked = _preview(raw)
        if not picked:
            continue
        raw = picked
        try:
            path = acquire(raw, is_model_dir=is_model_dir)
        except HubError as e:
            print(_dim(f"  {e}"))
            continue
        except Exception as e:
            print(_dim(f"  download failed: {e}"))
            continue
        if path and is_model_dir(path):
            return {"kind": "mlx", "path": path}
        print(_dim("  download did not produce a model folder"))


def _try_hub_or_gguf(raw, is_model_dir):
    from ..hub import HubError, acquire, looks_like_gguf_input, normalize_repo_id

    if normalize_repo_id(raw) or looks_like_gguf_input(raw):
        try:
            path = acquire(raw, is_model_dir=is_model_dir)
        except HubError as e:
            print(_dim(f"  {e}"))
            return False
        except Exception as e:
            print(_dim(f"  download failed: {e}"))
            return False
        if path and is_model_dir(path):
            return {"kind": "mlx", "path": path}
        print(_dim("  download did not produce a model folder"))
        return False
    return None


def pick_source(state, is_model_dir, pick_local):
    remote = remote_ui_enabled()
    ollama_url = state["prefs"].get("ollama_url") or DEFAULT_OLLAMA
    lm_url = state["prefs"].get("lmstudio_url") or DEFAULT_LMSTUDIO
    lm_key = state["prefs"].get("lmstudio_api_key") or None
    ollama = probe_ollama(ollama_url) if remote else None
    lmstudio = probe_lmstudio(lm_url, api_key=lm_key) if remote else None
    recents = iter_recents(state, is_model_dir, remote=remote, ollama=ollama, lmstudio=lmstudio)

    items = []
    print()
    sessions = list_sessions(8, one_per_project=True)
    if sessions:
        print("Resume")
        for s in sessions:
            items.append(("resume", s))
            title = project_name(s)
            if s.get("in_progress") or s.get("pending"):
                title = "● " + title
            prov = s.get("provider") or s.get("kind") or "?"
            if "/" in str(prov):
                prov = str(prov).rsplit("/", 1)[-1]
            meta = f"{prov} · {age(s.get('updated'))}"
            if s.get("in_progress") or s.get("pending"):
                meta = "in progress · " + meta
            print(f"  {len(items)}  {title:<28} {_dim(meta)}")
        print()
    if recents:
        print("Recent")
        for s in recents:
            items.append(("recent", s))
            print(f"  {len(items)}  {s.get('label') or s['key']:<28} {_dim(s['kind'])}")
        print()

    print("Connect")
    for kind in list_connect_kinds(remote=remote):
        extra = None
        if kind == "mlx":
            label, hint = "Local MLX folder", "stream or resident"
        elif kind == "huggingface":
            label, hint = "Download Hugging Face", "paste org/name"
        elif kind == "ollama":
            extra, label, hint = ollama, "Ollama", _backend_status(ollama, "not running · " + ollama_url)
        elif kind == "lmstudio":
            extra, label, hint = lmstudio, "LM Studio", _backend_status(lmstudio, "not running · " + lm_url)
        else:
            label, hint = "Custom OpenAI URL", "vLLM, llama.cpp, …"
        items.append((kind, extra))
        print(f"  {len(items)}  {label:<28} {_dim(hint)}")
    print(_dim("\nPick a number — or paste a model folder or Hugging Face org/name.  (q to quit)"))

    while True:
        try:
            raw = _ask()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.lower() in ("q", "quit", "exit"):
            return None
        if not raw:
            continue
        if raw.isdigit() and 1 <= int(raw) <= len(items):
            kind, extra = items[int(raw) - 1]
            if kind == "recent":
                return _from_recent(extra, ollama_url, lm_url)
            if kind == "resume":
                return {"kind": "resume", "record": extra}
            if kind == "mlx":
                path = pick_local()
                if path:
                    return {"kind": "mlx", "path": path}
                continue
            if kind == "huggingface":
                picked = pick_huggingface(is_model_dir)
                if picked:
                    return picked
                continue
            if kind == "ollama":
                picked = _pick_ollama(ollama, ollama_url)
                if picked:
                    return picked
                continue
            if kind == "lmstudio":
                picked = _pick_lmstudio(lmstudio, lm_url, state)
                if picked:
                    return picked
                continue
            if kind == "openai":
                picked = pick_custom()
                if picked:
                    return picked
                continue
        d = _clean(raw)
        if is_model_dir(d):
            return {"kind": "mlx", "path": d}
        hub = _try_hub_or_gguf(raw, is_model_dir)
        if hub is None and d != raw:
            hub = _try_hub_or_gguf(d, is_model_dir)
        if hub:
            return hub
        if hub is False:
            continue
        print(_dim(f"  not a model folder: {d}  — pick a number, paste a path or org/name, or q"))


def _from_recent(s, ollama_url, lm_url):
    kind = s["kind"]
    if kind == "mlx":
        return {"kind": "mlx", "path": s["key"]}
    url = s.get("url") or (ollama_url if kind == "ollama" else lm_url if kind == "lmstudio" else None)
    return {"kind": kind, "model": s["key"], "url": url, "api_key": s.get("api_key")}


def _offline_server(kind, url, hint):
    print(_dim(f"\n  {kind} is not running at {url}"))
    print(_dim(f"  {hint}"))
    print("   1  try a different address")
    print("   2  type a model name anyway")
    print(_dim("   Enter to go back"))
    try:
        c = input("  " + _bold("›") + " ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None
    if c == "1":
        try:
            raw = input(_dim("  address › ")).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if not raw:
            return None
        if "://" not in raw:
            raw = "http://" + raw
        return raw.rstrip("/"), None
    if c == "2":
        try:
            name = input(_dim("  model name › ")).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if not name:
            return None
        return url, name
    return None


def _pick_ollama(info, url):
    if info is None:
        got = _offline_server("Ollama", url, "start it with:  ollama serve")
        if got is None:
            return None
        new_url, name = got
        if name:
            return {"kind": "ollama", "model": name, "url": new_url}
        info = probe_ollama(new_url)
        url = new_url
        if info is None:
            print(_dim(f"  still not running at {url}"))
            return None
    name = pick_remote_model("Ollama models", _loaded_names(info) or info["models"], url)
    if not name:
        return None
    return {"kind": "ollama", "model": name, "url": info["url"]}


def _ask_lm_token(state):
    print(_dim("  LM Studio wants an API token  (Developer → Server Settings → Manage Tokens)"))
    print("   1  paste a token")
    print("   2  try again without a token")
    print(_dim("   Enter to go back"))
    try:
        c = input("  " + _bold("›") + " ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None
    if c == "1":
        try:
            token = input(_dim("  token › ")).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if token:
            state["prefs"]["lmstudio_api_key"] = token
            return token
        return None
    if c == "2":
        return ""
    return None


def _pick_lmstudio(info, url, state=None):
    state = state or {"prefs": {}}
    key = (info or {}).get("api_key") or state.get("prefs", {}).get("lmstudio_api_key") or None
    if info and info.get("auth_required") and not info.get("models"):
        token = _ask_lm_token(state)
        if token is None:
            return None
        info = probe_lmstudio(url, api_key=token or None)
        if info is None:
            print(_dim("  still cannot reach LM Studio"))
            return None
        if info.get("auth_required") and not info.get("models"):
            print(_dim("  still unauthorized — check the token, or turn auth off in LM Studio"))
            return None
        key = info.get("api_key") or token or key
    if info is None:
        got = _offline_server("LM Studio", url, "Developer → Start Server  (default port 1234)")
        if got is None:
            return None
        new_url, name = got
        if name:
            return {"kind": "lmstudio", "model": name, "url": new_url, "api_key": key}
        info = probe_lmstudio(new_url, api_key=key)
        url = new_url
        if info is None:
            print(_dim(f"  still not running at {url}"))
            return None
        key = info.get("api_key") or key
    name = pick_remote_model(
        "LM Studio models",
        _loaded_names(info),
        info.get("url") or url,
    )
    if not name:
        return None
    return {"kind": "lmstudio", "model": name, "url": info.get("url") or url, "api_key": info.get("api_key") or key}


def build_provider(source):
    kind = source["kind"]
    if kind == "ollama":
        return Ollama(source["model"], base_url=source.get("url"))
    if kind == "lmstudio":
        return LMStudio(source["model"], base_url=source.get("url"), api_key=source.get("api_key"))
    if kind == "openai":
        return CustomOpenAI(source["model"], source["url"], api_key=source.get("api_key"))
    raise ValueError(f"not a remote source: {kind}")
