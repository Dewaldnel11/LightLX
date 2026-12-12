# Hugging Face acquire path: download models that fit, convert GGUF sources to MLX.

import os
import re
import shutil
import sys
from pathlib import Path

from .state import STATE_DIR

FIT_RATIO = 0.65
# Module global — reassigned by lightlx.paths.configure().
MODELS_DIR = os.path.join(STATE_DIR, "models")

CURATED = [
    "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "mlx-community/Llama-3.2-3B-Instruct-4bit",
    "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "mlx-community/Qwen3-8B-4bit",
]


class HubError(Exception):
    """User-facing acquire failure."""


def models_dir(root=None):
    d = root or MODELS_DIR
    os.makedirs(d, exist_ok=True)
    return d


def slug(repo_id):
    return repo_id.strip().strip("/").replace("/", "--")


def dest_for(repo_id, root=None):
    return os.path.join(models_dir(root), slug(repo_id))


def total_ram_bytes():
    try:
        import subprocess
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    except Exception:
        return int(24e9)


def disk_free_bytes(path):
    try:
        cur = os.path.abspath(os.path.expanduser(path))
        while cur and not os.path.exists(cur):
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        return shutil.disk_usage(cur).free
    except OSError:
        return 0


def _api_or_default(api):
    if api is not None:
        return api
    from huggingface_hub import HfApi
    return HfApi()


def search_models(query, *, api=None, limit=8):
    """Search Hub for MLX-ready repos. MLX-community hits first, 4-bit first."""
    api = _api_or_default(api)
    text = (query or "").strip()
    if not text:
        return []
    try:
        models = api.list_models(search=text, limit=int(limit) * 3)
    except Exception:
        return []
    rows = []
    for m in models or []:
        mid = getattr(m, "id", None) or getattr(m, "modelId", None)
        if not mid or "/" not in mid:
            continue
        likes = int(getattr(m, "likes", 0) or 0)
        rows.append((0 if str(mid).startswith("mlx-community/") else 1, -likes, mid))
    rows.sort()
    return [mid for _, _, mid in rows[: int(limit)]]


def preflight(repo_id, *, api=None, ram_bytes=None, dest_root=None):
    """Check size/fit for a repo without downloading. Raises HubError if unknown."""
    api = _api_or_default(api)
    ram_bytes = ram_bytes if ram_bytes is not None else total_ram_bytes()
    rid = normalize_repo_id(repo_id or "")
    if not rid:
        raise HubError(f"not a Hugging Face id: {repo_id!r}  (expected org/name)")
    try:
        info = api.model_info(rid, files_metadata=True)
    except Exception as e:
        raise HubError(f"could not look up {rid}: {e}") from e
    files = _siblings(info)
    card = getattr(info, "card_data", None)
    mlx_ids = _list_mlx_community(api, rid)
    if is_gguf_only(files):
        src = gguf_source_repo(rid, card)
        return {
            "repo_id": rid, "action": "gguf_source", "suggested": src,
            "weight_bytes": weight_bytes(files), "fits_ram": False,
            "reason": f"GGUF-only — would convert from source {src}",
        }
    size = weight_bytes(files)
    try:
        decision = resolve_download(rid, files, ram_bytes, mlx_ids=mlx_ids, card=card)
    except HubError as e:
        free = disk_free_bytes(dest_root or MODELS_DIR)
        return {
            "repo_id": rid, "action": "too_big", "weight_bytes": size,
            "fits_ram": False, "disk_free": free,
            "disk_ok": bool(size and free > size * 1.2),
            "reason": str(e),
        }
    final_id = decision["repo_id"]
    free = disk_free_bytes(dest_root or MODELS_DIR)
    return {
        "repo_id": rid, "action": decision["action"], "suggested": final_id,
        "weight_bytes": size, "fits_ram": decision["action"] == "use",
        "disk_free": free, "disk_ok": bool(size and free > size * 1.2),
        "reason": decision.get("reason"),
    }


def fits_budget(size_bytes, ram_bytes, ratio=FIT_RATIO):
    if not size_bytes or not ram_bytes or size_bytes < 0 or ram_bytes < 0:
        return False
    return size_bytes < ratio * ram_bytes


def file_name(entry):
    if isinstance(entry, dict):
        return entry.get("rfilename") or entry.get("name") or ""
    return getattr(entry, "rfilename", None) or getattr(entry, "name", "") or str(entry)


def file_size(entry):
    if isinstance(entry, dict):
        return int(entry.get("size") or 0)
    return int(getattr(entry, "size", 0) or 0)


def weight_bytes(files):
    total = 0
    for f in files or []:
        name = file_name(f).lower()
        if name.endswith(".safetensors") or name.endswith(".bin") or name.endswith(".pt"):
            total += file_size(f)
    return total


def is_gguf_only(files):
    names = [file_name(f).lower() for f in files or []]
    has_gguf = any(n.endswith(".gguf") for n in names)
    has_weights = any(n.endswith(ext) for n in names for ext in (".safetensors", ".bin", ".pt"))
    return has_gguf and not has_weights


def card_mapping(card):
    if card is None:
        return {}
    if isinstance(card, dict):
        return card
    if hasattr(card, "to_dict"):
        try:
            return card.to_dict() or {}
        except Exception:
            pass
    data = getattr(card, "data", None)
    if isinstance(data, dict):
        return data
    try:
        return dict(card)
    except Exception:
        return {}


def base_model_from_card(card):
    data = card_mapping(card)
    bm = data.get("base_model") or data.get("base_models")
    if isinstance(bm, list):
        bm = next((x for x in bm if x), None)
    if not isinstance(bm, str):
        return None
    bm = bm.strip()
    if not bm or bm.lower().endswith(".gguf"):
        return None
    if bm.count("/") != 1:
        return None
    return bm


def gguf_source_repo(repo_id, card=None):
    """GGUF is not served in-process. Return a HF/mlx-community source id or raise."""
    base = base_model_from_card(card)
    if base:
        return base
    raise HubError(
        f"{repo_id} is GGUF-only. LightLX does not run llama.cpp — convert from a "
        "Hugging Face source (card base_model) or pick an mlx-community MLX build."
    )


def _quant_rank(repo_id):
    name = repo_id.split("/")[-1].lower()
    if "4bit" in name or "4-bit" in name:
        return 2
    if "8bit" in name or "8-bit" in name:
        return 1
    return 0


def match_mlx_community(repo_id, candidate_ids):
    stem = repo_id.split("/")[-1]
    stem = re.sub(r"-(gguf|ggml).*$", "", stem, flags=re.I)
    stem_l = stem.lower()
    compact = stem_l.replace("-instruct", "").replace("-it", "")
    scored = []
    for cid in candidate_ids or []:
        if not str(cid).startswith("mlx-community/"):
            continue
        rname = cid.split("/")[-1].lower()
        if stem_l not in rname and compact not in rname:
            continue
        rank = _quant_rank(cid)
        if rank <= 0:
            continue
        scored.append((rank, len(rname), cid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [c for _, _, c in scored]


def resolve_download(repo_id, files, ram_bytes, mlx_ids=None, card=None):
    """Pick what to download. Pure — used by tests and acquire()."""
    if is_gguf_only(files):
        src = gguf_source_repo(repo_id, card)
        return {
            "action": "gguf_source",
            "repo_id": src,
            "reason": f"GGUF repo — converting from source {src}",
        }
    size = weight_bytes(files)
    if fits_budget(size, ram_bytes):
        return {"action": "use", "repo_id": repo_id, "size": size, "reason": None}
    if _quant_rank(repo_id) > 0:
        gb = size / 1e9
        raise HubError(
            f"{repo_id} is ~{gb:.1f} GB, still over {FIT_RATIO:.0%} of RAM. "
            "Pick a smaller mlx-community build."
        )
    cands = [c for c in match_mlx_community(repo_id, mlx_ids) if c != repo_id]
    if cands:
        chosen = cands[0]
        gb = size / 1e9
        return {
            "action": "prefer",
            "repo_id": chosen,
            "size": size,
            "reason": (
                f"BF16 ~{gb:.1f} GB exceeds {FIT_RATIO:.0%} of RAM; "
                f"using {chosen}"
            ),
        }
    gb = size / 1e9
    raise HubError(
        f"{repo_id} is ~{gb:.1f} GB, over {FIT_RATIO:.0%} of RAM, and no "
        "mlx-community 4-bit/8-bit sibling was found. Pick a quantized MLX build."
    )


def normalize_repo_id(raw):
    if not raw:
        return None
    s = raw.strip().strip("'\"")
    s = s.split()[0] if s.split() else s
    if os.path.isabs(os.path.expanduser(s)) or s.startswith((".", "~")):
        return None
    for prefix in (
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
    ):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    s = s.strip("/")
    if s.lower().startswith("models/"):
        s = s[7:]
    if "/tree/" in s:
        s = s.split("/tree/", 1)[0]
    if "/blob/" in s:
        s = s.split("/blob/", 1)[0]
    if s.count("/") != 1:
        return None
    org, name = s.split("/")
    if not org or not name or os.sep in name:
        return None
    if name.lower().endswith(".gguf"):
        return None
    return f"{org}/{name}"


def looks_like_gguf_input(raw):
    if not raw:
        return False
    s = raw.strip().strip("'\"")
    if s.lower().endswith(".gguf"):
        return True
    nid = normalize_repo_id(s)
    if nid and "gguf" in nid.lower():
        return True
    return False


def _emit(on_progress, phase, message="", *, bytes_done=0, bytes_total=0, progress=None):
    if on_progress:
        on_progress(phase, bytes_done=bytes_done, bytes_total=bytes_total, message=message)
    elif progress:
        progress(message)


def _log(msg, progress):
    if progress:
        progress(msg)


def _siblings(info):
    return list(getattr(info, "siblings", None) or [])


def _list_mlx_community(api, repo_id):
    stem = re.sub(r"-(gguf|ggml).*$", "", repo_id.split("/")[-1], flags=re.I)
    try:
        models = api.list_models(author="mlx-community", search=stem, limit=40)
    except Exception:
        return []
    ids = []
    for m in models or []:
        mid = getattr(m, "id", None) or getattr(m, "modelId", None)
        if mid:
            ids.append(mid)
    return ids


def _check_cancel(cancel):
    if cancel is None:
        return
    check = getattr(cancel, "raise_if_cancelled", None) or getattr(cancel, "check", None)
    if callable(check):
        check()
    elif callable(getattr(cancel, "is_set", None)) and cancel.is_set():
        from .inference.cancel import GenerationCancelled
        raise GenerationCancelled()


def _make_hub_tqdm(on_progress=None, cancel=None):
    """Build a tqdm stand-in. Structured callback suppresses stdout writes."""

    class _HubTqdm:
        def __init__(self, iterable=None, total=None, desc=None, unit=None, **kwargs):
            self.iterable = iterable
            self.total = total or 0
            self.n = 0
            self.desc = desc or ""
            self._last = -1

        def __iter__(self):
            for x in self.iterable or []:
                yield x
                self.update(1)

        def update(self, n=1):
            if cancel is not None:
                check = getattr(cancel, "raise_if_cancelled", None) or getattr(cancel, "check", None)
                if callable(check):
                    check()
                elif callable(getattr(cancel, "is_set", None)) and cancel.is_set():
                    from .inference.cancel import GenerationCancelled
                    raise GenerationCancelled()
            self.n += n
            if not self.total:
                if on_progress:
                    on_progress(
                        "download",
                        bytes_done=int(self.n),
                        bytes_total=0,
                        message=self.desc or "",
                    )
                return
            pct = int(100 * self.n / self.total)
            if pct == self._last and n > 0:
                return
            self._last = pct
            if on_progress:
                on_progress(
                    "download",
                    bytes_done=int(self.n),
                    bytes_total=int(self.total),
                    message=self.desc or "",
                )
                return
            label = f"{self.desc} " if self.desc else ""
            sys.stdout.write(
                f"\r  {label}{self.n / 1e9:.2f} / {self.total / 1e9:.2f} GB ({pct}%)"
            )
            sys.stdout.flush()

        def close(self):
            if self.total and not on_progress:
                sys.stdout.write("\n")
                sys.stdout.flush()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def set_description(self, *a, **k):
            if a:
                self.desc = a[0]

        def set_postfix(self, *a, **k):
            pass

        def refresh(self):
            pass

        def clear(self):
            pass

        def reset(self, total=None):
            if total is not None:
                self.total = total
            self.n = 0
            self._last = -1

        def unpause(self):
            pass

    return _HubTqdm


# Default tqdm class for CLI acquire (stdout progress).
_HubTqdm = _make_hub_tqdm()


def _needs_convert(path, is_model_dir):
    if is_model_dir(path):
        return False
    p = Path(path)
    if not (p / "config.json").exists():
        return True
    if list(p.glob("*.bin")) or list(p.glob("*.pt")):
        return True
    return not list(p.glob("*.safetensors"))


def _convert_to_mlx(hf_dir, mlx_dir, quantize, progress=None, on_progress=None):
    from mlx_lm.convert import convert

    msg = f"  converting to MLX{' (4-bit)' if quantize else ''}…"
    _emit(on_progress, "convert", msg, progress=progress)
    kwargs = {"hf_path": hf_dir, "mlx_path": mlx_dir, "quantize": quantize}
    if quantize:
        kwargs["q_bits"] = 4
    convert(**kwargs)


def _dir_bytes(path):
    total = 0
    p = Path(path)
    for f in list(p.glob("*.safetensors")) + list(p.glob("*.bin")):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


def acquire(
    raw,
    *,
    ram_bytes=None,
    dest_root=None,
    is_model_dir=None,
    progress=print,
    on_progress=None,
    cancel=None,
    api=None,
):
    """Download (and convert if needed) into ~/.lightlx/models. Returns a local path.

    When ``on_progress`` is provided, progress is reported as structured
    ``(phase, *, bytes_done, bytes_total, message)`` callbacks and stdout from
    the download bar is suppressed. ``progress`` remains the CLI string logger.
    """
    if on_progress is not None and progress is print:
        progress = None
    ram_bytes = ram_bytes if ram_bytes is not None else total_ram_bytes()
    dest_root = models_dir(dest_root)
    if is_model_dir is None:
        from .inference.model_dir import is_model_dir as _imd
        is_model_dir = _imd

    text = (raw or "").strip().strip("'\"")
    if text.lower().endswith(".gguf") and os.path.isfile(os.path.expanduser(text)):
        raise HubError(
            "LightLX does not run llama.cpp / GGUF files. Paste a Hugging Face "
            "org/name for the source model, or an mlx-community 4-bit build."
        )

    repo_id = normalize_repo_id(text)
    if not repo_id:
        if looks_like_gguf_input(text):
            raise HubError(
                "LightLX does not run llama.cpp. Paste the Hugging Face source "
                "org/name (or mlx-community/*) to convert to MLX."
            )
        raise HubError(f"not a Hugging Face id: {text!r}  (expected org/name)")

    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()

    _check_cancel(cancel)
    _emit(on_progress, "resolve", f"  resolving {repo_id}", progress=progress)

    seen = set()
    while True:
        _check_cancel(cancel)
        if repo_id in seen:
            raise HubError(f"could not resolve a downloadable MLX source for {repo_id}")
        seen.add(repo_id)
        try:
            info = api.model_info(repo_id, files_metadata=True)
        except Exception as e:
            raise HubError(f"could not look up {repo_id}: {e}") from e
        files = _siblings(info)
        mlx_ids = _list_mlx_community(api, repo_id)
        card = getattr(info, "card_data", None)
        decision = resolve_download(repo_id, files, ram_bytes, mlx_ids=mlx_ids, card=card)
        if decision["action"] in ("gguf_source", "prefer"):
            _emit(on_progress, "resolve", f"  {decision['reason']}", progress=progress)
            repo_id = decision["repo_id"]
            continue
        repo_id = decision["repo_id"]
        break

    dest = dest_for(repo_id, dest_root)
    if is_model_dir(dest):
        _emit(on_progress, "verify", f"  already downloaded {dest}", progress=progress)
        return dest

    from huggingface_hub import snapshot_download

    partial = dest + ".partial"
    # Keep .partial in place so snapshot_download resumes instead of restarting.
    os.makedirs(partial, exist_ok=True)
    need = 0
    try:
        need = int((decision.get("size") if isinstance(decision, dict) else 0) or 0)
    except (TypeError, ValueError):
        need = 0
    if need:
        free = disk_free_bytes(dest_root)
        if free and free < need * 1.2:
            raise HubError(
                f"{repo_id} needs ~{need / 1e9:.1f} GB disk but only {free / 1e9:.1f} GB free at {dest_root}."
            )
    _emit(on_progress, "download", f"  downloading {repo_id} → {dest}", progress=progress)
    tqdm_class = _make_hub_tqdm(on_progress=on_progress, cancel=cancel)
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=partial,
            tqdm_class=tqdm_class,
        )
    except TypeError:
        snapshot_download(repo_id=repo_id, local_dir=partial)
    except Exception as e:
        from .inference.cancel import GenerationCancelled
        if isinstance(e, GenerationCancelled):
            raise  # keep .partial so a retry resumes
        shutil.rmtree(partial, ignore_errors=True)
        raise HubError(f"download failed: {e}") from e

    _check_cancel(cancel)
    if os.path.isdir(dest):
        shutil.rmtree(dest, ignore_errors=True)
    os.replace(partial, dest)

    if _needs_convert(dest, is_model_dir):
        mlx_dest = dest if dest.endswith("-mlx") else dest + "-mlx"
        quantize = not fits_budget(_dir_bytes(dest), ram_bytes)
        try:
            _convert_to_mlx(
                dest, mlx_dest, quantize=quantize, progress=progress, on_progress=on_progress
            )
        except Exception as e:
            raise HubError(
                f"downloaded {repo_id} but could not convert to MLX: {e}"
            ) from e
        _emit(on_progress, "verify", f"  verifying {mlx_dest}", progress=progress)
        if is_model_dir(mlx_dest):
            return mlx_dest
        raise HubError(f"conversion of {repo_id} did not produce an MLX model folder")

    _emit(on_progress, "verify", f"  verifying {dest}", progress=progress)
    if not is_model_dir(dest):
        raise HubError(
            f"{repo_id} downloaded but is not an MLX/safetensors model folder"
        )
    return dest
