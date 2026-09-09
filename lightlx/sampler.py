# Vendor generation settings for resident MLX. First hit per field wins.
# Never invent LightLX house temperatures — missing fields stay unset so mlx-lm
# sampler defaults apply.

from __future__ import annotations

import json
import re
from pathlib import Path

FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repetition_penalty",
    "do_sample",
    "eos_token_id",
    "bos_token_id",
)

_ALIASES = {
    "temperature": ("temperature", "temp"),
    "top_p": ("top_p", "top-p"),
    "top_k": ("top_k", "top-k"),
    "min_p": ("min_p", "min-p"),
    "typical_p": ("typical_p", "typical-p"),
    "repetition_penalty": ("repetition_penalty", "repeat_penalty", "repetition-penalty", "repeat-penalty"),
    "do_sample": ("do_sample",),
    "eos_token_id": ("eos_token_id",),
    "bos_token_id": ("bos_token_id",),
}

_USER_KEYS = ("temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty")


def _pick(blob, field):
    if not isinstance(blob, dict):
        return None
    for key in _ALIASES[field]:
        if key in blob and blob[key] is not None:
            return blob[key]
    return None


def _fill(dst, blob, source, origins):
    if not isinstance(blob, dict):
        return
    for field in FIELDS:
        if field in dst:
            continue
        val = _pick(blob, field)
        if val is None:
            continue
        dst[field] = val
        origins[field] = source


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _frontmatter(text: str) -> dict:
    if not text:
        return {}
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if not m:
        return {}
    body = m.group(1)
    out = {}
    section = None
    for raw in body.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        if re.match(r"^(generation_parameters|params|generation)\s*:\s*$", line.strip()):
            section = "gen"
            continue
        if not line.startswith(" ") and not line.startswith("\t") and ":" in line:
            section = None
        key, _, rest = line.partition(":")
        key = key.strip().lstrip("- ").strip()
        rest = rest.strip().strip('"').strip("'")
        if not key or rest in ("", "|", ">", "{}", "[]"):
            continue
        try:
            if rest.lower() in ("true", "false"):
                val = rest.lower() == "true"
            elif rest.isdigit() or (rest.startswith("-") and rest[1:].isdigit()):
                val = int(rest)
            else:
                val = float(rest)
        except ValueError:
            val = rest
        if section == "gen" or key in _ALIASES or any(key in a for a in _ALIASES.values()):
            out[key] = val
    return out


def _card_blob(model_dir: Path) -> dict:
    merged = {}
    for name in ("README.md", "README.mlx.md", "model_card.md"):
        path = model_dir / name
        if not path.is_file():
            continue
        try:
            blob = _frontmatter(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            blob = {}
        for k, v in blob.items():
            merged.setdefault(k, v)
    return merged


def _mlx_blob(model, tokenizer) -> dict:
    for obj in (model, tokenizer, getattr(model, "args", None), getattr(tokenizer, "_tokenizer", None)):
        cfg = getattr(obj, "generation_config", None) if obj is not None else None
        if cfg is None:
            continue
        if hasattr(cfg, "to_dict"):
            try:
                return cfg.to_dict()
            except Exception:
                pass
        if isinstance(cfg, dict):
            return cfg
        out = {}
        for field in FIELDS:
            for key in _ALIASES[field]:
                if hasattr(cfg, key):
                    val = getattr(cfg, key)
                    if val is not None:
                        out[key] = val
                        break
        if out:
            return out
    return {}


def resolve_generation_config(model_dir, model=None, tokenizer=None) -> dict:
    """Load vendor decode settings. Returns a dict of set fields plus `_origins`."""
    root = Path(model_dir)
    dst = {}
    origins = {}

    gen_path = root / "generation_config.json"
    if gen_path.is_file():
        _fill(dst, _read_json(gen_path), "generation_config.json", origins)

    cfg = _read_json(root / "config.json") or {}
    nested = {}
    if isinstance(cfg.get("generation_config"), dict):
        nested.update(cfg["generation_config"])
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        if isinstance(tc.get("generation_config"), dict):
            for k, v in tc["generation_config"].items():
                nested.setdefault(k, v)
        for field in FIELDS:
            val = _pick(tc, field)
            if val is not None:
                nested.setdefault(field, val)
    _fill(dst, nested, "config.json", origins)

    _fill(dst, _mlx_blob(model, tokenizer), "mlx", origins)
    _fill(dst, _card_blob(root), "model card", origins)

    dst["_origins"] = origins
    return dst


def overlay_user_sampler(gen_cfg: dict, prefs: dict) -> dict:
    """Apply only sampler fields the user set in /menu (`prefs['sampler']`)."""
    gen_cfg = gen_cfg if isinstance(gen_cfg, dict) else {}
    origins = dict(gen_cfg.get("_origins") or {})
    user = (prefs or {}).get("sampler")
    if not isinstance(user, dict):
        gen_cfg["_origins"] = origins
        return gen_cfg
    for field in _USER_KEYS:
        if field not in user or user[field] is None:
            continue
        gen_cfg[field] = user[field]
        origins[field] = "/menu"
    gen_cfg["_origins"] = origins
    return gen_cfg


def format_sampler_line(gen_cfg: dict) -> str:
    cfg = gen_cfg or {}
    parts = []
    if cfg.get("do_sample") is False:
        parts.append("temp 0 (greedy)")
    elif "temperature" in cfg:
        parts.append(f"temp {cfg['temperature']}")
    if "top_p" in cfg:
        parts.append(f"top_p {cfg['top_p']}")
    if "top_k" in cfg:
        parts.append(f"top_k {cfg['top_k']}")
    if "min_p" in cfg:
        parts.append(f"min_p {cfg['min_p']}")
    if "repetition_penalty" in cfg:
        parts.append(f"rep {cfg['repetition_penalty']}")
    origins = cfg.get("_origins") or {}
    sources = []
    for src in origins.values():
        if src not in sources:
            sources.append(src)
    if not parts:
        label = "mlx-lm defaults"
        if sources:
            label = sources[0]
        return f"sampler · {label}"
    where = sources[0] if len(sources) == 1 else ("mixed" if sources else "mlx-lm defaults")
    return " · ".join(parts) + f" · from {where}"


def make_mlx_sampler(gen_cfg: dict):
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    cfg = gen_cfg or {}
    kw = {}
    if cfg.get("do_sample") is False:
        kw["temp"] = 0.0
    elif "temperature" in cfg and cfg["temperature"] is not None:
        kw["temp"] = float(cfg["temperature"])
    if cfg.get("do_sample") is not False and "top_p" in cfg and cfg["top_p"] is not None:
        kw["top_p"] = float(cfg["top_p"])
    if cfg.get("do_sample") is not False and "top_k" in cfg and cfg["top_k"] is not None:
        kw["top_k"] = int(cfg["top_k"])
    if cfg.get("do_sample") is not False and "min_p" in cfg and cfg["min_p"] is not None:
        kw["min_p"] = float(cfg["min_p"])
    sampler = make_sampler(**kw)
    processors = []
    if "repetition_penalty" in cfg and cfg["repetition_penalty"] is not None:
        processors = make_logits_processors(repetition_penalty=float(cfg["repetition_penalty"]))
    return sampler, processors
