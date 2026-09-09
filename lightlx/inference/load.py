"""Model and tokenizer loading (no terminal UX)."""

from __future__ import annotations

import json
from pathlib import Path


def build_model(
    model_dir,
    *,
    max_layers=None,
    verbose=False,
    expert_cache_gb=0,
    pin_attn_layers=0,
    wired_gb=None,
    skeleton_bits=None,
    prefetch=False,
    force_stream=False,
):
    from mlx_lm.models.glm_moe_dsa import ModelArgs

    from lightlx.generic import GenericStreamingModel, ResidentModel
    from lightlx.model import StreamingGLM, _total_ram_gb

    cfg = json.load(open(Path(model_dir) / "config.json"))
    mtype = cfg.get("model_type")
    size_gb = sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors")) / 1e9
    fits = size_gb < 0.65 * _total_ram_gb()  # leave room for KV cache, activations, OS

    if fits and not force_stream and not max_layers:  # fits in RAM → resident (fast)
        return ResidentModel(model_dir, verbose=verbose)

    if mtype == "glm_moe_dsa":
        args = ModelArgs.from_dict(cfg)
        if max_layers:
            args.num_hidden_layers = min(max_layers, args.num_hidden_layers)
        return StreamingGLM(
            model_dir,
            args,
            verbose=verbose,
            expert_cache_gb=expert_cache_gb,
            pin_attn_layers=pin_attn_layers,
            wired_gb=wired_gb,
            skeleton_bits=skeleton_bits,
            prefetch=prefetch,
        )
    return GenericStreamingModel(model_dir, verbose=verbose, max_layers=max_layers)


def load_tokenizer(model_dir, *, trust_remote_code=False):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
