# Generic out-of-core engine: stream ANY mlx-lm-supported model that's too big
# for RAM but fits on disk. Reuses mlx-lm's exact model definition + forward pass
# (so the math is correct for free) and only injects streaming: each decoder layer
# is wrapped so its weights are paged in from disk on demand, run, then freed.
#
# Supports:
#   - Dense models (Llama, Qwen, Mistral, Gemma, Phi, ...)
#   - Uniform-MoE AND mixed Dense+MoE models (DeepSeek, Qwen2/3-MoE, OLMoE, Mixtral, ...)
#   - Both unstacked HF per-expert shards (experts.{e}.{proj}.weight) and stacked
#     mlx-community shards (switch_mlp.{proj}.weight)
#   - Both full-precision (BF16/F16) and quantized (4-bit/8-bit) MLX safetensors

import json
import os
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten

from mlx_lm.models.cache import make_prompt_cache
try:
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
except ImportError:
    try:
        from mlx_lm.models.switch_layers import SwitchGLU
        QuantizedSwitchLinear = None  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "LightLX generic engine needs mlx_lm.models.switch_layers.SwitchGLU; "
            f"installed mlx-lm is incompatible: {exc}"
        ) from exc
try:
    from mlx_lm.utils import _get_classes
except ImportError:
    try:
        from mlx_lm.utils import get_classes as _get_classes  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "LightLX generic engine needs mlx_lm model-class lookup "
            "(_get_classes/get_classes); installed mlx-lm is incompatible."
        ) from exc

from .sampler import resolve_generation_config
from .weights import StreamingWeights


# expert projection naming per MoE family (file-level per-expert tensors -> gate/up/down)
_EXPERT_PROJS = [
    {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},  # qwen2/3_moe, olmoe, deepseek, granite…
    {"gate": "w1", "up": "w3", "down": "w2"},                       # mixtral / phixtral
]

_PARAM_SUFFIXES = ("weight", "scales", "biases", "bias")


def _extract_quantization(cfg: dict) -> dict | None:
    q = cfg.get("quantization")
    if isinstance(q, dict) and "group_size" in q and "bits" in q:
        return q
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict):
        tc = cfg.get("text_config")
        if isinstance(tc, dict) and isinstance(tc.get("quantization_config"), dict):
            qc = tc["quantization_config"]
    if isinstance(qc, dict):
        if "group_size" in qc and "bits" in qc:
            return qc
        method = str(qc.get("quant_method") or "").lower()
        if method == "mxfp4":
            return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        if method == "compressed-tensors":
            return {"group_size": 32, "bits": 4, "mode": "affine"}
    return None


class StreamingSwitchGLU(nn.Module):
    """Drop-in replacement for mlx-lm's SwitchGLU that holds NO expert weights.
    On each call it reads ONLY the routed (top-k) experts for the current layer
    from disk in ONE parallel batch pread (supporting both per-expert HF layout
    and stacked mlx-community layout, unquantized or quantized), remaps indices,
    and runs SwitchGLU's exact math."""

    def __init__(self, parent, orig_sg, projs, stacked: bool = False):
        super().__init__()
        self.parent = parent
        self.projs = projs  # {'gate': ..., 'up': ..., 'down': ...}
        self.stacked = stacked
        has_bias = hasattr(orig_sg.gate_proj, "bias")
        self.quantized = (
            QuantizedSwitchLinear is not None
            and isinstance(orig_sg.gate_proj, QuantizedSwitchLinear)
        )
        if self.quantized:
            in_dims = orig_sg.gate_proj.input_dims
            hid_dims = orig_sg.gate_proj.output_dims
            gs = orig_sg.gate_proj.group_size
            bits = orig_sg.gate_proj.bits
            mode = getattr(orig_sg.gate_proj, "mode", "affine")
            self._compute = SwitchGLU(in_dims, hid_dims, 1, bias=has_bias)
            self._compute.gate_proj = QuantizedSwitchLinear(
                in_dims, hid_dims, 1, bias=has_bias, group_size=gs, bits=bits, mode=mode
            )
            self._compute.up_proj = QuantizedSwitchLinear(
                in_dims, hid_dims, 1, bias=has_bias, group_size=gs, bits=bits, mode=mode
            )
            self._compute.down_proj = QuantizedSwitchLinear(
                hid_dims, in_dims, 1, bias=has_bias, group_size=gs, bits=bits, mode=mode
            )
        else:
            in_dims = orig_sg.gate_proj.weight.shape[2]
            hid_dims = orig_sg.gate_proj.weight.shape[1]
            self._compute = SwitchGLU(in_dims, hid_dims, 1, bias=has_bias)
        if hasattr(orig_sg, "activation"):
            self._compute.activation = orig_sg.activation

    def __call__(self, x, indices):
        i = self.parent._cur_layer
        w = self.parent.w
        flat = np.array(indices).reshape(-1).tolist()  # forces router eval; tells us which experts
        uniq = sorted(set(int(e) for e in flat))
        remap = {e: k for k, e in enumerate(uniq)}

        specs = []
        proj_map = (
            ("gate_proj", self.projs["gate"]),
            ("up_proj", self.projs["up"]),
            ("down_proj", self.projs["down"]),
        )
        if self.stacked:
            pre = f"model.layers.{i}.mlp.switch_mlp."
            for mod_name, file_proj in proj_map:
                for suffix in _PARAM_SUFFIXES:
                    tname = f"{pre}{file_proj}.{suffix}"
                    if w.has(tname):
                        specs.append((f"{mod_name}.{suffix}", (tname, uniq)))
        else:
            pre = f"model.layers.{i}.mlp.experts."
            for mod_name, file_proj in proj_map:
                for suffix in _PARAM_SUFFIXES:
                    probe = f"{pre}{uniq[0]}.{file_proj}.{suffix}"
                    if w.has(probe):
                        names = [f"{pre}{e}.{file_proj}.{suffix}" for e in uniq]
                        specs.append((f"{mod_name}.{suffix}", names))

        loaded = w.read_batch_stacked(specs)
        for mod_name, _ in proj_map:
            upd = {}
            for suffix in _PARAM_SUFFIXES:
                k = f"{mod_name}.{suffix}"
                if k in loaded:
                    upd[suffix] = loaded[k]
            if upd:
                getattr(self._compute, mod_name).update(upd)

        local = mx.array([remap[int(e)] for e in flat]).reshape(indices.shape).astype(indices.dtype)
        return self._compute(x, local)


class _StreamLayer:
    """Stands in for one decoder layer. On call, pages that layer's weights into a
    shared proto module, runs the real forward, returns. Proxies attribute reads
    (e.g. `use_sliding`) so the parent model's layer loop works unchanged."""

    def __init__(self, proto, idx, parent, use_sliding=False):
        self.proto = proto
        self.idx = idx
        self.parent = parent
        self.use_sliding = use_sliding

    def __call__(self, *args, **kwargs):
        self.parent._page_in(self.idx, self.proto)
        out = self.proto(*args, **kwargs)
        # Force THIS layer to compute now, so its weights can be freed before the next
        # layer loads. Without this, mlx-lm builds the whole forward lazily and keeps
        # every layer's weights alive at once → the full model is forced into RAM → swap.
        mx.eval(out, *(a for a in args if isinstance(a, mx.array)))
        self.parent._tick()
        return out

    def __getattr__(self, name):  # defer unknown attrs to the shared proto module
        return getattr(object.__getattribute__(self, "proto"), name)


class GenericStreamingModel:
    def __init__(self, model_dir, verbose=True, max_layers=None):
        self.dir = model_dir
        self.verbose = verbose
        self.streaming = True
        self._on_layer = None
        self._t0 = 0.0
        self._done = 0
        self.w = StreamingWeights(model_dir)
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.arch = cfg.get("model_type", "?")
        Model, ModelArgs = _get_classes(cfg)
        self.args = ModelArgs.from_dict(cfg)
        self.model = Model(self.args)  # lazy params -> instantiating a >RAM model is cheap

        quant = _extract_quantization(cfg)
        if quant is not None:
            def _quant_predicate(p, m):
                if p in quant:
                    return quant[p]
                if not hasattr(m, "to_quantized"):
                    return False
                return self.w.has(f"{p}.scales")

            nn.quantize(
                self.model,
                group_size=int(quant["group_size"]),
                bits=int(quant["bits"]),
                mode=str(quant.get("mode", "affine")),
                class_predicate=_quant_predicate,
            )

        inner = getattr(self.model, "model", self.model)
        if not hasattr(inner, "layers"):
            raise RuntimeError(f"arch '{self.arch}': no model.model.layers; not supported by generic engine")
        self.inner = inner
        orig = inner.layers
        n = len(orig)
        self._cur_layer = 0

        # --- MoE detection: a layer is MoE if its mlp carries a SwitchGLU (switch_mlp) ---
        def _is_moe(layer):
            mlp = getattr(layer, "mlp", None)
            return mlp is not None and hasattr(mlp, "switch_mlp")

        moe_flags = [_is_moe(l) for l in orig]
        self.is_moe = any(moe_flags)
        self._moe_layers = {i for i, flag in enumerate(moe_flags) if flag}
        self._expert_projs = None
        self._stacked_experts = False

        # Build reusable prototype modules per distinct layer kind (supports dense,
        # uniform-MoE, AND mixed dense+MoE stacks like DeepSeek / hybrid Qwen).
        self._protos = {}
        layer_protos = []
        for i, layer in enumerate(orig):
            key = (moe_flags[i], type(layer))
            if key not in self._protos:
                self._protos[key] = layer
            layer_protos.append(self._protos[key])
        self.proto = layer_protos[0] if layer_protos else None

        if self.is_moe:
            sample = min(self._moe_layers)
            stacked_pre = f"model.layers.{sample}.mlp.switch_mlp."
            stacked_present = {
                nm[len(stacked_pre):-len(".weight")]
                for nm in self.w.weight_map
                if nm.startswith(stacked_pre) and nm.endswith(".weight")
            }
            if stacked_present:
                self._stacked_experts = True
                self._expert_projs = next(
                    (c for c in _EXPERT_PROJS if set(c.values()) <= stacked_present),
                    None,
                )
                if self._expert_projs is None:
                    raise RuntimeError(
                        f"arch '{self.arch}': unrecognized stacked expert projections {stacked_present}"
                    )
            else:
                sample_exp = next(
                    (int(nm.split(".")[2]) for nm in self.w.weight_map if ".mlp.experts." in nm),
                    sample,
                )
                spre = f"model.layers.{sample_exp}.mlp.experts.0."
                present = {
                    nm[len(spre):-len(".weight")]
                    for nm in self.w.weight_map
                    if nm.startswith(spre) and nm.endswith(".weight")
                }
                self._expert_projs = next(
                    (c for c in _EXPERT_PROJS if set(c.values()) <= present),
                    None,
                )
                if self._expert_projs is None:
                    raise RuntimeError(
                        f"arch '{self.arch}': unrecognized expert projections {present}"
                    )

            for (is_moe_key, _), proto in self._protos.items():
                if is_moe_key:
                    orig_sg = proto.mlp.switch_mlp
                    proto.mlp.switch_mlp = StreamingSwitchGLU(
                        self, orig_sg, self._expert_projs, stacked=self._stacked_experts
                    )

        # precompute per-layer tensor name lists (avoid scanning the full weight_map each layer).
        # For MoE layers, EXCLUDE routed-expert tensors — the scalpel pages them on demand.
        self._lnames = {}
        for nm in self.w.weight_map:
            if not nm.startswith("model.layers.") or "rotary_emb.inv_freq" in nm:
                continue
            i = int(nm.split(".")[2])
            if i in self._moe_layers and (".mlp.experts." in nm or ".mlp.switch_mlp." in nm):
                continue
            self._lnames.setdefault(i, []).append(nm)

        if verbose:
            moe = ""
            if self.is_moe:
                ne = getattr(self.args, "num_experts", getattr(self.args, "num_local_experts", "?"))
                tk = getattr(self.args, "num_experts_per_tok", "?")
                layout = "stacked" if self._stacked_experts else "per-expert"
                mixed = f", {len(self._moe_layers)}/{n} MoE layers" if len(self._moe_layers) < n else ""
                moe = f", MoE scalpel ({layout}): {tk}/{ne} experts/tok{mixed}"
            qtxt = f", {quant['bits']}-bit" if quant else ""
            print(
                f"streaming '{self.arch}': {n} layers, hidden={getattr(self.args, 'hidden_size', '?')}{qtxt}{moe}",
                flush=True,
            )

        self.gen_cfg_vendor = resolve_generation_config(model_dir, self.model, None)
        self.gen_cfg = dict(self.gen_cfg_vendor)
        self.gen_cfg["_origins"] = dict(self.gen_cfg_vendor.get("_origins") or {})

        self._load_resident()

        wrappers = [
            _StreamLayer(layer_protos[i], i, self, getattr(orig[i], "use_sliding", False))
            for i in range(n)
        ]
        if max_layers:  # debug: run only the first N layers (output not meaningful)
            wrappers = wrappers[:max_layers]
        inner.layers = wrappers
        self.n = len(wrappers)

    def _load_resident(self):
        # embeddings + final norm (+ lm_head if present & untied), including quantized scales/biases
        to_load = []
        for prefix in ("model.embed_tokens", "model.norm", "lm_head"):
            for suffix in _PARAM_SUFFIXES:
                nm = f"{prefix}.{suffix}"
                if self.w.has(nm):
                    to_load.append(nm)
        fetched = self.w.fetch(to_load, eval_now=False)

        def _apply(module, prefix):
            upd = {}
            for suffix in _PARAM_SUFFIXES:
                nm = f"{prefix}.{suffix}"
                if nm in fetched:
                    upd[suffix] = fetched[nm]
            if upd:
                module.update(upd)

        _apply(self.inner.embed_tokens, "model.embed_tokens")
        _apply(self.inner.norm, "model.norm")
        if hasattr(self.model, "lm_head"):
            _apply(self.model.lm_head, "lm_head")
        mx.eval(self.inner.embed_tokens.parameters(), self.inner.norm.parameters())
        if hasattr(self.model, "lm_head") and any(k.startswith("lm_head.") for k in fetched):
            mx.eval(self.model.lm_head.parameters())
        if self.verbose:
            print(f"  resident set: {self.w.bytes_read/1e9:.2f} GB", flush=True)

    def _page_in(self, i, proto=None):
        target = proto if proto is not None else self.proto
        self._cur_layer = i  # tells StreamingSwitchGLU which layer's experts to fetch
        mx.clear_cache()  # free the previous layer's weights
        pre = f"model.layers.{i}."
        names = self._lnames.get(i, [])
        fetched = self.w.fetch(names, eval_now=False)
        flat = {nm[len(pre):]: fetched[nm] for nm in names}
        target.update(tree_unflatten(list(flat.items())))
        mx.eval(target.parameters())

    def _tick(self):
        self._done += 1
        if self._on_layer is not None:
            self._on_layer(self._done, self.n, self.w.bytes_read, time.time() - self._t0)

    def __call__(self, inputs, cache, on_layer=None):
        self._on_layer = on_layer
        self._t0 = time.time()
        self._done = 0
        return self.model(inputs, cache)

    def make_cache(self):
        return make_prompt_cache(self.model)


class _Bytes:
    def __init__(self):
        self.bytes_read = 0


class ResidentModel:
    """Fast path: the model FITS in RAM, so load it fully resident and run on the
    GPU at full speed — exactly like LM Studio / Ollama. No streaming, no overhead.
    Exposes the inner mlx module + tokenizer from mlx_lm.load, plus vendor gen_cfg."""

    def __init__(self, model_dir, verbose=True):
        from mlx_lm import load as _load
        if verbose:
            print("model fits in memory — loading fully resident (GPU, fast)...", flush=True)
        self.model, self.tokenizer = _load(model_dir)  # full in-memory load + eval
        self._tok = self.tokenizer
        self.streaming = False
        self.w = _Bytes()  # bytes_read stays 0: nothing streams during generation
        self.gen_cfg_vendor = resolve_generation_config(model_dir, self.model, self.tokenizer)
        self.gen_cfg = dict(self.gen_cfg_vendor)
        self.gen_cfg["_origins"] = dict(self.gen_cfg_vendor.get("_origins") or {})
        if verbose:
            print("  loaded resident.", flush=True)

    def __call__(self, inputs, cache, on_layer=None):
        return self.model(inputs, cache)  # native forward, whole model on GPU

    def make_cache(self):
        return make_prompt_cache(self.model)
