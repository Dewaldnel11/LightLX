# LightLX — Design Notes

How LightLX runs models that don't fit in RAM, why it's built the way it is, and
what we measured along the way. Everything in the streaming sections is from runs
on a **MacBook Pro M4 Pro, 24 GB** unified memory. Later sections cover
**resident decode** (vendor sampling), **Hub acquire**, and the **local coding
agent** (resident MLX first; Ollama / LM Studio behind `LIGHTLX_REMOTE=1`).

---

## The problem: the memory wall

A transformer must read every weight it uses for **every token**. Tools like LM
Studio and Ollama load the whole model into RAM first — so the largest model you
can run is capped by your memory. No Apple Silicon machine, not even a 512 GB Mac
Studio, can hold full-precision GLM-5.2 (~1.5 TB).

But a model that doesn't fit in **RAM** usually *does* fit on **disk**. LightLX
runs it from there: keep a small part resident, stream the rest layer-by-layer as
each token needs it, and free it again. The model never has to fit in memory — only
on the SSD.

The cost is speed, and it's honest physics:

```
tokens/sec  ≈  disk bandwidth  ÷  active bytes per token
```

A dense model reads its *entire* weight set per token; a Mixture-of-Experts model
reads only the handful of experts the router picks. LightLX exploits that.

---

## Three execution modes (auto-selected)

LightLX picks a mode by size, then architecture:

1. **Resident** — the model fits in RAM → `mlx_lm.load` once, then
   `mlx_lm.stream_generate` with the publisher's `generation_config`. No
   layer-by-layer weight streaming.
2. **Generic streaming** — too big for RAM, any mlx-lm-supported architecture:
   - **Dense** (Llama, Qwen, Mistral, Gemma, Phi): stream each decoder layer.
   - **MoE** (Mixtral, Qwen2/3-MoE, OLMoE, DeepSeek): stream only the routed
     top-k experts per token — the *scalpel* (see below).
3. **GLM-5.2** — a bespoke MoE-native engine for the 753B flagship, with a
   resident skeleton and the MLA / DSA specifics.

The math always comes from mlx-lm's real forward pass — LightLX replaces only
weight *residency*, never the numerics. Output is **bit-identical to native**
(verified `max|Δ logits| = 0` on both a dense and an MoE model).

---

## How streaming works

MLX is lazy: instantiating `Model(args)` allocates *lazy* zero-parameters that are
never materialized, so building a model far larger than RAM costs almost nothing.
LightLX then:

- loads a small **resident set** (embeddings, final norm, lm_head) once;
- replaces each decoder layer with a wrapper that **pages that layer's weights in
  from disk, runs the real forward, then frees them** before the next layer;
- forces `mx.eval` + `mx.clear_cache()` per layer so peak memory stays bounded.

### Why `pread`, not `mmap` — the swap fix

The first version read tensors with `mx.load`, which **mmaps** the safetensors
shards. On a model larger than RAM this is catastrophic: every mmap'd page lands in
the OS page cache, and macOS then **swaps out process memory** to keep those pages
resident. Measured on a 28 GB dense model (Qwen3-14B) on 24 GB: **~170 s/token**
with **+10 GB of swap** during a single read — pure thrash.

The fix: read each tensor with direct `os.pread` → `np.frombuffer` (bf16 via
`ml_dtypes`) → `mx.array`. `pread` pages are immediately reclaimable, so there's no
swap pressure. Result: **170 → 11 s/token (~15×), zero swap growth, bit-identical
output.** This single change is what makes out-of-core inference viable, and it
holds at **1.5 TB scale** (the GLM-5.2 run showed swap *declining*).

---

## The MoE scalpel

A Mixture-of-Experts layer has many experts (64–256) but the router activates only
a few per token (top-8). So per token you need a small, *data-dependent* slice of
the model — and that's exactly what streaming can exploit.

mlx-lm represents experts with one shared module, `SwitchGLU`, whose
`SwitchLinear.__call__` does `mx.gather_mm(x, weight[indices])`. The key insight:
**if you supply only the routed experts' weights and remap the indices, the result
is identical.** And the HF format stores experts as *separate* per-expert tensors
(`...mlp.experts.{e}.gate_proj.weight`), so they can be read individually.

LightLX swaps in a `StreamingSwitchGLU` that holds **no expert weights**. On each
call it reads only the unique routed experts for the current layer from disk,
stacks them, remaps the indices, and runs `SwitchGLU`'s exact math. Because nearly
every mlx-lm MoE architecture shares `SwitchGLU`, this **one replacement** covers
Mixtral, Qwen2/3-MoE, OLMoE, DeepSeek, and more — verified bit-identical (`Δ=0`) on
OLMoE.

> **Why this matters:** streaming *whole* MoE layers would read every expert
> (~all 256/layer on GLM-5.2). Reading only the routed experts is ~16–32× less I/O
> per token — the difference between a model that finishes a token in minutes and one
> that effectively never does.

v0 supports **uniform-MoE** models (every layer MoE); mixed dense/MoE stacks raise a
clear error.

---

## Performance: the measured truth

Single-stream decode is bound by `seconds/token = active-bytes ÷ disk-speed`. On
24 GB you can keep only a small fraction resident, so the rest streams every token.
We tried several software optimizations and **measured** each one:

| Optimization | Result | Why |
|---|---|---|
| Expert LRU cache | **~0% hit** | MoE routing is too diverse; 24 GB caches almost nothing |
| Async prefetch | **0.99×** | prefill is largely disk-*idle* — not I/O-bound to begin with |
| Gather/scatter MoE | **0.76× (slower)** | overhead-bound; for real prompts ~all experts activate anyway |
| Read/compute overlap | **0.86× (slower)** | decode compute is µs/layer — nothing to hide the read behind |
| Queue-depth (parallel reads) | **~1.25×** | the SSD is near its ceiling for this access pattern |
| `--fast` (4-bit skeleton) | **~1.2×** | the one win — the skeleton stops streaming |

### Where a layer's time actually goes

Per decoder layer (Qwen3-14B, internal SSD), measured:

| stage | time | share |
|---|---|---|
| disk read | ~175 ms | **~87%** |
| copy → mx.array (one CPU core) | ~25 ms | ~12% |
| GPU compute | ~1.5 ms | **<1%** |

This is why the CPU and GPU look idle: **LLM decode is memory-bound, not
compute-bound** (~1 FLOP per byte moved; a GPU wants ~20). Even a *resident* 14B on
this machine would cap around 10 tok/s — limited by RAM bandwidth (273 GB/s), with
the GPU mostly waiting. Streaming just swaps RAM for an SSD ~70–100× slower, turning
that invisible wait into a visible one. The only way to use the GPU is **batching**
many sequences (throughput), which a single interactive chat doesn't have.

### Conclusion

No software trick is a big win on 24 GB + a ~1 GB/s drive. The real levers are
outside the box:

1. **Faster storage** (Thunderbolt-5 NVMe, ~5 GB/s) — the cleanest ~5× at full
   precision; disk bandwidth is 87% of the time and scales linearly.
2. **More RAM / lower precision** — shrink the bytes that stream per token.
3. **Two-tier** — a small resident model for instant replies, the big one on demand.

---

## Validation

- **Dense, bit-identical:** generic engine vs native mlx-lm on Qwen2 → `Δ = 0`.
- **MoE, bit-identical:** `StreamingSwitchGLU` vs native `SwitchGLU` on OLMoE →
  `max|Δ logits| = 0.0000`, both predict the same token.
- **Flagship, end-to-end:** full unquantized **GLM-5.2 (1.4 TB, 753B MoE)** on a
  24 GB M4 Pro: `The capital of France is` → **`Paris.`** Skeleton wired ~12 GB,
  712 s for prefill + 2 tokens, 465 GB streamed, **zero swap thrash**.

---

## Limitations (v0)

- Streaming is slow by design — tens of seconds to minutes per token on a ~1 GB/s
  drive. Full precision is the trade.
- Generic MoE supports **uniform-MoE** models only (mixed dense/MoE raises).
- GLM-5.2: context ≤ 2048 (the DSA sparse-attention indexer is bypassed — exact
  below `index_topk = 2048`).
- Requires the model as safetensors with a `config.json`, fitting on disk.
- Streaming decode is greedy. Resident decode uses the model's sampler.

---

## Resident decode and vendor sampling

`ResidentModel` keeps the inner mlx-lm module, tokenizer, and a resolved
generation config (`lightlx/sampler.py`). First hit per field wins:

1. `generation_config.json`
2. nested `generation_config` in `config.json` / `text_config`
3. mlx model / tokenizer objects
4. Hugging Face card YAML (`generation_parameters`)
5. mlx-lm sampler defaults (unset fields stay unset — no LightLX house temp)

`prefs["sampler"]` from `/menu` (`t`) is the only user override. The old
`prefs["temperature"]` default is ignored on the resident path. Load prints
the active sampler, e.g. `temp 0.6 · top_p 0.95 · from generation_config.json`.
`typical_p` is recorded from vendor files; mlx-lm has no typical-p hook.

Streaming still uses the layer spinner and greedy `mx.argmax`.

---

## Hub acquire and GGUF

`lightlx/hub.py` downloads into `~/.lightlx/models/<org>--<name>`:

- Size gate: weight bytes must be **< 0.65 × RAM**. If not, prefer an
  `mlx-community` **4-bit then 8-bit** sibling; already-quantized and still too
  big fails with a clear message.
- Already-MLX / safetensors repos download as-is; others run `mlx_lm.convert`.
- **GGUF-only** Hub ids: follow `cardData.base_model` and acquire that source.
  No base model (or a local `.gguf` file) is refused — LightLX does not serve
  llama.cpp.

The default picker (`lightlx/agent/discover.py`) is: resume sessions, recent
**MLX** folders, local MLX folder, Download Hugging Face. Ollama / LM Studio /
custom OpenAI appear only with `LIGHTLX_REMOTE=1`.

---

## Local coding agent

The agent is a REPL over the same `lightlx` entrypoint. Default path: pick an
MLX folder or Hub download, set a workspace, tools run against that tree.
Resident MLX sets `native_tools=True` so OpenAI tool schemas go into
`apply_chat_template(..., tools=)`; parsed output still uses
`parse_text_tool_calls`. If the template rejects `tools=`, the text-tool prompt
is injected. Streaming MLX stays on text tools.

Remote servers (Ollama / LM Studio / custom) are the same agent when
`LIGHTLX_REMOTE=1`.

### Single-slot local GPUs

LM Studio serves **one** loaded model. Overlapping `/v1/chat/completions`
streams (several `task` subagents in one turn) make the server log
`Client disconnected. Stopping generation...`. The parent turn then ends with
no `[DONE]` and no text — which used to look like a successful empty reply.

LightLX therefore:

- sets `parallel_safe = False` on LM Studio and MLX, so tools/`task` run
  **one at a time** (prompts say one subagent after another, not same-turn
  parallel);
- treats a stream that ends without `[DONE]` as `disconnected`;
- retries **once** on an empty completion, then status `empty` with a visible
  line (“model returned nothing”);
- streams answer tokens into the chat as they arrive;
- does not abort the HTTP connection because Qwen-style **reasoning** tokens
  repeat (“wait/hmm”) — only repeating **answer** text trips the loop detector.

Kickoff maps the repo with `list_dir` / `glob` / `read_file` in the parent
turn (or a single `task`, not a fan-out).

### Plan gate

`/kickoff <goal>` is **plan only**. After a non-empty plan:

- `/approve` — implement that plan in a new turn;
- `/deny` — drop it.

There is no silent “looks done” with nothing to accept.

### Terminal UI

The agent uses a two-row sticky footer (input + context meter) and a slash
palette when you type `/`. DECSTBM + cursor-save is unreliable across some
macOS Terminal profiles (a grey block covering the window was that path
failing). Set `LIGHTLX_STICKY_BAR=0` to fall back to a plain `›` prompt.

Subagents emit `subagent_start` / `subagent_step` / `subagent_end`. The UI
shows a pulsing bar and the live step count while they run, and stops the
animation before printing tool/text lines so the bar cannot overwrite them.

### State persistence

`~/.lightlx/state.json` is written atomically: serialize to a tempfile in the
same directory, `fsync`, then `os.replace`. A crash mid-save cannot leave an
empty or truncated file.

### Brain

`~/.lightlx/brain/` holds a tiny `DIGEST.md` plus grep-able records.
Idle extract is **off** until `/brain on`. `/brain` with no args prints status.

### Completion loop

After a no-tool reply on an **implementation** turn (`/approve`, or a user
message like “write/fix/implement…”), the harness audits the transcript. If
the model only narrated, dumped a file in chat, or searched without
`write_file`/`edit_file`, LightLX injects a sequential check-in (up to 6)
instead of returning to `›`. `/kickoff` and questions skip this. After 6
failed check-ins the status is `incomplete`, not `done`.

---

## Host / worker boundary (macOS Workbench Phase 1)

The terminal CLI remains the default interactive entrypoint. Inference, catalog,
downloads, trust, and agent turns also live behind UI-independent modules so a
native host can drive the same core:

| Layer | Role |
|---|---|
| `lightlx.paths` | Configurable state root (`~/.lightlx` by default; Application Support in the app) |
| `lightlx.inference` | `build_model` / `load_tokenizer` / `generate` + cancel tokens — no StatusLine / stdout progress |
| `lightlx.service` | Non-interactive catalog, downloads, trust Ask/Auto, agent facade |
| `lightlx.worker` | Supervised JSON-RPC 2.0 over stdin/stdout with `Content-Length` framing (`python -m lightlx.worker`) |

Stdout is protocol-only; diagnostics go to stderr. The CLI adapts over the same
inference path (TTY StatusLine wrapper). Spec:
`docs/superpowers/specs/2026-09-08-lightlx-macos-workbench-design.md`.

## macOS Workbench Phase 2 boundary

The native shell lives in `macos/LightLXWorkbench`. `LightLXWorkbenchCore`
owns Content-Length framing, JSON-RPC envelopes, ordered notification events,
restoration snapshots, and the supervised `WorkerClient`; the SwiftUI
executable owns only window/navigation state. In development the client launches
`python3 -m lightlx.worker`; the packaged app will resolve the bundled
`lightlx-worker` executable and pass an Application Support state directory.

The client treats `notifications/worker.ready` as the readiness handshake,
correlates response IDs without replaying requests, drains stderr as bounded
diagnostics, and surfaces unexpected exits as recovery state. The shell opens
immediately from the last atomic `WorkbenchSnapshot` while the worker starts.
Production chat turns run off the worker's stdin dispatch loop, so
`chat.cancel` remains readable while inference or tools are running; worker
output is serialized to prevent concurrent event frames from interleaving.
Swift checks can be run without SwiftPM's restricted cache location with:

```bash
swiftc -typecheck -module-name LightLXWorkbenchCore \
  -module-cache-path /private/tmp/lightlx-swift-cache \
  macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/*.swift
```

Packaging scaffolding is in `scripts/package_macos.sh`. It requires an
arm64-only Python 3.12 runtime and locked wheelhouse through
`LIGHTLX_PYTHON_RUNTIME` and `LIGHTLX_WHEELHOUSE`; signing is enabled with
`LIGHTLX_SIGNING_IDENTITY`. The deterministic worker smoke test is
`scripts/acceptance_worker.py`. Terminal CLI removal remains gated on the full
clean-user packaged journeys in the Workbench specification.

---

## Native C+GCD I/O, KV-Cache Reuse & Workbench Phase 3 Hardening

- **Native Apple C + Grand Central Dispatch I/O (`lightlx/csrc/fastio.c`, `lightlx/_fastio.py`)**:
  `StreamingWeights` now maintains a thread-safe refcounted LRU file descriptor cache opened
  with Darwin `fcntl(fd, F_NOCACHE, 1)`, reads directly into pre-allocated contiguous `numpy`
  buffers (eliminating intermediate Python `bytes` and `b"".join` double copies), and issues
  parallel NVMe queue-depth `pread` batches via `dispatch_apply` outside the GIL—including
  direct strided slice reads for stacked MoE tensors (`read_batch_stacked`) with zero `mx.stack`.
- **Hybrid Dense+MoE, Quantized Streaming & Prefix KV-Cache Reuse (`lightlx/generic.py`, `lightlx/inference/generate.py`)**:
  `GenericStreamingModel` supports mixed dense/MoE architectures via per-kind prototypes, both
  unstacked HF and stacked `mlx-community` 4-bit/8-bit MoE shards, non-greedy vendor sampling,
  prefix-matched KV-cache reuse across multi-turn chats and agent tool steps, and optional
  speculative decoding (`draft_model`).
- **Workbench Reliability & Native UX (`macos/LightLXWorkbench`, `lightlx/worker/dispatch.py`)**:
  Cooperative `cancel` and streaming `inference.progress` telemetry propagate end-to-end through
  `run_agent` → `MlxLocal`/`OpenAICompat` → JSON-RPC → SwiftUI; `chat.send` persists and forwards
  conversation `sessionID`s; subagent tokens (`depth > 0`) stay isolated in `subagent.progress`;
  inference and model lifecycle share a worker lock; remote API keys persist via macOS Keychain
  (`KeychainCredentialStore`); and `ChatView` renders Markdown, copyable fenced code blocks,
  collapsible `<think>` reasoning blocks, and unified diff previews on `Ask` permission cards.
