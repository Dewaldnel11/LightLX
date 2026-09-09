# LightLX macOS Workbench Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract UI-independent Python inference, catalog, download, and agent services behind a Content-Length JSON-RPC worker that SwiftUI can supervise.

**Architecture:** Move model loading/generation out of `cli.py` into `lightlx.inference`, wrap agent/catalog/download behind service modules, and expose them through `lightlx.worker` using framed JSON-RPC over stdin/stdout. The existing terminal CLI keeps working by calling the same services. Cooperative cancellation tokens replace KeyboardInterrupt-only stop.

**Tech Stack:** Python 3.10+, existing MLX/mlx-lm stack, unittest/pytest, Content-Length JSON-RPC framing (same pattern as `lightlx/agent/mcp.py`)

**Spec:** [docs/superpowers/specs/2026-09-08-lightlx-macos-workbench-design.md](../specs/2026-09-08-lightlx-macos-workbench-design.md)

## Global Constraints

- Preserve all existing passing tests (`pytest -q` green after every task).
- Do not remove the terminal CLI in Phase 1; only decouple it from service paths.
- Protocol uses JSON-RPC 2.0 with `Content-Length` framing (not newline-delimited).
- Stdout is protocol-only; diagnostics go to stderr.
- Cancellation is cooperative via `threading.Event` (or equivalent), checked between tokens/layers/tool starts.
- `trust_remote_code=False` by default for tokenizers.
- State root must be configurable (not hard-coded only to `~/.lightlx` at import time).
- No SwiftUI code in Phase 1 — Python foundation only.
- Commit after each task with a focused message.

## File map

| Path | Responsibility |
|---|---|
| `lightlx/paths.py` | Configurable state/models/sessions roots |
| `lightlx/inference/__init__.py` | Public inference API |
| `lightlx/inference/model_dir.py` | `is_model_dir`, path helpers |
| `lightlx/inference/load.py` | `build_model`, `load_tokenizer` |
| `lightlx/inference/generate.py` | `generate` without StatusLine/print |
| `lightlx/inference/cancel.py` | Cancel token helpers |
| `lightlx/service/catalog.py` | Non-interactive model/session listing |
| `lightlx/service/downloads.py` | Structured Hub progress callbacks |
| `lightlx/service/agent.py` | Thin wrapper around session + `run_turn` |
| `lightlx/service/trust.py` | Ask/Auto policy checks |
| `lightlx/worker/framing.py` | Content-Length encode/decode |
| `lightlx/worker/protocol.py` | Command/event schemas + version |
| `lightlx/worker/dispatch.py` | Command handlers |
| `lightlx/worker/__main__.py` | Worker entrypoint |
| `lightlx/cli.py` | Thin terminal adapter over services |
| `tests/test_inference.py` | Inference extraction tests |
| `tests/test_worker_framing.py` | Framing tests |
| `tests/test_worker_protocol.py` | Protocol/dispatch tests |
| `tests/test_service_catalog.py` | Catalog service tests |
| `tests/test_service_trust.py` | Trust policy tests |

---

### Task 1: Configurable state paths

**Files:**
- Create: `lightlx/paths.py`
- Modify: `lightlx/state.py`, `lightlx/hub.py`, `lightlx/agent/sessions.py`
- Test: `tests/test_paths.py`

**Interfaces:**
- Produces: `get_state_dir() -> str`, `set_state_dir(path: str | None) -> None`, `STATE_DIR` remains a property-like alias or updated module globals via `configure(state_dir=...)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_paths.py
import os
import tempfile
import unittest
from pathlib import Path

class PathsTests(unittest.TestCase):
    def test_configure_state_dir_redirects_state_and_sessions(self):
        import lightlx.paths as paths
        import lightlx.state as state
        import lightlx.agent.sessions as sessions
        with tempfile.TemporaryDirectory() as d:
            root = str(Path(d) / "LightLX")
            paths.configure(state_dir=root)
            self.assertEqual(paths.get_state_dir(), root)
            self.assertTrue(str(state.STATE_FILE).startswith(root))
            self.assertTrue(str(sessions.SESS_DIR).startswith(root))
            state.save_state({"recent_models": [], "recent_sources": [], "prefs": {}})
            self.assertTrue((Path(root) / "state.json").is_file())
        paths.configure(state_dir=None)  # restore default
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q tests/test_paths.py::PathsTests::test_configure_state_dir_redirects_state_and_sessions`
Expected: FAIL (module missing or configure undefined)

- [ ] **Step 3: Implement `lightlx/paths.py` and wire dependents**

```python
# lightlx/paths.py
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
```

Update `state.py`, `hub.py`, and `sessions.py` so their module-level dirs are settable (assignable globals, not constants that are closed over incorrectly).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest -q tests/test_paths.py tests/test_agent.py::StateTests -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add lightlx/paths.py lightlx/state.py lightlx/hub.py lightlx/agent/sessions.py tests/test_paths.py
git commit -m "feat: make LightLX state root configurable"
```

---

### Task 2: Extract model-dir and cancel helpers

**Files:**
- Create: `lightlx/inference/__init__.py`, `lightlx/inference/model_dir.py`, `lightlx/inference/cancel.py`
- Modify: `lightlx/cli.py`, `lightlx/hub.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Produces: `is_model_dir(path: str) -> bool`, `CancelToken` with `.set()`, `.is_set()`, `.check()` raising `CancelledError`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_inference.py
import tempfile
import unittest
from pathlib import Path

class ModelDirTests(unittest.TestCase):
    def test_is_model_dir_requires_config_and_weights(self):
        from lightlx.inference.model_dir import is_model_dir
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertFalse(is_model_dir(str(root)))
            (root / "config.json").write_text("{}")
            self.assertFalse(is_model_dir(str(root)))
            (root / "model.safetensors").write_bytes(b"x")
            self.assertTrue(is_model_dir(str(root)))

class CancelTests(unittest.TestCase):
    def test_check_raises_when_set(self):
        from lightlx.inference.cancel import CancelToken, CancelledError
        t = CancelToken()
        t.check()  # no raise
        t.set()
        with self.assertRaises(CancelledError):
            t.check()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest -q tests/test_inference.py`
Expected: FAIL import error

- [ ] **Step 3: Implement helpers; re-export from cli for compatibility**

Move `is_model_dir` body from `cli.py` into `lightlx/inference/model_dir.py`. In `cli.py`:

```python
from .inference.model_dir import is_model_dir  # re-export
```

In `hub.py`, import `is_model_dir` from `lightlx.inference.model_dir` instead of lazy-importing from `cli`.

```python
# lightlx/inference/cancel.py
class CancelledError(Exception):
    pass

class CancelToken:
    def __init__(self):
        self._set = False
    def set(self):
        self._set = True
    def is_set(self) -> bool:
        return self._set
    def check(self):
        if self._set:
            raise CancelledError()
```

- [ ] **Step 4: Run tests**

Run: `pytest -q tests/test_inference.py tests/test_hub.py tests/test_resident_generate.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add lightlx/inference lightlx/cli.py lightlx/hub.py tests/test_inference.py
git commit -m "feat: extract model_dir and cancel token helpers"
```

---

### Task 3: Extract generate/build_model into lightlx.inference

**Files:**
- Create: `lightlx/inference/load.py`, `lightlx/inference/generate.py`
- Modify: `lightlx/cli.py`, `lightlx/agent/providers.py`
- Test: `tests/test_inference.py`, `tests/test_resident_generate.py`

**Interfaces:**
- Produces:
  - `build_model(model_dir, *, max_layers=None, verbose=False, expert_cache_gb=0, pin_attn_layers=0, wired_gb=None, skeleton_bits=None, prefetch=False, force_stream=False)`
  - `load_tokenizer(model_dir, *, trust_remote_code=False)`
  - `generate(model, tok, eos, messages, max_tokens, *, think=False, ctx_limit=8192, on_token=None, on_layer=None, tools=None, cancel=None) -> str`

- [ ] **Step 1: Write failing tests for cancel + no-print generate + trust_remote_code default**

```python
class GenerateApiTests(unittest.TestCase):
    def test_generate_signature_accepts_cancel_and_on_layer(self):
        import inspect
        from lightlx.inference.generate import generate
        params = inspect.signature(generate).parameters
        self.assertIn("cancel", params)
        self.assertIn("on_layer", params)
        self.assertNotIn("verbose", params)  # host owns UX

    def test_load_tokenizer_defaults_trust_remote_code_false(self):
        import inspect
        from lightlx.inference.load import load_tokenizer
        default = inspect.signature(load_tokenizer).parameters["trust_remote_code"].default
        self.assertIs(default, False)
```

Also extend `tests/test_resident_generate.py` so imports use `lightlx.inference.generate` / keep CLI re-exports working.

- [ ] **Step 2: Run tests — expect FAIL**

Run: `pytest -q tests/test_inference.py::GenerateApiTests`
Expected: FAIL

- [ ] **Step 3: Move implementation**

Move `build_model`, `load_tokenizer`, `_encode`, `_ids_from_template`, `_trim_prompt`, `_generate_resident`, and `generate` logic into `lightlx/inference/`. Strip `StatusLine` and `print` from the service path. Honor `cancel.check()` inside resident and streaming loops between tokens/layers. Raise `CancelledError` (catchable by callers) instead of relying on KeyboardInterrupt.

`cli.generate` becomes a thin wrapper that optionally wires `StatusLine` for TTY verbose mode, then calls `inference.generate`.

`MlxLocal` in `providers.py` must import generate from `lightlx.inference.generate`, not `cli`.

- [ ] **Step 4: Run full suite**

Run: `pytest -q`
Expected: all previously passing tests still pass; new tests pass

- [ ] **Step 5: Commit**

```bash
git add lightlx/inference lightlx/cli.py lightlx/agent/providers.py tests/test_inference.py tests/test_resident_generate.py
git commit -m "feat: extract inference generate/load from CLI"
```

---

### Task 4: Catalog and downloads services

**Files:**
- Create: `lightlx/service/__init__.py`, `lightlx/service/catalog.py`, `lightlx/service/downloads.py`
- Modify: `lightlx/hub.py` (ensure progress callback is structured)
- Test: `tests/test_service_catalog.py`

**Interfaces:**
- Produces:
  - `list_model_sources(state, *, remote=None) -> list[dict]`
  - `list_sessions(*, limit=20, one_per_project=True) -> list[dict]`
  - `probe_source(kind, **opts) -> dict`
  - `start_download(repo_or_path, *, on_progress, cancel=None) -> str`  # local path

Progress callback signature:

```python
def on_progress(phase: str, *, bytes_done: int = 0, bytes_total: int = 0, message: str = "") -> None: ...
```

Phases: `"resolve" | "download" | "convert" | "verify"`

- [ ] **Step 1: Write failing catalog/download tests**

```python
# tests/test_service_catalog.py
class CatalogTests(unittest.TestCase):
    def test_list_model_sources_includes_local_kinds_by_default(self):
        from lightlx.service.catalog import list_model_sources
        rows = list_model_sources({"recent_sources": [], "prefs": {}}, remote=False)
        kinds = {r["kind"] for r in rows}
        self.assertIn("mlx", kinds)
        self.assertIn("huggingface", kinds)
        self.assertNotIn("ollama", kinds)

    def test_list_model_sources_remote_includes_ollama_lmstudio(self):
        from lightlx.service.catalog import list_model_sources
        rows = list_model_sources({"recent_sources": [], "prefs": {}}, remote=True)
        kinds = {r["kind"] for r in rows}
        self.assertTrue({"ollama", "lmstudio", "openai"} <= kinds)
```

```python
# in tests/test_hub.py or test_service_catalog.py
class DownloadProgressTests(unittest.TestCase):
    def test_acquire_reports_structured_progress(self):
        # mock api + snapshot_download; assert on_progress called with phase="download"
        ...
```

- [ ] **Step 2: Run — expect FAIL**

- [ ] **Step 3: Implement services without `input()`**

`catalog.list_model_sources` reuses `list_connect_kinds` / `iter_recents` from `discover.py` but never calls pickers. Downloads wrap `hub.acquire` and convert `_HubTqdm` / print progress into `on_progress` callbacks (no stdout writes when a callback is provided).

- [ ] **Step 4: Run tests**

Run: `pytest -q tests/test_service_catalog.py tests/test_hub.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add lightlx/service lightlx/hub.py tests/test_service_catalog.py tests/test_hub.py
git commit -m "feat: add non-interactive catalog and download services"
```

---

### Task 5: Agent service + trust policy

**Files:**
- Create: `lightlx/service/agent.py`, `lightlx/service/trust.py`
- Modify: `lightlx/agent/tools.py` (optional hook for permission gate)
- Test: `tests/test_service_trust.py`, extend `tests/test_agent.py`

**Interfaces:**
- Produces:
  - `TrustMode = Literal["ask", "auto"]`
  - `TrustPolicy.decide(tool_name, args, *, workspace, mode) -> "allow" | "deny" | "confirm"`
  - `AgentService.send(session, text, *, on_event, completion_mode="auto", cancel=None) -> AgentResult`

Trust rules (from spec):
- Ask: confirm writes, edits, shell, MCP mutations
- Auto: allow in-workspace reads/writes/shell; confirm outside workspace, privilege escalation, destructive, credentials, sensitive MCP

- [ ] **Step 1: Write failing trust tests**

```python
# tests/test_service_trust.py
class TrustPolicyTests(unittest.TestCase):
    def test_ask_mode_confirms_write_file(self):
        from lightlx.service.trust import TrustPolicy
        p = TrustPolicy(workspace="/tmp/ws", mode="ask")
        self.assertEqual(p.decide("write_file", {"path": "/tmp/ws/a.py"}), "confirm")

    def test_auto_allows_in_workspace_write(self):
        from lightlx.service.trust import TrustPolicy
        p = TrustPolicy(workspace="/tmp/ws", mode="auto")
        self.assertEqual(p.decide("write_file", {"path": "/tmp/ws/a.py"}), "allow")

    def test_auto_confirms_outside_workspace(self):
        from lightlx.service.trust import TrustPolicy
        p = TrustPolicy(workspace="/tmp/ws", mode="auto")
        self.assertEqual(p.decide("write_file", {"path": "/etc/passwd"}), "confirm")

    def test_read_tools_always_allowed_in_workspace(self):
        from lightlx.service.trust import TrustPolicy
        p = TrustPolicy(workspace="/tmp/ws", mode="ask")
        self.assertEqual(p.decide("read_file", {"path": "/tmp/ws/a.py"}), "allow")
```

- [ ] **Step 2: Run — expect FAIL**

- [ ] **Step 3: Implement TrustPolicy + AgentService**

`AgentService` wraps existing `run_turn` / `resume_pending` without terminal printers. Events pass through unchanged. Cancel token is threaded into provider complete / run_agent when available (if wiring cancel through the full agent loop is large, at minimum check cancel between agent iterations in `run_agent`).

- [ ] **Step 4: Run tests**

Run: `pytest -q tests/test_service_trust.py tests/test_agent.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add lightlx/service/trust.py lightlx/service/agent.py lightlx/agent/loop.py tests/test_service_trust.py
git commit -m "feat: add trust policy and agent service facade"
```

---

### Task 6: Worker framing + protocol version

**Files:**
- Create: `lightlx/worker/__init__.py`, `lightlx/worker/framing.py`, `lightlx/worker/protocol.py`
- Test: `tests/test_worker_framing.py`

**Interfaces:**
- Produces:
  - `PROTOCOL_VERSION = "1.0"`
  - `encode_message(obj: dict) -> bytes`
  - `MessageReader` that yields decoded dicts from a byte stream
  - Command/event type name constants matching the spec

- [ ] **Step 1: Write framing tests**

```python
# tests/test_worker_framing.py
import io
import json
import unittest

class FramingTests(unittest.TestCase):
    def test_round_trip(self):
        from lightlx.worker.framing import encode_message, MessageReader
        payload = {"jsonrpc": "2.0", "id": 1, "method": "app.bootstrap", "params": {}}
        raw = encode_message(payload)
        self.assertTrue(raw.startswith(b"Content-Length: "))
        self.assertIn(b"\r\n\r\n", raw)
        reader = MessageReader(io.BytesIO(raw))
        self.assertEqual(reader.read(), payload)

    def test_handles_embedded_newlines_in_text(self):
        from lightlx.worker.framing import encode_message, MessageReader
        payload = {"jsonrpc": "2.0", "method": "chat.token", "params": {"text": "a\nb\n"}}
        raw = encode_message(payload)
        self.assertEqual(MessageReader(io.BytesIO(raw)).read(), payload)
```

Mirror MCP framing in `lightlx/agent/mcp.py` (`Content-Length: N\r\n\r\n` + body).

- [ ] **Step 2: Run — expect FAIL**

- [ ] **Step 3: Implement framing + protocol constants**

- [ ] **Step 4: Run — expect PASS**

- [ ] **Step 5: Commit**

```bash
git add lightlx/worker tests/test_worker_framing.py
git commit -m "feat: add Content-Length JSON-RPC framing for worker"
```

---

### Task 7: Worker dispatch + entrypoint

**Files:**
- Create: `lightlx/worker/dispatch.py`, `lightlx/worker/__main__.py`
- Modify: `pyproject.toml` (optional console script `lightlx-worker`)
- Test: `tests/test_worker_protocol.py`

**Interfaces:**
- Produces: `Worker` class with `handle(request) -> None` emitting responses/events via write callback
- Commands implemented in Phase 1 (minimum viable):
  - `app.bootstrap` → `worker.ready`
  - `state.get`
  - `sessions.list` / `sessions.open`
  - `models.list`
  - `workspace.select`
  - `trust.set`
  - `chat.send` / `chat.cancel` (with fake or stubbed provider in tests)
  - `worker.shutdown`

- [ ] **Step 1: Write subprocess + unit dispatch tests**

```python
# tests/test_worker_protocol.py
class WorkerDispatchTests(unittest.TestCase):
    def test_bootstrap_emits_ready(self):
        from lightlx.worker.dispatch import Worker
        out = []
        w = Worker(write=lambda msg: out.append(msg), state_dir=self.tmp)
        w.handle({"jsonrpc": "2.0", "id": 1, "method": "app.bootstrap", "params": {}})
        # response for id=1 plus notification worker.ready
        methods = [m.get("method") or m.get("result", {}).get("ok") for m in out]
        self.assertTrue(any(m.get("method") == "notifications/worker.ready" or
                            (m.get("id") == 1 and m.get("result")) for m in out))
```

Also add a framing integration test: spawn `python -m lightlx.worker` with a temporary state dir, send bootstrap, read ready, send shutdown.

- [ ] **Step 2: Run — expect FAIL**

- [ ] **Step 3: Implement Worker + `__main__.py`**

`__main__.py` loop:
1. configure state dir from env `LIGHTLX_STATE_DIR` or argv
2. write `worker.ready` notification
3. read framed messages forever; dispatch; on `worker.shutdown` exit 0
4. never write non-protocol bytes to stdout

Events use monotonically increasing `seq` per `requestID`.

- [ ] **Step 4: Run full suite**

Run: `pytest -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add lightlx/worker pyproject.toml tests/test_worker_protocol.py
git commit -m "feat: add LightLX JSON-RPC worker entrypoint"
```

---

### Task 8: Phase 1 verification + docs note

**Files:**
- Modify: `docs/DESIGN.md` (short section: worker / service boundary)
- Test: full suite

- [ ] **Step 1: Run full verification**

```bash
pytest -q
python -m compileall -q lightlx tests
python -m lightlx.worker --help 2>/dev/null || python -c "import lightlx.worker"
```

Expected: suite green; worker importable

- [ ] **Step 2: Document in DESIGN.md** the service/worker boundary and that terminal CLI now adapts over services

- [ ] **Step 3: Commit**

```bash
git add docs/DESIGN.md
git commit -m "docs: document Phase 1 worker service boundary"
```

---

## Phase 1 done when

- Configurable state root works
- Inference lives outside `cli.py` with cancel + no stdout progress on the service path
- Catalog/downloads/agent/trust services exist and are tested
- `python -m lightlx.worker` speaks framed JSON-RPC and handles bootstrap / sessions.list / models.list / shutdown
- Existing terminal CLI still runs via compatibility wrappers
- `pytest -q` is green

## Later phases (not in this plan)

- Phase 2: SwiftUI `WorkerClient` + restoration shell
- Phase 3: Workbench chat / composer / inspector
- Phase 4: Model Library + downloads UI + first-run
- Phase 5: Permission cards, recovery, packaging, notarization
- Phase 6: Remove terminal entry after acceptance

---

## Spec coverage checklist

| Spec requirement | Task |
|---|---|
| Configurable state root | 1 |
| Extract inference from CLI | 2–3 |
| Cancel tokens | 2–3, 5, 7 |
| Catalog without input() | 4 |
| Structured download progress | 4 |
| Agent service / event bus | 5 |
| Trust Ask/Auto | 5 |
| Content-Length JSON-RPC | 6–7 |
| worker.ready / shutdown | 7 |
| trust_remote_code default false | 3 |
| Preserve Python tests | every task |
