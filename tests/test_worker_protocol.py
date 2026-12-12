"""Worker JSON-RPC dispatch and stdin/stdout entrypoint tests."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

_ROOT = Path(__file__).resolve().parents[1]


def _rpc(method, *, id=None, params=None):
    msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if id is not None:
        msg["id"] = id
    return msg


class WorkerDispatchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        import lightlx.paths as paths

        paths.configure(state_dir=self.tmp)

    def tearDown(self):
        import lightlx.paths as paths

        paths.configure(state_dir=None)
        self._tmp.cleanup()

    def _worker(self, **kwargs):
        from lightlx.worker.dispatch import Worker

        out = []
        w = Worker(write=lambda msg: out.append(msg), state_dir=self.tmp, **kwargs)
        return w, out

    def test_bootstrap_emits_ready(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_APP_BOOTSTRAP, id=1, params={}))
        self.assertTrue(
            any(
                m.get("method") == f"notifications/{protocol.EVENT_WORKER_READY}"
                or (m.get("id") == 1 and m.get("result"))
                for m in out
            )
        )
        ready = next(
            m for m in out if m.get("method") == f"notifications/{protocol.EVENT_WORKER_READY}"
        )
        self.assertEqual(ready["params"]["protocolVersion"], protocol.PROTOCOL_VERSION)
        result = next(m for m in out if m.get("id") == 1)
        self.assertTrue(result["result"].get("ok"))
        self.assertIn("readiness", result["result"])
        readiness = result["result"]["readiness"]
        self.assertIn("architecture", readiness)
        self.assertGreater(readiness["memoryBytes"], 0)
        self.assertGreater(readiness["diskAvailableBytes"], 0)
        self.assertEqual(
            set(readiness["modules"]),
            {"huggingface_hub", "mlx", "mlx_lm", "numpy", "tokenizers", "transformers"},
        )
        self.assertTrue(all(isinstance(value, bool) for value in readiness["modules"].values()))

    def test_state_get_returns_state(self):
        from lightlx.state import save_state
        from lightlx.worker import protocol

        save_state(
            {
                "recent_models": ["m1"],
                "recent_sources": [],
                "prefs": {"workspace": "/tmp/ws"},
            }
        )
        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_STATE_GET, id=2))
        result = next(m for m in out if m.get("id") == 2)["result"]
        self.assertEqual(result["recent_models"], ["m1"])
        self.assertEqual(result["prefs"]["workspace"], "/tmp/ws")

    def test_bootstrap_offers_legacy_migration_and_runs_only_on_command(self):
        from lightlx.worker import protocol

        with tempfile.TemporaryDirectory() as legacy_root:
            legacy = Path(legacy_root) / ".lightlx"
            legacy.mkdir()
            (legacy / "state.json").write_text(json.dumps({"prefs": {"workspace": "/legacy"}}), encoding="utf-8")
            w, out = self._worker(migration_source=str(legacy))
            w.handle(_rpc(protocol.CMD_APP_BOOTSTRAP, id=201))
            offered = next(m for m in out if m.get("id") == 201)["result"]["migration"]
            self.assertEqual(offered["status"], "available")
            self.assertFalse((Path(self.tmp) / "migration.json").exists())

            out.clear()
            w.handle(_rpc(protocol.CMD_STATE_MIGRATE, id=202))
            migrated = next(m for m in out if m.get("id") == 202)["result"]["migration"]
            self.assertEqual(migrated["status"], "migrated")
            self.assertTrue((Path(self.tmp) / "migration.json").exists())

    def test_sessions_list_and_open(self):
        from lightlx.worker import protocol

        sess_dir = Path(self.tmp) / "sessions"
        sess_dir.mkdir(parents=True)
        rec = {
            "id": "abc123",
            "title": "demo",
            "workspace": str(Path(self.tmp) / "proj"),
            "updated": "2026-01-02T00:00:00Z",
            "created": "2026-01-01T00:00:00Z",
            "history": [],
        }
        (sess_dir / "abc123.json").write_text(json.dumps(rec), encoding="utf-8")

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_SESSIONS_LIST, id=3))
        listed = next(m for m in out if m.get("id") == 3)["result"]
        self.assertEqual(listed["sessions"][0]["id"], "abc123")

        out.clear()
        w.handle(_rpc(protocol.CMD_SESSIONS_OPEN, id=4, params={"sessionID": "abc123"}))
        opened = next(m for m in out if m.get("id") == 4)["result"]
        self.assertEqual(opened["session"]["id"], "abc123")
        self.assertEqual(opened["session"]["title"], "demo")

    def test_models_list_uses_catalog(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_MODELS_LIST, id=5, params={"remote": False}))
        result = next(m for m in out if m.get("id") == 5)["result"]
        kinds = {r["kind"] for r in result["models"]}
        self.assertIn("mlx", kinds)
        self.assertIn("huggingface", kinds)

    def test_workbench_catalog_shows_remote_connections_by_default(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_MODELS_LIST, id=20))
        kinds = {row["kind"] for row in next(m for m in out if m.get("id") == 20)["result"]["models"]}
        self.assertTrue({"ollama", "lmstudio", "openai"}.issubset(kinds))

    def test_extended_catalog_and_control_methods(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_MODELS_PROBE, id=21, params={"kind": "mlx"}))
        self.assertEqual(next(m for m in out if m.get("id") == 21)["result"]["kind"], "mlx")
        w.handle(_rpc(protocol.CMD_PERMISSION_RESOLVE, id=22, params={"permissionID": "p1", "decision": "allow"}))
        self.assertEqual(next(m for m in out if m.get("id") == 22)["result"]["decision"], "allow")
        w.handle(_rpc(protocol.CMD_SETTINGS_UPDATE, id=23, params={"settings": {"max_tokens": 99}}))
        self.assertEqual(next(m for m in out if m.get("id") == 23)["result"]["prefs"]["max_tokens"], 99)

    def test_local_model_probe_returns_preflight_details(self):
        from lightlx.worker import protocol

        model_dir = Path(self.tmp) / "demo-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "max_position_embeddings": 32768,
                    "quantization": {"bits": 4},
                }
            ),
            encoding="utf-8",
        )
        (model_dir / "model.safetensors").write_bytes(b"weights")

        w, out = self._worker()
        w.handle(
            _rpc(
                protocol.CMD_MODELS_PROBE,
                id=26,
                params={"kind": "mlx", "path": str(model_dir)},
            )
        )

        detail = next(m for m in out if m.get("id") == 26)["result"]
        self.assertTrue(detail["ok"])
        self.assertEqual(detail["architecture"], "qwen2")
        self.assertEqual(detail["contextLength"], 32768)
        self.assertEqual(detail["quantization"], "4-bit")
        self.assertEqual(detail["weightBytes"], 7)
        self.assertEqual(detail["mode"], "resident")

    def test_local_model_probe_reports_incompatible_folder(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w.handle(
            _rpc(
                protocol.CMD_MODELS_PROBE,
                id=27,
                params={"kind": "mlx", "path": self.tmp},
            )
        )

        detail = next(m for m in out if m.get("id") == 27)["result"]
        self.assertFalse(detail["ok"])
        self.assertEqual(detail["status"], "incompatible")

    def test_model_library_move_preserves_models_and_updates_recents(self):
        from lightlx.state import load_state, save_state

        source = Path(self.tmp) / "models"
        model = source / "demo-model"
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"weights")
        save_state(
            {
                "recent_models": [str(model)],
                "recent_sources": [],
                "prefs": {},
            }
        )
        destination = Path(self.tmp) / "external-models"

        w, out = self._worker()
        w.handle(
            _rpc(
                "models.library.move",
                id=28,
                params={"path": str(destination)},
            )
        )

        result = next(m for m in out if m.get("id") == 28)["result"]
        moved = destination / "demo-model"
        self.assertTrue(result["ok"])
        self.assertTrue((moved / "model.safetensors").exists())
        self.assertFalse(model.exists())
        state = load_state()
        self.assertEqual(state["prefs"]["model_library_path"], str(destination.resolve()))
        self.assertEqual(state["recent_models"], [str(moved.resolve())])

    def test_model_activation_rejects_incompatible_directory(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_MODELS_ACTIVATE, id=24, params={"path": self.tmp}))
        error = next(m for m in out if m.get("id") == 24)
        self.assertEqual(error["error"]["code"], -32010)

    def test_remote_activation_persists_active_source(self):
        from lightlx.worker import protocol
        from lightlx.state import load_state

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_MODELS_ACTIVATE, id=27, params={"path": "demo", "kind": "openai", "endpoint": "http://localhost:8000", "api_key": "secret"}))
        result = next(m for m in out if m.get("id") == 27)["result"]
        self.assertEqual(result["model"]["kind"], "openai")
        state = load_state()
        self.assertEqual(state["prefs"]["active_model"]["endpoint"], "http://localhost:8000")
        self.assertNotIn("api_key", state["prefs"]["active_model"])
        self.assertEqual(state["recent_sources"][0]["kind"], "openai")

    def test_activation_loads_and_verifies_before_becoming_active(self):
        from lightlx.worker import protocol

        provider = object()
        loaded = []

        def loader(connection):
            loaded.append(dict(connection))
            return provider, True

        w, out = self._worker(model_loader=loader)
        w.handle(
            _rpc(
                protocol.CMD_MODELS_ACTIVATE,
                id=271,
                params={"path": "demo", "kind": "openai", "endpoint": "http://localhost:8000"},
            )
        )

        result = next(m for m in out if m.get("id") == 271)["result"]
        statuses = [
            m["params"]["status"]
            for m in out
            if m.get("method") == f"notifications/{protocol.EVENT_MODEL_STATUS}"
        ]
        self.assertEqual(statuses, ["validating", "loading", "ready"])
        self.assertEqual(loaded[0]["path"], "demo")
        self.assertIs(w._loaded_provider, provider)
        self.assertEqual(result["model"]["status"], "ready")

    def test_failed_model_switch_keeps_previous_usable_connection(self):
        from lightlx.state import load_state
        from lightlx.worker import protocol

        previous_provider = object()

        def loader(connection):
            if connection["path"] == "broken":
                raise RuntimeError("load failed")
            return previous_provider, True

        w, out = self._worker(model_loader=loader)
        w.handle(
            _rpc(
                protocol.CMD_MODELS_ACTIVATE,
                id=272,
                params={"path": "working", "kind": "openai", "endpoint": "http://localhost:8000"},
            )
        )
        out.clear()

        w.handle(
            _rpc(
                protocol.CMD_MODELS_ACTIVATE,
                id=273,
                params={"path": "broken", "kind": "openai", "endpoint": "http://localhost:8000"},
            )
        )

        error = next(m for m in out if m.get("id") == 273)
        self.assertEqual(error["error"]["code"], -32011)
        self.assertEqual(w._active_model["path"], "working")
        self.assertIs(w._loaded_provider, previous_provider)
        self.assertEqual(load_state()["prefs"]["active_model"]["path"], "working")

    def test_unload_clears_persisted_active_source(self):
        from lightlx.worker import protocol
        from lightlx.state import load_state

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_MODELS_ACTIVATE, id=28, params={"path": "demo", "kind": "openai", "endpoint": "http://localhost:8000"}))
        w.handle(_rpc(protocol.CMD_MODELS_UNLOAD, id=29))
        self.assertTrue(next(m for m in out if m.get("id") == 29)["result"]["ok"])
        self.assertNotIn("active_model", load_state()["prefs"])

    def test_production_remote_activation_builds_real_agent_session(self):
        from unittest.mock import patch
        from lightlx.worker.dispatch import Worker

        w, _ = self._worker()
        w._active_model = {"kind": "openai", "path": "demo-model", "endpoint": "http://127.0.0.1:9"}
        with patch("lightlx.agent.repl.refresh_remote_provider", return_value=None):
            session = w._build_session({"workspace": self.tmp})
        self.assertEqual(session.provider.model, "demo-model")
        self.assertEqual(str(session.ws.root), str(Path(self.tmp).resolve()))

    def test_switching_conversation_ids_rehydrates_distinct_agent_sessions(self):
        from lightlx.worker.dispatch import Worker

        provider = MagicMock()
        provider.label = "fake"
        provider.kind = "fake"
        provider.context_length = 8192
        w = Worker(
            write=lambda message: None,
            state_dir=self.tmp,
            model_loader=lambda connection: (provider, True),
        )
        w._active_model = {"kind": "openai", "path": "demo", "endpoint": "http://localhost"}

        first = w._build_session({"workspace": self.tmp, "sessionID": "conversation-a"})
        first.history.append({"role": "user", "content": "first"})
        second = w._build_session({"workspace": self.tmp, "sessionID": "conversation-b"})

        self.assertIsNot(first, second)
        self.assertEqual(second.session_id, "conversation-b")
        self.assertEqual(second.history, [])

    def test_permission_resolution_unblocks_chat_callback(self):
        from lightlx.worker import protocol
        from lightlx.worker.dispatch import Worker

        out = []; w = Worker(write=lambda msg: out.append(msg), state_dir=self.tmp)
        result = []
        def ask(): result.append(w._permission_callback("write_file", {"path": "x.txt"}))
        thread = threading.Thread(target=ask); thread.start()
        deadline = time.time() + 1.0
        while time.time() < deadline and not out: time.sleep(0.005)
        event = next(m for m in out if m.get("method", "").endswith(protocol.EVENT_TOOL_PERMISSION_REQUESTED))
        permission_id = event["params"]["permissionID"]
        w.handle(_rpc(protocol.CMD_PERMISSION_RESOLVE, id=41, params={"permissionID": permission_id, "decision": "always"}))
        thread.join(timeout=1.0)
        self.assertEqual(result, ["allow"])
        from lightlx.state import load_state
        self.assertIn("write_file", load_state()["prefs"]["permission_allowlist"][str(Path.cwd())])

    def test_download_start_returns_durable_job(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_DOWNLOADS_START, id=25, params={"repo": "owner/model"}))
        result = next(m for m in out if m.get("id") == 25)["result"]
        self.assertIn(result["status"], {"queued", "running", "failed"})
        self.assertIn(result["jobID"], w._download_jobs)
        thread = w._download_threads.get(result["jobID"])
        if thread is not None:
            thread.join(timeout=2.0)

    def test_download_cancel_marks_job_and_emits_cancel_event(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        w._download_jobs["job-1"] = {"jobID": "job-1", "repo": "owner/model", "status": "running"}
        w._download_cancels["job-1"] = __import__("lightlx.inference.cancel", fromlist=["CancelToken"]).CancelToken()
        w.handle(_rpc(protocol.CMD_DOWNLOADS_CANCEL, id=26, params={"jobID": "job-1"}))
        result = next(m for m in out if m.get("id") == 26)["result"]
        self.assertEqual(result["status"], "cancelled")
        self.assertTrue(w._download_cancels["job-1"].is_set())

    def test_workspace_select_persists_pref(self):
        from lightlx.state import load_state
        from lightlx.worker import protocol

        ws = str(Path(self.tmp) / "project")
        Path(ws).mkdir()
        w, out = self._worker()
        w.handle(_rpc(protocol.CMD_WORKSPACE_SELECT, id=6, params={"path": ws}))
        result = next(m for m in out if m.get("id") == 6)["result"]
        self.assertEqual(result["workspace"], str(Path(ws).resolve()))
        self.assertEqual(load_state()["prefs"]["workspace"], str(Path(ws).resolve()))

    def test_trust_set(self):
        from lightlx.service import trust as trust_mod
        from lightlx.worker import protocol

        ws = str(Path(self.tmp) / "trusted")
        Path(ws).mkdir()
        w, out = self._worker()
        w.handle(
            _rpc(protocol.CMD_TRUST_SET, id=7, params={"workspace": ws, "mode": "auto"})
        )
        result = next(m for m in out if m.get("id") == 7)["result"]
        self.assertEqual(result["mode"], "auto")
        self.assertEqual(trust_mod.get_trust(ws), "auto")

    def test_chat_send_emits_sequenced_events(self):
        from lightlx.worker import protocol
        from lightlx.worker.dispatch import Worker

        class StubAgent:
            def send(self, session, text, *, on_event, cancel=None, **kwargs):
                on_event("text", text="hi ")
                on_event("text", text="there")
                return MagicMock(status="done", text="hi there", steps=1)

        out = []
        w = Worker(
            write=lambda msg: out.append(msg),
            state_dir=self.tmp,
            agent_service=StubAgent(),
        )
        w.handle(
            _rpc(
                protocol.CMD_CHAT_SEND,
                id=10,
                params={"text": "hello", "sessionID": "s1", "requestID": "req-10"},
            )
        )
        methods = [m.get("method") for m in out if m.get("method")]
        self.assertIn(f"notifications/{protocol.EVENT_CHAT_STARTED}", methods)
        self.assertIn(f"notifications/{protocol.EVENT_CHAT_TOKEN}", methods)
        self.assertIn(f"notifications/{protocol.EVENT_CHAT_COMPLETED}", methods)
        events = [m for m in out if m.get("method", "").startswith("notifications/")]
        seqs = [e["params"]["seq"] for e in events]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
        self.assertTrue(all(e["params"]["requestID"] == "req-10" for e in events))
        result = next(m for m in out if m.get("id") == 10)
        self.assertEqual(result["result"]["status"], "done")

    def test_chat_send_emits_only_one_terminal_completion(self):
        from lightlx.worker import protocol
        from lightlx.worker.dispatch import Worker

        class StubAgent:
            def send(self, session, text, *, on_event, cancel=None, **kwargs):
                on_event("text", text="done")
                on_event("turn_end", status="done")
                return MagicMock(status="done", text="done", steps=1)

        out = []
        worker = Worker(
            write=lambda message: out.append(message),
            state_dir=self.tmp,
            agent_service=StubAgent(),
        )
        worker.handle(_rpc(protocol.CMD_CHAT_SEND, id=30, params={"text": "hello"}))

        completed = [
            message
            for message in out
            if message.get("method") == f"notifications/{protocol.EVENT_CHAT_COMPLETED}"
        ]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["params"]["status"], "done")

    def test_chat_cancel_sets_token(self):
        from lightlx.worker import protocol
        from lightlx.worker.dispatch import Worker

        gate = threading.Event()
        done = threading.Event()

        class SlowAgent:
            def send(self, session, text, *, on_event, cancel=None, **kwargs):
                gate.set()
                for _ in range(50):
                    if cancel is not None and cancel.is_set():
                        on_event("cancelled")
                        from lightlx.inference.cancel import GenerationCancelled

                        raise GenerationCancelled()
                    time.sleep(0.01)
                on_event("text", text="late")
                return MagicMock(status="done", text="late", steps=1)

        out = []
        w = Worker(
            write=lambda msg: out.append(msg),
            state_dir=self.tmp,
            agent_service=SlowAgent(),
        )

        def run_send():
            try:
                w.handle(
                    _rpc(
                        protocol.CMD_CHAT_SEND,
                        id=11,
                        params={"text": "go", "requestID": "req-11"},
                    )
                )
            finally:
                done.set()

        t = threading.Thread(target=run_send)
        t.start()
        self.assertTrue(gate.wait(2.0))
        w.handle(_rpc(protocol.CMD_CHAT_CANCEL, id=12, params={"requestID": "req-11"}))
        self.assertTrue(done.wait(2.0))
        t.join(timeout=2.0)
        cancel_result = next(m for m in out if m.get("id") == 12)
        self.assertTrue(cancel_result["result"].get("ok"))
        methods = [m.get("method") for m in out if m.get("method")]
        self.assertIn(f"notifications/{protocol.EVENT_CHAT_CANCELLED}", methods)

    def test_async_chat_allows_cancel_on_worker_main_loop(self):
        from lightlx.worker import protocol
        from lightlx.worker.dispatch import Worker

        started = threading.Event(); stopped = threading.Event()
        class SlowAgent:
            def send(self, session, text, *, on_event, cancel=None, **kwargs):
                started.set()
                while not cancel.is_set():
                    time.sleep(0.005)
                on_event("cancelled")
                from lightlx.inference.cancel import GenerationCancelled
                raise GenerationCancelled()

        out = []
        w = Worker(write=lambda msg: out.append(msg), state_dir=self.tmp, agent_service=SlowAgent(), async_chat=True)
        w.handle(_rpc(protocol.CMD_CHAT_SEND, id=31, params={"text": "go", "requestID": "chat-31"}))
        self.assertTrue(started.wait(1.0))
        w.handle(_rpc(protocol.CMD_CHAT_CANCEL, id=32, params={"requestID": "chat-31"}))
        deadline = time.time() + 1.0
        while time.time() < deadline and not any(m.get("id") == 31 for m in out): time.sleep(0.005)
        self.assertTrue(any(m.get("id") == 32 for m in out))
        self.assertTrue(any(m.get("id") == 31 for m in out))

    def test_shutdown_flags_exit(self):
        from lightlx.worker import protocol

        w, out = self._worker()
        self.assertFalse(w.should_shutdown)
        w.handle(_rpc(protocol.CMD_WORKER_SHUTDOWN, id=99))
        self.assertTrue(w.should_shutdown)
        result = next(m for m in out if m.get("id") == 99)
        self.assertTrue(result["result"].get("ok"))

    def test_unknown_method_returns_error(self):
        w, out = self._worker()
        w.handle(_rpc("no.such.method", id=50))
        err = next(m for m in out if m.get("id") == 50)
        self.assertIn("error", err)
        self.assertEqual(err["error"]["code"], -32601)

    def test_subagent_tokens_do_not_bleed_into_chat_token(self):
        from lightlx.worker import protocol
        from lightlx.worker.dispatch import Worker

        class SubagentStub:
            def send(self, session, text, *, on_event, cancel=None, **kwargs):
                on_event("text", text="internal subagent note", depth=1)
                on_event("inference.progress", done=10, total=20, bytesRead=1_000_000_000, elapsed=1.0)
                on_event("text", text="final answer", depth=0)
                return MagicMock(status="done", text="final answer", steps=1)

        out = []
        w = Worker(write=lambda msg: out.append(msg), state_dir=self.tmp, agent_service=SubagentStub())
        w.handle(_rpc(protocol.CMD_CHAT_SEND, id=60, params={"text": "hi", "requestID": "req-60"}))

        chat_tokens = [
            m["params"]["text"]
            for m in out
            if m.get("method") == f"notifications/{protocol.EVENT_CHAT_TOKEN}"
        ]
        subagent_events = [
            m["params"]
            for m in out
            if m.get("method") == f"notifications/{protocol.EVENT_SUBAGENT_PROGRESS}"
        ]
        progress_events = [
            m["params"]
            for m in out
            if m.get("method") == f"notifications/{protocol.EVENT_INFERENCE_PROGRESS}"
        ]
        self.assertEqual(chat_tokens, ["final answer"])
        self.assertEqual(len(subagent_events), 1)
        self.assertEqual(subagent_events[0]["delta"], "internal subagent note")
        self.assertEqual(len(progress_events), 1)
        self.assertEqual(progress_events[0]["done"], 10)
        self.assertEqual(progress_events[0]["total"], 20)
        self.assertGreater(progress_events[0]["gbps"], 0.0)
        result = next(m for m in out if m.get("id") == 60)["result"]
        self.assertTrue(result.get("sessionID"))

    def test_permission_preview_contains_unified_diff_for_edit_file(self):
        from lightlx.worker.dispatch import _build_permission_preview

        p = Path(self.tmp) / "hello.py"
        p.write_text("x = 1\ny = 2\n", encoding="utf-8")
        preview = _build_permission_preview(
            "edit_file",
            {"path": "hello.py", "old_string": "x = 1", "new_string": "x = 42"},
            self.tmp,
        )
        self.assertIn("-x = 1", preview)
        self.assertIn("+x = 42", preview)
        bash_prev = _build_permission_preview("bash", {"command": "pytest -q"}, self.tmp)
        self.assertIn("$ pytest -q", bash_prev)


class WorkerEntrypointTests(unittest.TestCase):
    def test_subprocess_bootstrap_ready_shutdown(self):
        from lightlx.worker.framing import MessageReader, encode_message
        from lightlx.worker import protocol

        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "LIGHTLX_STATE_DIR": d, "PYTHONPATH": str(_ROOT)}
            proc = subprocess.Popen(
                [sys.executable, "-m", "lightlx.worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None
                # Startup may emit ready; drain until we can send bootstrap.
                startup = []
                reader = MessageReader(proc.stdout)

                def _read_one(timeout=5.0):
                    deadline = time.time() + timeout
                    while time.time() < deadline:
                        msg = reader.read()
                        if msg is not None:
                            return msg
                        if proc.poll() is not None:
                            err = (proc.stderr.read() if proc.stderr else b"") or b""
                            self.fail(f"worker exited early: {proc.returncode} {err!r}")
                        time.sleep(0.01)
                    self.fail("timed out waiting for worker message")

                # Optional startup ready
                # Send bootstrap immediately after a short wait for process start.
                time.sleep(0.05)
                proc.stdin.write(
                    encode_message(
                        _rpc(protocol.CMD_APP_BOOTSTRAP, id=1, params={})
                    )
                )
                proc.stdin.flush()

                saw_ready = False
                saw_result = False
                deadline = time.time() + 5.0
                while time.time() < deadline and not (saw_ready and saw_result):
                    msg = _read_one()
                    startup.append(msg)
                    if msg.get("method") == f"notifications/{protocol.EVENT_WORKER_READY}":
                        saw_ready = True
                        self.assertEqual(
                            msg["params"]["protocolVersion"], protocol.PROTOCOL_VERSION
                        )
                    if msg.get("id") == 1 and msg.get("result"):
                        saw_result = True
                self.assertTrue(saw_ready, f"no ready in {startup!r}")
                self.assertTrue(saw_result, f"no bootstrap result in {startup!r}")

                proc.stdin.write(
                    encode_message(_rpc(protocol.CMD_WORKER_SHUTDOWN, id=2))
                )
                proc.stdin.flush()
                # Read shutdown ack if present, then wait for clean exit.
                deadline = time.time() + 5.0
                while time.time() < deadline and proc.poll() is None:
                    r, _, _ = select.select([proc.stdout], [], [], 0.1)
                    if r:
                        reader.read()
                    else:
                        break
                self.assertEqual(proc.wait(timeout=5), 0)
                # Protocol-only on stdout: stderr may have diagnostics but no Content-Length framing required there
                if proc.stderr:
                    err = proc.stderr.read().decode("utf-8", "replace")
                    self.assertNotIn("Content-Length:", err)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2)


if __name__ == "__main__":
    unittest.main()
