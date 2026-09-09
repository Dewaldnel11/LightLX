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
