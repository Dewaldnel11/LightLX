"""JSON-RPC command dispatch for the LightLX worker process."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from . import protocol
from ..inference.cancel import CancelToken, GenerationCancelled
from ..paths import configure as configure_paths
from .. import state as state_mod
from ..service import catalog
from ..service import trust as trust_mod


WriteFn = Callable[[dict], None]


def _pkg_version() -> str:
    try:
        from importlib.metadata import version

        return version("lightlx")
    except Exception:
        return "0.0.0"


class Worker:
    """Handle framed JSON-RPC requests and emit responses/events via ``write``."""

    def __init__(
        self,
        write: WriteFn,
        state_dir: str | None = None,
        *,
        agent_service=None,
        session_factory=None,
    ):
        if state_dir is not None:
            configure_paths(state_dir=state_dir)
        self._write = write
        self._agent = agent_service
        self._session_factory = session_factory
        self.should_shutdown = False
        self._seq_lock = threading.Lock()
        self._seqs: dict[str, int] = {}
        self._cancels: dict[str, CancelToken] = {}
        self._cancels_lock = threading.Lock()
        self._workspace: Optional[str] = None
        # Soft session cache for chat without full AgentSession wiring
        self._open_sessions: dict[str, Any] = {}

    # --- messaging helpers -------------------------------------------------

    def _request_id(self, request: dict, params: dict | None = None) -> str:
        params = params if params is not None else (request.get("params") or {})
        if params.get("requestID") is not None:
            return str(params["requestID"])
        rid = request.get("id")
        return str(rid) if rid is not None else "0"

    def _next_seq(self, request_id: str) -> int:
        with self._seq_lock:
            n = self._seqs.get(request_id, 0) + 1
            self._seqs[request_id] = n
            return n

    def _notify(self, event: str, params: dict, *, request_id: str) -> None:
        payload = {
            **params,
            "requestID": request_id,
            "seq": self._next_seq(request_id),
            "type": event,
        }
        if "protocolVersion" not in payload and event == protocol.EVENT_WORKER_READY:
            payload["protocolVersion"] = protocol.PROTOCOL_VERSION
        self._write(
            {
                "jsonrpc": "2.0",
                "method": f"notifications/{event}",
                "params": payload,
            }
        )

    def _reply(self, request: dict, result: Any) -> None:
        rid = request.get("id")
        if rid is None:
            return
        self._write({"jsonrpc": "2.0", "id": rid, "result": result})

    def _error(self, request: dict, code: int, message: str, data=None) -> None:
        rid = request.get("id")
        if rid is None:
            return
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        self._write({"jsonrpc": "2.0", "id": rid, "error": err})

    def emit_ready(self, *, request_id: str = "0") -> None:
        """Emit ``worker.ready`` (startup or after bootstrap)."""
        self._notify(
            protocol.EVENT_WORKER_READY,
            {
                "protocolVersion": protocol.PROTOCOL_VERSION,
                "runtimeVersion": _pkg_version(),
                "python": sys.version.split()[0],
            },
            request_id=request_id,
        )

    # --- dispatch ----------------------------------------------------------

    def handle(self, request: dict) -> None:
        if not isinstance(request, dict):
            return
        method = request.get("method") or ""
        params = request.get("params") if isinstance(request.get("params"), dict) else {}
        handlers = {
            protocol.CMD_APP_BOOTSTRAP: self._app_bootstrap,
            protocol.CMD_STATE_GET: self._state_get,
            protocol.CMD_SESSIONS_LIST: self._sessions_list,
            protocol.CMD_SESSIONS_OPEN: self._sessions_open,
            protocol.CMD_MODELS_LIST: self._models_list,
            protocol.CMD_WORKSPACE_SELECT: self._workspace_select,
            protocol.CMD_TRUST_SET: self._trust_set,
            protocol.CMD_CHAT_SEND: self._chat_send,
            protocol.CMD_CHAT_CANCEL: self._chat_cancel,
            protocol.CMD_WORKER_SHUTDOWN: self._worker_shutdown,
        }
        handler = handlers.get(method)
        if handler is None:
            self._error(request, -32601, f"Method not found: {method}")
            return
        try:
            handler(request, params)
        except Exception as e:
            self._error(request, -32000, str(e))

    def _app_bootstrap(self, request: dict, params: dict) -> None:
        rid = self._request_id(request, params)
        self.emit_ready(request_id=rid)
        self._reply(
            request,
            {
                "ok": True,
                "protocolVersion": protocol.PROTOCOL_VERSION,
                "runtimeVersion": _pkg_version(),
            },
        )

    def _state_get(self, request: dict, params: dict) -> None:
        self._reply(request, state_mod.load_state())

    def _sessions_list(self, request: dict, params: dict) -> None:
        limit = int(params.get("limit") or 20)
        one = params.get("onePerProject", True)
        rows = catalog.list_sessions(limit=limit, one_per_project=bool(one))
        self._reply(request, {"sessions": rows})

    def _sessions_open(self, request: dict, params: dict) -> None:
        from ..agent import sessions as session_store

        sid = params.get("sessionID") or params.get("id") or ""
        rec = session_store.load_session(str(sid))
        if not rec:
            self._error(request, -32004, f"session not found: {sid}")
            return
        self._open_sessions[str(rec.get("id") or sid)] = rec
        self._reply(request, {"session": rec})

    def _models_list(self, request: dict, params: dict) -> None:
        remote = params.get("remote")
        st = state_mod.load_state()
        rows = catalog.list_model_sources(st, remote=remote)
        self._reply(request, {"models": rows})

    def _workspace_select(self, request: dict, params: dict) -> None:
        raw = params.get("path") or params.get("workspace") or ""
        if not raw:
            self._error(request, -32602, "workspace path required")
            return
        path = str(Path(raw).expanduser().resolve())
        st = state_mod.load_state()
        st.setdefault("prefs", {})["workspace"] = path
        state_mod.save_state(st)
        self._workspace = path
        rid = self._request_id(request, params)
        self._notify(
            protocol.EVENT_STATE_CHANGED,
            {"workspace": path},
            request_id=rid,
        )
        self._reply(request, {"workspace": path})

    def _trust_set(self, request: dict, params: dict) -> None:
        ws = params.get("workspace") or self._workspace or ""
        mode = params.get("mode") or "ask"
        if not ws:
            self._error(request, -32602, "workspace required")
            return
        saved = trust_mod.set_trust(ws, mode)
        self._reply(
            request,
            {"workspace": str(Path(ws).expanduser().resolve()), "mode": saved},
        )

    def _resolve_session(self, params: dict):
        """Return a session-like object for chat.send (injectable factory or stub)."""
        sid = str(params.get("sessionID") or params.get("sessionId") or "default")
        if self._session_factory is not None:
            return self._session_factory(params)
        if sid in self._open_sessions and hasattr(self._open_sessions[sid], "provider"):
            return self._open_sessions[sid]
        # Minimal stub session for injectable agent services that ignore session shape
        ws = (
            params.get("workspace")
            or self._workspace
            or (state_mod.load_state().get("prefs") or {}).get("workspace")
            or "."
        )
        return {"id": sid, "workspace": ws}

    def _get_agent(self):
        if self._agent is not None:
            return self._agent
        from ..service.agent import AgentService

        ws = self._workspace or (state_mod.load_state().get("prefs") or {}).get("workspace") or "."
        return AgentService(workspace=ws)

    def _map_agent_event(self, kind: str, kw: dict, *, request_id: str) -> None:
        if kind in ("text", "token"):
            self._notify(
                protocol.EVENT_CHAT_TOKEN,
                {"text": kw.get("text") or kw.get("delta") or ""},
                request_id=request_id,
            )
        elif kind in ("model_start", "turn_start", "started"):
            self._notify(protocol.EVENT_CHAT_STARTED, dict(kw), request_id=request_id)
        elif kind in ("turn_end", "completed", "done"):
            self._notify(protocol.EVENT_CHAT_COMPLETED, dict(kw), request_id=request_id)
        elif kind in ("cancelled", "cancel"):
            self._notify(protocol.EVENT_CHAT_CANCELLED, dict(kw), request_id=request_id)
        elif kind == "permission":
            self._notify(
                protocol.EVENT_TOOL_PERMISSION_REQUESTED,
                dict(kw),
                request_id=request_id,
            )
        elif kind in ("tool_start", "tool"):
            self._notify(protocol.EVENT_TOOL_STARTED, dict(kw), request_id=request_id)
        elif kind in ("tool_end", "tool_done"):
            self._notify(protocol.EVENT_TOOL_COMPLETED, dict(kw), request_id=request_id)
        elif kind in ("error",):
            self._notify(protocol.EVENT_ERROR_RAISED, dict(kw), request_id=request_id)
        # Other agent bus events are ignored for Phase 1 protocol surface

    def _chat_send(self, request: dict, params: dict) -> None:
        text = params.get("text") or params.get("message") or ""
        if not text:
            self._error(request, -32602, "text required")
            return
        request_id = self._request_id(request, params)
        cancel = CancelToken()
        with self._cancels_lock:
            self._cancels[request_id] = cancel

        self._notify(protocol.EVENT_CHAT_STARTED, {}, request_id=request_id)

        def on_event(kind, **kw):
            self._map_agent_event(kind, kw, request_id=request_id)

        session = self._resolve_session(params)
        agent = self._get_agent()
        try:
            result = agent.send(
                session, text, on_event=on_event, cancel=cancel
            )
            status = getattr(result, "status", None) or (
                result.get("status") if isinstance(result, dict) else "done"
            )
            body = {
                "status": status,
                "text": getattr(result, "text", None)
                if not isinstance(result, dict)
                else result.get("text"),
                "steps": getattr(result, "steps", None)
                if not isinstance(result, dict)
                else result.get("steps"),
            }
            self._notify(
                protocol.EVENT_CHAT_COMPLETED,
                {"status": status},
                request_id=request_id,
            )
            self._reply(request, body)
        except GenerationCancelled:
            self._notify(protocol.EVENT_CHAT_CANCELLED, {}, request_id=request_id)
            self._reply(request, {"status": "cancelled"})
        except Exception as e:
            self._notify(
                protocol.EVENT_ERROR_RAISED,
                {"message": str(e)},
                request_id=request_id,
            )
            self._error(request, -32000, str(e))
        finally:
            with self._cancels_lock:
                self._cancels.pop(request_id, None)

    def _chat_cancel(self, request: dict, params: dict) -> None:
        request_id = self._request_id(request, params)
        with self._cancels_lock:
            token = self._cancels.get(request_id)
        if token is not None:
            token.set()
        self._reply(request, {"ok": True, "requestID": request_id})

    def _worker_shutdown(self, request: dict, params: dict) -> None:
        self.should_shutdown = True
        self._reply(request, {"ok": True})
