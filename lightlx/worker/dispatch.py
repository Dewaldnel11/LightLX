"""JSON-RPC command dispatch for the LightLX worker process."""

from __future__ import annotations

import difflib
import sys
import threading
import os
import uuid
import platform
import importlib.util
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

from .._version import VERSION
from . import protocol
from ..inference.cancel import CancelToken, GenerationCancelled
from ..paths import configure as configure_paths, get_state_dir
from .. import state as state_mod
from ..service import catalog
from ..service import trust as trust_mod


WriteFn = Callable[[dict], None]


def _pkg_version() -> str:
    return VERSION


def _build_permission_preview(name: str, args: dict, workspace: str) -> str:
    """Build a human-readable diff or command preview for Ask permission cards."""
    args = args or {}
    if name == "bash":
        cmd = str(args.get("command") or "").strip()
        wd = str(args.get("workdir") or workspace or ".")
        return f"$ {cmd}\n(workdir: {wd})" if cmd else ""
    if name in ("edit_file", "write_file"):
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return ""
        try:
            ws_root = Path(workspace or ".").expanduser().resolve()
            target = Path(raw_path).expanduser()
            if not target.is_absolute():
                target = ws_root / target
            target = target.resolve()
            old_lines: list[str] = []
            if target.is_file():
                old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            if name == "edit_file":
                old_str = str(args.get("old_string") or "")
                new_str = str(args.get("new_string") or "")
                if old_lines:
                    old_text = "\n".join(old_lines)
                    replace_all = bool(args.get("replace_all"))
                    new_text = (
                        old_text.replace(old_str, new_str)
                        if replace_all
                        else old_text.replace(old_str, new_str, 1)
                    )
                    new_lines = new_text.splitlines()
                else:
                    old_lines = old_str.splitlines()
                    new_lines = new_str.splitlines()
            else:
                new_lines = str(args.get("content") or "").splitlines()
            diff = list(
                difflib.unified_diff(
                    old_lines,
                    new_lines,
                    fromfile=f"a/{raw_path}",
                    tofile=f"b/{raw_path}",
                    lineterm="",
                    n=2,
                )
            )
            if len(diff) > 120:
                diff = diff[:120] + [f"… ({len(diff) - 120} more diff lines)"]
            return "\n".join(diff)
        except Exception:
            return ""
    return ""


def _module_available(name: str) -> bool:
    """Return True if ``name`` is importable.

    ``importlib.util.find_spec`` raises ``ValueError`` when ``sys.modules``
    holds a spec-less stub (as test doubles do). Treat an already-imported
    module as available instead of crashing bootstrap.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError):
        return name in sys.modules


class Worker:
    """Handle framed JSON-RPC requests and emit responses/events via ``write``."""

    def __init__(
        self,
        write: WriteFn,
        state_dir: str | None = None,
        *,
        agent_service=None,
        session_factory=None,
        model_loader=None,
        migration_source=None,
        async_chat=False,
    ):
        if state_dir is not None:
            configure_paths(state_dir=state_dir)
        self._migration_source = migration_source
        self.migration = {"status": "not_checked"}
        if state_dir is not None:
            try:
                from ..service.migration import inspect_legacy_state
                self.migration = inspect_legacy_state(source=migration_source, destination=state_dir)
            except Exception as exc:
                self.migration = {"status": "failed", "error": str(exc)}
        self._write_fn = write
        self._write_lock = threading.Lock()
        self._agent = agent_service
        self._session_factory = session_factory
        self._model_loader = model_loader
        self._async_chat = bool(async_chat)
        self.should_shutdown = False
        self._seq_lock = threading.Lock()
        self._seqs: dict[str, int] = {}
        self._cancels: dict[str, CancelToken] = {}
        self._cancels_lock = threading.Lock()
        self._workspace: Optional[str] = None
        # Soft session cache for chat without full AgentSession wiring
        self._open_sessions: dict[str, Any] = {}
        initial_state = state_mod.load_state()
        persisted_model = (initial_state.get("prefs") or {}).get("active_model")
        self._active_model: dict[str, Any] | None = (
            dict(persisted_model) if isinstance(persisted_model, dict) else None
        )
        self._loaded_provider = None
        self._loaded_native_tools = True
        self._agent_session = None
        self._agent_sessions: dict[str, Any] = {}
        self._agent_session_id: str | None = None
        self._download_jobs: dict[str, dict[str, Any]] = {str(job.get("jobID")): job for job in (initial_state.get("downloads") or []) if job.get("jobID")}
        self._download_cancels: dict[str, CancelToken] = {}
        self._download_threads: dict[str, threading.Thread] = {}
        self._permission_decisions: dict[str, str] = {}
        self._permission_waiters: dict[str, threading.Event] = {}
        self._permission_metadata: dict[str, dict[str, str]] = {}
        self._permission_lock = threading.Lock()
        self._permission_context = threading.local()
        self._inference_lock = threading.RLock()

    def _write(self, message: dict) -> None:
        with self._write_lock:
            self._write_fn(message)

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
            protocol.CMD_STATE_MIGRATE: self._state_migrate,
            protocol.CMD_STATE_GET: self._state_get,
            protocol.CMD_SESSIONS_LIST: self._sessions_list,
            protocol.CMD_SESSIONS_OPEN: self._sessions_open,
            protocol.CMD_SESSIONS_DELETE: self._sessions_delete,
            protocol.CMD_MODELS_LIST: self._models_list,
            protocol.CMD_MODELS_PROBE: self._models_probe,
            protocol.CMD_MODELS_ACTIVATE: self._models_activate,
            protocol.CMD_MODELS_UNLOAD: self._models_unload,
            protocol.CMD_MODELS_LIBRARY_MOVE: self._models_library_move,
            protocol.CMD_DOWNLOADS_START: self._downloads_start,
            protocol.CMD_DOWNLOADS_CANCEL: self._downloads_cancel,
            protocol.CMD_DOWNLOADS_LIST: self._downloads_list,
            protocol.CMD_WORKSPACE_SELECT: self._workspace_select,
            protocol.CMD_TRUST_SET: self._trust_set,
            protocol.CMD_PERMISSION_RESOLVE: self._permission_resolve,
            protocol.CMD_SETTINGS_UPDATE: self._settings_update,
            protocol.CMD_CHAT_SEND: self._chat_send,
            protocol.CMD_CHAT_CANCEL: self._chat_cancel,
            protocol.CMD_CHAT_RESUME: self._chat_resume,
            protocol.CMD_WORKER_SHUTDOWN: self._worker_shutdown,
        }
        handler = handlers.get(method)
        if handler is None:
            self._error(request, -32601, f"Method not found: {method}")
            return
        try:
            if self._async_chat and method in {protocol.CMD_CHAT_SEND, protocol.CMD_CHAT_RESUME}:
                threading.Thread(target=handler, args=(request, params), name="lightlx-chat", daemon=True).start()
            else:
                handler(request, params)
        except Exception as e:
            self._error(request, -32000, str(e))

    def _app_bootstrap(self, request: dict, params: dict) -> None:
        rid = self._request_id(request, params)
        self.emit_ready(request_id=rid)
        python_version = sys.version_info
        arch = platform.machine()
        required_modules = (
            "huggingface_hub",
            "mlx",
            "mlx_lm",
            "numpy",
            "tokenizers",
            "transformers",
        )
        modules = {name: _module_available(name) for name in required_modules}
        try:
            memory_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(
                os.sysconf("SC_PHYS_PAGES")
            )
        except (OSError, ValueError, TypeError):
            memory_bytes = 0
        state_path = Path(get_state_dir()).expanduser()
        disk_path = state_path if state_path.exists() else state_path.parent
        try:
            disk_available = shutil.disk_usage(disk_path).free
        except OSError:
            disk_available = 0
        supported = (
            arch == "arm64"
            and (python_version.major, python_version.minor) >= (3, 12)
            and all(modules.values())
        )
        self._reply(
            request,
            {
                "ok": True,
                "protocolVersion": protocol.PROTOCOL_VERSION,
                "runtimeVersion": _pkg_version(),
                "migration": self.migration,
                "readiness": {
                    "architecture": arch,
                    "python": f"{python_version.major}.{python_version.minor}.{python_version.micro}",
                    "memoryBytes": memory_bytes,
                    "diskAvailableBytes": disk_available,
                    "modules": modules,
                    "supported": supported,
                },
            },
        )

    def _state_get(self, request: dict, params: dict) -> None:
        self._reply(request, state_mod.load_state())

    def _state_migrate(self, request: dict, params: dict) -> None:
        from ..service.migration import migrate_legacy_state

        try:
            self.migration = migrate_legacy_state(
                source=self._migration_source,
                destination=get_state_dir(),
            )
        except Exception as exc:
            self.migration = {"status": "failed", "error": str(exc)}
            self._error(request, -32020, f"state migration failed: {exc}")
            return
        self._notify(
            protocol.EVENT_STATE_CHANGED,
            {"migration": self.migration},
            request_id=self._request_id(request, params),
        )
        self._reply(request, {"migration": self.migration})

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

    def _sessions_delete(self, request: dict, params: dict) -> None:
        from ..agent import sessions as session_store
        sid = str(params.get("sessionID") or params.get("id") or "")
        if not sid or not session_store.delete_session(sid):
            self._error(request, -32004, f"session not found: {sid}")
            return
        self._reply(request, {"ok": True, "sessionID": sid})

    def _models_list(self, request: dict, params: dict) -> None:
        # The Workbench exposes every first-class connection by default. The
        # terminal picker keeps its legacy LIGHTLX_REMOTE gate separately.
        remote = params.get("remote", True)
        st = state_mod.load_state()
        rows = catalog.list_model_sources(st, remote=remote)
        self._reply(request, {"models": rows})

    def _models_probe(self, request: dict, params: dict) -> None:
        kind = params.get("kind") or params.get("source") or "mlx"
        opts = {key: value for key, value in params.items() if key not in {"kind", "source"}}
        prefs = state_mod.load_state().get("prefs") or {}
        if kind == "ollama":
            opts.setdefault("url", prefs.get("ollama_url") or None)
        elif kind in ("lmstudio", "lm_studio", "lms"):
            opts.setdefault("url", prefs.get("lmstudio_url") or None)
            opts.setdefault("api_key", prefs.get("lmstudio_api_key") or None)
        self._reply(request, catalog.probe_source(kind, **opts))

    def _models_activate(self, request: dict, params: dict) -> None:
        path = params.get("path") or params.get("model") or params.get("modelPath")
        if not path:
            self._error(request, -32602, "model path required")
            return
        kind = params.get("kind") or "mlx"
        request_id = self._request_id(request, params)
        self._notify(
            protocol.EVENT_MODEL_STATUS,
            {"path": str(path), "kind": kind, "status": "validating"},
            request_id=request_id,
        )
        if kind == "mlx":
            path = os.path.abspath(os.path.expanduser(str(path)))
            from ..inference.model_dir import is_model_dir
            if not is_model_dir(path):
                self._error(request, -32010, "incompatible model directory")
                return
        candidate = {"id": params.get("modelID") or str(path), "path": str(path), "kind": kind, "endpoint": params.get("endpoint"), "status": "loading"}
        if params.get("api_key"):
            candidate["api_key"] = str(params["api_key"])
        self._notify(protocol.EVENT_MODEL_STATUS, dict(candidate), request_id=request_id)
        try:
            provider, native_tools = self._load_connection(candidate)
        except Exception as exc:
            self._notify(
                protocol.EVENT_MODEL_STATUS,
                {**candidate, "status": "failed", "error": str(exc)},
                request_id=request_id,
            )
            self._error(request, -32011, f"model load failed: {exc}")
            return
        with self._cancels_lock:
            for token in list(self._cancels.values()):
                token.set()
        with self._inference_lock:
            previous_session = self._agent_session
            previous_provider = self._loaded_provider
            for sess in list(getattr(self, "_agent_sessions", {}).values()):
                try:
                    close_sess = getattr(sess, "close", None)
                    if callable(close_sess):
                        close_sess()
                except Exception:
                    pass
            self._agent_sessions = {}
            self._agent_session_id = None
            if previous_session is not None:
                try:
                    previous_session.close()
                except Exception:
                    pass
            if previous_provider is not None and previous_provider is not provider:
                close = getattr(previous_provider, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            self._agent_session = None
            self._loaded_provider = provider
            self._loaded_native_tools = bool(native_tools)
            candidate["status"] = "ready"
            self._active_model = candidate
        state = state_mod.load_state()
        # API keys are process-local credentials; never write them to the
        # portable JSON state file. The user can re-enter one after relaunch.
        persisted_model = {key: value for key, value in self._active_model.items() if key != "api_key"}
        state.setdefault("prefs", {})["active_model"] = persisted_model
        if kind == "mlx":
            state_mod.add_recent(state, str(path))
        else:
            state_mod.add_recent_source(state, kind, str(path), label=str(path), url=params.get("endpoint"))
        state_mod.save_state(state)
        self._notify(protocol.EVENT_MODEL_STATUS, dict(self._active_model), request_id=request_id)
        self._reply(request, {"model": self._active_model})

    def _models_unload(self, request: dict, params: dict) -> None:
        with self._cancels_lock:
            for token in list(self._cancels.values()):
                token.set()
        with self._inference_lock:
            previous = self._active_model
            for sess in list(getattr(self, "_agent_sessions", {}).values()):
                try:
                    close_sess = getattr(sess, "close", None)
                    if callable(close_sess):
                        close_sess()
                except Exception:
                    pass
            self._agent_sessions = {}
            self._agent_session_id = None
            if self._agent_session is not None:
                try: self._agent_session.close()
                except Exception: pass
            self._agent_session = None; self._active_model = None
            provider = self._loaded_provider
            self._loaded_provider = None
            if provider is not None:
                close = getattr(provider, "close", None)
                if callable(close):
                    try: close()
                    except Exception: pass
        state = state_mod.load_state()
        state.setdefault("prefs", {}).pop("active_model", None)
        state_mod.save_state(state)
        self._notify(protocol.EVENT_MODEL_STATUS, {"status": "idle", "previous": previous}, request_id=self._request_id(request, params))
        self._reply(request, {"ok": True, "previous": previous})

    def _models_library_move(self, request: dict, params: dict) -> None:
        raw_target = params.get("path") or params.get("destination")
        if not raw_target:
            self._error(request, -32602, "destination path required")
            return
        from .. import hub

        state = state_mod.load_state()
        prefs = state.setdefault("prefs", {})
        source = Path(prefs.get("model_library_path") or hub.MODELS_DIR).expanduser().resolve()
        target = Path(str(raw_target)).expanduser().resolve()
        if source == target:
            self._reply(request, {"ok": True, "path": str(target), "moved": []})
            return
        if source in target.parents:
            self._error(request, -32602, "destination cannot be inside the current model library")
            return
        entries = list(source.iterdir()) if source.exists() else []
        collisions = [entry.name for entry in entries if (target / entry.name).exists()]
        if collisions:
            self._error(
                request,
                -32012,
                "destination already contains model library entries",
                {"collisions": collisions},
            )
            return
        required = sum(
            file.stat().st_size
            for entry in entries
            for file in ([entry] if entry.is_file() else entry.rglob("*"))
            if file.is_file()
        )
        disk_root = target if target.exists() else target.parent
        disk_root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(disk_root).free < required:
            self._error(request, -32013, "insufficient disk space for model library move")
            return
        target.mkdir(parents=True, exist_ok=True)
        moved = []
        for entry in entries:
            destination = target / entry.name
            shutil.move(str(entry), str(destination))
            moved.append(entry.name)

        def relocated(value):
            try:
                relative = Path(str(value)).expanduser().resolve().relative_to(source)
            except (ValueError, OSError):
                return value
            return str(target / relative)

        state["recent_models"] = [relocated(path) for path in state.get("recent_models", [])]
        for row in state.get("recent_sources", []):
            if isinstance(row, dict) and row.get("kind") == "mlx":
                for key in ("key", "path", "model"):
                    if row.get(key):
                        row[key] = relocated(row[key])
        prefs["model_library_path"] = str(target)
        state_mod.save_state(state)
        self._notify(
            protocol.EVENT_STATE_CHANGED,
            {"modelLibraryPath": str(target)},
            request_id=self._request_id(request, params),
        )
        self._reply(request, {"ok": True, "path": str(target), "moved": moved})

    def _downloads_start(self, request: dict, params: dict) -> None:
        repo = params.get("repo") or params.get("repoID") or params.get("path")
        if not repo:
            self._error(request, -32602, "repo required")
            return
        job_id = str(uuid.uuid4()); job = {"jobID": job_id, "repo": str(repo), "phase": "queued", "status": "queued"}
        self._download_jobs[job_id] = job
        self._persist_downloads()
        self._reply(request, job)

        cancel = CancelToken(); self._download_cancels[job_id] = cancel
        def run():
            try:
                from ..service.downloads import start_download
                from ..inference.model_dir import is_model_dir
                job.update({"phase": "resolve", "status": "running"})
                self._notify(protocol.EVENT_DOWNLOAD_PROGRESS, dict(job), request_id=job_id)
                prefs = state_mod.load_state().get("prefs") or {}
                local = start_download(
                    str(repo),
                    on_progress=lambda phase, **kw: self._download_progress(job_id, phase, kw),
                    cancel=cancel,
                    is_model_dir=is_model_dir,
                    dest_root=prefs.get("model_library_path"),
                )
                cancel.raise_if_cancelled()
                job.update({"phase": "verify", "status": "completed", "path": str(local)})
                self._notify(protocol.EVENT_DOWNLOAD_COMPLETED, dict(job), request_id=job_id)
            except GenerationCancelled:
                job.update({"status": "cancelled", "phase": "cancelled"})
                self._persist_downloads()
                self._notify(protocol.EVENT_DOWNLOAD_CANCELLED, dict(job), request_id=job_id)
            except Exception as exc:
                job.update({"status": "failed", "error": str(exc)})
                self._persist_downloads()
                self._notify(protocol.EVENT_ERROR_RAISED, {"operation": "download", **job}, request_id=job_id)
            finally:
                self._download_cancels.pop(job_id, None)
                self._download_threads.pop(job_id, None)
        thread = threading.Thread(target=run, name=f"lightlx-download-{job_id[:8]}", daemon=True)
        self._download_threads[job_id] = thread
        thread.start()

    def _download_progress(self, job_id: str, phase: str, values: dict) -> None:
        job = self._download_jobs.get(job_id)
        if job:
            job.update({"phase": phase, **values})
            self._persist_downloads()
            self._notify(protocol.EVENT_DOWNLOAD_PROGRESS, dict(job), request_id=job_id)

    def _persist_downloads(self) -> None:
        state = state_mod.load_state(); state["downloads"] = list(self._download_jobs.values()); state_mod.save_state(state)

    def _downloads_list(self, request: dict, params: dict) -> None:
        self._reply(request, {"downloads": list(self._download_jobs.values())})

    def _downloads_cancel(self, request: dict, params: dict) -> None:
        job_id = str(params.get("jobID") or params.get("id") or "")
        job = self._download_jobs.get(job_id)
        if not job:
            self._error(request, -32004, f"download not found: {job_id}")
            return
        token = self._download_cancels.get(job_id)
        if token is not None: token.set()
        job["status"] = "cancelled"; self._persist_downloads(); self._reply(request, dict(job))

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

    def _permission_resolve(self, request: dict, params: dict) -> None:
        permission_id = str(params.get("permissionID") or params.get("id") or "")
        decision = params.get("decision") or "deny"
        if decision not in ("allow", "deny", "always"):
            self._error(request, -32602, "decision must be allow, deny, or always")
            return
        self._permission_decisions[permission_id] = decision
        if decision == "always":
            metadata = self._permission_metadata.get(permission_id) or {}
            state = state_mod.load_state(); allowlist = state.setdefault("prefs", {}).setdefault("permission_allowlist", {})
            tools = list(allowlist.get(metadata.get("workspace", ""), []))
            if metadata.get("name") and metadata["name"] not in tools: tools.append(metadata["name"])
            allowlist[metadata.get("workspace", "")] = tools; state_mod.save_state(state)
        waiter = self._permission_waiters.get(permission_id)
        if waiter is not None: waiter.set()
        self._reply(request, {"permissionID": permission_id, "decision": decision})

    def _permission_callback(self, name: str, args: dict) -> str:
        request_id = getattr(self._permission_context, "request_id", "0")
        workspace = (
            getattr(self._permission_context, "workspace", None)
            or getattr(getattr(self._agent_session, "ws", None), "root", None)
            or self._workspace
            or os.getcwd()
        )
        state = state_mod.load_state(); allowlist = (state.get("prefs") or {}).get("permission_allowlist", {})
        if name in list(allowlist.get(str(workspace), [])): return "allow"
        permission_id = uuid.uuid4().hex
        preview = _build_permission_preview(name, args or {}, str(workspace))
        waiter = threading.Event()
        with self._permission_lock:
            self._permission_waiters[permission_id] = waiter
            self._permission_metadata[permission_id] = {"name": name, "workspace": str(workspace)}
            self._permission_decisions[permission_id] = "deny"
        self._notify(
            protocol.EVENT_TOOL_PERMISSION_REQUESTED,
            {
                "permissionID": permission_id,
                "name": name,
                "args": dict(args or {}),
                "detail": f"{name} {args or {}}",
                "preview": preview,
            },
            request_id=request_id,
        )
        waiter.wait(timeout=300)
        with self._permission_lock:
            decision = self._permission_decisions.pop(permission_id, "deny")
            self._permission_waiters.pop(permission_id, None)
            self._permission_metadata.pop(permission_id, None)
        return "allow" if decision in ("allow", "always") else "deny"

    def _settings_update(self, request: dict, params: dict) -> None:
        updates = params.get("settings") if isinstance(params.get("settings"), dict) else params
        st = state_mod.load_state(); prefs = st.setdefault("prefs", {})
        for key, value in updates.items():
            if key not in {"settings", "requestID", "reload_mcp"}:
                prefs[key] = value
        state_mod.save_state(st)
        for sess in list(getattr(self, "_agent_sessions", {}).values()):
            try:
                sess.prefs.update(prefs)
                sess.temperature = float(prefs.get("temperature", 0.1))
                raw_max = int(prefs.get("agent_max_tokens", 0) or 0)
                sess.max_tokens = 0 if raw_max in (0, 4096) else max(raw_max, 0)
                if updates.get("reload_mcp"):
                    sess._connect_mcp()
            except Exception:
                pass
        if self._agent_session is not None and self._agent_session not in getattr(self, "_agent_sessions", {}).values():
            self._agent_session.prefs.update(prefs)
            self._agent_session.temperature = float(prefs.get("temperature", 0.1))
            raw_max = int(prefs.get("agent_max_tokens", 0) or 0)
            self._agent_session.max_tokens = 0 if raw_max in (0, 4096) else max(raw_max, 0)
            if updates.get("reload_mcp"):
                self._agent_session._connect_mcp()
        self._notify(protocol.EVENT_STATE_CHANGED, {"prefs": prefs}, request_id=self._request_id(request, params))
        self._reply(request, {"prefs": prefs})

    def _resolve_session(self, params: dict):
        """Return a session-like object for chat.send (injectable factory or stub)."""
        raw_sid = params.get("sessionID") or params.get("sessionId")
        sid = str(raw_sid).strip() if raw_sid else uuid.uuid4().hex[:12]
        if self._session_factory is not None:
            return self._session_factory(params)
        if sid in self._open_sessions and hasattr(self._open_sessions[sid], "provider"):
            return self._open_sessions[sid]
        if self._agent is None:
            return self._build_session({**params, "sessionID": sid})
        # Minimal stub session for injectable agent services that ignore session shape
        ws = (
            params.get("workspace")
            or self._workspace
            or (state_mod.load_state().get("prefs") or {}).get("workspace")
            or "."
        )
        return {"id": sid, "workspace": ws}

    def _build_session(self, params: dict):
        if not self._active_model:
            raise RuntimeError("select and activate a model before chatting")
        from ..agent.repl import AgentSession, apply_record

        raw_sid = params.get("sessionID") or params.get("sessionId")
        sid = str(raw_sid).strip() if raw_sid else uuid.uuid4().hex[:12]
        existing = self._agent_sessions.get(sid)
        if existing is not None:
            self._agent_session = existing
            self._agent_session_id = sid
            return existing
        if self._loaded_provider is None:
            self._loaded_provider, self._loaded_native_tools = self._load_connection(
                self._active_model
            )
        provider = self._loaded_provider
        native_tools = self._loaded_native_tools
        state = state_mod.load_state(); workspace = params.get("workspace") or self._workspace or (state.get("prefs") or {}).get("workspace") or os.getcwd()
        sess = AgentSession(provider, workspace, state.get("prefs") or {}, native_tools=native_tools, source=dict(self._active_model))
        record = self._open_sessions.get(sid)
        if isinstance(record, dict): apply_record(sess, record)
        if not getattr(sess, "session_id", None):
            sess.session_id = sid
        self._agent_sessions[sid] = sess
        self._agent_session = sess
        self._agent_session_id = sid
        return sess

    def _load_connection(self, connection: dict):
        if self._model_loader is not None:
            return self._model_loader(dict(connection))
        from ..agent.providers import CustomOpenAI, LMStudio, MlxLocal, Ollama
        kind = connection.get("kind")
        if kind == "mlx":
            from ..inference.load import build_model, load_tokenizer
            model_path = connection["path"]
            model = build_model(model_path, verbose=False)
            tokenizer = load_tokenizer(model_path, trust_remote_code=False)
            import json
            with open(os.path.join(model_path, "config.json"), encoding="utf-8") as fh: config = json.load(fh)
            eos = config.get("eos_token_id", [])
            eos = set(eos if isinstance(eos, list) else [eos])
            provider = MlxLocal(model=model, tok=tokenizer, eos=eos, name=os.path.basename(model_path))
            native_tools = not getattr(model, "streaming", True)
        elif kind == "ollama":
            provider = Ollama(connection["path"], base_url=connection.get("endpoint")); native_tools = True
        elif kind == "lmstudio":
            provider = LMStudio(connection["path"], base_url=connection.get("endpoint")); native_tools = True
        elif kind == "openai":
            provider = CustomOpenAI(connection["path"], connection.get("endpoint") or "", api_key=connection.get("api_key")); native_tools = True
        else:
            raise RuntimeError(f"unsupported model connection: {kind}")
        return provider, native_tools

    def _get_agent(self, params=None):
        if self._agent is not None:
            return self._agent
        from ..service.agent import AgentService

        ws = (params or {}).get("workspace") or self._workspace or (state_mod.load_state().get("prefs") or {}).get("workspace") or "."
        return AgentService(workspace=ws, on_permission=self._permission_callback)

    def _map_agent_event(self, kind: str, kw: dict, *, request_id: str) -> None:
        if kind in ("text", "token"):
            delta = kw.get("text") or kw.get("delta") or ""
            depth = int(kw.get("depth") or 0)
            if depth > 0:
                self._notify(
                    protocol.EVENT_SUBAGENT_PROGRESS,
                    {"delta": delta, "depth": depth},
                    request_id=request_id,
                )
                return
            self._notify(
                protocol.EVENT_CHAT_TOKEN,
                {"text": delta},
                request_id=request_id,
            )
        elif kind in ("inference.progress", "layer_progress"):
            done = int(kw.get("done") or 0)
            total = int(kw.get("total") or 0)
            bytes_read = int(kw.get("bytesRead") or kw.get("bytes_read") or 0)
            elapsed = float(kw.get("elapsed") or 0.0)
            gbps = (bytes_read / 1e9) / elapsed if elapsed > 1e-3 else 0.0
            eta = (elapsed / done) * max(total - done, 0) if done > 0 and total > 0 else 0.0
            self._notify(
                protocol.EVENT_INFERENCE_PROGRESS,
                {
                    "done": done,
                    "total": total,
                    "bytesRead": bytes_read,
                    "elapsed": elapsed,
                    "gbps": round(gbps, 3),
                    "etaSeconds": round(eta, 1),
                },
                request_id=request_id,
            )
        elif kind in ("model_start", "turn_start", "started"):
            self._notify(protocol.EVENT_CHAT_STARTED, dict(kw), request_id=request_id)
        elif kind in ("turn_end", "completed", "done", "cancelled", "cancel"):
            # The command handler emits exactly one authoritative terminal
            # event after the service returns or raises.
            return
        elif kind == "permission":
            # AgentService emits the actual permission card from its blocking
            # on_permission callback, which attaches a resolvable ID.
            return
        elif kind in ("tool_start", "tool"):
            self._notify(protocol.EVENT_TOOL_STARTED, dict(kw), request_id=request_id)
        elif kind in ("tool_end", "tool_done"):
            self._notify(protocol.EVENT_TOOL_COMPLETED, dict(kw), request_id=request_id)
        elif kind in ("subagent_start", "subagent_started"):
            self._notify(protocol.EVENT_SUBAGENT_STARTED, dict(kw), request_id=request_id)
        elif kind in ("subagent_step", "subagent_progress"):
            self._notify(protocol.EVENT_SUBAGENT_PROGRESS, dict(kw), request_id=request_id)
        elif kind in ("subagent_end", "subagent_completed"):
            self._notify(protocol.EVENT_SUBAGENT_COMPLETED, dict(kw), request_id=request_id)
        elif kind in ("compact_done", "context.changed"):
            self._notify(protocol.EVENT_CONTEXT_CHANGED, dict(kw), request_id=request_id)
        elif kind in ("checkpoint", "session.checkpointed"):
            self._notify(protocol.EVENT_SESSION_CHECKPOINTED, dict(kw), request_id=request_id)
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

        def on_event(kind, **kw):
            self._map_agent_event(kind, kw, request_id=request_id)

        session = self._resolve_session(params)
        session_id = (
            getattr(session, "session_id", None)
            or (session.get("id") if isinstance(session, dict) else None)
            or str(params.get("sessionID") or params.get("sessionId") or "")
        )
        session_ws = (
            getattr(getattr(session, "ws", None), "root", None)
            or (session.get("workspace") if isinstance(session, dict) else None)
            or params.get("workspace")
            or self._workspace
        )
        self._notify(
            protocol.EVENT_CHAT_STARTED,
            {"sessionID": session_id} if session_id else {},
            request_id=request_id,
        )
        agent = self._get_agent(params)
        try:
            self._permission_context.request_id = request_id
            self._permission_context.workspace = str(session_ws) if session_ws else None
            with self._inference_lock:
                result = agent.send(
                    session, text, on_event=on_event, cancel=cancel
                )
            final_sid = (
                getattr(session, "session_id", None)
                or (session.get("id") if isinstance(session, dict) else None)
                or session_id
            )
            status = getattr(result, "status", None) or (
                result.get("status") if isinstance(result, dict) else "done"
            )
            body = {
                "status": status,
                "sessionID": final_sid,
                "text": getattr(result, "text", None)
                if not isinstance(result, dict)
                else result.get("text"),
                "steps": getattr(result, "steps", None)
                if not isinstance(result, dict)
                else result.get("steps"),
            }
            self._notify(
                protocol.EVENT_CHAT_COMPLETED,
                {"status": status, **({"sessionID": final_sid} if final_sid else {})},
                request_id=request_id,
            )
            self._reply(request, body)
        except GenerationCancelled:
            self._notify(protocol.EVENT_CHAT_CANCELLED, {}, request_id=request_id)
            self._reply(request, {"status": "cancelled", **({"sessionID": session_id} if session_id else {})})
        except Exception as e:
            self._notify(
                protocol.EVENT_ERROR_RAISED,
                {"message": str(e)},
                request_id=request_id,
            )
            self._error(request, -32000, str(e))
        finally:
            self._permission_context.request_id = None
            self._permission_context.workspace = None
            with self._cancels_lock:
                self._cancels.pop(request_id, None)

    def _chat_cancel(self, request: dict, params: dict) -> None:
        request_id = self._request_id(request, params)
        with self._cancels_lock:
            token = self._cancels.get(request_id)
        if token is not None:
            token.set()
        self._reply(request, {"ok": True, "requestID": request_id})

    def _chat_resume(self, request: dict, params: dict) -> None:
        session = self._resolve_session(params)
        if not getattr(session, "pending", None):
            self._reply(request, {"status": "nothing_to_resume"})
            return
        request_id = self._request_id(request, params); cancel = CancelToken()
        with self._cancels_lock:
            self._cancels[request_id] = cancel
        try:
            self._permission_context.request_id = request_id
            ws = getattr(getattr(session, "ws", None), "root", None) or params.get("workspace") or self._workspace
            self._permission_context.workspace = str(ws) if ws else None
            with self._inference_lock:
                result = self._get_agent(params).resume(session, on_event=lambda kind, **kw: self._map_agent_event(kind, kw, request_id=request_id), cancel=cancel)
            status = getattr(result, "status", "done") if result else "done"
            self._notify(protocol.EVENT_CHAT_COMPLETED, {"status": status}, request_id=request_id)
            self._reply(request, {"status": status})
        except GenerationCancelled:
            self._notify(protocol.EVENT_CHAT_CANCELLED, {}, request_id=request_id)
            self._reply(request, {"status": "cancelled"})
        except Exception as exc:
            self._notify(protocol.EVENT_ERROR_RAISED, {"message": str(exc)}, request_id=request_id)
            self._error(request, -32000, str(exc))
        finally:
            self._permission_context.request_id = None
            self._permission_context.workspace = None
            with self._cancels_lock:
                self._cancels.pop(request_id, None)

    def _worker_shutdown(self, request: dict, params: dict) -> None:
        for token in list(self._download_cancels.values()):
            token.set()
        self.should_shutdown = True
        self._reply(request, {"ok": True})
