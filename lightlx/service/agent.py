"""UI-independent agent turn facade with workspace trust gating."""

from __future__ import annotations

import time

from ..agent.context import completion_tokens, estimate_tokens, maybe_compact
from ..agent.loop import AgentResult, SubagentLauncher, run_agent, seed_messages
from ..agent.sessions import hydrate_messages
from ..agent.tools import BuiltinTools
from .trust import TrustPolicy, get_trust


def _check_cancel(cancel):
    if cancel is None:
        return
    check = getattr(cancel, "raise_if_cancelled", None) or getattr(cancel, "check", None)
    if check:
        check()
        return
    if callable(getattr(cancel, "is_set", None)) and cancel.is_set():
        from ..inference.cancel import GenerationCancelled

        raise GenerationCancelled()


def _finish_turn(sess, result, dur=None):
    from ..agent.loop import _fmt_dur

    sess.pending = None
    sess.history = [m for m in (result.messages or []) if m.get("role") != "system"]
    sess.last_turn = {
        "steps": getattr(result, "steps", 0),
        "dur": _fmt_dur(dur or 0),
        "status": getattr(result, "status", "done"),
    }
    sess.persist()


def _tools_http_rejected(err):
    return str(err).lstrip().startswith("400")


def _emit_context(sess, on_event):
    if on_event is None:
        return
    history = getattr(sess, "history", None) or []
    window = int(getattr(sess, "context_length", 0) or 8192)
    cap = int(getattr(sess, "max_tokens", 0) or 0)
    on_event(
        "context.changed",
        used=estimate_tokens(history),
        window=window,
        replyBudget=completion_tokens(history, window, cap),
    )


class AgentService:
    """Thin wrapper around session + run_agent with trust + cancel."""

    def __init__(self, workspace=None, mode=None, policy=None, on_permission=None):
        if policy is not None:
            self.policy = policy
        else:
            ws = workspace or "."
            trust_mode = mode if mode in ("ask", "auto") else get_trust(ws)
            self.policy = TrustPolicy(workspace=ws, mode=trust_mode)
        self.on_permission = on_permission

    def gate_tool(self, name, args=None, *, on_event=None) -> str:
        """Resolve trust for a tool call.

        Returns ``allow`` or ``deny``. Confirm decisions emit a ``permission``
        event and ask ``on_permission`` when provided; without a callback they
        deny immediately (never block forever).
        """
        decision = self.policy.decide(name, args or {})
        if decision == "allow":
            return "allow"
        if decision == "deny":
            return "deny"
        detail = f"{name} {args or {}}"
        if on_event:
            on_event(
                "permission",
                name=name,
                args=dict(args or {}),
                detail=detail,
                decision="confirm",
            )
        cb = self.on_permission
        if cb is None:
            return "deny"
        resolved = cb(name, args or {})
        return "allow" if resolved == "allow" else "deny"

    def _bind_registry(self, sess, on_event):
        def make_registry(kind="general", depth=0):
            include_task = depth < 1 and kind != "explore" and getattr(sess, "allow_subagents", True)
            readonly = kind == "explore"
            launcher = None
            if include_task:
                launcher = SubagentLauncher(
                    sess.provider,
                    make_registry,
                    str(sess.ws.root),
                    sess.max_tokens,
                    sess.temperature,
                    on_event,
                    sess.native_tools,
                    extra=sess.prompt_extra(),
                )
            builtin = BuiltinTools(
                sess.ws, launch_task=launcher, skills=sess.skills, memory=sess.memory,
            )
            specs = builtin.specs(include_task=include_task, readonly=readonly)
            if kind != "explore":
                specs.extend(sess.hub.tool_specs())
            return {s.name: s for s in specs}

        sess.make_registry = make_registry
        return make_registry

    def _permission_gate(self, on_event):
        def gate(name, args):
            return self.gate_tool(name, args, on_event=on_event)

        return gate

    def send(self, session, text, *, on_event, completion_mode="auto", cancel=None) -> AgentResult:
        """Run one user turn without terminal printers."""
        sess = session
        command = text.strip()
        kickoff = command == "/kickoff" or command.startswith("/kickoff ")
        if command == "/approve":
            plan = (getattr(sess, "kickoff_plan", None) or "").strip()
            if not plan:
                return self._local_reply(
                    sess,
                    command,
                    "No kickoff plan is awaiting approval. Run /kickoff first.",
                    "nothing_to_approve",
                    on_event,
                )
            sess.kickoff_plan = None
            text = (
                "The user approved this kickoff plan. Implement it now. "
                "Make the requested code changes, verify them, and report the results.\n\n"
                + plan
            )
            completion_mode = "implementation"
        elif command == "/deny":
            had_plan = bool((getattr(sess, "kickoff_plan", None) or "").strip())
            sess.kickoff_plan = None
            return self._local_reply(
                sess,
                command,
                "Kickoff plan discarded." if had_plan else "No kickoff plan is awaiting approval.",
                "denied" if had_plan else "nothing_to_deny",
                on_event,
            )
        elif kickoff:
            from ..agent.skills import expand_skill

            topic = command.partition(" ")[2].strip() or "(use the conversation so far)"
            skill = sess.skills.get("kickoff")
            body = expand_skill(skill, topic, workspace=str(sess.ws.root)) if skill else topic
            text = "Follow the kickoff protocol. Topic:\n" + topic + "\n\n" + body
            completion_mode = "plan"
        _check_cancel(cancel)
        try:
            sess.refresh_runtime(announce=False)
            registry = self._bind_registry(sess, on_event)
            sess.history.append({"role": "user", "content": text})
            sess.history, _ = maybe_compact(
                sess.provider,
                sess.history,
                sess.context_length,
                sess.max_tokens,
                on_event=on_event,
            )
            _emit_context(sess, on_event)
            messages = seed_messages(
                str(sess.ws.root),
                registry(kind="general", depth=0),
                sess.history,
                tools_as_text=not sess.native_tools,
                extra=sess.prompt_extra(),
                subagents=sess.allow_subagents,
            )
            sess.checkpoint(messages)
            t0 = time.time()
            result = run_agent(
                sess.provider,
                messages,
                registry(kind="general", depth=0),
                max_tokens=sess.max_tokens,
                temperature=sess.temperature,
                on_event=on_event,
                native_tools=sess.native_tools,
                context_length=sess.context_length,
                on_checkpoint=sess.checkpoint,
                completion_mode=completion_mode,
                cancel=cancel,
                permission_gate=self._permission_gate(on_event),
            )
        except Exception as e:
            if sess.native_tools and _tools_http_rejected(e):
                if sess.history and sess.history[-1].get("role") == "user":
                    sess.history.pop()
                sess.pending = None
                sess.native_tools = False
                return self.send(
                    sess, text, on_event=on_event, completion_mode=completion_mode, cancel=cancel,
                )
            if not sess.pending and sess.history and sess.history[-1].get("role") == "user":
                sess.history.pop()
            sess.persist()
            raise
        _finish_turn(sess, result, dur=time.time() - t0)
        _emit_context(sess, on_event)
        if kickoff:
            plan = (getattr(result, "text", None) or "").strip()
            if plan:
                sess.kickoff_plan = plan
                result.status = "awaiting_approval"
                sess.persist()
        return result

    @staticmethod
    def _local_reply(sess, user_text, text, status, on_event):
        sess.history.append({"role": "user", "content": user_text})
        sess.history.append({"role": "assistant", "content": text})
        result = AgentResult(text, list(sess.history), 0, status=status)
        if on_event:
            on_event("text", text=text)
            on_event("turn_end", status=status)
        _finish_turn(sess, result)
        _emit_context(sess, on_event)
        return result

    def resume(self, session, *, on_event, cancel=None) -> AgentResult | None:
        """Resume an in-flight turn without terminal printers."""
        sess = session
        if not sess.pending:
            return None
        _check_cancel(cancel)
        registry = self._bind_registry(sess, on_event)
        rest = hydrate_messages(sess.pending)
        messages = seed_messages(
            str(sess.ws.root),
            registry(kind="general", depth=0),
            rest,
            tools_as_text=not sess.native_tools,
            extra=sess.prompt_extra(),
            subagents=sess.allow_subagents,
        )
        t0 = time.time()
        result = run_agent(
            sess.provider,
            messages,
            registry(kind="general", depth=0),
            max_tokens=sess.max_tokens,
            temperature=sess.temperature,
            on_event=on_event,
            native_tools=sess.native_tools,
            context_length=sess.context_length,
            on_checkpoint=sess.checkpoint,
            completion_mode="auto",
            cancel=cancel,
            permission_gate=self._permission_gate(on_event),
        )
        _finish_turn(sess, result, dur=time.time() - t0)
        _emit_context(sess, on_event)
        return result
