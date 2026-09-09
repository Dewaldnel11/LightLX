# LightLX CLI — fully input-driven. No flags:
#
#   lightlx          → menus and questions, then the agent REPL

import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

from .state import add_recent, add_recent_source, load_state, save_state
from .agent.ui import ChatBar
from .inference.model_dir import is_model_dir  # re-export

BANNER = r"""
  _    _       _     _   _    __  __
 | |  (_) __ _| |__ | |_| |  \ \/ /   LightLX
 | |  | |/ _` | '_ \| __| |   \  /    run models too big for memory
 | |__| | (_| | | | | |_| |___/  \    (and the ones that fit, fast)
 |_____|_|\__, |_| |_|\__|_____/_/\_\
          |___/
"""

HELP = """commands
  /menu          settings — reasoning, reply length, switch model
  /think         toggle reasoning (deeper answers, much slower)
  /tokens N      set max tokens per reply
  /clear         forget the conversation, start fresh
  /model         load a different local MLX folder or Hugging Face download
  /agent         switch into the agent (tools + MCP) — startup already uses this
  /fast          GLM-5.2 only — 4-bit skeleton, reloads (~1.2× faster)
  /help          show this
  /exit          quit
type anything else to send it to the model   ·   Ctrl-C stops a reply"""


def _dim(s):
    return f"\033[2m{s}\033[0m"


def _bold(s):
    return f"\033[1m{s}\033[0m"


def nice_name(path):
    return os.path.basename(path.rstrip("/")) or path


def _shorten(path, width=46):
    p = path.replace(os.path.expanduser("~"), "~")
    return p if len(p) <= width else "…" + p[-(width - 1):]


# ---------------------------------------------------------------- status line

class StatusLine:
    """Animated single-line status that rides as a suffix after streamed text."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, enabled=True):
        self.enabled = enabled and sys.stdout.isatty()
        self.lock = threading.Lock()
        self.text = ""
        self.frame = 0
        self.running = False
        self.thread = None

    def start(self):
        if not self.enabled:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            with self.lock:
                self.frame = (self.frame + 1) % len(self.FRAMES)
                self._draw()
            time.sleep(0.1)

    def _draw(self):
        s = f" {self.FRAMES[self.frame]} {self.text}"
        sys.stdout.write("\033[K" + s + f"\033[{len(s)}D")
        sys.stdout.flush()

    def update(self, text):
        with self.lock:
            self.text = text

    def emit(self, text):
        with self.lock:
            if self.enabled:
                sys.stdout.write("\033[K")
            sys.stdout.write(text)
            sys.stdout.flush()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.3)
        with self.lock:
            if self.enabled:
                sys.stdout.write("\033[K")
                sys.stdout.flush()


# ---------------------------------------------------------------- model paths

def clean_path(p: str) -> str:
    p = p.strip()
    if p.startswith("@"):
        p = p[1:].strip()
    p = p.strip("'\"").strip()
    p = p.replace("\\ ", " ")  # shell drag-and-drop escapes spaces
    return os.path.expanduser(p)


def pick_model(state) -> str | None:
    """Interactive picker: choose a remembered model by number, or drag/paste a
    folder. Returns a valid model dir, or None if the user quits."""
    recent = [p for p in state.get("recent_models", []) if is_model_dir(p)]
    if recent:
        print("\nRecent models")
        for i, p in enumerate(recent, 1):
            print(f"  {i}  {nice_name(p):<26} {_dim(_shorten(p))}")
        print(_dim("\nPick a number — or drag in / paste a model folder.  (q to quit)"))
    else:
        print("\nDrag a model folder here, or paste its path to begin.  " + _dim("(q to quit)"))
        print(_dim("a model folder contains config.json and .safetensors weights"))
    while True:
        try:
            raw = input("\n" + _bold("›") + " ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.lower() in ("q", "quit", "exit"):
            return None
        if not raw:
            continue
        if raw.isdigit() and recent and 1 <= int(raw) <= len(recent):
            return recent[int(raw) - 1]
        d = clean_path(raw)
        if is_model_dir(d):
            return d
        print(_dim(f"  not a model folder: {d}  — pick a number, paste a valid path, or q"))


# ---------------------------------------------------------------- model build

def build_model(model_dir, max_layers, verbose, expert_cache_gb, pin_attn_layers, wired_gb,
                skeleton_bits, prefetch=False, force_stream=False):
    from .inference.load import build_model as _build
    from .model import _total_ram_gb

    if verbose:
        size_gb = sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors")) / 1e9
        fits = size_gb < 0.65 * _total_ram_gb()
        if fits and not force_stream and not max_layers:
            print(f"  {size_gb:.1f} GB — fits in memory, loading resident (fast)")
        else:
            why = "forced" if force_stream else ("debug" if max_layers else f"{size_gb:.0f} GB > memory")
            print(f"  {why} — streaming from disk (slow but it runs)")

    return _build(
        model_dir,
        max_layers=max_layers,
        verbose=verbose,
        expert_cache_gb=expert_cache_gb,
        pin_attn_layers=pin_attn_layers,
        wired_gb=wired_gb,
        skeleton_bits=skeleton_bits,
        prefetch=prefetch,
        force_stream=force_stream,
    )


def load_tokenizer(model_dir, *, trust_remote_code=True):
    """CLI default keeps trust_remote_code=True for existing HF models."""
    from .inference.load import load_tokenizer as _load
    return _load(model_dir, trust_remote_code=trust_remote_code)


def model_arch(model_dir):
    return json.load(open(Path(model_dir) / "config.json")).get("model_type", "?")


# ---------------------------------------------------------------- generation

def _fmt_eta(s: float) -> str:
    return f"{s:.0f}s" if s < 90 else f"{s/60:.1f}m"


# Re-exports for tests and callers that still import helpers from cli.
from .inference.generate import _encode, _ids_from_template, _trim_prompt  # noqa: E402,F401


def _finish_generate(sl, t0, n, verbose, on_token, streaming, model):
    sl.stop()
    dt = time.time() - t0
    if verbose:
        extra = f" · {model.w.bytes_read/1e9:.0f} GB read" if streaming and getattr(model, "w", None) and model.w.bytes_read else ""
        rate = n / max(dt, 1e-9)
        speed = f"{rate:.2f} tok/s" if rate >= 0.01 else f"{dt/max(n,1):.0f}s/token"
        print(_dim(f"\n\n  {n} tokens · {dt:.0f}s · {speed}{extra}"))
    elif not on_token:
        print()


def generate(model, tok, eos, messages, max_tokens, verbose, think=False, ctx_limit=8192,
             on_token=None, tools=None, cancel=None):
    """TTY wrapper around inference.generate — StatusLine + prints when verbose."""
    from .inference.generate import generate as infer_generate

    streaming = getattr(model, "streaming", True)
    sl = StatusLine(enabled=verbose)
    state = {"phase": "prefill", "tok": 0, "win": deque(maxlen=10), "n": 0}
    pieces = []

    def token_cb(piece):
        pieces.append(piece)
        state["n"] += 1
        state["tok"] = state["n"]
        state["phase"] = "decode"
        state["win"] = deque(maxlen=10)
        if on_token:
            on_token(piece)
        else:
            sl.emit(piece)

    def layer_cb(done, total, gb_read, elapsed):
        if done <= 1:
            state["win"] = deque(maxlen=10)
        win = state["win"]
        win.append((elapsed, gb_read))
        e0, b0 = win[0]
        de, db = elapsed - e0, gb_read - b0
        if de > 1e-3:
            gbps = (db / 1e9) / de
            eta = (de / max(len(win) - 1, 1)) * (total - done)
            state["last"] = (gbps, eta)
        else:
            # window just reset (layer 1 of a token) -> reuse the previous reading
            gbps, eta = state.get("last", (0.0, 0.0))
        head = "prefill" if state["phase"] == "prefill" else f"tok {state['tok']}/{max_tokens}"
        sl.update(f"{head} · layer {done}/{total} · {gbps:.2f} GB/s · ~{_fmt_eta(eta)} left")

    label = "reasoning — long" if think else "direct"
    if verbose:
        mode = "streaming from disk" if streaming else "resident"
        print(_dim(f"\n{mode} · {label}\n"))
    sl.start()
    sl.update("thinking…")
    t0 = time.time()
    stopped = False
    text = ""
    try:
        text = infer_generate(
            model, tok, eos, messages, max_tokens,
            think=think, ctx_limit=ctx_limit,
            on_token=token_cb,
            on_layer=layer_cb if streaming else None,
            tools=tools, cancel=cancel,
        )
    except KeyboardInterrupt:
        sl.stop()
        stopped = True
        print(_dim("\n— stopped —"))
        return (text or "".join(pieces)).strip()
    finally:
        if not stopped:
            sl.stop()
    _finish_generate(StatusLine(enabled=False), t0, state["n"], verbose, on_token, streaming, model)
    return text


# ---------------------------------------------------------------- session

class Session:
    def __init__(self, state):
        self.state = state
        prefs = state.get("prefs") or {}
        self._pref = {"think": bool(prefs.get("think", False)),
                      "max_tokens": int(prefs.get("max_tokens", 512)),
                      "fast": bool(prefs.get("fast", False)),
                      "stream": bool(prefs.get("stream", False))}
        self.think = self._pref["think"]
        self.max_tokens = self._pref["max_tokens"]
        self.fast = self._pref["fast"]
        self.force_stream = self._pref["stream"]
        self.model = self.tok = self.eos = None
        self.model_dir = self.name = self.arch = None
        self.history = []
        self._pending_source = None

    @property
    def label(self):
        return self.name

    def load(self, model_dir, announce=True):
        if announce:
            print(f"\nloading {_bold(nice_name(model_dir))} …")
        self.model = build_model(
            model_dir, None, True,
            float(self.state["prefs"].get("expert_cache_gb") or 0),
            int(self.state["prefs"].get("pin_attn_layers") or 0),
            self.state["prefs"].get("wired_gb"),
            skeleton_bits=(4 if self.fast else None),
            prefetch=bool(self.state["prefs"].get("prefetch")),
            force_stream=self.force_stream,
        )
        self.tok = load_tokenizer(model_dir)
        eos = json.load(open(Path(model_dir) / "config.json")).get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.model_dir = model_dir
        self.name = nice_name(model_dir)
        self.arch = model_arch(model_dir)
        self.history = []  # fresh conversation per loaded model
        if hasattr(self.model, "gen_cfg"):
            from .sampler import format_sampler_line, overlay_user_sampler
            vendor = getattr(self.model, "gen_cfg_vendor", None) or self.model.gen_cfg
            self.model.gen_cfg = overlay_user_sampler(dict(vendor), self.state.get("prefs") or {})
            print(_dim("  " + format_sampler_line(self.model.gen_cfg)))
        add_recent(self.state, model_dir)
        add_recent_source(self.state, "mlx", model_dir, self.name)
        self.persist()

    @property
    def mode(self):
        return "resident" if not getattr(self.model, "streaming", True) else "streaming"

    @property
    def ctx_limit(self):
        # Use the model's full context window (from config.json) rather than a
        # hardcoded 8k ceiling. GLM's DSA streaming attention keeps a floor at
        # its 2048 index_topk bound; everything else uses the advertised window.
        cfg = {}
        if self.model_dir:
            try:
                cfg = json.load(open(Path(self.model_dir) / "config.json"))
            except Exception:
                cfg = {}
        n = cfg.get("max_position_embeddings") or cfg.get("max_sequence_length")
        try:
            n = int(n) if n else 0
        except (TypeError, ValueError):
            n = 0
        if n <= 0:
            n = 32768
        return max(2048, n) if self.is_glm else n

    @property
    def is_glm(self):
        return self.arch == "glm_moe_dsa"

    def persist(self):
        self.state["prefs"] = {**self.state.get("prefs", {}), **self._pref}
        save_state(self.state)


# ---------------------------------------------------------------- REPL + menus

def _prompt_line(sess):
    from .agent.ui import fallback_prompt
    return fallback_prompt(sess)


def set_tokens(sess, arg=None):
    val = arg
    if val is None:
        try:
            val = input(_dim(f"  reply length in tokens (now {sess.max_tokens}) › ")).strip()
        except (EOFError, KeyboardInterrupt):
            return
    if val.isdigit() and int(val) > 0:
        sess.max_tokens = sess._pref["max_tokens"] = int(val)
        sess.persist()
        print(_dim(f"  reply length = {sess.max_tokens} tokens"))
    else:
        print(_dim("  enter a positive number"))


def toggle_fast(sess):
    if not sess.is_glm:
        print(_dim("  /fast is GLM-5.2 only (it 4-bit-quantizes the skeleton)"))
        return
    sess.fast = not sess.fast
    print(_dim(f"  switching to {'fast (4-bit skeleton)' if sess.fast else 'full (BF16)'} — reloading, ~30–60s…"))
    try:
        sess.load(sess.model_dir, announce=False)
        print(_dim(f"  now in {'fast' if sess.fast else 'full'} mode"))
    except Exception as e:
        sess.fast = not sess.fast
        print(_dim(f"  reload failed ({e})"))


def switch_model(sess) -> bool:
    from .agent.discover import pick_source
    src = pick_source(sess.state, is_model_dir, lambda: pick_model(sess.state))
    if src is None:
        return False
    if src.get("kind") != "mlx":
        sess._pending_source = src
        return True
    sess.fast = False
    sess._pending_source = None
    sess.load(src["path"])
    print(_dim(f"  loaded {sess.name} · {sess.mode}"))
    return True


def _sampler_label(sess):
    from .sampler import format_sampler_line
    cfg = getattr(getattr(sess, "model", None), "gen_cfg", None)
    if cfg:
        return format_sampler_line(cfg)
    user = (sess.state.get("prefs") or {}).get("sampler") or {}
    if user:
        return "user override"
    return "vendor (on load)"


def _set_sampler(sess):
    from .sampler import format_sampler_line, overlay_user_sampler
    prefs = sess.state.setdefault("prefs", {})
    user = dict(prefs.get("sampler") or {})
    print(_dim("  sampler override — blank keeps current, 'vendor' clears to the model card"))
    try:
        raw = input(_dim(f"  temperature (now {user.get('temperature', 'vendor')}) › ")).strip()
    except (EOFError, KeyboardInterrupt):
        return
    if raw.lower() in ("vendor", "reset", "clear", "-"):
        prefs["sampler"] = {}
        print(_dim("  sampler = vendor"))
    elif raw:
        try:
            user["temperature"] = float(raw)
            prefs["sampler"] = user
        except ValueError:
            print(_dim("  enter a number, or vendor"))
            return
    if getattr(sess, "model", None) is not None and hasattr(sess.model, "gen_cfg"):
        vendor = getattr(sess.model, "gen_cfg_vendor", None) or {}
        sess.model.gen_cfg = overlay_user_sampler(dict(vendor), prefs)
        print(_dim("  " + format_sampler_line(sess.model.gen_cfg)))
    sess.persist()


def settings_menu(sess) -> str:
    """Returns 'quit' if the user chose to quit, else '' (back to chat)."""
    while True:
        print("\n  " + _bold("Settings") + _dim("   number to change · Enter for back"))
        print(f"   1  Reasoning      {_bold('on' if sess.think else 'off')}   {_dim('deeper, much slower')}")
        print(f"   2  Reply length   {_bold(str(sess.max_tokens))} {_dim('tokens')}")
        print(f"   3  Switch model   {_dim(sess.name)}")
        print(f"   4  Force stream   {_bold('on' if sess.force_stream else 'off')}   {_dim('even if it fits in RAM')}")
        if sess.is_glm:
            print(f"   5  Fast mode      {_bold('on' if sess.fast else 'off')}   {_dim('4-bit skeleton, reloads')}")
        print(f"   t  Sampler        {_dim(_sampler_label(sess))}")
        print(f"   q  Quit LightLX")
        try:
            c = input("  " + _bold("›") + " ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return ""
        if c in ("", "b", "back"):
            return ""
        elif c == "1":
            sess.think = sess._pref["think"] = not sess.think
            sess.persist()
        elif c == "2":
            set_tokens(sess)
        elif c == "3":
            if switch_model(sess):
                return "switch" if getattr(sess, "_pending_source", None) else ""
        elif c == "4":
            sess.force_stream = sess._pref["stream"] = not sess.force_stream
            sess.persist()
            print(_dim("  will apply on next load — /model to reload"))
        elif c == "5" and sess.is_glm:
            toggle_fast(sess)
        elif c == "t":
            _set_sampler(sess)
        elif c in ("q", "quit"):
            return "quit"
        else:
            print(_dim("  pick a number"))


def repl(sess):
    from .agent.loop import _fmt_dur
    print(_dim(f"\n  {sess.name} · {sess.mode} · {sess.max_tokens} tokens max · remembers the chat"))
    print(_dim("  message the model, or /menu for settings · /help · /clear · /exit"))
    bar = ChatBar()
    bar.attach(sess)
    bar.start()
    try:
        while True:
            try:
                line = bar.readline().strip()
            except (EOFError, KeyboardInterrupt):
                return
            if not line:
                continue
            if line in ("/exit", "/quit", "exit", "quit", "/q"):
                return
            if line in ("/menu", "/settings"):
                with bar.paused():
                    action = settings_menu(sess)
                if action == "quit":
                    return
                if action == "switch" and getattr(sess, "_pending_source", None):
                    return "switch"
                continue
            if line == "/help":
                print(HELP)
                continue
            if line in ("/clear", "/reset", "/new"):
                sess.history = []
                sess.last_turn = None
                print(_dim("  conversation cleared — fresh start"))
                bar.refresh()
                continue
            if line == "/think":
                sess.think = sess._pref["think"] = not sess.think
                sess.persist()
                print(_dim(f"  reasoning {'on — deeper, much slower' if sess.think else 'off'}"))
                bar.refresh()
                continue
            if line == "/fast":
                with bar.paused():
                    toggle_fast(sess)
                continue
            if line == "/model" or line == "/switch":
                with bar.paused():
                    if switch_model(sess) and getattr(sess, "_pending_source", None):
                        return "switch"
                continue
            if line == "/agent":
                return "agent"
            if line.startswith("/tokens"):
                parts = line.split()
                with bar.paused():
                    set_tokens(sess, parts[1] if len(parts) == 2 else None)
                bar.refresh()
                continue
            if line.startswith("/"):
                print(_dim(f"  unknown command {line} — try /help"))
                continue
            sess.history.append({"role": "user", "content": line})
            bar.busy = True
            bar.refresh()
            t0 = time.time()
            try:
                reply = generate(sess.model, sess.tok, sess.eos, sess.history, sess.max_tokens,
                                 verbose=True, think=sess.think, ctx_limit=sess.ctx_limit)
            except KeyboardInterrupt:
                print(_dim("\n— stopped —"))
                sess.history.pop()
                bar.busy = False
                bar.refresh()
                continue
            except Exception as e:
                print(_dim(f"\n  {type(e).__name__}: {e}"))
                sess.history.pop()
                bar.busy = False
                bar.refresh()
                continue
            dt = time.time() - t0
            if reply:
                sess.history.append({"role": "assistant", "content": reply})
                ntok = max(1, len(reply) // 4)
                sess.last_turn = {"steps": ntok, "dur": _fmt_dur(dt)}
            else:
                sess.history.pop()
            bar.busy = False
            bar.refresh()
    finally:
        bar.stop()


# ---------------------------------------------------------------- entrypoint

def _remember(state, source):
    if source["kind"] == "mlx":
        add_recent_source(state, "mlx", source["path"], nice_name(source["path"]))
    else:
        add_recent_source(state, source["kind"], source["model"], source["model"], url=source.get("url"))
        if source.get("url") and source["kind"] in ("ollama", "lmstudio"):
            state["prefs"][f"{source['kind']}_url"] = source["url"]
        if source["kind"] == "lmstudio" and source.get("api_key"):
            state["prefs"]["lmstudio_api_key"] = source["api_key"]
    save_state(state)


def _workspace_for(state, carry):
    """Last session folder, then saved prefs, then cwd. Never a blocking picker."""
    candidates = []
    if isinstance(carry, dict) and carry.get("workspace"):
        candidates.append(carry["workspace"])
    elif carry is not None:
        ws = getattr(getattr(carry, "ws", None), "root", None)
        if ws:
            candidates.append(str(ws))
    saved = (state.get("prefs") or {}).get("workspace")
    if saved:
        candidates.append(saved)
    candidates.append(os.getcwd())
    for raw in candidates:
        path = os.path.abspath(os.path.expanduser(raw)) if raw else ""
        if path and os.path.isdir(path):
            state.setdefault("prefs", {})["workspace"] = path
            return path
    return os.getcwd()


def _run_agent(provider, state, native_tools=True, carry=None, source=None, workspace=None):
    from .agent.repl import AgentSession, agent_repl, apply_record
    ws = workspace or state["prefs"].get("workspace") or os.getcwd()
    sess = AgentSession(
        provider,
        ws,
        state["prefs"],
        native_tools=native_tools,
        source=source,
        on_prefs_change=lambda: save_state(state),
    )
    old_label = None
    if isinstance(carry, dict) and carry.get("history") is not None:
        apply_record(sess, carry)
        old_label = carry.get("provider")
    elif carry is not None and getattr(carry, "history", None) is not None:
        sess.history = list(carry.history)
        sess.session_id = getattr(carry, "session_id", None)
        old = getattr(carry, "provider", None)
        old_label = getattr(old, "label", None) or getattr(carry, "label", None) or getattr(carry, "name", None)
    if old_label and old_label != provider.label and sess.history:
        did = sess.apply_handoff(old_label)
        print(_dim(f"  handed off {old_label} → {provider.label} · ctx {sess.context_length}"
                   + (" · compacted" if did else "")))
    try:
        return agent_repl(sess), sess
    finally:
        sess.persist()
        sess.close()
        save_state(state)


def _mlx_provider(sess):
    from .agent.providers import MlxLocal
    from .inference.generate import generate as infer_generate
    return MlxLocal(
        infer_generate, sess.model, sess.tok, sess.eos,
        think=sess.think, ctx_limit=sess.ctx_limit, name=sess.name,
    )


def main():
    if len(sys.argv) > 1:
        print(_dim("lightlx is menu-driven — extra arguments are ignored. just run:  lightlx"))

    print(BANNER)
    state = load_state()
    carry = None
    from .agent.discover import pick_source
    source = pick_source(state, is_model_dir, lambda: pick_model(state))
    if source is None:
        print("bye.")
        return

    while source:
        if source.get("kind") == "resume":
            rec = source.get("record") or {}
            carry = rec
            source = rec.get("source") or None
            if source is None:
                print(_dim("  session has no backend — pick one"))
                source = pick_source(state, is_model_dir, lambda: pick_model(state))
                continue
        _remember(state, source)
        if source["kind"] != "mlx":
            from .agent.discover import build_provider
            try:
                provider = build_provider(source)
            except Exception as e:
                print(_dim(f"  {e}"))
                return
            ws = _workspace_for(state, carry)
            try:
                action, agent_sess = _run_agent(
                    provider, state, native_tools=True, carry=carry, source=source, workspace=ws,
                )
            except Exception as e:
                print(_dim(f"\n  agent error: {type(e).__name__}: {e}"))
                break
            if action == "switch":
                carry = agent_sess
                source = pick_source(state, is_model_dir, lambda: pick_model(state))
                continue
            break

        sess = Session(state)
        sess.load(source["path"])
        ws = _workspace_for(state, carry)
        native = not getattr(sess.model, "streaming", True)
        try:
            action, agent_sess = _run_agent(
                _mlx_provider(sess), state, native_tools=native, carry=carry, source=source, workspace=ws,
            )
        except Exception as e:
            print(_dim(f"\n  agent error: {type(e).__name__}: {e}"))
            sess.persist()
            break
        sess.persist()
        if action == "switch":
            carry = agent_sess if agent_sess is not None else sess
            source = getattr(sess, "_pending_source", None)
            if source is None:
                source = pick_source(state, is_model_dir, lambda: pick_model(state))
            continue
        break

    save_state(state)
    print(_dim("\nsaved. see you next time."))


if __name__ == "__main__":
    main()
