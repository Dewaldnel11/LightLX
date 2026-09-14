import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


_ORIGINAL_MODULES: dict = {}


def tearDownModule():
    for name, original in _ORIGINAL_MODULES.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
    _ORIGINAL_MODULES.clear()


def _install_mlx_stubs():
    import importlib.machinery
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            sys.modules["numpy"] = MagicMock()
    names = [
        "mlx", "mlx.core", "mlx.nn", "mlx.utils",
        "mlx_lm", "mlx_lm.generate", "mlx_lm.sample_utils", "mlx_lm.utils",
        "mlx_lm.models", "mlx_lm.models.activations", "mlx_lm.models.base",
        "mlx_lm.models.cache", "mlx_lm.models.deepseek_v32",
        "mlx_lm.models.glm_moe_dsa", "mlx_lm.models.mla",
        "mlx_lm.models.rope_utils", "mlx_lm.models.switch_layers",
    ]
    mods = {}
    for name in names:
        if name not in _ORIGINAL_MODULES:
            _ORIGINAL_MODULES[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        mods[name] = mod
        sys.modules[name] = mod
    mods["mlx_lm.models.activations"].swiglu = MagicMock()
    mods["mlx_lm.models.base"].create_attention_mask = MagicMock()
    mods["mlx_lm.models.cache"].KVCache = MagicMock()
    mods["mlx_lm.models.cache"].make_prompt_cache = MagicMock()
    mods["mlx_lm.models.deepseek_v32"].group_expert_select = MagicMock()
    mods["mlx_lm.models.glm_moe_dsa"].ModelArgs = MagicMock()
    mods["mlx_lm.models.mla"].MultiLinear = MagicMock()
    mods["mlx_lm.models.rope_utils"].initialize_rope = MagicMock()
    mods["mlx_lm.models.switch_layers"].SwitchGLU = MagicMock()
    mods["mlx_lm.utils"]._get_classes = MagicMock()
    mods["mlx.utils"].tree_unflatten = MagicMock()
    class DummyModule:
        def __init__(self, *a, **k):
            pass

    mods["mlx.nn"].Module = DummyModule
    mods["mlx"].core = mods["mlx.core"]
    mods["mlx"].nn = mods["mlx.nn"]
    mods["mlx"].utils = mods["mlx.utils"]


_install_mlx_stubs()


class ResolveGenerationConfigTests(unittest.TestCase):
    def test_generation_config_json_wins(self):
        from lightlx.sampler import resolve_generation_config
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "generation_config.json").write_text(json.dumps({
                "temperature": 0.6, "top_p": 0.95, "do_sample": True,
            }))
            (root / "config.json").write_text(json.dumps({
                "generation_config": {"temperature": 0.2, "top_k": 40},
            }))
            cfg = resolve_generation_config(root)
            self.assertEqual(cfg["temperature"], 0.6)
            self.assertEqual(cfg["top_p"], 0.95)
            self.assertEqual(cfg["top_k"], 40)
            self.assertEqual(cfg["_origins"]["temperature"], "generation_config.json")
            self.assertEqual(cfg["_origins"]["top_k"], "config.json")

    def test_text_config_and_card_fill_gaps(self):
        from lightlx.sampler import format_sampler_line, resolve_generation_config
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text(json.dumps({
                "text_config": {"min_p": 0.05},
            }))
            (root / "README.md").write_text(
                "---\ngeneration_parameters:\n  repeat_penalty: 1.1\n  temp: 0.7\n---\n# model\n"
            )
            cfg = resolve_generation_config(root)
            self.assertEqual(cfg["temperature"], 0.7)
            self.assertEqual(cfg["min_p"], 0.05)
            self.assertEqual(cfg["repetition_penalty"], 1.1)
            line = format_sampler_line(cfg)
            self.assertIn("temp 0.7", line)
            self.assertIn("from", line)

    def test_user_menu_overrides_vendor_only_when_set(self):
        from lightlx.sampler import overlay_user_sampler
        vendor = {"temperature": 0.6, "top_p": 0.95, "_origins": {"temperature": "generation_config.json"}}
        out = overlay_user_sampler(dict(vendor), {"temperature": 0.2, "prefs": {}})
        self.assertEqual(out["temperature"], 0.6)
        out = overlay_user_sampler(dict(vendor), {"sampler": {"temperature": 0.3}})
        self.assertEqual(out["temperature"], 0.3)
        self.assertEqual(out["_origins"]["temperature"], "/menu")
        self.assertEqual(out["top_p"], 0.95)

    def test_do_sample_false_forces_greedy_sampler(self):
        from lightlx.sampler import format_sampler_line, make_mlx_sampler
        make_sampler = MagicMock(return_value="sampler")
        make_processors = MagicMock(return_value=[])
        sample_utils = types.ModuleType("mlx_lm.sample_utils")
        sample_utils.make_sampler = make_sampler
        sample_utils.make_logits_processors = make_processors
        with patch.dict(sys.modules, {"mlx_lm.sample_utils": sample_utils}):
            sampler, _ = make_mlx_sampler({
                "do_sample": False,
                "temperature": 0.8,
                "top_p": 0.9,
            })
        self.assertEqual(sampler, "sampler")
        self.assertEqual(make_sampler.call_args.kwargs, {"temp": 0.0})
        self.assertIn("temp 0 (greedy)", format_sampler_line({
            "do_sample": False,
            "temperature": 0.8,
        }))


class ResidentGenerateTests(unittest.TestCase):
    def test_resident_uses_stream_generate_not_argmax(self):
        class Tok:
            def apply_chat_template(self, messages, **kw):
                return {"input_ids": [1, 2, 3]}

            def encode(self, text, add_special_tokens=False):
                return [1]

        class Inner:
            pass

        class Resident:
            streaming = False
            model = Inner()
            tokenizer = Tok()
            gen_cfg = {"temperature": 0.6, "top_p": 0.95}
            w = type("W", (), {"bytes_read": 0})()

            def make_cache(self):
                return ["cache"]

        class Resp:
            def __init__(self, text, n):
                self.text = text
                self.generation_tokens = n

        calls = {}

        def fake_stream(inner, tok, ids, **kw):
            calls["inner"] = inner
            calls["ids"] = ids
            calls["kw"] = kw
            yield Resp("hello", 1)
            yield Resp(" world", 2)

        mlx_lm = MagicMock()
        mlx_gen = MagicMock()
        mlx_gen.stream_generate = fake_stream
        with patch.dict(sys.modules, {"mlx_lm": mlx_lm, "mlx_lm.generate": mlx_gen}), \
             patch("lightlx.sampler.make_mlx_sampler", return_value=("sampler", None)):
            from lightlx.inference.generate import generate
            text = generate(Resident(), Tok(), {0}, [{"role": "user", "content": "hi"}],
                            max_tokens=16, on_token=lambda t: None)
        self.assertEqual(text, "hello world")
        self.assertIsInstance(calls["inner"], Inner)
        self.assertEqual(calls["ids"], [1, 2, 3])
        self.assertEqual(calls["kw"]["sampler"], "sampler")
        self.assertEqual(calls["kw"]["prompt_cache"], ["cache"])

    def test_encode_passes_tools(self):
        from lightlx.inference.generate import _encode
        seen = {}

        class Tok:
            def apply_chat_template(self, messages, **kw):
                seen.update(kw)
                return {"input_ids": [9]}

        tools = [{"type": "function", "function": {"name": "bash"}}]
        ids = _encode(Tok(), [{"role": "user", "content": "x"}], False, tools=tools)
        self.assertEqual(ids, [9])
        self.assertEqual(seen.get("tools"), tools)

    def test_encode_tools_valueerror_falls_back(self):
        from lightlx.inference.generate import _encode

        class Tok:
            def apply_chat_template(self, messages, **kw):
                if "tools" in kw:
                    raise ValueError("jinja: unknown role tool")
                return [4, 5]

        ids = _encode(Tok(), [{"role": "user", "content": "x"}], False, tools=[{"type": "function"}])
        self.assertEqual(ids, [4, 5])

    def test_cli_reexports_encode(self):
        from lightlx.cli import _encode as cli_encode
        from lightlx.inference.generate import _encode as infer_encode
        self.assertIs(cli_encode, infer_encode)

    def test_resident_generate_error_stops_status_and_raises(self):
        class Tok:
            def apply_chat_template(self, messages, **kw):
                return {"input_ids": [1, 2, 3]}

        class Resident:
            streaming = False
            model = object()
            tokenizer = Tok()
            gen_cfg = {}
            def make_cache(self):
                return []

        def boom(*a, **k):
            raise RuntimeError("stream_generate failed")

        mlx_gen = MagicMock()
        mlx_gen.stream_generate = boom
        with patch.dict(sys.modules, {"mlx_lm.generate": mlx_gen}), \
             patch("lightlx.sampler.make_mlx_sampler", return_value=(lambda x: 0, None)):
            from lightlx.inference.generate import generate
            with self.assertRaises(RuntimeError) as ctx:
                generate(Resident(), Tok(), {0}, [{"role": "user", "content": "hi"}],
                         max_tokens=8, on_token=lambda t: None)
        self.assertIn("stream_generate failed", str(ctx.exception))


class MlxLocalToolsTests(unittest.TestCase):
    def test_native_tools_passed_to_generate(self):
        from lightlx.agent.providers import MlxLocal

        class Tok:
            def apply_chat_template(self, messages, **kw):
                if "tools" not in kw:
                    raise TypeError("unexpected")
                return [1]

        captured = {}

        def gen(model, tok, eos, messages, max_tokens, think=False,
                ctx_limit=8, on_token=None, tools=None):
            captured["tools"] = tools
            captured["messages"] = messages
            text = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'
            if on_token:
                on_token(text)
            return text

        class Model:
            streaming = False

        mlx = MlxLocal(gen, Model(), Tok(), set(), name="t")
        openai_tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        msgs = [{"role": "user", "content": "ls"}]
        comp = mlx.complete(msgs, tools=openai_tools, max_tokens=32)
        self.assertEqual(captured["tools"], openai_tools)
        self.assertEqual(captured["messages"], msgs)
        self.assertEqual(len(comp.tool_calls), 1)
        self.assertEqual(comp.tool_calls[0].name, "bash")

    def test_template_reject_falls_back_to_text_tools(self):
        from lightlx.agent.providers import MlxLocal

        class Tok:
            def apply_chat_template(self, messages, **kw):
                raise TypeError("apply_chat_template() got an unexpected keyword argument 'tools'")

        captured = {}

        def gen(model, tok, eos, messages, max_tokens, think=False,
                ctx_limit=8, on_token=None, tools=None):
            captured["tools"] = tools
            captured["sys"] = messages[0]["content"] if messages else ""
            return "ok"

        class Model:
            streaming = False

        mlx = MlxLocal(gen, Model(), Tok(), set(), name="t")
        openai_tools = [{"type": "function", "function": {
            "name": "read_file", "description": "read",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        }}]
        mlx.complete([{"role": "user", "content": "hi"}], tools=openai_tools)
        self.assertIsNone(captured["tools"])
        self.assertIn("read_file", captured["sys"])
        self.assertIn("<tool_call>", captured["sys"])

    def test_streaming_model_stays_on_text_tools(self):
        from lightlx.agent.providers import MlxLocal

        class Tok:
            def apply_chat_template(self, messages, **kw):
                return [1]

        captured = {}

        def gen(model, tok, eos, messages, max_tokens, think=False,
                ctx_limit=8, on_token=None, tools=None):
            captured["tools"] = tools
            return "hi"

        class Model:
            streaming = True

        mlx = MlxLocal(gen, Model(), Tok(), set(), name="t")
        mlx.complete(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "bash"}}],
        )
        self.assertIsNone(captured["tools"])

    def test_template_exception_does_not_force_native_tools(self):
        from lightlx.agent.providers import MlxLocal

        class Tok:
            def apply_chat_template(self, messages, **kw):
                raise ValueError("broken template")

        captured = {}

        def gen(model, tok, eos, messages, max_tokens, think=False,
                ctx_limit=8, on_token=None, tools=None):
            captured["tools"] = tools
            return "ok"

        class Model:
            streaming = False

        mlx = MlxLocal(gen, Model(), Tok(), set(), name="t")
        mlx.complete(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "bash"}}],
        )
        self.assertIsNone(captured["tools"])

    def test_generation_error_is_not_retried(self):
        from lightlx.agent.providers import MlxLocal

        class Tok:
            def apply_chat_template(self, messages, **kw):
                return [1]

        calls = []

        def gen(*args, **kwargs):
            calls.append(kwargs.get("tools"))
            if kwargs.get("on_token"):
                kwargs["on_token"]("partial")
            raise RuntimeError("generation failed")

        class Model:
            streaming = False

        mlx = MlxLocal(gen, Model(), Tok(), set(), name="t")
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            mlx.complete(
                [{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "bash"}}],
            )
        self.assertEqual(len(calls), 1)

    def test_native_tool_probe_uses_resident_generation_tokenizer(self):
        from lightlx.agent.providers import MlxLocal

        class ExternalTok:
            def apply_chat_template(self, messages, **kw):
                if "tools" in kw:
                    raise TypeError("external tokenizer lacks tools")
                return [1]

        class ResidentTok:
            def apply_chat_template(self, messages, **kw):
                return [2]

        class Model:
            streaming = False
            tokenizer = ResidentTok()

        captured = {}

        def gen(*args, **kwargs):
            captured["tools"] = kwargs.get("tools")
            return "ok"

        tools = [{"type": "function", "function": {"name": "bash"}}]
        mlx = MlxLocal(gen, Model(), ExternalTok(), set(), name="t")
        mlx.complete([{"role": "user", "content": "hi"}], tools=tools)
        self.assertEqual(captured["tools"], tools)


class SubagentPromptTests(unittest.TestCase):
    def test_subagents_are_serial(self):
        from lightlx.agent.prompts import SUBAGENTS_ON, system_prompt
        self.assertIn("one after another", SUBAGENTS_ON.lower())
        self.assertNotIn("they run in parallel", SUBAGENTS_ON.lower())
        text = system_prompt("/tmp/ws", subagents=True)
        self.assertIn("not same-turn parallel", text.lower())

    def test_task_tool_description_is_serial(self):
        from lightlx.agent.tools import BuiltinTools, Workspace
        with tempfile.TemporaryDirectory() as d:
            tools = BuiltinTools(
                Workspace(d),
                launch_task=lambda **kwargs: "ok",
            )
            task = next(s for s in tools.specs(include_task=True) if s.name == "task")
        self.assertIn("one at a time", task.description.lower())
        self.assertNotIn("same turn run in parallel", task.description.lower())


if __name__ == "__main__":
    unittest.main()
