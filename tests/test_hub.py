import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# lightlx/__init__.py imports mlx. Stub the package so these tests run without GPU.
_ROOT = Path(__file__).resolve().parents[1]
if "lightlx" not in sys.modules:
    _pkg = types.ModuleType("lightlx")
    _pkg.__path__ = [str(_ROOT / "lightlx")]
    _pkg.__file__ = str(_ROOT / "lightlx" / "__init__.py")
    sys.modules["lightlx"] = _pkg
if "lightlx.agent" not in sys.modules:
    _agent = types.ModuleType("lightlx.agent")
    _agent.__path__ = [str(_ROOT / "lightlx" / "agent")]
    _agent.__package__ = "lightlx.agent"
    sys.modules["lightlx.agent"] = _agent

from lightlx.hub import (
    FIT_RATIO,
    HubError,
    base_model_from_card,
    fits_budget,
    gguf_source_repo,
    is_gguf_only,
    match_mlx_community,
    normalize_repo_id,
    preflight,
    resolve_download,
    search_models,
    weight_bytes,
)
from lightlx.agent.discover import iter_recents, list_connect_kinds


def _files(*pairs):
    return [{"rfilename": n, "size": sz} for n, sz in pairs]


class HubGatingTests(unittest.TestCase):
    def test_fits_budget_ratio(self):
        ram = 24 * 10**9
        self.assertTrue(fits_budget(int(0.5 * ram), ram))
        self.assertFalse(fits_budget(int(0.80 * ram), ram))
        self.assertFalse(fits_budget(int(FIT_RATIO * ram), ram))
        self.assertFalse(fits_budget(0, ram))

    def test_weight_bytes_ignores_tokenizer(self):
        files = _files(
            ("model.safetensors", 4_000_000_000),
            ("tokenizer.json", 5_000_000),
            ("config.json", 2_000),
        )
        self.assertEqual(weight_bytes(files), 4_000_000_000)

    def test_use_when_bf16_fits(self):
        ram = 24 * 10**9
        files = _files(("model.safetensors", 8 * 10**9))
        d = resolve_download("Qwen/Qwen2.5-7B-Instruct", files, ram)
        self.assertEqual(d["action"], "use")
        self.assertEqual(d["repo_id"], "Qwen/Qwen2.5-7B-Instruct")

    def test_prefer_mlx_community_4bit_when_too_big(self):
        ram = 16 * 10**9
        files = _files(("model-00001-of-00002.safetensors", 12 * 10**9),
                       ("model-00002-of-00002.safetensors", 8 * 10**9))
        mlx = [
            "mlx-community/Qwen2.5-7B-Instruct-8bit",
            "mlx-community/Qwen2.5-7B-Instruct-4bit",
            "mlx-community/unrelated-4bit",
        ]
        d = resolve_download("Qwen/Qwen2.5-7B-Instruct", files, ram, mlx_ids=mlx)
        self.assertEqual(d["action"], "prefer")
        self.assertEqual(d["repo_id"], "mlx-community/Qwen2.5-7B-Instruct-4bit")
        self.assertIn("65%", d["reason"] or "")

    def test_quantized_still_too_big_fails(self):
        ram = 8 * 10**9
        files = _files(("model.safetensors", 12 * 10**9))
        with self.assertRaises(HubError) as ctx:
            resolve_download("mlx-community/Qwen2.5-7B-Instruct-4bit", files, ram)
        self.assertIn("smaller", str(ctx.exception))

    def test_fail_when_too_big_and_no_sibling(self):
        ram = 16 * 10**9
        files = _files(("model.safetensors", 20 * 10**9))
        with self.assertRaises(HubError) as ctx:
            resolve_download("Qwen/Huge-70B", files, ram, mlx_ids=[])
        self.assertIn("mlx-community", str(ctx.exception))
        self.assertIn("RAM", str(ctx.exception))

    def test_gguf_only_uses_card_base(self):
        files = _files(("model.Q4_K_M.gguf", 4 * 10**9), ("README.md", 1000))
        self.assertTrue(is_gguf_only(files))
        d = resolve_download(
            "TheBloke/Qwen-GGUF",
            files,
            16 * 10**9,
            card={"base_model": "Qwen/Qwen2.5-7B-Instruct"},
        )
        self.assertEqual(d["action"], "gguf_source")
        self.assertEqual(d["repo_id"], "Qwen/Qwen2.5-7B-Instruct")

    def test_gguf_without_base_fails_clearly(self):
        with self.assertRaises(HubError) as ctx:
            gguf_source_repo("someone/mystery-gguf", card={})
        msg = str(ctx.exception)
        self.assertIn("llama.cpp", msg)
        self.assertIn("GGUF", msg)

    def test_base_model_list_and_urls(self):
        self.assertEqual(
            base_model_from_card({"base_model": ["Qwen/Qwen2.5-7B-Instruct"]}),
            "Qwen/Qwen2.5-7B-Instruct",
        )
        self.assertEqual(
            normalize_repo_id("https://huggingface.co/mlx-community/Qwen3-8B-4bit/tree/main"),
            "mlx-community/Qwen3-8B-4bit",
        )
        self.assertIsNone(normalize_repo_id("/tmp/local-model"))

    def test_match_prefers_4bit(self):
        ids = match_mlx_community(
            "Qwen/Qwen2.5-7B-Instruct",
            [
                "mlx-community/Qwen2.5-7B-Instruct-8bit",
                "mlx-community/Qwen2.5-7B-Instruct-4bit",
            ],
        )
        self.assertEqual(ids[0], "mlx-community/Qwen2.5-7B-Instruct-4bit")


class FakeInfo:
    def __init__(self, files, card=None):
        self.siblings = files
        self.card_data = card


class FakeApi:
    def __init__(self, files, card=None, search_ids=()):
        self._files = files
        self._card = card
        self._search = list(search_ids)

    def model_info(self, repo_id, files_metadata=True):
        return FakeInfo(self._files, self._card)

    def list_models(self, **kwargs):
        return [type("M", (), {"id": mid, "likes": i})() for i, mid in enumerate(self._search)]


class PreflightTests(unittest.TestCase):
    def test_preflight_use_when_fits(self):
        api = FakeApi(_files(("model.safetensors", 4 * 10**9)), search_ids=[])
        pf = preflight("Qwen/Qwen2.5-3B", api=api, ram_bytes=24 * 10**9)
        self.assertEqual(pf["action"], "use")
        self.assertTrue(pf["fits_ram"])

    def test_preflight_too_big_reports_reason(self):
        api = FakeApi(_files(("model.safetensors", 20 * 10**9)), search_ids=[])
        pf = preflight("Qwen/Huge-70B", api=api, ram_bytes=16 * 10**9)
        self.assertEqual(pf["action"], "too_big")
        self.assertFalse(pf["fits_ram"])
        self.assertIn("mlx-community", pf["reason"])

    def test_search_prefers_mlx_community(self):
        api = FakeApi([], search_ids=["Qwen/other", "mlx-community/Qwen-4bit"])
        hits = search_models("qwen", api=api, limit=5)
        self.assertEqual(hits[0], "mlx-community/Qwen-4bit")

    def test_catalog_preflight_and_search(self):
        from unittest.mock import patch

        from lightlx.service.catalog import probe_source

        with patch("lightlx.hub.search_models", return_value=["mlx-community/X-4bit"]):
            out = probe_source("huggingface", query="qwen 7b")
            self.assertEqual(out["status"], "search")
            self.assertIn("mlx-community/X-4bit", out["models"])
        with patch("lightlx.hub.preflight", return_value={"action": "use", "fits_ram": True}):
            out = probe_source("huggingface", repo="mlx-community/X-4bit")
            self.assertEqual(out["status"], "preflight")
            self.assertTrue(out["ok"])


class PickerListingTests(unittest.TestCase):
    def test_default_connect_hides_remote(self):
        self.assertEqual(list_connect_kinds(remote=False), ["mlx", "huggingface"])
        self.assertEqual(
            list_connect_kinds(remote=True),
            ["mlx", "huggingface", "ollama", "lmstudio", "openai"],
        )

    def test_lightlx_remote_env(self):
        with patch.dict(os.environ, {"LIGHTLX_REMOTE": "1"}, clear=False):
            self.assertIn("ollama", list_connect_kinds())
        with patch.dict(os.environ, {"LIGHTLX_REMOTE": ""}, clear=False):
            self.assertEqual(list_connect_kinds(), ["mlx", "huggingface"])

    def test_recents_mlx_only_by_default(self):
        state = {
            "recent_sources": [
                {"kind": "mlx", "key": "/models/ok", "label": "ok"},
                {"kind": "ollama", "key": "qwen", "label": "qwen"},
                {"kind": "lmstudio", "key": "gemma", "label": "gemma"},
            ],
            "recent_models": [],
        }
        rec = iter_recents(state, lambda p: p == "/models/ok", remote=False)
        self.assertEqual([s["kind"] for s in rec], ["mlx"])
        rec_r = iter_recents(state, lambda p: p == "/models/ok", remote=True)
        self.assertEqual({s["kind"] for s in rec_r}, {"mlx", "ollama", "lmstudio"})


if __name__ == "__main__":
    unittest.main()
