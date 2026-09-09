import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Stub lightlx package root like other tests so imports work without GPU.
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

    def test_list_sessions_returns_dicts(self):
        from lightlx.service.catalog import list_sessions

        with patch("lightlx.agent.sessions.list_sessions") as mock_list:
            mock_list.return_value = [{"id": "s1", "updated": "2026-01-01T00:00:00Z"}]
            rows = list_sessions(limit=5, one_per_project=True)
        self.assertEqual(rows[0]["id"], "s1")
        mock_list.assert_called_once_with(5, one_per_project=True)

    def test_probe_source_ollama_returns_dict(self):
        from lightlx.service.catalog import probe_source

        with patch(
            "lightlx.service.catalog.probe_ollama",
            return_value={"url": "http://127.0.0.1:11434", "models": ["qwen"], "loaded": ["qwen"]},
        ):
            info = probe_source("ollama", url="http://127.0.0.1:11434")
        self.assertEqual(info["kind"], "ollama")
        self.assertTrue(info["ok"])
        self.assertIn("qwen", info["models"])

    def test_catalog_has_no_input_calls(self):
        import ast
        import inspect
        from lightlx.service import catalog

        tree = ast.parse(inspect.getsource(catalog))
        calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "input"
        ]
        self.assertEqual(calls, [])


class DownloadProgressTests(unittest.TestCase):
    def test_acquire_reports_structured_progress(self):
        from lightlx.service.downloads import start_download

        events = []

        def on_progress(phase, *, bytes_done=0, bytes_total=0, message=""):
            events.append(
                {
                    "phase": phase,
                    "bytes_done": bytes_done,
                    "bytes_total": bytes_total,
                    "message": message,
                }
            )

        class FakeInfo:
            siblings = [
                {"rfilename": "config.json", "size": 10},
                {"rfilename": "model.safetensors", "size": 1000},
            ]
            card_data = None

        api = MagicMock()
        api.model_info.return_value = FakeInfo()
        api.list_models.return_value = []

        def fake_snapshot_download(repo_id, local_dir, tqdm_class=None, **kwargs):
            os.makedirs(local_dir, exist_ok=True)
            Path(local_dir, "config.json").write_text("{}", encoding="utf-8")
            Path(local_dir, "model.safetensors").write_bytes(b"x" * 100)
            if tqdm_class is not None:
                bar = tqdm_class(total=1000, desc=repo_id)
                bar.update(400)
                bar.update(600)
                bar.close()

        with patch("huggingface_hub.HfApi", return_value=api), patch(
            "huggingface_hub.snapshot_download", side_effect=fake_snapshot_download
        ):
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                path = start_download(
                    "org/tiny-model",
                    on_progress=on_progress,
                    dest_root=tmp,
                    ram_bytes=64 * 10**9,
                    api=api,
                )
                self.assertTrue(Path(path, "model.safetensors").exists())

        phases = {e["phase"] for e in events}
        self.assertIn("download", phases)
        download_events = [e for e in events if e["phase"] == "download"]
        self.assertTrue(any(e["bytes_done"] > 0 for e in download_events))

    def test_downloads_has_no_input_calls(self):
        import ast
        import inspect
        from lightlx.service import downloads

        tree = ast.parse(inspect.getsource(downloads))
        calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "input"
        ]
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
