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
    def test_raise_if_cancelled_raises_when_set(self):
        from lightlx.inference.cancel import CancelToken, GenerationCancelled

        t = CancelToken()
        self.assertFalse(t.is_set())
        t.raise_if_cancelled()  # no raise
        t.set()
        self.assertTrue(t.is_set())
        with self.assertRaises(GenerationCancelled):
            t.raise_if_cancelled()
