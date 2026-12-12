"""Tests for native C+GCD _fastio, StreamingWeights, and mixed/quantized MoE streaming."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.uint32): "U32",
        np.dtype(np.int32): "I32",
    }
    header = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(body)


class _FakeMx:
    @staticmethod
    def array(arr):
        return np.array(arr, copy=True)

    @staticmethod
    def eval(*args):
        return None


class FastIOAndWeightsTests(unittest.TestCase):
    def test_fastio_open_pread_and_batch_on_real_file(self):
        from lightlx import _fastio

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "blob.bin"
            payload = bytes(range(256)) * 16  # 4096 bytes
            p.write_bytes(payload)

            fd = _fastio.open_nocache(str(p))
            try:
                single = np.empty(128, dtype=np.uint8)
                got = _fastio.pread_into(fd, int(single.ctypes.data), 128, 300)
                self.assertEqual(got, 128)
                self.assertEqual(single.tobytes(), payload[300:428])

                b0 = np.empty(256, dtype=np.uint8)
                b1 = np.empty(512, dtype=np.uint8)
                b2 = np.empty(1024, dtype=np.uint8)
                _fastio.pread_batch(
                    [fd, fd, fd],
                    [0, 500, 2000],
                    [256, 512, 1024],
                    [int(b0.ctypes.data), int(b1.ctypes.data), int(b2.ctypes.data)],
                )
                self.assertEqual(b0.tobytes(), payload[0:256])
                self.assertEqual(b1.tobytes(), payload[500:1012])
                self.assertEqual(b2.tobytes(), payload[2000:3024])
            finally:
                _fastio.close_fd(fd)

    def test_streaming_weights_lru_eviction_fetch_and_stacked_slices(self):
        from lightlx.weights import StreamingWeights

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            e0 = np.arange(12, dtype=np.float32).reshape(3, 4)
            e1 = (np.arange(12, dtype=np.float32) + 100).reshape(3, 4)
            e2 = (np.arange(12, dtype=np.float32) + 200).reshape(3, 4)
            stacked = np.stack([e0, e1, e2], axis=0)
            q_stacked = np.arange(3 * 3 * 2, dtype=np.uint32).reshape(3, 3, 2)

            _write_safetensors(root / "shard-01.safetensors", {
                "model.layers.0.mlp.experts.0.gate_proj.weight": e0,
                "model.layers.0.mlp.experts.1.gate_proj.weight": e1,
            })
            _write_safetensors(root / "shard-02.safetensors", {
                "model.layers.0.mlp.experts.2.gate_proj.weight": e2,
            })
            _write_safetensors(root / "shard-03.safetensors", {
                "model.layers.1.mlp.switch_mlp.gate_proj.weight": stacked,
                "model.layers.1.mlp.switch_mlp.gate_proj.qweight": q_stacked,
            })

            fake_mlx = types.ModuleType("mlx")
            fake_mx = types.ModuleType("mlx.core")
            fake_mx.array = _FakeMx.array
            fake_mx.eval = _FakeMx.eval
            fake_mlx.core = fake_mx

            with patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mx}):
                w = StreamingWeights(str(root), shard_cache=2)
                try:
                    # Single read + LRU cache eviction across 3 shards with limit=2
                    arr0 = w.read("model.layers.0.mlp.experts.0.gate_proj.weight")
                    np.testing.assert_array_equal(arr0, e0)

                    fetched = w.fetch([
                        "model.layers.0.mlp.experts.1.gate_proj.weight",
                        "model.layers.0.mlp.experts.2.gate_proj.weight",
                    ])
                    np.testing.assert_array_equal(fetched["model.layers.0.mlp.experts.1.gate_proj.weight"], e1)
                    np.testing.assert_array_equal(fetched["model.layers.0.mlp.experts.2.gate_proj.weight"], e2)
                    self.assertLessEqual(len(w._fds), 2)

                    # Batch stacked: both per-expert names AND strided slices of stacked tensors
                    batched = w.read_batch_stacked([
                        ("per_expert", [
                            "model.layers.0.mlp.experts.0.gate_proj.weight",
                            "model.layers.0.mlp.experts.2.gate_proj.weight",
                        ]),
                        ("stacked_slice", ("model.layers.1.mlp.switch_mlp.gate_proj.weight", [2, 0])),
                        ("quant_slice", ("model.layers.1.mlp.switch_mlp.gate_proj.qweight", [1, 2])),
                    ])
                    np.testing.assert_array_equal(batched["per_expert"], np.stack([e0, e2], axis=0))
                    np.testing.assert_array_equal(batched["stacked_slice"], np.stack([e2, e0], axis=0))
                    np.testing.assert_array_equal(batched["quant_slice"], q_stacked[[1, 2]])
                finally:
                    w.close()
                    self.assertEqual(len(w._fds), 0)


if __name__ == "__main__":
    unittest.main()
