# Streaming weight store: reads individual tensors and stacked expert slices on
# demand from original safetensors shards via native C+GCD pread + F_NOCACHE
# (never mmap, which thrashes swap on >RAM models).
#
# Key improvements:
#   - Persistent refcounted LRU FD cache with Darwin F_NOCACHE (eliminates
#     per-tensor open/close syscalls and XNU unified buffer cache churn).
#   - Direct pread into pre-allocated numpy buffers (eliminates intermediate
#     Python bytes allocations and b"".join double-copies).
#   - Parallel batch pread (llx_pread_batch via Apple GCD dispatch_apply) for
#     dense layers, attention blocks, and stacked MoE experts (zero mx.stack).

from __future__ import annotations

from collections import OrderedDict
import glob
import json
import os
import queue
import struct
import threading

import numpy as np

from . import _fastio

try:
    import ml_dtypes
    _BF16 = ml_dtypes.bfloat16
except ImportError:  # pragma: no cover
    _BF16 = None

# safetensors dtype string -> numpy dtype (bf16 via ml_dtypes)
_NP_DTYPE = {
    "BF16": _BF16, "F16": np.float16, "F32": np.float32, "F64": np.float64,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "BOOL": np.bool_,
}


def _mx():
    import mlx.core as mx
    return mx


class _FDEntry:
    __slots__ = ("fd", "refcount", "evicted")

    def __init__(self, fd: int):
        self.fd = fd
        self.refcount = 0
        self.evicted = False


class StreamingWeights:
    def __init__(self, model_dir: str, shard_cache: int = 64):
        self.dir = model_dir
        self._shard_cache_limit = max(int(shard_cache or 1), 1)
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                self.weight_map = json.load(f)["weight_map"]  # tensor name -> shard file
        else:
            # single-file or sharded-without-index: build the map from each file's header
            self.weight_map = {}
            for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
                fn = os.path.basename(path)
                with open(path, "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(n))
                for name in hdr:
                    if name != "__metadata__":
                        self.weight_map[name] = fn
            if not self.weight_map:
                raise FileNotFoundError(f"no safetensors weights found in {model_dir}")
        self.bytes_read = 0
        self.tensors_read = 0
        self._stats_lock = threading.Lock()
        self._fd_lock = threading.Lock()
        self._fds: "OrderedDict[str, _FDEntry]" = OrderedDict()
        # Pre-read every shard's safetensors header once, so _offsets is a pure dict
        # lookup -> safe to call from worker threads (no shared-state races).
        self._headers: dict = {}  # shard path -> (header_json, data_base_offset)
        for shard in set(self.weight_map.values()):
            path = os.path.join(self.dir, shard)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._headers[path] = (json.loads(f.read(n)), 8 + n)

    def _acquire_fd(self, path: str) -> _FDEntry:
        to_close: list[int] = []
        with self._fd_lock:
            entry = self._fds.get(path)
            if entry is not None:
                self._fds.move_to_end(path)
                entry.refcount += 1
                return entry
            fd = _fastio.open_nocache(path)
            entry = _FDEntry(fd)
            entry.refcount = 1
            self._fds[path] = entry
            while len(self._fds) > self._shard_cache_limit:
                _, victim = self._fds.popitem(last=False)
                victim.evicted = True
                if victim.refcount == 0 and victim.fd >= 0:
                    to_close.append(victim.fd)
                    victim.fd = -1
        for old_fd in to_close:
            _fastio.close_fd(old_fd)
        return entry

    def _release_fd(self, entry: _FDEntry) -> None:
        close_now = -1
        with self._fd_lock:
            entry.refcount = max(entry.refcount - 1, 0)
            if entry.evicted and entry.refcount == 0 and entry.fd >= 0:
                close_now = entry.fd
                entry.fd = -1
        if close_now >= 0:
            _fastio.close_fd(close_now)

    def close(self) -> None:
        to_close: list[int] = []
        with self._fd_lock:
            for entry in self._fds.values():
                entry.evicted = True
                if entry.refcount == 0 and entry.fd >= 0:
                    to_close.append(entry.fd)
                    entry.fd = -1
            self._fds.clear()
        for fd in to_close:
            _fastio.close_fd(fd)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _offsets(self, name: str):
        """Resolve a tensor to (shard_path, file_offset, nbytes) via the safetensors header."""
        path = os.path.join(self.dir, self.weight_map[name])
        hdr = self._headers.get(path)
        if hdr is None:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = (json.loads(f.read(n)), 8 + n)
            self._headers[path] = hdr
        meta, base = hdr
        s, e = meta[name]["data_offsets"]
        return path, base + s, e - s

    def tensor_meta(self, name: str) -> dict:
        path = os.path.join(self.dir, self.weight_map[name])
        hdr = self._headers.get(path)
        if hdr is None:
            self._offsets(name)
            hdr = self._headers[path]
        meta_map, base = hdr
        info = meta_map[name]
        s, e = info["data_offsets"]
        return {
            "path": path,
            "offset": base + s,
            "nbytes": e - s,
            "dtype": info["dtype"],
            "shape": list(info["shape"]),
        }

    def _np_dtype(self, name: str, dtype_str: str):
        dtype = _NP_DTYPE.get(dtype_str)
        if dtype is None:
            raise ValueError(f"unsupported safetensors dtype {dtype_str} for {name}")
        return dtype

    def warm(self, name: str):
        """Read a tensor's raw bytes into the OS page cache (thread-safe, no MLX)."""
        try:
            path, off, ln = self._offsets(name)
            fd = os.open(path, os.O_RDONLY)
            try:
                got = 0
                while got < ln:
                    chunk = os.pread(fd, min(ln - got, 8 << 20), off + got)
                    if not chunk:
                        break
                    got += len(chunk)
            finally:
                os.close(fd)
        except Exception:
            pass

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _pread(self, path: str, off: int, ln: int) -> bytes:
        """Raw chunked pread returning bytes (kept for backwards compatibility)."""
        entry = self._acquire_fd(path)
        try:
            buf = np.empty(ln, dtype=np.uint8)
            got = _fastio.pread_into(entry.fd, int(buf.ctypes.data), ln, off)
            if got != ln:
                raise IOError(f"short read on {path}: expected {ln}, got {got}")
            return buf.tobytes()
        finally:
            self._release_fd(entry)

    def _to_mx(self, name: str, buf: bytes):
        """Build a materialized mx.array from raw bytes."""
        info = self.tensor_meta(name)
        dtype = self._np_dtype(name, info["dtype"])
        arr = np.frombuffer(buf, dtype=dtype)
        if info["shape"]:
            arr = arr.reshape(info["shape"])
        return _mx().array(arr)

    def read(self, name: str):
        """Read one tensor synchronously via F_NOCACHE pread directly into numpy -> mx.array."""
        info = self.tensor_meta(name)
        dtype = self._np_dtype(name, info["dtype"])
        shape = tuple(info["shape"])
        arr = np.empty(shape, dtype=dtype)
        ln = info["nbytes"]
        entry = self._acquire_fd(info["path"])
        try:
            got = _fastio.pread_into(entry.fd, int(arr.ctypes.data), ln, info["offset"])
            if got != ln:
                raise IOError(f"short read on {name}: expected {ln}, got {got}")
        finally:
            self._release_fd(entry)
        with self._stats_lock:
            self.tensors_read += 1
            self.bytes_read += ln
        return _mx().array(arr)

    def get(self, name: str):
        return self.read(name)

    def fetch(self, names, eval_now: bool = True) -> dict:
        """Read multiple tensors in parallel via native batch pread."""
        names = list(names)
        if not names:
            return {}
        if len(names) == 1:
            out = {names[0]: self.read(names[0])}
            if eval_now:
                _mx().eval(list(out.values()))
            return out

        arrays: dict[str, np.ndarray] = {}
        entries: list[_FDEntry] = []
        fds: list[int] = []
        offsets: list[int] = []
        lengths: list[int] = []
        dst_ptrs: list[int] = []
        total_bytes = 0
        try:
            for nm in names:
                info = self.tensor_meta(nm)
                dtype = self._np_dtype(nm, info["dtype"])
                arr = np.empty(tuple(info["shape"]), dtype=dtype)
                arrays[nm] = arr
                entry = self._acquire_fd(info["path"])
                entries.append(entry)
                fds.append(entry.fd)
                offsets.append(info["offset"])
                lengths.append(info["nbytes"])
                dst_ptrs.append(int(arr.ctypes.data))
                total_bytes += info["nbytes"]
            _fastio.pread_batch(fds, offsets, lengths, dst_ptrs)
        finally:
            for entry in entries:
                self._release_fd(entry)

        with self._stats_lock:
            self.tensors_read += len(names)
            self.bytes_read += total_bytes

        mx = _mx()
        out = {nm: mx.array(arrays[nm]) for nm in names}
        if eval_now:
            mx.eval(list(out.values()))
        return out

    def read_batch_stacked(self, specs: list[tuple[str, list[str] | tuple[str, list[int]]]]) -> dict:
        """Read multiple stacked expert arrays in ONE parallel pread_batch sweep.

        Each item in ``specs`` is ``(key, source)`` where ``source`` is either:
          - ``list[str]``: separate per-expert tensor names to stack along axis 0
          - ``(tensor_name, indices)``: strided slices along axis 0 of a stacked tensor
        Returns ``{key: mx.array}`` with zero intermediate mx.stack copies.
        """
        if not specs:
            return {}

        buffers: dict[str, np.ndarray] = {}
        entries: list[_FDEntry] = []
        fds: list[int] = []
        offsets: list[int] = []
        lengths: list[int] = []
        dst_ptrs: list[int] = []
        total_bytes = 0
        total_reads = 0

        try:
            for key, source in specs:
                if isinstance(source, tuple):
                    tensor_name, indices = source
                    if not indices:
                        continue
                    info = self.tensor_meta(tensor_name)
                    shape = info["shape"]
                    if not shape or shape[0] <= 0:
                        raise ValueError(f"stacked tensor {tensor_name} has invalid shape {shape}")
                    num_slices = shape[0]
                    row_bytes = info["nbytes"] // num_slices
                    dtype = self._np_dtype(tensor_name, info["dtype"])
                    buf = np.empty((len(indices), *shape[1:]), dtype=dtype)
                    buffers[key] = buf
                    base_ptr = int(buf.ctypes.data)
                    entry = self._acquire_fd(info["path"])
                    entries.append(entry)
                    base_off = info["offset"]
                    for k, idx in enumerate(indices):
                        fds.append(entry.fd)
                        offsets.append(base_off + int(idx) * row_bytes)
                        lengths.append(row_bytes)
                        dst_ptrs.append(base_ptr + k * row_bytes)
                        total_bytes += row_bytes
                        total_reads += 1
                else:
                    names = list(source)
                    if not names:
                        continue
                    first = self.tensor_meta(names[0])
                    dtype = self._np_dtype(names[0], first["dtype"])
                    elem_shape = tuple(first["shape"])
                    row_bytes = first["nbytes"]
                    buf = np.empty((len(names), *elem_shape), dtype=dtype)
                    buffers[key] = buf
                    base_ptr = int(buf.ctypes.data)
                    for k, nm in enumerate(names):
                        info = first if k == 0 else self.tensor_meta(nm)
                        entry = self._acquire_fd(info["path"])
                        entries.append(entry)
                        fds.append(entry.fd)
                        offsets.append(info["offset"])
                        lengths.append(info["nbytes"])
                        dst_ptrs.append(base_ptr + k * row_bytes)
                        total_bytes += info["nbytes"]
                        total_reads += 1

            _fastio.pread_batch(fds, offsets, lengths, dst_ptrs)
        finally:
            for entry in entries:
                self._release_fd(entry)

        with self._stats_lock:
            self.tensors_read += total_reads
            self.bytes_read += total_bytes

        mx = _mx()
        return {key: mx.array(buf) for key, buf in buffers.items()}


class Prefetcher:
    """Background threads that warm upcoming tensors into the OS page cache."""

    def __init__(self, weights: StreamingWeights, workers: int = 2, depth: int = 64):
        self.w = weights
        self.q: "queue.Queue" = queue.Queue(maxsize=depth)
        self.threads = [threading.Thread(target=self._run, daemon=True) for _ in range(workers)]
        for t in self.threads:
            t.start()

    def _run(self):
        while True:
            name = self.q.get()
            if name is None:
                return
            self.w.warm(name)

    def submit(self, names):
        for n in names:
            try:
                self.q.put_nowait(n)
            except queue.Full:
                break
