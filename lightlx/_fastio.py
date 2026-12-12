"""Native C + Grand Central Dispatch out-of-core I/O loader with POSIX fallback."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

_F_NOCACHE = 48  # Darwin fcntl flag to bypass XNU unified buffer cache
_CHUNK_MAX = 16 << 20
_LIB = None
_LIBSYSTEM = None
_POOL: ThreadPoolExecutor | None = None
HAS_NATIVE_FASTIO = False


def _in_app_bundle() -> bool:
    return ".app/Contents/" in str(Path(__file__).resolve()) or ".app/Contents/" in sys.executable


def _candidate_dylibs() -> list[Path]:
    out: list[Path] = []
    env_lib = os.environ.get("LIGHTLX_FASTIO_LIB")
    if env_lib:
        out.append(Path(env_lib))
    exe = Path(sys.executable).resolve()
    for rel in (
        exe.parent.parent / "Frameworks" / "liblightlx_fastio.dylib",
        exe.parent.parent.parent / "Frameworks" / "liblightlx_fastio.dylib",
        exe.parent.parent.parent.parent / "Frameworks" / "liblightlx_fastio.dylib",
        Path(__file__).resolve().parent / "liblightlx_fastio.dylib",
    ):
        out.append(rel)
    return out


def _compile_cached_dylib() -> Path | None:
    if sys.platform != "darwin" or _in_app_bundle():
        return None
    src = Path(__file__).resolve().parent / "csrc" / "fastio.c"
    if not src.is_file():
        return None
    clang = shutil.which("clang")
    if not clang:
        return None
    try:
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    except OSError:
        return None
    target = Path(f"/tmp/lightlx-fastio-{digest}.dylib")
    if target.is_file():
        return target
    tmp = Path(f"/tmp/lightlx-fastio-{digest}.{os.getpid()}.tmp.dylib")
    try:
        r = subprocess.run(
            [clang, "-O3", "-shared", "-fPIC", "-Wall", str(src), "-o", str(tmp)],
            capture_output=True,
            timeout=20,
        )
        if r.returncode != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            return None
        os.replace(tmp, target)
        return target
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _bind_native(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.llx_open_nocache.argtypes = [ctypes.c_char_p]
    lib.llx_open_nocache.restype = ctypes.c_int
    lib.llx_close_fd.argtypes = [ctypes.c_int]
    lib.llx_close_fd.restype = None
    lib.llx_pread_into.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int64,
    ]
    lib.llx_pread_into.restype = ctypes.c_ssize_t
    lib.llx_pread_batch.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    lib.llx_pread_batch.restype = ctypes.c_int
    return lib


def _init_native() -> None:
    global _LIB, _LIBSYSTEM, HAS_NATIVE_FASTIO
    for cand in _candidate_dylibs():
        try:
            if cand.is_file():
                _LIB = _bind_native(cand)
                HAS_NATIVE_FASTIO = True
                return
        except Exception:
            continue
    built = _compile_cached_dylib()
    if built is not None:
        try:
            _LIB = _bind_native(built)
            HAS_NATIVE_FASTIO = True
            return
        except Exception:
            pass
    if sys.platform == "darwin":
        try:
            ls = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            ls.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
            ls.pread.restype = ctypes.c_ssize_t
            _LIBSYSTEM = ls
        except Exception:
            _LIBSYSTEM = None


_init_native()


def _fallback_pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="lightlx-io")
    return _POOL


def open_nocache(path: str) -> int:
    if _LIB is not None:
        fd = int(_LIB.llx_open_nocache(os.fsencode(path)))
        if fd < 0:
            raise OSError(f"failed to open {path}")
        return fd
    fd = os.open(path, os.O_RDONLY)
    if sys.platform == "darwin":
        try:
            import fcntl

            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass
    return fd


def close_fd(fd: int) -> None:
    if fd < 0:
        return
    if _LIB is not None:
        _LIB.llx_close_fd(int(fd))
        return
    try:
        os.close(fd)
    except OSError:
        pass


def pread_into(fd: int, dst_ptr: int, nbytes: int, offset: int) -> int:
    if nbytes == 0:
        return 0
    if _LIB is not None:
        got = int(_LIB.llx_pread_into(int(fd), ctypes.c_void_p(dst_ptr), int(nbytes), int(offset)))
        if got < 0:
            raise OSError(f"llx_pread_into failed on fd={fd} offset={offset} nbytes={nbytes}")
        return got
    if _LIBSYSTEM is not None:
        got = 0
        while got < nbytes:
            want = min(nbytes - got, _CHUNK_MAX)
            n = int(_LIBSYSTEM.pread(int(fd), ctypes.c_void_p(dst_ptr + got), want, int(offset + got)))
            if n < 0:
                raise OSError(f"pread failed on fd={fd} offset={offset + got}")
            if n == 0:
                break
            got += n
        return got
    # Pure Python fallback: copy chunks into raw memory at dst_ptr
    got = 0
    while got < nbytes:
        chunk = os.pread(fd, min(nbytes - got, _CHUNK_MAX), offset + got)
        if not chunk:
            break
        ctypes.memmove(dst_ptr + got, chunk, len(chunk))
        got += len(chunk)
    return got


def pread_batch(
    fds: Sequence[int],
    offsets: Sequence[int],
    lengths: Sequence[int],
    dst_ptrs: Sequence[int],
) -> None:
    count = len(fds)
    if count == 0:
        return
    if count == 1:
        got = pread_into(fds[0], dst_ptrs[0], lengths[0], offsets[0])
        if got != lengths[0]:
            raise IOError(f"short read: expected {lengths[0]} bytes, got {got}")
        return
    if _LIB is not None:
        c_fds = (ctypes.c_int * count)(*fds)
        c_offs = (ctypes.c_int64 * count)(*offsets)
        c_lens = (ctypes.c_int64 * count)(*lengths)
        c_dsts = (ctypes.c_uint64 * count)(*dst_ptrs)
        rc = int(_LIB.llx_pread_batch(c_fds, c_offs, c_lens, c_dsts, count))
        if rc != 0:
            raise IOError("llx_pread_batch failed or short read")
        return

    def _one(i: int) -> None:
        got = pread_into(fds[i], dst_ptrs[i], lengths[i], offsets[i])
        if got != lengths[i]:
            raise IOError(f"short read: expected {lengths[i]} bytes, got {got}")

    futs = [_fallback_pool().submit(_one, i) for i in range(count)]
    for f in futs:
        f.result()
