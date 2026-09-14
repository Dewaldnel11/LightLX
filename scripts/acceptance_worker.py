#!/usr/bin/env python3
"""Clean-environment worker acceptance smoke test."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile

def frame(value):
    body = json.dumps(value, separators=(",", ":")).encode()
    return f"Content-Length: {len(body)}\r\n\r\n".encode() + body

def read_frame(stream):
    headers = b""
    while b"\r\n\r\n" not in headers:
        headers += stream.read(1)
    length = int(headers.split(b":", 1)[1].split(b"\r", 1)[0])
    return json.loads(stream.read(length))

with tempfile.TemporaryDirectory() as state:
    worker_python = os.environ.get("LIGHTLX_WORKER_PYTHON") or sys.executable
    env = {
        **os.environ,
        "LIGHTLX_STATE_DIR": state,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    worker_path = os.environ.get("LIGHTLX_WORKER_PYTHONPATH")
    if worker_path:
        env["PYTHONPATH"] = worker_path
    p = subprocess.Popen([worker_python, "-m", "lightlx.worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    assert p.stdin and p.stdout
    ready = read_frame(p.stdout); assert ready["method"].endswith("worker.ready")
    p.stdin.write(frame({"jsonrpc": "2.0", "id": 1, "method": "app.bootstrap", "params": {}})); p.stdin.flush()
    seen = [read_frame(p.stdout), read_frame(p.stdout)]
    assert any(item.get("id") == 1 and item.get("result", {}).get("ok") for item in seen)
    p.stdin.write(frame({"jsonrpc": "2.0", "id": 2, "method": "worker.shutdown", "params": {}})); p.stdin.flush()
    p.wait(timeout=5); assert p.returncode == 0
print("worker acceptance: PASS")
