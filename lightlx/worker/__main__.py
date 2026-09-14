"""LightLX worker entrypoint: Content-Length JSON-RPC over stdin/stdout.

Stdout is protocol-only. Diagnostics go to stderr.
"""

from __future__ import annotations

import argparse
import os
import sys


def _parse_args(argv=None):
    p = argparse.ArgumentParser(prog="lightlx-worker", description="LightLX JSON-RPC worker")
    p.add_argument(
        "--state-dir",
        default=None,
        help="State root (default: LIGHTLX_STATE_DIR or ~/.lightlx)",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    state_dir = args.state_dir or os.environ.get("LIGHTLX_STATE_DIR") or None

    # Binary stdio for framing; keep text stderr for diagnostics.
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    from .framing import MessageReader, encode_message
    from .dispatch import Worker

    def write(msg: dict) -> None:
        stdout.write(encode_message(msg))
        stdout.flush()

    worker = Worker(write=write, state_dir=state_dir, async_chat=True)
    # Announce readiness so the supervisor can proceed without a bootstrap race.
    try:
        worker.emit_ready(request_id="0")
    except Exception as e:
        print(f"lightlx.worker: failed to emit ready: {e}", file=sys.stderr)

    reader = MessageReader(stdin)
    for request in reader:
        try:
            worker.handle(request)
        except Exception as e:
            print(f"lightlx.worker: handle error: {e}", file=sys.stderr)
            rid = request.get("id") if isinstance(request, dict) else None
            if rid is not None:
                write(
                    {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32000, "message": str(e)},
                    }
                )
        if worker.should_shutdown:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
