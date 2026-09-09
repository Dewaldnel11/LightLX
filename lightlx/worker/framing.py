"""Content-Length JSON framing for the worker stdin/stdout transport."""

from __future__ import annotations

import json
from typing import BinaryIO, Iterator, Optional


def encode_message(obj: dict) -> bytes:
    """Encode ``obj`` as ``Content-Length: N\\r\\n\\r\\n`` + JSON body."""
    data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header = f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
    return header + data


class MessageReader:
    """Read framed JSON-RPC messages from a binary stream.

    Handles split reads: incomplete headers and partial bodies are buffered until
    a full ``Content-Length`` frame is available. Iteration yields decoded dicts
    until EOF.
    """

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._buf = b""
        self._eof = False

    def read(self) -> Optional[dict]:
        """Return the next decoded message, or ``None`` at EOF / incomplete frame."""
        while True:
            msg = self._try_parse()
            if msg is not None:
                return msg
            if self._eof:
                return None
            chunk = self._fill()
            if not chunk:
                self._eof = True
                return self._try_parse()
            self._buf += chunk

    def __iter__(self) -> Iterator[dict]:
        while True:
            msg = self.read()
            if msg is None:
                return
            yield msg

    def _fill(self) -> bytes:
        # Prefer read1() so PIPE/BufferedReader returns available bytes without
        # blocking until the full size is satisfied (avoids stdin/stdout deadlock).
        read1 = getattr(self._stream, "read1", None)
        if read1 is not None:
            return read1(4096) or b""
        read = getattr(self._stream, "read", None)
        if read is not None:
            return read(4096) or b""
        return self._stream.readline() or b""

    def _try_parse(self) -> Optional[dict]:
        if not self._buf:
            return None
        while self._buf.startswith(b"\r\n") or self._buf.startswith(b"\n"):
            self._buf = self._buf[2:] if self._buf.startswith(b"\r\n") else self._buf[1:]

        sep = self._buf.find(b"\r\n\r\n")
        header_term = 4
        if sep < 0:
            sep = self._buf.find(b"\n\n")
            header_term = 2
            if sep < 0:
                return None

        headers = {}
        for line in self._buf[:sep].split(b"\n"):
            line = line.rstrip(b"\r")
            if not line or b":" not in line:
                continue
            key, value = line.split(b":", 1)
            headers[key.strip().lower()] = value.strip()

        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            length = 0
        if length <= 0:
            return None

        body_start = sep + header_term
        body_end = body_start + length
        if len(self._buf) < body_end:
            return None

        body = self._buf[body_start:body_end]
        self._buf = self._buf[body_end:]
        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            return None
