import io
import json
import unittest


class _ChunkedStream:
    """Byte stream that returns at most ``chunk_size`` bytes per read/readline."""

    def __init__(self, data: bytes, chunk_size: int = 1):
        self._buf = data
        self._pos = 0
        self._chunk_size = max(1, chunk_size)

    def readline(self):
        if self._pos >= len(self._buf):
            return b""
        end = self._buf.find(b"\n", self._pos)
        if end < 0:
            end = len(self._buf) - 1
        take = min(self._chunk_size, end - self._pos + 1)
        start = self._pos
        self._pos += take
        return self._buf[start:self._pos]

    def read(self, n=-1):
        if self._pos >= len(self._buf):
            return b""
        if n is None or n < 0:
            n = len(self._buf) - self._pos
        take = min(n, self._chunk_size, len(self._buf) - self._pos)
        start = self._pos
        self._pos += take
        return self._buf[start:self._pos]


class FramingTests(unittest.TestCase):
    def test_round_trip(self):
        from lightlx.worker.framing import encode_message, MessageReader

        payload = {"jsonrpc": "2.0", "id": 1, "method": "app.bootstrap", "params": {}}
        raw = encode_message(payload)
        self.assertTrue(raw.startswith(b"Content-Length: "))
        self.assertIn(b"\r\n\r\n", raw)
        length = int(raw.split(b"\r\n\r\n", 1)[0].split(b":", 1)[1].strip())
        body = raw.split(b"\r\n\r\n", 1)[1]
        self.assertEqual(length, len(body))
        self.assertEqual(json.loads(body.decode()), payload)
        reader = MessageReader(io.BytesIO(raw))
        self.assertEqual(reader.read(), payload)

    def test_handles_embedded_newlines_in_text(self):
        from lightlx.worker.framing import encode_message, MessageReader

        payload = {"jsonrpc": "2.0", "method": "chat.token", "params": {"text": "a\nb\n"}}
        raw = encode_message(payload)
        self.assertEqual(MessageReader(io.BytesIO(raw)).read(), payload)

    def test_handles_split_reads(self):
        from lightlx.worker.framing import encode_message, MessageReader

        payloads = [
            {"jsonrpc": "2.0", "id": 1, "method": "state.get", "params": {}},
            {"jsonrpc": "2.0", "method": "chat.token", "params": {"text": "hello\nworld"}},
        ]
        raw = b"".join(encode_message(p) for p in payloads)
        reader = MessageReader(_ChunkedStream(raw, chunk_size=3))
        self.assertEqual(reader.read(), payloads[0])
        self.assertEqual(reader.read(), payloads[1])
        self.assertIsNone(reader.read())

    def test_message_reader_iterates(self):
        from lightlx.worker.framing import encode_message, MessageReader

        payloads = [
            {"jsonrpc": "2.0", "id": 1, "method": "app.bootstrap", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "worker.shutdown", "params": {}},
        ]
        raw = b"".join(encode_message(p) for p in payloads)
        self.assertEqual(list(MessageReader(io.BytesIO(raw))), payloads)

    def test_protocol_constants(self):
        from lightlx.worker import protocol

        self.assertEqual(protocol.PROTOCOL_VERSION, "1.0")
        self.assertEqual(protocol.CMD_APP_BOOTSTRAP, "app.bootstrap")
        self.assertEqual(protocol.CMD_WORKER_SHUTDOWN, "worker.shutdown")
        self.assertEqual(protocol.EVENT_WORKER_READY, "worker.ready")
        self.assertEqual(protocol.EVENT_CHAT_TOKEN, "chat.token")


if __name__ == "__main__":
    unittest.main()
