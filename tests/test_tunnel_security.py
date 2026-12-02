"""Security & transport tests for `TunnelTransport` (proxy bypass, redirect rejection, RFC 6455)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import threading
import time
import unittest

from open_pilot.transports.tunnel import (
    TunnelSecurityError,
    TunnelTransport,
    encode_ws_frame,
    read_ws_frame,
    scrubbed_proxy_env,
)


class TunnelSecurityTests(unittest.TestCase):
    def test_scrubbed_proxy_env_removes_all_proxy_vars(self) -> None:
        dirty = {
            "HTTP_PROXY": "http://127.0.0.1:8080",
            "HTTPS_PROXY": "http://127.0.0.1:8080",
            "ALL_PROXY": "socks5://127.0.0.1:1080",
            "PATH": "/usr/bin",
        }
        clean = scrubbed_proxy_env(dirty)
        self.assertNotIn("HTTP_PROXY", clean)
        self.assertNotIn("HTTPS_PROXY", clean)
        self.assertNotIn("ALL_PROXY", clean)
        self.assertEqual(clean["NO_PROXY"], "*")

    def test_ws_frame_masking_and_roundtrip(self) -> None:
        s1, s2 = socket.socketpair()
        try:
            payload = "你好，测试帧！".encode("utf-8")
            frame = encode_ws_frame(payload, opcode=0x1, mask=True)
            # Client frame must have mask bit set (0x80 on second byte) and must not contain raw payload verbatim
            self.assertTrue(bool(frame[1] & 0x80))
            self.assertNotIn(payload, frame)
            s1.sendall(frame)
            opcode, decoded = read_ws_frame(s2)
            self.assertEqual(opcode, 0x1)
            self.assertEqual(decoded, payload)
        finally:
            s1.close()
            s2.close()

    def test_redirect_during_upgrade_is_strictly_rejected_even_with_proxy_env(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _fake_redirect_server():
            conn, _ = srv.accept()
            conn.recv(2048)
            conn.sendall(
                b"HTTP/1.1 302 Found\r\n"
                b"Location: ws://evil.example.com/steal\r\n"
                b"Content-Length: 0\r\n\r\n"
            )
            conn.close()

        t = threading.Thread(target=_fake_redirect_server, daemon=True)
        t.start()

        old_proxy = os.environ.get("ALL_PROXY")
        os.environ["ALL_PROXY"] = "http://127.0.0.1:1"
        try:
            with self.assertRaises(TunnelSecurityError) as ctx:
                TunnelTransport(gateway_url=f"ws://127.0.0.1:{port}/v1/stream", api_key="sk_test")
            self.assertIn("redirect_rejected:302", str(ctx.exception))
        finally:
            if old_proxy is None:
                os.environ.pop("ALL_PROXY", None)
            else:
                os.environ["ALL_PROXY"] = old_proxy
            srv.close()

    def test_auto_reconnects_after_server_drops_idle_socket(self) -> None:
        ws_guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]
        accepted = []

        def _handshake(conn: socket.socket) -> None:
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf.extend(chunk)
            headers = {}
            for line in bytes(buf).decode("latin-1").split("\r\n")[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            acc = base64.b64encode(
                hashlib.sha1((headers["sec-websocket-key"] + ws_guid).encode("ascii")).digest()
            ).decode("ascii")
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {acc}\r\n\r\n"
                ).encode("ascii")
            )

        def _server_loop() -> None:
            # First connection: push ONLINE, then abruptly close (simulate tunnel idle drop)
            c1, _ = srv.accept()
            accepted.append(1)
            _handshake(c1)
            note1 = json.dumps({"jsonrpc": "2.0", "method": "channel.status", "params": {"status": "ONLINE"}}).encode()
            c1.sendall(encode_ws_frame(note1, opcode=0x1, mask=False))
            time.sleep(0.05)
            c1.close()

            # Second connection: push ONLINE again after client auto-reconnects
            c2, _ = srv.accept()
            accepted.append(2)
            _handshake(c2)
            note2 = json.dumps({"jsonrpc": "2.0", "method": "channel.status", "params": {"status": "ONLINE"}}).encode()
            c2.sendall(encode_ws_frame(note2, opcode=0x1, mask=False))
            time.sleep(0.3)
            c2.close()

        t = threading.Thread(target=_server_loop, daemon=True)
        t.start()

        tr = TunnelTransport(
            gateway_url=f"ws://127.0.0.1:{port}/v1/stream",
            api_key="sk_test",
            reconnect_min_sec=0.1,
            reconnect_max_sec=0.2,
            ping_interval_sec=5.0,
            pong_timeout_sec=15.0,
        )
        try:
            seen_statuses = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and tr.reconnect_count < 1:
                batch = tr.drain_events(timeout_sec=0.1)
                seen_statuses.extend(s.status for s in batch.statuses)
            batch = tr.drain_events(timeout_sec=0.2)
            seen_statuses.extend(s.status for s in batch.statuses)

            self.assertEqual(len(accepted), 2)
            self.assertGreaterEqual(tr.reconnect_count, 1)
            self.assertIn("INITIALIZING", seen_statuses)
            self.assertEqual(seen_statuses[-1], "ONLINE")
        finally:
            tr.close()
            srv.close()


if __name__ == "__main__":
    unittest.main()
