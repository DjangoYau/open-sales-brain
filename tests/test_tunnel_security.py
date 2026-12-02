"""Security & transport tests for `TunnelTransport` (proxy bypass, redirect rejection, RFC 6455)."""
from __future__ import annotations

import os
import socket
import threading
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


if __name__ == "__main__":
    unittest.main()
