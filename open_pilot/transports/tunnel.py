"""Outbound-only China-direct TLS 1.3 WebSocket JSON-RPC 2.0 client (`TunnelTransport`).

Security & routing invariants:
  1. Pure Python 3.9+ stdlib RFC 6455 implementation (zero external package dependencies).
  2. Connects via raw `socket.create_connection` bypassing all `HTTP_PROXY` / `HTTPS_PROXY` /
     `ALL_PROXY` environment variables so 0 MB traverses foreign VPN proxies.
  3. Rejects any HTTP redirect (`3xx`) during WebSocket Upgrade (`101 Switching Protocols` required).
  4. Enforces TLS 1.2+ (preferring TLS 1.3) on `wss://` connections.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import queue
import socket
import ssl
import struct
import threading
import time
import urllib.parse
from typing import Any, Deque, Dict, Optional, Tuple

from open_pilot.channel_port import (
    ChannelStatusEvent,
    ConversationPolicyIntent,
    FriendDecisionIntent,
    FriendRequestEvent,
    GatewayEventBatch,
    IntentOutcomeEvent,
    ReplyIntent,
    TurnReadyEvent,
)

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_PROXY_ENV_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "SOCKS_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "socks_proxy",
)


_SYSTEM_CA_CANDIDATES = (
    "/etc/ssl/cert.pem",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
)


def build_tls_context(ca_file: Optional[str] = None) -> ssl.SSLContext:
    """Create a verified TLS 1.2+ SSLContext with macOS/Linux system CA fallback."""
    if ca_file:
        ctx = ssl.create_default_context(cafile=ca_file)
    else:
        ctx = ssl.create_default_context()
        if not ctx.get_ca_certs():
            loaded = False
            try:
                import certifi  # type: ignore[import-not-found]

                cpath = certifi.where()
                if cpath and os.path.isfile(cpath):
                    ctx.load_verify_locations(cafile=cpath)
                    loaded = True
            except Exception:
                pass
            if not loaded:
                for cand in _SYSTEM_CA_CANDIDATES:
                    if os.path.isfile(cand):
                        ctx.load_verify_locations(cafile=cand)
                        break
    if hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


class TunnelSecurityError(RuntimeError):
    """Raised on proxy leak attempts, unexpected HTTP redirects, or invalid WS handshakes."""


def scrubbed_proxy_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return an environment dictionary with all proxy variables unconditionally stripped."""
    cleaned = dict(os.environ if env is None else env)
    for k in _PROXY_ENV_KEYS:
        cleaned.pop(k, None)
    cleaned["NO_PROXY"] = "*"
    cleaned["no_proxy"] = "*"
    return cleaned


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket_closed_mid_frame")
        buf.extend(chunk)
    return bytes(buf)


def encode_ws_frame(payload: bytes, *, opcode: int = 0x1, mask: bool = True) -> bytes:
    """Encode an RFC 6455 WebSocket frame (client frames MUST set mask=True)."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))

    if not mask:
        return bytes(header) + payload

    mask_key = os.urandom(4)
    header.extend(mask_key)
    masked = bytearray(length)
    for i in range(length):
        masked[i] = payload[i] ^ mask_key[i & 3]
    return bytes(header) + bytes(masked)


def read_ws_frame(sock: socket.socket, *, max_frame_bytes: int = 32 * 1024 * 1024) -> Tuple[int, bytes]:
    """Read and reassemble a single (possibly fragmented) RFC 6455 message."""
    fragments = bytearray()
    message_opcode: Optional[int] = None

    while True:
        first_two = _recv_exact(sock, 2)
        b0, b1 = first_two[0], first_two[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F

        if length == 126:
            length = struct.unpack("!H", _recv_exact(sock, 2))[0]
        elif length == 127:
            length = struct.unpack("!Q", _recv_exact(sock, 8))[0]

        if length > max_frame_bytes or len(fragments) + length > max_frame_bytes:
            raise TunnelSecurityError("ws_frame_exceeds_limit")

        mask_key = _recv_exact(sock, 4) if masked else b""
        data = _recv_exact(sock, length) if length > 0 else b""
        if masked and data:
            unmasked = bytearray(length)
            for i in range(length):
                unmasked[i] = data[i] ^ mask_key[i & 3]
            data = bytes(unmasked)

        # Control frames (close=0x8, ping=0x9, pong=0xA) can arrive immediately
        if opcode in (0x8, 0x9, 0xA):
            return opcode, data

        if message_opcode is None:
            message_opcode = opcode
        fragments.extend(data)
        if fin:
            return message_opcode, bytes(fragments)


class TunnelTransport:
    """Outbound JSON-RPC 2.0 WebSocket client implementing `ChannelGatewayPort`."""

    def __init__(
        self,
        *,
        gateway_url: str,
        api_key: str,
        tenant_id: str = "",
        ca_file: Optional[str] = None,
        connect_timeout: float = 10.0,
        rpc_timeout: float = 10.0,
        ping_interval_sec: float = 20.0,
        pong_timeout_sec: float = 45.0,
        auto_reconnect: bool = True,
        reconnect_min_sec: float = 1.0,
        reconnect_max_sec: float = 15.0,
        auto_connect: bool = True,
        ssl_context: Optional[ssl.SSLContext] = None,
    ):
        self.gateway_url = (gateway_url or "").strip()
        self.api_key = (api_key or "").strip()
        self.tenant_id = (tenant_id or "").strip()
        self.ca_file = ca_file
        self.connect_timeout = max(2.0, float(connect_timeout))
        self.rpc_timeout = max(2.0, float(rpc_timeout))
        self.ping_interval_sec = max(1.0, float(ping_interval_sec))
        self.pong_timeout_sec = max(self.ping_interval_sec + 5.0, float(pong_timeout_sec))
        self.auto_reconnect = bool(auto_reconnect)
        self.reconnect_min_sec = max(0.1, float(reconnect_min_sec))
        self.reconnect_max_sec = max(self.reconnect_min_sec, float(reconnect_max_sec))
        self._custom_ssl = ssl_context

        if not self.gateway_url.startswith(("ws://", "wss://")):
            raise TunnelSecurityError("gateway_url must use ws:// or wss://")
        if not self.api_key:
            raise TunnelSecurityError("api_key is required")

        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._rpc_lock = threading.Lock()
        self._rpc_seq = 0
        self._pending_rpcs: Dict[int, "queue.Queue[Dict[str, Any]]"] = {}
        self._event_Cond = threading.Condition()
        self._inbound_events: Deque[Tuple[str, Dict[str, Any]]] = collections.deque(maxlen=4096)
        self._closed = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._keepalive_thread: Optional[threading.Thread] = None
        now = time.monotonic()
        self._last_rx_at = now
        self._last_ping_at = now
        self.reconnect_count = 0

        if auto_connect:
            self.connect()

    def _open_direct_socket(self) -> socket.socket:
        """Establish direct TCP (+ optional TLS 1.3) socket completely ignoring system proxies."""
        parsed = urllib.parse.urlsplit(self.gateway_url)
        is_tls = parsed.scheme == "wss"
        host = parsed.hostname
        if not host:
            raise TunnelSecurityError("missing_gateway_hostname")
        port = parsed.port or (443 if is_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        # Direct TCP connection: never consults HTTP_PROXY / HTTPS_PROXY / ALL_PROXY
        raw_sock = socket.create_connection((host, port), timeout=self.connect_timeout)
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        if is_tls:
            ctx = self._custom_ssl or build_tls_context(self.ca_file if self.ca_file else None)
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")

        host_hdr = f"{host}:{port}" if parsed.port else host
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_hdr}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
            "Sec-WebSocket-Protocol: channel-port.v1",
            f"Authorization: Bearer {self.api_key}",
        ]
        if self.tenant_id:
            req_lines.append(f"X-Tenant-Id: {self.tenant_id}")
        req_bytes = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8")
        sock.sendall(req_bytes)

        # Read HTTP upgrade header
        resp_buf = bytearray()
        while b"\r\n\r\n" not in resp_buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise TunnelSecurityError("handshake_closed_prematurely")
            resp_buf.extend(chunk)
            if len(resp_buf) > 16384:
                sock.close()
                raise TunnelSecurityError("handshake_header_too_large")

        header_blob, leftover = bytes(resp_buf).split(b"\r\n\r\n", 1)
        lines = header_blob.decode("latin-1").split("\r\n")
        status_line = lines[0]
        parts = status_line.split(" ", 2)
        code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

        if 300 <= code < 400:
            sock.close()
            raise TunnelSecurityError(f"redirect_rejected:{code}")
        if code != 101:
            sock.close()
            raise TunnelSecurityError(f"upgrade_failed:{code}")

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if headers.get("sec-websocket-accept") != expected_accept:
            sock.close()
            raise TunnelSecurityError("invalid_sec_websocket_accept")

        sock.settimeout(None)
        if leftover:
            # Wrap socket if server pipelined first frame alongside 101 response
            return _PrefixedSocket(sock, leftover)  # type: ignore[return-value]
        return sock

    def connect(self) -> None:
        sock = self._open_direct_socket()
        now = time.monotonic()
        with self._send_lock:
            self._sock = sock
            self._last_rx_at = now
            self._last_ping_at = now
        self._reader_thread = threading.Thread(target=self._reader_loop, name="tunnel-ws-reader", daemon=True)
        self._reader_thread.start()
        self._keepalive_thread = threading.Thread(target=self._keepalive_loop, name="tunnel-ws-keepalive", daemon=True)
        self._keepalive_thread.start()

    def _drop_socket(self, target: Optional[socket.socket] = None) -> None:
        with self._send_lock:
            sock = self._sock
            if sock is None:
                return
            if target is not None and sock is not target:
                return
            self._sock = None
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass

    def _keepalive_loop(self) -> None:
        step = min(5.0, max(0.2, self.ping_interval_sec / 2.0))
        while not self._closed.wait(timeout=step):
            now = time.monotonic()
            with self._send_lock:
                sock = self._sock
                last_rx = self._last_rx_at
                last_ping = self._last_ping_at
            if sock is None:
                continue
            if now - last_rx >= self.pong_timeout_sec:
                self._drop_socket(sock)
                continue
            if now - last_ping >= self.ping_interval_sec:
                try:
                    frame = encode_ws_frame(b"hb", opcode=0x9, mask=True)
                    with self._send_lock:
                        if self._sock is sock:
                            sock.sendall(frame)
                            self._last_ping_at = now
                except Exception:
                    self._drop_socket(sock)

    def _send_json(self, obj: Dict[str, Any]) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        frame = encode_ws_frame(raw, opcode=0x1, mask=True)
        with self._send_lock:
            if self._sock is None:
                raise ConnectionError("tunnel_not_connected")
            self._sock.sendall(frame)

    def _fail_pending_rpcs(self) -> None:
        with self._rpc_lock:
            for q in self._pending_rpcs.values():
                try:
                    q.put_nowait({"error": {"code": -32000, "message": "SESSION_UNAVAILABLE"}})
                except queue.Full:
                    pass

    def _emit_internal_status(self, status: str) -> None:
        with self._event_Cond:
            self._inbound_events.append(("channel.status", {"status": status}))
            self._event_Cond.notify_all()

    def _reader_loop(self) -> None:
        backoff = self.reconnect_min_sec
        while not self._closed.is_set():
            sock = self._sock
            if sock is not None:
                while not self._closed.is_set():
                    try:
                        opcode, data = read_ws_frame(sock)
                    except Exception:
                        break

                    self._last_rx_at = time.monotonic()
                    if opcode == 0x8:  # Close
                        break
                    if opcode == 0x9:  # Ping -> Pong
                        try:
                            with self._send_lock:
                                if self._sock is sock:
                                    sock.sendall(encode_ws_frame(data, opcode=0xA, mask=True))
                        except Exception:
                            break
                        continue
                    if opcode == 0xA:  # Pong
                        continue
                    if opcode != 0x1:
                        continue

                    try:
                        msg = json.loads(data.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if not isinstance(msg, dict):
                        continue

                    # JSON-RPC 2.0 response to an outbound request
                    if "id" in msg and ("result" in msg or "error" in msg):
                        req_id = msg.get("id")
                        with self._rpc_lock:
                            waiter = self._pending_rpcs.get(req_id) if isinstance(req_id, int) else None
                        if waiter is not None:
                            waiter.put(msg)
                        continue

                    # Server-pushed notification (`method` + `params`)
                    method = str(msg.get("method") or "")
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    if method:
                        with self._event_Cond:
                            self._inbound_events.append((method, params))
                            self._event_Cond.notify_all()

                self._drop_socket(sock)
                self._fail_pending_rpcs()
                if self._closed.is_set():
                    break
                self._emit_internal_status("INITIALIZING")

            if not self.auto_reconnect or self._closed.is_set():
                break

            if self._closed.wait(timeout=backoff):
                break
            try:
                new_sock = self._open_direct_socket()
            except Exception:
                backoff = min(self.reconnect_max_sec, backoff * 2.0)
                continue
            now = time.monotonic()
            with self._send_lock:
                if self._closed.is_set():
                    try:
                        new_sock.close()
                    except Exception:
                        pass
                    break
                self._sock = new_sock
                self._last_rx_at = now
                self._last_ping_at = now
                self.reconnect_count += 1
            backoff = self.reconnect_min_sec

    def _call_rpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._rpc_lock:
            self._rpc_seq += 1
            req_id = self._rpc_seq
            waiter: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
            self._pending_rpcs[req_id] = waiter

        try:
            self._send_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params,
            })
            resp = waiter.get(timeout=self.rpc_timeout)
        except queue.Empty:
            return {"ok": False, "status": "SESSION_UNAVAILABLE"}
        except Exception:
            return {"ok": False, "status": "SESSION_UNAVAILABLE"}
        finally:
            with self._rpc_lock:
                self._pending_rpcs.pop(req_id, None)

        if "error" in resp:
            return {"ok": False, "status": "SESSION_UNAVAILABLE"}
        res = resp.get("result")
        return res if isinstance(res, dict) else {"ok": True}

    def drain_events(self, *, timeout_sec: float = 0.0) -> GatewayEventBatch:
        batch = GatewayEventBatch()
        with self._event_Cond:
            if not self._inbound_events and timeout_sec > 0:
                self._event_Cond.wait(timeout=timeout_sec)
            items = list(self._inbound_events)
            self._inbound_events.clear()

        for method, params in items:
            if method == "channel.status":
                batch.statuses.append(ChannelStatusEvent.from_dict(params))
            elif method == "channel.turn_ready":
                batch.turns.append(TurnReadyEvent.from_dict(params))
            elif method == "channel.friend_event":
                batch.friend_events.append(FriendRequestEvent.from_dict(params))
            elif method == "channel.intent_outcome":
                batch.outcomes.append(IntentOutcomeEvent.from_dict(params))
        return batch

    def submit_reply_intent(self, intent: ReplyIntent) -> Dict[str, Any]:
        return self._call_rpc("channel.submit_reply_intent", intent.to_dict())

    def set_conversation_policy(self, intent: ConversationPolicyIntent) -> Dict[str, Any]:
        return self._call_rpc("channel.set_conversation_policy", intent.to_dict())

    def decide_friend_request(self, intent: FriendDecisionIntent) -> Dict[str, Any]:
        return self._call_rpc("channel.decide_friend_request", intent.to_dict())

    def close(self) -> None:
        self._closed.set()
        with self._send_lock:
            sock = self._sock
            self._sock = None
            if sock is not None:
                try:
                    sock.sendall(encode_ws_frame(b"", opcode=0x8, mask=True))
                except Exception:
                    pass
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
        self._fail_pending_rpcs()


class _PrefixedSocket:
    """Thin wrapper replaying leftover upgrade bytes before delegating to the underlying socket."""

    def __init__(self, sock: socket.socket, prefix: bytes):
        self._sock = sock
        self._buf = bytearray(prefix)

    def recv(self, n: int) -> bytes:
        if self._buf:
            take = bytes(self._buf[:n])
            del self._buf[:n]
            return take
        return self._sock.recv(n)

    def sendall(self, data: bytes) -> None:
        self._sock.sendall(data)

    def shutdown(self, how: int) -> None:
        self._sock.shutdown(how)

    def close(self) -> None:
        self._sock.close()
