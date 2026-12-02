"""China-direct voice bridge: Aliyun fun-asr-realtime transcript cache + MiniMax cloned voice TTS."""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from open_pilot.config import BrainConfig
from open_pilot.privacy import redact_text
from open_pilot.schema import RejectRedirects

_MARKDOWN_NOISE_RE = re.compile(r"[`*_#>~]|\[[^\]]+\]\([^)]+\)")
_FAKE_VOICE_PREFIX_RE = re.compile(r"^\s*(?:\[语音\]|（语音）|\(语音\)|语音回复[:：]?)\s*")

DEFAULT_MINIMAX_BASE_URL = "https://api.minimaxi.com"
DEFAULT_MINIMAX_MODEL = "speech-2.8-turbo"
DEFAULT_ALIYUN_ASR_URL = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription"


def sanitize_for_voice_tts(text: str, *, max_chars: int = 300) -> str:
    cleaned = _FAKE_VOICE_PREFIX_RE.sub("", str(text or ""))
    cleaned = _MARKDOWN_NOISE_RE.sub("", cleaned)
    cleaned = redact_text(cleaned, voice_mode=True)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_chars and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip("，,、；; ") + "。"
    return cleaned


class VoiceTranscriptCache:
    """Persistent per-tenant voice transcript cache keyed by opaque item ref."""

    def __init__(self, cache_path: str | Path, *, max_entries: int = 1000):
        self.cache_path = Path(cache_path)
        self._max_entries = max(50, int(max_entries))
        self._lock = threading.Lock()
        self._entries: Dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self.cache_path.is_file():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(raw, dict):
            self._entries = {str(k): str(v) for k, v in raw.items() if k and isinstance(v, str)}

    def _save_locked(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if len(self._entries) > self._max_entries:
            keys = list(self._entries.keys())[-self._max_entries:]
            self._entries = {k: self._entries[k] for k in keys}
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self.cache_path))

    def get(self, item_ref: str) -> Optional[str]:
        with self._lock:
            return self._entries.get(str(item_ref))

    def set(self, item_ref: str, transcript: str) -> None:
        if not item_ref or not transcript.strip():
            return
        with self._lock:
            self._entries[str(item_ref)] = transcript.strip()
            self._save_locked()


class VoiceBridge:
    """Tenant-isolated standard 16kHz WAV ASR transcription and cloned TTS synthesis."""

    def __init__(
        self,
        cfg: BrainConfig,
        *,
        opener: Optional[Any] = None,
        asr_callable: Optional[Callable[[bytes], Optional[str]]] = None,
    ):
        self.cfg = cfg
        self._opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            RejectRedirects(),
        )
        self._asr_callable = asr_callable
        self.cache = VoiceTranscriptCache(cfg.runtime_dir / "voice_cache" / "transcripts.json")

    @staticmethod
    def _read_key(key_file: str, env_name: str) -> str:
        if key_file and Path(key_file).is_file():
            val = Path(key_file).read_text(encoding="utf-8").strip()
            if val:
                return val
        return os.environ.get(env_name, "").strip()

    def transcribe_audio(self, item_ref: str, wav_bytes: bytes) -> Optional[str]:
        cached = self.cache.get(item_ref) if item_ref else None
        if cached:
            return cached
        if not wav_bytes:
            return None

        text: Optional[str] = None
        if callable(self._asr_callable):
            text = self._asr_callable(wav_bytes)
        else:
            api_key = self._read_key(self.cfg.asr_api_key_file, "DASHSCOPE_API_KEY")
            if not api_key:
                return None
            payload = {
                "model": "fun-asr-realtime",
                "input": {"audio_base64": base64.b64encode(wav_bytes).decode("ascii"), "format": "wav"},
            }
            req = urllib.request.Request(
                DEFAULT_ALIYUN_ASR_URL,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with self._opener.open(req, timeout=20) as resp:
                    data = json.load(resp)
                out = data.get("output") if isinstance(data, dict) else {}
                raw_text = (out or {}).get("text") or data.get("text") or ""
                text = str(raw_text).strip() or None
            except Exception:
                return None

        if text and text.strip():
            cleaned = redact_text(text.strip())
            if item_ref:
                self.cache.set(item_ref, cleaned)
            return cleaned
        return None

    def synthesize_reply_wav_bytes(
        self,
        text: str,
        *,
        speed: float = 1.0,
        base_url: str = DEFAULT_MINIMAX_BASE_URL,
        model: str = DEFAULT_MINIMAX_MODEL,
        timeout: float = 20.0,
    ) -> bytes:
        if not self.cfg.tts_enabled:
            raise RuntimeError("tts_disabled_for_tenant")
        spoken = sanitize_for_voice_tts(text)
        if not spoken:
            raise ValueError("empty_spoken_text")
        api_key = self._read_key(self.cfg.tts_api_key_file, "MINIMAX_API_KEY")
        if not api_key:
            raise RuntimeError("minimax_api_key_missing")
        voice_id = self.cfg.tts_voice_id.strip()
        if not voice_id:
            raise RuntimeError("minimax_voice_id_missing")

        payload = {
            "model": model,
            "text": spoken,
            "stream": False,
            "voice_setting": {
                "voice_id": voice_id,
                "speed": float(speed),
                "vol": 1.0,
                "pitch": 0,
            },
            "audio_setting": {
                "sample_rate": 24000,
                "format": "wav",
                "channel": 1,
            },
            "output_format": "hex",
        }
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/t2a_v2",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with self._opener.open(req, timeout=timeout) as resp:
            data = json.load(resp)
        base_resp = data.get("base_resp") or {}
        if base_resp.get("status_code") not in (0, None):
            raise RuntimeError(f"minimax_tts_error:{base_resp.get('status_msg')}")
        hex_audio = (data.get("data") or {}).get("audio") or ""
        raw = bytes.fromhex(hex_audio) if hex_audio else b""
        if len(raw) < 64:
            raise RuntimeError("minimax_tts_empty_audio")
        return raw
