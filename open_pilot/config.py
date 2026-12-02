"""Runtime & model configuration for Open Sales Brain (`twin` or `tunnel` transport mode)."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

_TENANT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_CHANNEL_MODES = frozenset({"twin", "tunnel"})
_DEFAULT_ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"


class BrainConfigError(ValueError):
    """Raised when a brain configuration file is invalid or unsafe."""


def _resolve_path(base_dir: Path, raw: Any, default_rel: str) -> Path:
    text = str(raw).strip() if isinstance(raw, str) and raw.strip() else default_rel
    p = Path(text).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    else:
        p = p.resolve()
    return p


def _optional_path(base_dir: Path, raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""
    p = Path(raw.strip()).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return str(p)


@dataclass(frozen=True)
class BrainConfig:
    """Isolated runtime configuration for a store's sales brain instance."""

    tenant_id: str
    store_name: str
    industry: str = "general"

    # Transport mode: local digital twin ("twin") or remote outbound WebSocket ("tunnel")
    channel_mode: str = "twin"
    gateway_url: str = ""
    gateway_api_key: str = ""
    gateway_ca_file: str = ""

    # Business policy knobs
    human_takeover_pause_sec: int = 1800
    handoff_auto_pause_urgent: bool = True
    worker_threads: int = 4
    poll_interval_sec: float = 0.25

    # China-direct LLM & voice providers
    ark_base_url: str = _DEFAULT_ARK_BASE_URL
    ark_api_key_file: str = ""
    ark_main_model: str = "doubao-seed-2-1-pro-260915"
    ark_fast_model: str = "deepseek-v4-1-flash-261017"
    ark_thinking: str = "disabled"
    ark_timeout_sec: float = 45.0
    asr_api_key_file: str = ""
    tts_enabled: bool = False
    tts_api_key_file: str = ""
    tts_group_id: str = ""
    tts_voice_id: str = ""

    # Isolated directories & files
    base_dir: Path = field(default_factory=lambda: Path.cwd())
    runtime_dir: Path = field(default_factory=lambda: Path.cwd() / "runtime")
    assets_dir: Path = field(default_factory=lambda: Path.cwd() / "assets")
    catalog_path: Path = field(default_factory=lambda: Path.cwd() / "catalog.json")
    persona_path: Path = field(default_factory=lambda: Path.cwd() / "persona.json")

    def ensure_runtime_dirs(self) -> None:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        (self.runtime_dir / "voice_cache").mkdir(parents=True, exist_ok=True)

    @property
    def crm_memory_path(self) -> Path:
        return self.runtime_dir / "crm-memory.json"

    @property
    def usage_path(self) -> Path:
        return self.runtime_dir / "ark-usage.json"

    @property
    def status_path(self) -> Path:
        return self.runtime_dir / "status.json"

    def safe_asset_path(self, relative_path: str) -> Path:
        """Resolve a product media path strictly inside `assets_dir` (blocks path traversal)."""
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise BrainConfigError("empty asset path")
        raw = relative_path.strip()
        if "\x00" in raw or raw.startswith("/") or raw.startswith("\\"):
            raise BrainConfigError(f"illegal asset path: {raw}")
        root = self.assets_dir.resolve()
        candidate = (root / raw).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise BrainConfigError(f"asset path escapes assets_dir: {raw}") from None
        return candidate

    def redacted_summary(self) -> Dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "store_name": self.store_name,
            "industry": self.industry,
            "channel_mode": self.channel_mode,
            "gateway_url": self.gateway_url if self.channel_mode == "tunnel" else "",
            "gateway_key_configured": bool(self.gateway_api_key),
            "human_takeover_pause_sec": self.human_takeover_pause_sec,
            "ark_main_model": self.ark_main_model,
            "ark_fast_model": self.ark_fast_model,
            "tts_enabled": self.tts_enabled,
        }


def validate_brain_config(cfg: BrainConfig) -> BrainConfig:
    if not isinstance(cfg.tenant_id, str) or not _TENANT_ID_RE.fullmatch(cfg.tenant_id):
        raise BrainConfigError(f"invalid tenant_id: {cfg.tenant_id!r}")
    if not isinstance(cfg.store_name, str) or not cfg.store_name.strip():
        raise BrainConfigError("store_name is required")
    if cfg.channel_mode not in _CHANNEL_MODES:
        raise BrainConfigError(f"unsupported channel_mode: {cfg.channel_mode!r}")
    if cfg.channel_mode == "tunnel":
        if not cfg.gateway_url.startswith(("ws://", "wss://")):
            raise BrainConfigError("tunnel mode requires gateway_url starting with wss:// or ws://")
        if not cfg.gateway_api_key.strip():
            raise BrainConfigError("tunnel mode requires gateway_api_key")
    if cfg.human_takeover_pause_sec < 60:
        raise BrainConfigError("human_takeover_pause_sec must be >= 60")
    if not cfg.ark_base_url.startswith("https://"):
        raise BrainConfigError("ark_base_url must use https://")
    return cfg


def load_brain_config(config_path: str | Path) -> BrainConfig:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise BrainConfigError(f"config not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BrainConfigError(f"failed to parse config: {exc}") from None
    if not isinstance(raw, dict):
        raise BrainConfigError("config root must be a JSON object")

    base_dir = path.parent
    ch_block = raw.get("channel") if isinstance(raw.get("channel"), dict) else {}
    ark_block = raw.get("ark") if isinstance(raw.get("ark"), dict) else {}
    voice_block = raw.get("voice") if isinstance(raw.get("voice"), dict) else {}
    paths_block = raw.get("paths") if isinstance(raw.get("paths"), dict) else {}

    def _pick(block: dict, key: str, top_key: str, default: Any) -> Any:
        if key in block and block[key] is not None:
            return block[key]
        if top_key in raw and raw[top_key] is not None:
            return raw[top_key]
        return default

    gw_url = str(_pick(ch_block, "gateway_url", "gateway_url", os.environ.get("GATEWAY_URL", "")) or "").strip()
    gw_key = str(_pick(ch_block, "gateway_api_key", "gateway_api_key", os.environ.get("GATEWAY_API_KEY", "")) or "").strip()

    cfg = BrainConfig(
        tenant_id=str(raw.get("tenant_id") or "").strip(),
        store_name=str(raw.get("store_name") or "").strip(),
        industry=str(raw.get("industry") or "general").strip(),
        channel_mode=str(_pick(ch_block, "mode", "channel_mode", "twin")).strip(),
        gateway_url=gw_url,
        gateway_api_key=gw_key,
        gateway_ca_file=_optional_path(base_dir, _pick(ch_block, "ca_file", "gateway_ca_file", "")),
        human_takeover_pause_sec=int(raw.get("human_takeover_pause_sec", 1800)),
        handoff_auto_pause_urgent=bool(raw.get("handoff_auto_pause_urgent", True)),
        worker_threads=max(1, int(raw.get("worker_threads", 4))),
        poll_interval_sec=max(0.02, float(raw.get("poll_interval_sec", 0.25))),
        ark_base_url=str(_pick(ark_block, "base_url", "ark_base_url", _DEFAULT_ARK_BASE_URL)).rstrip("/"),
        ark_api_key_file=_optional_path(base_dir, _pick(ark_block, "api_key_file", "ark_api_key_file", "")),
        ark_main_model=str(_pick(ark_block, "main_model", "ark_main_model", "doubao-seed-2-1-pro-260915")).strip(),
        ark_fast_model=str(_pick(ark_block, "fast_model", "ark_fast_model", "deepseek-v4-1-flash-261017")).strip(),
        ark_thinking=str(_pick(ark_block, "thinking", "ark_thinking", "disabled")).strip().lower(),
        ark_timeout_sec=float(_pick(ark_block, "timeout_sec", "ark_timeout_sec", 45.0)),
        asr_api_key_file=_optional_path(base_dir, _pick(voice_block, "asr_api_key_file", "asr_api_key_file", "")),
        tts_enabled=bool(_pick(voice_block, "tts_enabled", "tts_enabled", False)),
        tts_api_key_file=_optional_path(base_dir, _pick(voice_block, "tts_api_key_file", "tts_api_key_file", "")),
        tts_group_id=str(_pick(voice_block, "tts_group_id", "tts_group_id", "") or "").strip(),
        tts_voice_id=str(_pick(voice_block, "tts_voice_id", "tts_voice_id", "") or "").strip(),
        base_dir=base_dir,
        runtime_dir=_resolve_path(base_dir, _pick(paths_block, "runtime_dir", "runtime_dir", ""), "runtime"),
        assets_dir=_resolve_path(base_dir, _pick(paths_block, "assets_dir", "assets_dir", ""), "assets"),
        catalog_path=_resolve_path(base_dir, _pick(paths_block, "catalog_path", "catalog_path", ""), "catalog.json"),
        persona_path=_resolve_path(base_dir, _pick(paths_block, "persona_path", "persona_path", ""), "persona.json"),
    )
    return validate_brain_config(cfg)
