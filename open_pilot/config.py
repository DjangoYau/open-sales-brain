"""Runtime & multi-provider LLM configuration for Open Sales Brain (`twin` or `tunnel` mode)."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

from open_pilot.engine_llm import DEFAULT_ARK_BASE_URL, DEFAULT_ARK_FAST_MODEL, DEFAULT_ARK_MAIN_MODEL, resolve_llm_endpoint

_TENANT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_CHANNEL_MODES = frozenset({"twin", "tunnel"})
_PROXY_MODES = frozenset({"auto", "direct", "system"})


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

    # Universal multi-provider LLM settings (`provider="auto"` detects from env/key/url)
    llm_provider: str = "auto"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_api_key_file: str = ""
    llm_main_model: str = ""
    llm_fast_model: str = ""
    llm_thinking: str = "disabled"
    llm_proxy_mode: str = "auto"
    llm_proxy_url: str = ""
    llm_timeout_sec: float = 45.0

    # Backwards-compatible legacy `ark_*` fields
    ark_base_url: str = DEFAULT_ARK_BASE_URL
    ark_api_key_file: str = ""
    ark_main_model: str = DEFAULT_ARK_MAIN_MODEL
    ark_fast_model: str = DEFAULT_ARK_FAST_MODEL
    ark_thinking: str = "disabled"
    ark_timeout_sec: float = 45.0

    # Optional domestic voice providers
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

    def resolve_llm_summary(self) -> Dict[str, Any]:
        ep = resolve_llm_endpoint(
            provider=self.llm_provider,
            api_key=self.llm_api_key or None,
            api_key_file=(self.llm_api_key_file or self.ark_api_key_file) or None,
            base_url=self.llm_base_url,
            main_model=self.llm_main_model,
            proxy_mode=self.llm_proxy_mode,
            proxy_url=self.llm_proxy_url,
            require_key=False,
        )
        return {
            "provider": ep.provider,
            "protocol": ep.protocol,
            "base_url": ep.base_url,
            "model": ep.main_model,
            "key_configured": bool(ep.api_key),
            "key_source": ep.key_source,
            "proxy_route": ep.proxy_route,
        }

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
        llm_info = self.resolve_llm_summary()
        return {
            "tenant_id": self.tenant_id,
            "store_name": self.store_name,
            "industry": self.industry,
            "channel_mode": self.channel_mode,
            "gateway_url": self.gateway_url if self.channel_mode == "tunnel" else "",
            "gateway_key_configured": bool(self.gateway_api_key),
            "human_takeover_pause_sec": self.human_takeover_pause_sec,
            "llm": llm_info,
            "ark_main_model": llm_info["model"],
            "ark_fast_model": self.llm_fast_model or self.ark_fast_model,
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
    if cfg.llm_base_url and not cfg.llm_base_url.startswith(("https://", "http://")):
        raise BrainConfigError("llm.base_url must start with https:// or http://")
    if cfg.ark_base_url and not cfg.ark_base_url.startswith(("https://", "http://")):
        raise BrainConfigError("ark_base_url must start with https:// or http://")
    if cfg.llm_proxy_mode not in _PROXY_MODES:
        raise BrainConfigError(f"unsupported llm.proxy_mode: {cfg.llm_proxy_mode!r}")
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
    llm_block = raw.get("llm") if isinstance(raw.get("llm"), dict) else {}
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

    # Merge `llm` block with backwards-compatible fallback to `ark` block
    has_llm_block = bool(llm_block) or any(k.startswith("llm_") for k in raw)
    raw_provider = str(_pick(llm_block, "provider", "llm_provider", "auto") or "auto").strip().lower()
    raw_api_key = str(
        _pick(llm_block, "api_key", "llm_api_key", _pick(ark_block, "api_key", "ark_api_key", "")) or ""
    ).strip()
    raw_key_file = _optional_path(
        base_dir,
        _pick(llm_block, "api_key_file", "llm_api_key_file", _pick(ark_block, "api_key_file", "ark_api_key_file", "")),
    )

    if has_llm_block:
        llm_base_url = str(_pick(llm_block, "base_url", "llm_base_url", "") or "").strip().rstrip("/")
        llm_main_model = str(
            _pick(llm_block, "model", "llm_model", _pick(llm_block, "main_model", "llm_main_model", "")) or ""
        ).strip()
        llm_fast_model = str(_pick(llm_block, "fast_model", "llm_fast_model", "") or "").strip()
        llm_thinking = str(_pick(llm_block, "thinking", "llm_thinking", "disabled") or "disabled").strip().lower()
        llm_timeout = float(_pick(llm_block, "timeout_sec", "llm_timeout_sec", 45.0))
    else:
        ark_url_val = str(_pick(ark_block, "base_url", "ark_base_url", "") or "").strip().rstrip("/")
        ark_model_val = str(_pick(ark_block, "main_model", "ark_main_model", "") or "").strip()
        ark_fast_val = str(_pick(ark_block, "fast_model", "ark_fast_model", "") or "").strip()
        ark_has_own_key = bool(
            raw_api_key
            or raw_key_file
            or os.environ.get("ARK_API_KEY", "").strip()
            or os.environ.get("VOLCENGINE_API_KEY", "").strip()
        )
        # If config only carries untouched template defaults for `ark` and no Ark key is present,
        # keep `llm_base_url` / `llm_main_model` empty so any non-Ark API key auto-detects cleanly!
        is_untouched_ark_template = (
            ark_url_val in ("", DEFAULT_ARK_BASE_URL)
            and ark_model_val in ("", DEFAULT_ARK_MAIN_MODEL)
            and not ark_has_own_key
        )
        llm_base_url = "" if is_untouched_ark_template else ark_url_val
        llm_main_model = "" if is_untouched_ark_template else ark_model_val
        llm_fast_model = "" if is_untouched_ark_template else ark_fast_val
        llm_thinking = str(_pick(ark_block, "thinking", "ark_thinking", "disabled") or "disabled").strip().lower()
        llm_timeout = float(_pick(ark_block, "timeout_sec", "ark_timeout_sec", 45.0))

    llm_proxy_mode = str(_pick(llm_block, "proxy_mode", "llm_proxy_mode", "auto") or "auto").strip().lower()
    llm_proxy_url = str(_pick(llm_block, "proxy_url", "llm_proxy_url", "") or "").strip()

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
        llm_provider=raw_provider,
        llm_base_url=llm_base_url,
        llm_api_key=raw_api_key,
        llm_api_key_file=raw_key_file,
        llm_main_model=llm_main_model,
        llm_fast_model=llm_fast_model,
        llm_thinking=llm_thinking,
        llm_proxy_mode=llm_proxy_mode,
        llm_proxy_url=llm_proxy_url,
        llm_timeout_sec=llm_timeout,
        ark_base_url=llm_base_url or DEFAULT_ARK_BASE_URL,
        ark_api_key_file=raw_key_file,
        ark_main_model=llm_main_model or DEFAULT_ARK_MAIN_MODEL,
        ark_fast_model=llm_fast_model or DEFAULT_ARK_FAST_MODEL,
        ark_thinking=llm_thinking,
        ark_timeout_sec=llm_timeout,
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
