#!/usr/bin/env python3
"""Whitelisted diagnostic card & live LLM connectivity probe for Open Sales Brain."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from open_pilot.config import BrainConfig, load_brain_config
from open_pilot.engine_llm import UniversalLLMEngine
from open_pilot.usage import ArkUsage

_ALLOWED_HEARTBEAT_KEYS = (
    "tenant_id",
    "store_name",
    "channel_mode",
    "channel_status",
    "pid",
    "started_at",
    "heartbeat_at",
    "inflight_workers",
    "catalog_sku_count",
    "crm_customer_count",
    "last_error",
    "stats",
)


def probe_llm(cfg: BrainConfig) -> Dict[str, Any]:
    """Send a minimal structured ping to verify API key, model, protocol, and proxy routing."""
    eng = UniversalLLMEngine(
        provider=cfg.llm_provider,
        api_key=cfg.llm_api_key or None,
        api_key_file=(cfg.llm_api_key_file or cfg.ark_api_key_file) or None,
        base_url=cfg.llm_base_url,
        main_model=cfg.llm_main_model,
        fast_model=cfg.llm_fast_model,
        thinking_mode=cfg.llm_thinking,
        proxy_mode=cfg.llm_proxy_mode,
        proxy_url=cfg.llm_proxy_url,
        timeout=min(cfg.llm_timeout_sec, 25.0),
        tenant_id=cfg.tenant_id,
    )
    info = cfg.resolve_llm_summary()
    t0 = time.monotonic()
    try:
        dec = eng.generate(
            "你好，在吗？",
            system=(
                f"你是「{cfg.store_name}」的私域顾问。请简短礼貌回应客户问候，"
                '严格只输出 JSON：{"action":"reply","text":"简短问候"}'
            ),
            category="other",
            max_reply_len=120,
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "provider": eng.provider,
            "protocol": eng.protocol,
            "base_url": eng.base_url,
            "model": eng.main_model,
            "key_source": info["key_source"],
            "proxy_route": info["proxy_route"],
            "latency_ms": elapsed_ms,
            "sample_reply": dec.get("text", ""),
        }
    except Exception as exc:
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": False,
            "provider": info["provider"],
            "protocol": info["protocol"],
            "base_url": info["base_url"],
            "model": info["model"],
            "key_source": info["key_source"],
            "proxy_route": info["proxy_route"],
            "latency_ms": elapsed_ms,
            "error": f"{type(exc).__name__}: {str(exc)[:260]}",
        }


def build_diagnostic_card(config_path: str | Path, *, test_llm: bool = False) -> Dict[str, Any]:
    cfg = load_brain_config(config_path)
    heartbeat: Dict[str, Any] = {}
    if cfg.status_path.is_file():
        try:
            raw_hb = json.loads(cfg.status_path.read_text(encoding="utf-8"))
            if isinstance(raw_hb, dict):
                heartbeat = {k: raw_hb[k] for k in _ALLOWED_HEARTBEAT_KEYS if k in raw_hb}
        except (OSError, json.JSONDecodeError):
            heartbeat = {"status_read_error": True}

    usage = ArkUsage.load_file(cfg.usage_path, tenant_id=cfg.tenant_id)
    out: Dict[str, Any] = {
        "config": cfg.redacted_summary(),
        "heartbeat": heartbeat,
        "llm_usage_totals": usage.snapshot().get("totals", {}),
    }
    if test_llm:
        out["llm_probe"] = probe_llm(cfg)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Open Sales Brain redacted diagnostic card & LLM probe")
    parser.add_argument("--config", required=True, help="Path to brain config JSON")
    parser.add_argument("--test-llm", action="store_true", help="Send a 1-turn live probe to verify LLM API key & model")
    args = parser.parse_args(argv)
    card = build_diagnostic_card(args.config, test_llm=args.test_llm)
    print(json.dumps(card, ensure_ascii=False, indent=2))
    if args.test_llm and not card.get("llm_probe", {}).get("ok"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
