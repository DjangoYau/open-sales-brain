#!/usr/bin/env python3
"""Whitelisted, zero-chat-content diagnostic card for Open Sales Brain."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from open_pilot.config import load_brain_config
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
    "stats",
)


def build_diagnostic_card(config_path: str | Path) -> Dict[str, Any]:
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
    return {
        "config": cfg.redacted_summary(),
        "heartbeat": heartbeat,
        "ark_usage_totals": usage.snapshot().get("totals", {}),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Open Sales Brain redacted diagnostic card")
    parser.add_argument("--config", required=True, help="Path to brain config JSON")
    args = parser.parse_args(argv)
    print(json.dumps(build_diagnostic_card(args.config), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
