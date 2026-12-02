"""Structured JSON schemas and validators for 1v1 private-domain sales replies and owner ops."""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List


BIZ_REPLY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["reply", "skip"]},
        "text": {"type": "string"},
        "send_media_ids": {"type": "array", "items": {"type": "string"}},
        "voice_reply": {"type": "boolean"},
        "crm_updates": {
            "type": "object",
            "properties": {
                "height_cm": {"type": "number"},
                "weight_kg": {"type": "number"},
                "size_pref": {"type": "string"},
                "budget_range": {"type": "string"},
                "interested_skus": {"type": "array", "items": {"type": "string"}},
                "tags": {"type": "array", "items": {"type": "string"}},
                "stage": {"type": "string", "enum": ["new", "browsing", "quoting", "ready_to_pay", "after_sales"]},
                "notes": {"type": "string"},
            },
            "additionalProperties": False,
        },
        "handoff": {
            "type": "object",
            "properties": {
                "urgency": {"type": "string", "enum": ["normal", "high", "urgent"]},
                "reason": {"type": "string"},
                "customer_summary": {"type": "string"},
            },
            "required": ["urgency", "reason", "customer_summary"],
            "additionalProperties": False,
        },
    },
    "required": ["action", "text"],
    "additionalProperties": False,
}

OWNER_DM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["reply", "skip"]},
        "text": {"type": "string"},
        "tuning_ops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": [
                            "add_rule",
                            "update_rule",
                            "remove_rule",
                            "add_correction",
                            "revoke_example",
                            "rollback",
                            "update_sku_stock",
                            "update_sku_price",
                            "add_faq_note",
                            "delete_faq_note",
                            "pause_customer",
                            "resume_customer",
                            "list_handoffs",
                            "set_customer_profile",
                            "delete_customer_profile",
                            "list_settings",
                        ],
                    },
                    "rule": {"type": "string"},
                    "index": {"type": "integer"},
                    "user_message": {"type": "string"},
                    "good_reply": {"type": "string"},
                    "bad_reply": {"type": "string"},
                    "note": {"type": "string"},
                    "entry_id": {"type": "string"},
                    "sku_id": {"type": "string"},
                    "sku_query": {"type": "string"},
                    "stock_status": {"type": "string"},
                    "stock_note": {"type": "string"},
                    "retail_price": {"type": "number"},
                    "floor_price": {"type": "number"},
                    "faq_text": {"type": "string"},
                    "peer_query": {"type": "string"},
                    "pause_seconds": {"type": "integer"},
                    "customer_notes": {"type": "string"},
                    "size_pref": {"type": "string"},
                    "budget_range": {"type": "string"},
                },
                "required": ["op"],
            },
        },
    },
    "required": ["action", "text", "tuning_ops"],
    "additionalProperties": False,
}

_ALLOWED_CRM_KEYS = frozenset({
    "height_cm", "weight_kg", "size_pref", "budget_range",
    "interested_skus", "tags", "stage", "notes",
})
_ALLOWED_STAGES = frozenset({"new", "browsing", "quoting", "ready_to_pay", "after_sales"})
_ALLOWED_URGENCIES = frozenset({"normal", "high", "urgent"})


class DecisionError(ValueError):
    """Raised when a model's structured JSON output fails validation."""


class GenerationTimeout(DecisionError):
    """Raised when model generation exceeds its configured wall-clock timeout."""


class RejectRedirects(urllib.request.HTTPRedirectHandler):
    """Security guard rejecting unexpected HTTP redirects on API calls."""

    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DecisionError("duplicate JSON field")
    return result


def _clean_str_list(items: Any, *, field_name: str, limit: int = 6, max_item_len: int = 128) -> List[str]:
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise DecisionError(f"invalid {field_name}")
    cleaned: List[str] = []
    for item in items:
        val = item.strip()[:max_item_len]
        if val and val not in cleaned:
            cleaned.append(val)
        if len(cleaned) >= limit:
            break
    return cleaned


def validate_decision(
    raw_text: str,
    max_len: int = 280,
    *,
    allow_tuning_ops: bool = False,
    allow_biz_fields: bool = True,
) -> Dict[str, Any]:
    """Parse and strictly validate a model JSON decision payload."""
    try:
        choice = json.loads(raw_text, object_pairs_hook=unique_fields)
    except (TypeError, json.JSONDecodeError):
        raise DecisionError("malformed model response") from None

    allowed_keys = {"action", "text"}
    if allow_tuning_ops:
        allowed_keys = allowed_keys | {"tuning_ops"}
    if allow_biz_fields and not allow_tuning_ops:
        allowed_keys = allowed_keys | {"send_media_ids", "voice_reply", "crm_updates", "handoff"}

    if (
        not isinstance(choice, dict)
        or not {"action", "text"}.issubset(choice)
        or not set(choice).issubset(allowed_keys)
        or choice["action"] not in ("reply", "skip")
        or not isinstance(choice["text"], str)
        or len(choice["text"]) > max_len
        or "<think" in choice["text"].lower()
        or "</think" in choice["text"].lower()
        or (choice["action"] == "reply" and not choice["text"].strip())
        or (choice["action"] == "skip" and choice["text"] != "")
    ):
        raise DecisionError("invalid action or text")

    if allow_tuning_ops:
        ops = choice.get("tuning_ops")
        if ops is None:
            choice["tuning_ops"] = []
        elif not isinstance(ops, list) or not all(isinstance(item, dict) and isinstance(item.get("op"), str) for item in ops):
            raise DecisionError("invalid tuning_ops")

    if allow_biz_fields and not allow_tuning_ops:
        if "send_media_ids" in choice:
            media_ids = _clean_str_list(choice["send_media_ids"], field_name="send_media_ids", limit=4, max_item_len=160)
            if media_ids and choice["action"] != "skip":
                choice["send_media_ids"] = media_ids
            else:
                choice.pop("send_media_ids", None)

        if "voice_reply" in choice:
            if not isinstance(choice["voice_reply"], bool):
                raise DecisionError("invalid voice_reply")
            if choice["action"] == "skip":
                choice.pop("voice_reply", None)

        if "crm_updates" in choice:
            raw_crm = choice["crm_updates"]
            if raw_crm is None:
                choice.pop("crm_updates", None)
            else:
                if not isinstance(raw_crm, dict) or not set(raw_crm).issubset(_ALLOWED_CRM_KEYS):
                    raise DecisionError("invalid crm_updates")
                cleaned_crm: Dict[str, Any] = {}
                for num_key in ("height_cm", "weight_kg"):
                    if num_key in raw_crm and raw_crm[num_key] is not None:
                        val = raw_crm[num_key]
                        if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0 or val > 300:
                            raise DecisionError(f"invalid crm_updates.{num_key}")
                        cleaned_crm[num_key] = round(float(val), 1)
                for str_key in ("size_pref", "budget_range", "notes"):
                    if str_key in raw_crm and raw_crm[str_key] is not None:
                        val = raw_crm[str_key]
                        if not isinstance(val, str):
                            raise DecisionError(f"invalid crm_updates.{str_key}")
                        trimmed = val.strip()[:120]
                        if trimmed:
                            cleaned_crm[str_key] = trimmed
                for list_key in ("interested_skus", "tags"):
                    if list_key in raw_crm and raw_crm[list_key] is not None:
                        cleaned_list = _clean_str_list(raw_crm[list_key], field_name=f"crm_updates.{list_key}", limit=8, max_item_len=48)
                        if cleaned_list:
                            cleaned_crm[list_key] = cleaned_list
                if "stage" in raw_crm and raw_crm["stage"] is not None:
                    stage = raw_crm["stage"]
                    if stage not in _ALLOWED_STAGES:
                        raise DecisionError("invalid crm_updates.stage")
                    cleaned_crm["stage"] = stage
                if cleaned_crm and choice["action"] != "skip":
                    choice["crm_updates"] = cleaned_crm
                else:
                    choice.pop("crm_updates", None)

        if "handoff" in choice:
            raw_h = choice["handoff"]
            if raw_h is None:
                choice.pop("handoff", None)
            else:
                if not isinstance(raw_h, dict):
                    raise DecisionError("invalid handoff")
                urgency = raw_h.get("urgency")
                reason = raw_h.get("reason")
                summary = raw_h.get("customer_summary")
                if (
                    urgency not in _ALLOWED_URGENCIES
                    or not isinstance(reason, str) or not reason.strip()
                    or not isinstance(summary, str) or not summary.strip()
                ):
                    raise DecisionError("invalid handoff payload")
                choice["handoff"] = {
                    "urgency": urgency,
                    "reason": reason.strip()[:120],
                    "customer_summary": summary.strip()[:240],
                }

    return choice
