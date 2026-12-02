"""Per-tenant numeric usage accounting for LLM API requests."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict

_CATEGORIES = frozenset({
    "customer_dm", "owner_dm", "classify", "tool_followup", "welcome", "other",
})
_PHASES = frozenset({
    "initial", "tool_round", "reasoning_retry", "validation_retry",
    "stall_retry", "classify", "other",
})
_MODEL_NAME = re.compile(
    r"(?:doubao-seed-[0-9]{1,2}(?:[.-][0-9]{1,2}){0,2}"
    r"-(?:pro|lite|mini|flash|vision|thinking|turbo|character)"
    r"|deepseek-(?:r1|v[0-9]{1,2}(?:[.-][0-9]{1,2}){0,2})"
    r"(?:-(?:flash|pro|reasoner|thinking))?(?:-(?:ga|economy))?"
    r"|kimi-k[0-9]{1,2}(?:[.-][0-9]{1,2}){0,2}(?:-(?:pro|flash|thinking|vision))?"
    r"|glm-[0-9]{1,2}(?:[.-][0-9]{1,2}){0,2}(?:-(?:pro|flash|air))?)(?:-[0-9]{6,8})?"
)
_COUNTERS = (
    "http_requests", "metered_requests", "input_tokens", "output_tokens", "thought_tokens",
    "cached_tokens", "cache_reported_requests", "cache_reported_input_tokens", "cache_hit_requests",
    "request_bytes",
)


def _mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _count(value: Any):
    return value if type(value) is int and value >= 0 else None


def normalize_usage(usage: Any) -> Dict[str, int]:
    usage = _mapping(usage)
    chat = "prompt_tokens" in usage or "completion_tokens" in usage
    tokens: Dict[str, int] = {}
    for field, source, subset, source_subset in (
        ("input_tokens", "prompt_tokens" if chat else "input_tokens", "cached_tokens", "cached_tokens"),
        ("output_tokens", "completion_tokens" if chat else "output_tokens", "thought_tokens", "reasoning_tokens"),
    ):
        total = _count(usage.get(source))
        if total is not None:
            tokens[field] = total
            detail = _mapping(usage.get(f"{source}_details"))
            reported = _count(detail.get(source_subset))
            if reported is not None:
                tokens[subset] = min(total, reported)
    return tokens


def _model_allowed(value: Any) -> bool:
    return isinstance(value, str) and (value == "other" or _MODEL_NAME.fullmatch(value) is not None)


def _category_allowed(value: Any) -> bool:
    return isinstance(value, str) and value in _CATEGORIES


def _phase_allowed(value: Any) -> bool:
    return isinstance(value, str) and value in _PHASES


def _restore_counts(raw: Any) -> Dict[str, int]:
    raw = _mapping(raw)
    counts = {field: _count(raw.get(field)) or 0 for field in _COUNTERS}
    for subset, total in (
        ("metered_requests", "http_requests"),
        ("cache_reported_requests", "metered_requests"),
        ("cache_hit_requests", "cache_reported_requests"),
        ("cache_reported_input_tokens", "input_tokens"),
        ("cached_tokens", "cache_reported_input_tokens"),
        ("thought_tokens", "output_tokens"),
    ):
        counts[subset] = min(counts[subset], counts[total])
    return counts


def _restore_groups(raw: Any, allowed) -> Dict[str, Dict[str, int]]:
    return {
        label: _restore_counts(counts)
        for label, counts in _mapping(raw).items()
        if allowed(label) and isinstance(counts, dict)
    }


class ArkUsage:
    """Per-tenant request and token counter."""

    def __init__(self, raw_ark: Any = None, *, tenant_id: str = ""):
        raw = _mapping(raw_ark)
        self.tenant_id = tenant_id or str(raw.get("tenant_id") or "")
        self.totals = _restore_counts(raw.get("totals"))
        self.by_category = _restore_groups(raw.get("by_category"), _category_allowed)
        self.by_model = _restore_groups(raw.get("by_model"), _model_allowed)
        self.by_phase = _restore_groups(raw.get("by_phase"), _phase_allowed)

    def record(self, *, model: str, category: str, phase: str, usage: Any, request_bytes: int) -> Dict[str, Any]:
        model = model if _model_allowed(model) else "other"
        category = category if _category_allowed(category) else "other"
        phase = phase if _phase_allowed(phase) else "other"
        tokens = normalize_usage(usage)
        cache_reported = "cached_tokens" in tokens
        event: Dict[str, Any] = {
            "model": model,
            "category": category,
            "phase": phase,
            "http_requests": 1,
            "metered_requests": int(bool(tokens)),
            "request_bytes": _count(request_bytes) or 0,
            "cache_reported_requests": int(cache_reported),
            "cache_reported_input_tokens": tokens["input_tokens"] if cache_reported else 0,
            "cache_hit_requests": int(tokens.get("cached_tokens", 0) > 0),
            **tokens,
        }
        for counts in (
            self.totals,
            self.by_category.setdefault(category, dict.fromkeys(_COUNTERS, 0)),
            self.by_model.setdefault(model, dict.fromkeys(_COUNTERS, 0)),
            self.by_phase.setdefault(phase, dict.fromkeys(_COUNTERS, 0)),
        ):
            for field in _COUNTERS:
                counts[field] += event.get(field, 0)
        return event

    def snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "totals": self.totals.copy(),
            "by_category": {label: counts.copy() for label, counts in self.by_category.items()},
            "by_model": {label: counts.copy() for label, counts in self.by_model.items()},
            "by_phase": {label: counts.copy() for label, counts in self.by_phase.items()},
        }
        if self.tenant_id:
            out["tenant_id"] = self.tenant_id
        return out

    @classmethod
    def load_file(cls, path: str | Path, *, tenant_id: str = "") -> "ArkUsage":
        p = Path(path)
        if not p.is_file():
            return cls(tenant_id=tenant_id)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls(tenant_id=tenant_id)
        return cls(data, tenant_id=tenant_id)

    def save_file(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(p))
