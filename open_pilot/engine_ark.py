"""Backwards-compatible re-export shim for `open_pilot.engine_llm`."""
from __future__ import annotations

from open_pilot.engine_llm import (
    DEFAULT_ARK_BASE_URL,
    DEFAULT_ARK_FAST_MODEL,
    DEFAULT_ARK_MAIN_MODEL,
    PROVIDER_PRESETS,
    ArkEngine,
    LLMProvider,
    ProviderPreset,
    ResolvedLLMEndpoint,
    UniversalLLMEngine,
    infer_provider_from_key,
    infer_provider_from_url,
    is_domestic_or_local_url,
    load_ark_api_key,
    normalize_base_url,
    resolve_llm_endpoint,
)

__all__ = [
    "DEFAULT_ARK_BASE_URL",
    "DEFAULT_ARK_FAST_MODEL",
    "DEFAULT_ARK_MAIN_MODEL",
    "PROVIDER_PRESETS",
    "ArkEngine",
    "LLMProvider",
    "ProviderPreset",
    "ResolvedLLMEndpoint",
    "UniversalLLMEngine",
    "infer_provider_from_key",
    "infer_provider_from_url",
    "is_domestic_or_local_url",
    "load_ark_api_key",
    "normalize_base_url",
    "resolve_llm_endpoint",
]
