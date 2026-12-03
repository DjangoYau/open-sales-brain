"""Universal zero-dependency multi-provider LLM engine for Open Sales Brain.

Supports out-of-the-box auto-detection and adaptive parameter negotiation across:
  1. OpenAI Chat Completions (`/chat/completions`) — OpenAI, Volcengine Ark, DeepSeek,
     Alibaba Bailian/Qwen, Moonshot/Kimi, Zhipu GLM, SiliconFlow, OpenRouter, xAI,
     MiniMax, OneAPI/NewAPI relays, Ollama, and vLLM.
  2. OpenAI Responses API (`/responses`) — GPT-5 / Codex models and Responses-only relays
     (including automatic switchover if `/chat/completions` reports `v1/responses` required).
  3. Anthropic Messages API (`/v1/messages`) — Official Claude and Claude Code relays
     (`ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` + `ANTHROPIC_BASE_URL`).
  4. Google Gemini GenerateContent API (`/v1beta/models/{model}:generateContent`) —
     Official Gemini (`GEMINI_API_KEY` / `GOOGLE_API_KEY`) and custom Gemini endpoints.
"""
from __future__ import annotations

import dataclasses
import http.client
import ipaddress
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from open_pilot.privacy import redact_pii, redact_structure
from open_pilot.schema import (
    BIZ_REPLY_SCHEMA,
    OWNER_DM_SCHEMA,
    DecisionError,
    GenerationTimeout,
    RejectRedirects,
    validate_decision,
)
from open_pilot.transports.tunnel import build_tls_context
from open_pilot.usage import ArkUsage

DEFAULT_ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_ARK_MAIN_MODEL = "doubao-seed-2-1-pro-260915"
DEFAULT_ARK_FAST_MODEL = "deepseek-v4-1-flash-261017"


@dataclasses.dataclass(frozen=True)
class ProviderPreset:
    name: str
    protocol: str  # "openai_chat" | "openai_responses" | "anthropic" | "gemini"
    base_url: str
    default_model: str
    domestic_direct: bool


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "openai": ProviderPreset("openai", "openai_chat", "https://api.openai.com/v1", "gpt-4o", False),
    "openai_responses": ProviderPreset("openai_responses", "openai_responses", "https://api.openai.com/v1", "gpt-5", False),
    "anthropic": ProviderPreset("anthropic", "anthropic", "https://api.anthropic.com/v1", "claude-sonnet-4-5", False),
    "gemini": ProviderPreset("gemini", "gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash", False),
    "openrouter": ProviderPreset("openrouter", "openai_chat", "https://openrouter.ai/api/v1", "openai/gpt-4o", False),
    "xai": ProviderPreset("xai", "openai_chat", "https://api.x.ai/v1", "grok-2-vision-1212", False),
    "ark": ProviderPreset("ark", "openai_chat", DEFAULT_ARK_BASE_URL, DEFAULT_ARK_MAIN_MODEL, True),
    "deepseek": ProviderPreset("deepseek", "openai_chat", "https://api.deepseek.com", "deepseek-chat", True),
    "qwen": ProviderPreset("qwen", "openai_chat", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-vl-max", True),
    "moonshot": ProviderPreset("moonshot", "openai_chat", "https://api.moonshot.cn/v1", "moonshot-v1-8k-vision-preview", True),
    "zhipu": ProviderPreset("zhipu", "openai_chat", "https://open.bigmodel.cn/api/paas/v4", "glm-4v-plus", True),
    "siliconflow": ProviderPreset("siliconflow", "openai_chat", "https://api.siliconflow.cn/v1", "Qwen/Qwen2.5-VL-72B-Instruct", True),
    "minimax": ProviderPreset("minimax", "openai_chat", "https://api.minimax.chat/v1", "MiniMax-Text-01", True),
    "ollama": ProviderPreset("ollama", "openai_chat", "http://127.0.0.1:11434/v1", "qwen2.5vl:7b", True),
}

_PROVIDER_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "": "auto",
    "openai": "openai",
    "gpt": "openai",
    "oneapi": "openai",
    "newapi": "openai",
    "custom": "openai",
    "codex": "openai_responses",
    "responses": "openai_responses",
    "openai-responses": "openai_responses",
    "openai_responses": "openai_responses",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "gemini": "gemini",
    "google": "gemini",
    "openrouter": "openrouter",
    "xai": "xai",
    "grok": "xai",
    "ark": "ark",
    "volcengine": "ark",
    "volces": "ark",
    "doubao": "ark",
    "deepseek": "deepseek",
    "qwen": "qwen",
    "dashscope": "qwen",
    "bailian": "qwen",
    "aliyun": "qwen",
    "moonshot": "moonshot",
    "kimi": "moonshot",
    "zhipu": "zhipu",
    "zhipuai": "zhipu",
    "glm": "zhipu",
    "bigmodel": "zhipu",
    "siliconflow": "siliconflow",
    "minimax": "minimax",
    "ollama": "ollama",
}

# Ordered environment variable scan: (env_var_name, implied_provider_hint)
_ENV_KEY_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    ("LLM_API_KEY", "auto"),
    ("OPENAI_API_KEY", "openai"),
    ("ANTHROPIC_API_KEY", "anthropic"),
    ("ANTHROPIC_AUTH_TOKEN", "anthropic"),
    ("GEMINI_API_KEY", "gemini"),
    ("GOOGLE_API_KEY", "gemini"),
    ("ARK_API_KEY", "ark"),
    ("VOLCENGINE_API_KEY", "ark"),
    ("DEEPSEEK_API_KEY", "deepseek"),
    ("DASHSCOPE_API_KEY", "qwen"),
    ("QWEN_API_KEY", "qwen"),
    ("MOONSHOT_API_KEY", "moonshot"),
    ("KIMI_API_KEY", "moonshot"),
    ("ZHIPUAI_API_KEY", "zhipu"),
    ("GLM_API_KEY", "zhipu"),
    ("SILICONFLOW_API_KEY", "siliconflow"),
    ("OPENROUTER_API_KEY", "openrouter"),
    ("XAI_API_KEY", "xai"),
    ("MINIMAX_API_KEY", "minimax"),
)

_PROVIDER_SPECIFIC_ENV_KEYS: Dict[str, Tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY", "LLM_API_KEY"),
    "openai_responses": ("OPENAI_API_KEY", "LLM_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_API_KEY"),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY"),
    "ark": ("ARK_API_KEY", "VOLCENGINE_API_KEY", "LLM_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY", "LLM_API_KEY"),
    "qwen": ("DASHSCOPE_API_KEY", "QWEN_API_KEY", "LLM_API_KEY"),
    "moonshot": ("MOONSHOT_API_KEY", "KIMI_API_KEY", "LLM_API_KEY"),
    "zhipu": ("ZHIPUAI_API_KEY", "GLM_API_KEY", "LLM_API_KEY"),
    "siliconflow": ("SILICONFLOW_API_KEY", "LLM_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY", "LLM_API_KEY"),
    "xai": ("XAI_API_KEY", "LLM_API_KEY"),
    "minimax": ("MINIMAX_API_KEY", "LLM_API_KEY"),
    "ollama": ("OLLAMA_API_KEY", "LLM_API_KEY"),
}

_PROVIDER_BASE_URL_ENVS: Dict[str, Tuple[str, ...]] = {
    "openai": ("LLM_BASE_URL", "OPENAI_BASE_URL"),
    "openai_responses": ("LLM_BASE_URL", "OPENAI_BASE_URL"),
    "anthropic": ("LLM_BASE_URL", "ANTHROPIC_BASE_URL"),
    "gemini": ("LLM_BASE_URL", "GEMINI_BASE_URL"),
    "ark": ("LLM_BASE_URL", "ARK_BASE_URL"),
    "deepseek": ("LLM_BASE_URL", "DEEPSEEK_BASE_URL"),
    "qwen": ("LLM_BASE_URL", "DASHSCOPE_BASE_URL"),
    "moonshot": ("LLM_BASE_URL", "MOONSHOT_BASE_URL"),
    "zhipu": ("LLM_BASE_URL", "ZHIPUAI_BASE_URL"),
    "siliconflow": ("LLM_BASE_URL", "SILICONFLOW_BASE_URL"),
    "openrouter": ("LLM_BASE_URL", "OPENROUTER_BASE_URL"),
    "xai": ("LLM_BASE_URL", "XAI_BASE_URL"),
    "minimax": ("LLM_BASE_URL", "MINIMAX_BASE_URL"),
    "ollama": ("LLM_BASE_URL", "OLLAMA_BASE_URL"),
}

_PROVIDER_MODEL_ENVS: Dict[str, Tuple[str, ...]] = {
    "openai": ("LLM_MODEL", "OPENAI_MODEL"),
    "openai_responses": ("LLM_MODEL", "OPENAI_MODEL"),
    "anthropic": ("LLM_MODEL", "ANTHROPIC_MODEL"),
    "gemini": ("LLM_MODEL", "GEMINI_MODEL"),
    "ark": ("LLM_MODEL", "ARK_MODEL"),
    "deepseek": ("LLM_MODEL", "DEEPSEEK_MODEL"),
    "qwen": ("LLM_MODEL", "DASHSCOPE_MODEL", "QWEN_MODEL"),
    "moonshot": ("LLM_MODEL", "MOONSHOT_MODEL", "KIMI_MODEL"),
    "zhipu": ("LLM_MODEL", "ZHIPUAI_MODEL", "GLM_MODEL"),
    "siliconflow": ("LLM_MODEL", "SILICONFLOW_MODEL"),
    "openrouter": ("LLM_MODEL", "OPENROUTER_MODEL"),
    "xai": ("LLM_MODEL", "XAI_MODEL"),
    "minimax": ("LLM_MODEL", "MINIMAX_MODEL"),
    "ollama": ("LLM_MODEL", "OLLAMA_MODEL"),
}

_DOMESTIC_HOST_SUFFIXES = (
    ".cn",
    "volces.com",
    "volcengine.com",
    "deepseek.com",
    "aliyuncs.com",
    "baidubce.com",
    "minimax.chat",
    "minimaxi.com",
    "tencentcloudapi.com",
)

_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_REASONING_MODEL_RE = re.compile(r"^(?:o1|o3|o4|gpt-5)(?:$|[-_])", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_STALL_PROMISE_RE = re.compile(
    r"(?:稍等(?:一下|片刻|我查|我帮您查)?|等我(?:查|核实|确认|看下|看一下)|"
    r"我(?:先|这就|马上|现在|帮您|帮你|给您)?(?:查一下|核实一下|确认一下|查查库存|看下库存|查下价格)|"
    r"正在帮您查询|请稍候)"
)


@runtime_checkable
class LLMProvider(Protocol):
    """Standard pluggable LLM interface for Open Sales Brain."""

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        media: Optional[Sequence[Dict[str, Any]]] = None,
        category: str = "customer_dm",
        allow_tuning_ops: bool = False,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        max_reply_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        ...


@dataclasses.dataclass(frozen=True)
class ResolvedLLMEndpoint:
    provider: str
    protocol: str  # "openai_chat" | "openai_responses" | "anthropic" | "gemini"
    base_url: str
    main_model: str
    api_key: str
    key_source: str
    proxy_route: str  # "direct" | "system" | "custom"


def infer_provider_from_key(api_key: str) -> str:
    """Infer likely provider from well-known API key prefixes when not explicitly configured."""
    k = (api_key or "").strip()
    if not k:
        return "auto"
    low = k.lower()
    if low.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("AIza"):
        return "gemini"
    if low.startswith("sk-or-"):
        return "openrouter"
    if low.startswith("ark-") or _UUID_RE.fullmatch(k):
        return "ark"
    if low.startswith("xai-"):
        return "xai"
    if low.startswith(("sk-proj-", "sk-svcacct-", "sk-")):
        return "openai"
    return "auto"


def infer_provider_from_url(base_url: str) -> str:
    """Infer provider/protocol family from base_url hostname or path."""
    u = (base_url or "").strip().lower()
    if not u:
        return "auto"
    if "volces.com" in u or "volcengine.com" in u:
        return "ark"
    if "anthropic.com" in u or u.endswith("/v1/messages") or u.endswith("/messages"):
        return "anthropic"
    if "generativelanguage.googleapis.com" in u and "/openai" not in u:
        return "gemini"
    if u.endswith("/responses") or u.endswith("/v1/responses"):
        return "openai_responses"
    if "openrouter.ai" in u:
        return "openrouter"
    if "deepseek.com" in u:
        return "deepseek"
    if "aliyuncs.com" in u:
        return "qwen"
    if "moonshot.cn" in u:
        return "moonshot"
    if "bigmodel.cn" in u:
        return "zhipu"
    if "siliconflow.cn" in u:
        return "siliconflow"
    if "api.x.ai" in u:
        return "xai"
    if "minimax.chat" in u or "minimaxi.com" in u:
        return "minimax"
    if ":11434" in u:
        return "ollama"
    if "api.openai.com" in u:
        return "openai"
    return "auto"


def normalize_base_url(raw_url: str, *, protocol: str) -> str:
    """Strip accidental full endpoint suffixes pasted by users and normalize trailing slashes."""
    u = (raw_url or "").strip().rstrip("/")
    if not u:
        return ""
    for suffix in ("/chat/completions", "/responses", "/messages"):
        if u.lower().endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
            break
    if protocol == "openai_chat":
        parsed = urllib.parse.urlsplit(u)
        host = (parsed.hostname or "").lower()
        # Most OneAPI / NewAPI / OpenAI relays expect `/v1` when user only pasted domain root
        if parsed.path in ("", "/") and host and "deepseek.com" not in host:
            u = u + "/v1"
    return u


def is_domestic_or_local_url(url: str) -> bool:
    """Return True if URL points to loopback, private LAN, or mainland China direct LLM endpoints."""
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    except ValueError:
        return False
    if not host or host in ("localhost", "ip6-localhost"):
        return True
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_loopback or ip_obj.is_private or ip_obj.is_link_local:
            return True
    except ValueError:
        pass
    return any(host == sfx.lstrip(".") or host.endswith(sfx) for sfx in _DOMESTIC_HOST_SUFFIXES)


def resolve_llm_endpoint(
    *,
    provider: str = "auto",
    api_key: Optional[str] = None,
    api_key_file: Optional[str | Path] = None,
    base_url: str = "",
    main_model: str = "",
    proxy_mode: str = "auto",
    proxy_url: str = "",
    env: Optional[Dict[str, str]] = None,
    require_key: bool = True,
) -> ResolvedLLMEndpoint:
    """Resolve provider, wire protocol, base_url, model, and API key from config + environment."""
    environ = os.environ if env is None else env
    raw_prov = (provider or environ.get("LLM_PROVIDER", "") or "auto").strip().lower()
    prov = _PROVIDER_ALIASES.get(raw_prov, "openai")

    # 1. Discover API key & its implied provider hint
    resolved_key = ""
    key_source = "none"
    key_hint = "auto"

    if api_key and str(api_key).strip():
        resolved_key = str(api_key).strip()
        key_source = "inline"
        key_hint = infer_provider_from_key(resolved_key)
    elif api_key_file:
        p = Path(api_key_file)
        if p.is_file():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                resolved_key = val
                key_source = f"file:{p.name}"
                key_hint = infer_provider_from_key(resolved_key)

    if not resolved_key:
        if prov != "auto" and prov in _PROVIDER_SPECIFIC_ENV_KEYS:
            for env_name in _PROVIDER_SPECIFIC_ENV_KEYS[prov]:
                val = environ.get(env_name, "").strip()
                if val:
                    resolved_key = val
                    key_source = f"env:{env_name}"
                    key_hint = prov
                    break
        if not resolved_key:
            for env_name, hint in _ENV_KEY_CANDIDATES:
                val = environ.get(env_name, "").strip()
                if val:
                    resolved_key = val
                    key_source = f"env:{env_name}"
                    key_hint = infer_provider_from_key(val) if hint == "auto" else hint
                    break

    # 2. Check explicit/env base_url before finalizing provider
    explicit_url = (base_url or "").strip()
    env_url = ""
    env_url_var = ""
    env_url_hint = "auto"
    if not explicit_url:
        if environ.get("LLM_BASE_URL", "").strip():
            env_url = environ["LLM_BASE_URL"].strip()
            env_url_var = "LLM_BASE_URL"
        elif prov != "auto" and prov in _PROVIDER_BASE_URL_ENVS:
            for u_env in _PROVIDER_BASE_URL_ENVS[prov]:
                if environ.get(u_env, "").strip():
                    env_url = environ[u_env].strip()
                    env_url_var = u_env
                    break
        elif key_hint != "auto" and key_hint in _PROVIDER_BASE_URL_ENVS:
            for u_env in _PROVIDER_BASE_URL_ENVS[key_hint]:
                if environ.get(u_env, "").strip():
                    env_url = environ[u_env].strip()
                    env_url_var = u_env
                    break
        else:
            for candidate_prov, u_envs in (
                ("anthropic", ("ANTHROPIC_BASE_URL",)),
                ("openai", ("OPENAI_BASE_URL",)),
                ("gemini", ("GEMINI_BASE_URL",)),
                ("ark", ("ARK_BASE_URL",)),
                ("deepseek", ("DEEPSEEK_BASE_URL",)),
            ):
                for u_env in u_envs:
                    if environ.get(u_env, "").strip():
                        env_url = environ[u_env].strip()
                        env_url_var = u_env
                        env_url_hint = candidate_prov
                        break
                if env_url:
                    break
    if env_url_var == "ANTHROPIC_BASE_URL":
        env_url_hint = "anthropic"
    elif env_url_var == "GEMINI_BASE_URL":
        env_url_hint = "gemini"

    chosen_raw_url = explicit_url or env_url
    url_hint = infer_provider_from_url(chosen_raw_url) if chosen_raw_url else env_url_hint

    # 3. Finalize provider & wire protocol
    if prov == "auto":
        if url_hint != "auto":
            prov = url_hint
        elif key_hint != "auto":
            prov = key_hint
        elif chosen_raw_url:
            prov = "openai"
        else:
            prov = "ark"

    preset = PROVIDER_PRESETS.get(prov, PROVIDER_PRESETS["openai"])
    protocol = preset.protocol

    # If user gave a custom non-Anthropic/non-Gemini relay URL (e.g. OneAPI/OpenRouter) without
    # explicitly forcing `provider="anthropic"` / `"gemini"`, inspect URL suffix/host to avoid
    # sending native Anthropic/Gemini wire format to an OpenAI-compatible OneAPI relay:
    if raw_prov in ("auto", "") and chosen_raw_url:
        if url_hint == "anthropic" or env_url_hint == "anthropic":
            protocol = "anthropic"
        elif url_hint == "gemini":
            protocol = "gemini"
        elif url_hint == "openai_responses":
            protocol = "openai_responses"
        elif protocol in ("anthropic", "gemini") and url_hint != prov:
            protocol = "openai_chat"

    final_base_url = normalize_base_url(chosen_raw_url or preset.base_url, protocol=protocol)

    # Local Ollama does not require a real API key
    if not resolved_key and (prov == "ollama" or ":11434" in final_base_url):
        resolved_key = "ollama"
        key_source = "local-ollama"

    if require_key and not resolved_key:
        raise DecisionError(
            "missing LLM API key — set LLM_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY / "
            "GEMINI_API_KEY / DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / ARK_API_KEY) "
            "or configure `llm.api_key` in your config JSON"
        )

    # 4. Finalize model ID
    explicit_model = (main_model or "").strip()
    env_model = ""
    if not explicit_model:
        for m_env in _PROVIDER_MODEL_ENVS.get(prov, ("LLM_MODEL", "OPENAI_MODEL")):
            if environ.get(m_env, "").strip():
                env_model = environ[m_env].strip()
                break
        if not env_model and environ.get("LLM_MODEL", "").strip():
            env_model = environ["LLM_MODEL"].strip()

    final_model = explicit_model or env_model or preset.default_model
    # Auto-upgrade to `/responses` if model is explicitly a Codex-only model on OpenAI
    if protocol == "openai_chat" and "codex" in final_model.lower() and "anthropic" not in final_base_url.lower():
        protocol = "openai_responses"

    # 5. Proxy routing decision
    eff_proxy_url = (proxy_url or environ.get("LLM_PROXY_URL", "")).strip()
    pmode = (proxy_mode or "auto").strip().lower()
    if eff_proxy_url:
        proxy_route = "custom"
    elif pmode == "direct":
        proxy_route = "direct"
    elif pmode == "system":
        proxy_route = "system"
    else:
        proxy_route = "direct" if is_domestic_or_local_url(final_base_url) else "system"

    return ResolvedLLMEndpoint(
        provider=prov,
        protocol=protocol,
        base_url=final_base_url,
        main_model=final_model,
        api_key=resolved_key,
        key_source=key_source,
        proxy_route=proxy_route,
    )


def load_ark_api_key(api_key: Optional[str] = None, api_key_file: Optional[str | Path] = None) -> str:
    """Backwards-compatible helper returning any configured LLM API key."""
    ep = resolve_llm_endpoint(api_key=api_key, api_key_file=api_key_file, require_key=True)
    return ep.api_key


def _strip_json_fences(text: str) -> str:
    s = _THINK_BLOCK_RE.sub("", (text or "")).strip()
    m = _JSON_FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{"):
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            s = s[start : end + 1]
    return s


def _normalize_tools(tools: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for item in tools or ():
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            normalized.append(item)
        elif item.get("name"):
            normalized.append({
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item.get("description", ""),
                    "parameters": item.get("parameters", {"type": "object", "properties": {}}),
                },
            })
    return normalized


def _extract_media_images(media: Optional[Sequence[Dict[str, Any]]], limit: int = 4) -> List[Tuple[str, str]]:
    """Return up to `limit` `(mime_type, base64_data)` pairs from `media`."""
    images: List[Tuple[str, str]] = []
    for item in media or ():
        if not isinstance(item, dict):
            continue
        mime = str(item.get("mime_type") or "image/jpeg")
        if item.get("data_b64"):
            images.append((mime, str(item["data_b64"])))
        for frame_b64 in item.get("frames_b64") or ():
            if isinstance(frame_b64, str) and frame_b64:
                images.append(("image/jpeg", frame_b64))
        if len(images) >= limit:
            break
    return images[:limit]


class UniversalLLMEngine:
    """Adaptive multi-protocol LLM engine (OpenAI Chat/Responses, Anthropic, Gemini, Ark, DeepSeek, Qwen, etc.)."""

    def __init__(
        self,
        *,
        provider: str = "auto",
        api_key: Optional[str] = None,
        api_key_file: Optional[str | Path] = None,
        base_url: str = "",
        main_model: str = "",
        fast_model: str = "",
        thinking_mode: str = "disabled",
        proxy_mode: str = "auto",
        proxy_url: str = "",
        timeout: float = 45.0,
        max_output_tokens: int = 2048,
        max_reply_len: int = 280,
        max_tool_rounds: int = 4,
        usage_file: Optional[str | Path] = None,
        tenant_id: str = "",
        opener: Optional[Any] = None,
    ):
        self._raw_provider = provider
        self._api_key = api_key
        self._api_key_file = api_key_file
        self._raw_base_url = base_url
        self._raw_main_model = main_model
        self.fast_model = fast_model
        self.thinking_mode = (thinking_mode or "disabled").strip().lower()
        self.proxy_mode = (proxy_mode or "auto").strip().lower()
        self.proxy_url = (proxy_url or "").strip()
        self.timeout = max(5.0, float(timeout))
        self.max_output_tokens = max(256, int(max_output_tokens))
        self.max_reply_len = max(80, int(max_reply_len))
        self.max_tool_rounds = max(0, int(max_tool_rounds))
        self._usage_file = Path(usage_file) if usage_file else None
        self.tenant_id = tenant_id
        self._custom_opener = opener
        self._opener_cache: Dict[str, Any] = {}

        # Resolve initial endpoint without requiring key at construction time (lazy key resolution)
        ep = resolve_llm_endpoint(
            provider=self._raw_provider,
            api_key=self._api_key,
            api_key_file=self._api_key_file,
            base_url=self._raw_base_url,
            main_model=self._raw_main_model,
            proxy_mode=self.proxy_mode,
            proxy_url=self.proxy_url,
            require_key=False,
        )
        self.provider = ep.provider
        self.protocol = ep.protocol
        self.base_url = ep.base_url
        self.main_model = ep.main_model

        # Adaptive runtime capability flags (cached per engine instance after first negotiation)
        self._structured_mode = "json_schema" if "volces.com" in self.base_url.lower() else "json_object"
        self._use_max_completion_tokens = bool(_REASONING_MODEL_RE.search(self.main_model))
        self._omit_temperature = bool(_REASONING_MODEL_RE.search(self.main_model))
        self._vision_supported = True

        self._lock = threading.Lock()
        self.usage = (
            ArkUsage.load_file(self._usage_file, tenant_id=tenant_id)
            if self._usage_file is not None
            else ArkUsage(tenant_id=tenant_id)
        )

    def resolve_active_endpoint(self, *, require_key: bool = True) -> ResolvedLLMEndpoint:
        ep = resolve_llm_endpoint(
            provider=self._raw_provider,
            api_key=self._api_key,
            api_key_file=self._api_key_file,
            base_url=self._raw_base_url,
            main_model=self._raw_main_model,
            proxy_mode=self.proxy_mode,
            proxy_url=self.proxy_url,
            require_key=require_key,
        )
        # Preserve runtime protocol/base_url upgrades discovered via self-healing
        return ep

    def _get_opener(self, proxy_route: str) -> Any:
        if self._custom_opener is not None:
            return self._custom_opener
        key = f"{proxy_route}:{self.proxy_url}"
        if key not in self._opener_cache:
            tls_handler = urllib.request.HTTPSHandler(context=build_tls_context())
            if proxy_route == "custom" and self.proxy_url:
                proxy_handler = urllib.request.ProxyHandler({"http": self.proxy_url, "https": self.proxy_url})
            elif proxy_route == "direct":
                proxy_handler = urllib.request.ProxyHandler({})
            else:
                # System proxy mode: respects HTTP(S)_PROXY env vars & macOS system proxy
                proxy_handler = urllib.request.ProxyHandler()
            self._opener_cache[key] = urllib.request.build_opener(
                proxy_handler,
                tls_handler,
                RejectRedirects(),
            )
        return self._opener_cache[key]

    def _record_usage(self, *, model: str, category: str, phase: str, usage: Any, request_bytes: int) -> None:
        with self._lock:
            self.usage.record(
                model=model,
                category=category,
                phase=phase,
                usage=usage,
                request_bytes=request_bytes,
            )
            if self._usage_file is not None:
                try:
                    self.usage.save_file(self._usage_file)
                except OSError:
                    pass

    def _http_post_json(
        self,
        url: str,
        payload: Dict[str, Any],
        *,
        headers: Dict[str, str],
        proxy_route: str,
        model: str,
        category: str,
        phase: str,
        deadline: float,
    ) -> Tuple[Optional[Dict[str, Any]], int, str]:
        """Execute HTTP POST returning `(parsed_json, status_code, error_body)`.

        Raises `GenerationTimeout` or `DecisionError` on transport/timeout failures,
        and returns `(None, http_code, err_body)` on HTTP 4xx/5xx so callers can
        self-heal protocol/parameter mismatches before raising.
        """
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            raise GenerationTimeout("llm_request_timeout")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "open-sales-brain/1.0",
        }
        req_headers.update(headers)
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        opener = self._get_opener(proxy_route)

        try:
            with opener.open(req, timeout=min(self.timeout, remaining)) as resp:
                resp_data = json.load(resp)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:360]
            except Exception:
                pass
            self._record_usage(model=model, category=category, phase=phase, usage={}, request_bytes=len(body))
            return None, int(exc.code), err_body
        except TimeoutError:
            self._record_usage(model=model, category=category, phase=phase, usage={}, request_bytes=len(body))
            raise GenerationTimeout("llm_request_timeout") from None
        except (OSError, ValueError, http.client.HTTPException) as exc:
            self._record_usage(model=model, category=category, phase=phase, usage={}, request_bytes=len(body))
            raise DecisionError(f"llm_transport_error: {exc}") from None

        if not isinstance(resp_data, dict):
            self._record_usage(model=model, category=category, phase=phase, usage={}, request_bytes=len(body))
            raise DecisionError("llm_non_object_response")

        # Normalize usage across OpenAI Chat, OpenAI Responses, Anthropic, and Gemini
        raw_usage = resp_data.get("usage")
        if not isinstance(raw_usage, dict) and isinstance(resp_data.get("usageMetadata"), dict):
            um = resp_data["usageMetadata"]
            raw_usage = {
                "prompt_tokens": int(um.get("promptTokenCount") or 0),
                "completion_tokens": int(um.get("candidatesTokenCount") or 0),
                "completion_tokens_details": {"reasoning_tokens": int(um.get("thoughtsTokenCount") or 0)},
            }
        self._record_usage(model=model, category=category, phase=phase, usage=raw_usage or {}, request_bytes=len(body))
        return resp_data, 200, ""

    @staticmethod
    def _execute_single_tool(
        tool_executor: Callable[[str, Dict[str, Any]], Any],
        t_name: str,
        raw_args: Any,
    ) -> str:
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        except (ValueError, TypeError):
            parsed_args = {}
        try:
            tool_res = tool_executor(t_name, parsed_args)
        except Exception as exc:
            tool_res = {"ok": False, "error": str(exc)[:160]}
        safe_res, _ = redact_structure(tool_res)
        return json.dumps(safe_res, ensure_ascii=False)

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        media: Optional[Sequence[Dict[str, Any]]] = None,
        category: str = "customer_dm",
        allow_tuning_ops: bool = False,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        max_reply_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        ep = self.resolve_active_endpoint(require_key=True)
        # Update dynamically resolved attributes if config was "auto" and env vars arrived after init
        if not self._raw_base_url:
            self.base_url = ep.base_url
        if not self._raw_main_model:
            self.main_model = ep.main_model
            if _REASONING_MODEL_RE.search(self.main_model):
                self._use_max_completion_tokens = True
                self._omit_temperature = True
        if self._raw_provider in ("auto", ""):
            self.provider = ep.provider
            if self.protocol == "openai_chat" and ep.protocol != "openai_chat":
                self.protocol = ep.protocol

        deadline = time.monotonic() + self.timeout
        reply_limit = max_reply_len if max_reply_len is not None else self.max_reply_len
        norm_tools = _normalize_tools(tools) if tool_executor is not None else []

        if self.protocol == "anthropic":
            return self._generate_anthropic(
                ep,
                prompt=prompt,
                system=system,
                media=media,
                category=category,
                allow_tuning_ops=allow_tuning_ops,
                norm_tools=norm_tools,
                tool_executor=tool_executor,
                reply_limit=reply_limit,
                deadline=deadline,
            )
        if self.protocol == "gemini":
            return self._generate_gemini(
                ep,
                prompt=prompt,
                system=system,
                media=media,
                category=category,
                allow_tuning_ops=allow_tuning_ops,
                norm_tools=norm_tools,
                tool_executor=tool_executor,
                reply_limit=reply_limit,
                deadline=deadline,
            )
        if self.protocol == "openai_responses":
            return self._generate_openai_responses(
                ep,
                prompt=prompt,
                system=system,
                media=media,
                category=category,
                allow_tuning_ops=allow_tuning_ops,
                norm_tools=norm_tools,
                tool_executor=tool_executor,
                reply_limit=reply_limit,
                deadline=deadline,
            )
        return self._generate_openai_chat(
            ep,
            prompt=prompt,
            system=system,
            media=media,
            category=category,
            allow_tuning_ops=allow_tuning_ops,
            norm_tools=norm_tools,
            tool_executor=tool_executor,
            reply_limit=reply_limit,
            deadline=deadline,
        )

    # ------------------------------------------------------------------
    # 1. OpenAI-Compatible `/chat/completions` (with adaptive self-heal)
    # ------------------------------------------------------------------

    def _build_openai_user_content(self, prompt: str, media: Optional[Sequence[Dict[str, Any]]]) -> Any:
        safe_prompt, _ = redact_pii(prompt)
        images = _extract_media_images(media)
        if not images:
            return safe_prompt
        if not self._vision_supported:
            return f"{safe_prompt}\n[系统提示：客户同时发来 {len(images)} 张图片，当前所配文本模型不支持直接看图，请礼貌引导客户说明款式关键词或转店长核对]"
        parts: List[Dict[str, Any]] = [{"type": "text", "text": safe_prompt}]
        for mime, b64 in images:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        return parts

    def _generate_openai_chat(
        self,
        ep: ResolvedLLMEndpoint,
        *,
        prompt: str,
        system: str,
        media: Optional[Sequence[Dict[str, Any]]],
        category: str,
        allow_tuning_ops: bool,
        norm_tools: List[Dict[str, Any]],
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]],
        reply_limit: int,
        deadline: float,
    ) -> Dict[str, Any]:
        model = self.main_model
        schema = OWNER_DM_SCHEMA if allow_tuning_ops else BIZ_REPLY_SCHEMA
        has_images = bool(_extract_media_images(media))

        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": self._build_openai_user_content(prompt, media)})

        tool_calls_made = 0
        stall_retried = False
        validation_retried = False

        for round_idx in range(self.max_tool_rounds + 3):
            phase = "initial" if round_idx == 0 else "tool_round"
            active_tools = norm_tools if (norm_tools and tool_calls_made < self.max_tool_rounds) else []

            # Adaptive parameter negotiation loop (heals HTTP 400/404 quirks in-place)
            resp: Optional[Dict[str, Any]] = None
            for _attempt in range(5):
                payload: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                }
                if self._use_max_completion_tokens:
                    payload["max_completion_tokens"] = self.max_output_tokens
                else:
                    payload["max_tokens"] = self.max_output_tokens

                if not self._omit_temperature:
                    payload["temperature"] = 0.35 if allow_tuning_ops else 0.55

                if self._structured_mode == "json_schema":
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "owner_dm_decision" if allow_tuning_ops else "biz_reply_decision",
                            "schema": schema,
                        },
                    }
                elif self._structured_mode == "json_object" and not active_tools:
                    # Omit json_object while tool definitions are active so models freely emit tool_calls
                    payload["response_format"] = {"type": "json_object"}

                if self.thinking_mode == "disabled" and "volces.com" in self.base_url.lower():
                    payload["thinking"] = {"type": "disabled"}
                elif self.thinking_mode in ("low", "medium", "high"):
                    payload["reasoning_effort"] = self.thinking_mode

                if active_tools:
                    payload["tools"] = active_tools
                    payload["tool_choice"] = "auto"

                resp, code, err_body = self._http_post_json(
                    f"{self.base_url}/chat/completions",
                    payload,
                    headers={"Authorization": f"Bearer {ep.api_key}"},
                    proxy_route=ep.proxy_route,
                    model=model,
                    category=category,
                    phase=phase,
                    deadline=deadline,
                )
                if resp is not None:
                    break

                low_err = err_body.lower()
                # Self-heal 1: Endpoint requires OpenAI `/v1/responses` (e.g. GPT-5-Codex / Responses relay)
                if code in (400, 404) and ("v1/responses" in low_err or "responses api" in low_err):
                    self.protocol = "openai_responses"
                    return self._generate_openai_responses(
                        ep,
                        prompt=prompt,
                        system=system,
                        media=media,
                        category=category,
                        allow_tuning_ops=allow_tuning_ops,
                        norm_tools=norm_tools,
                        tool_executor=tool_executor,
                        reply_limit=reply_limit,
                        deadline=deadline,
                    )
                # Self-heal 2: Relay missing `/v1` suffix on 404
                if code == 404 and not self.base_url.endswith(("/v1", "/v3", "/v4")):
                    self.base_url = f"{self.base_url}/v1"
                    continue
                # Self-heal 3: Text-only model received multimodal `image_url` parts (e.g. deepseek-chat)
                if code == 400 and has_images and self._vision_supported and any(
                    tok in low_err for tok in ("image_url", "vision", "multimodal", "image input", "expected a string", "must be a string")
                ):
                    self._vision_supported = False
                    for m in messages:
                        if m.get("role") == "user" and isinstance(m.get("content"), list):
                            m["content"] = self._build_openai_user_content(prompt, media)
                    continue
                # Self-heal 4: Reasoning models requiring `max_completion_tokens` or rejecting `temperature`
                if code == 400 and "max_completion_tokens" in low_err and not self._use_max_completion_tokens:
                    self._use_max_completion_tokens = True
                    self._omit_temperature = True
                    continue
                if code == 400 and "temperature" in low_err and not self._omit_temperature:
                    self._omit_temperature = True
                    continue
                # Self-heal 5: Provider dislikes `reasoning_effort`
                if code == 400 and "reasoning_effort" in low_err and self.thinking_mode in ("low", "medium", "high"):
                    self.thinking_mode = "auto"
                    continue
                # Self-heal 6: Provider dislikes `response_format` (`json_schema` -> `json_object` -> `none`)
                if code == 400 and "response_format" in payload:
                    self._structured_mode = "json_object" if self._structured_mode == "json_schema" else "none"
                    continue

                raise DecisionError(f"llm_http_error_{code}: {err_body}")

            if resp is None:
                raise DecisionError("llm_negotiation_exhausted")

            choices = resp.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise DecisionError("llm_empty_choices")
            msg = choices[0].get("message") or {}
            tool_calls = msg.get("tool_calls") or []

            if tool_calls and active_tools and tool_executor is not None:
                messages.append({
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                })
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    t_name = str(fn.get("name") or "").strip()
                    out_json = self._execute_single_tool(tool_executor, t_name, fn.get("arguments") or "{}")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{tool_calls_made}"),
                        "name": t_name,
                        "content": out_json,
                    })
                tool_calls_made += 1
                continue

            raw_content = str(msg.get("content") or "")
            raw_text = _strip_json_fences(raw_content)
            try:
                decision = validate_decision(
                    raw_text,
                    max_len=reply_limit,
                    allow_tuning_ops=allow_tuning_ops,
                    allow_biz_fields=not allow_tuning_ops,
                )
            except DecisionError as exc:
                if validation_retried:
                    raise
                validation_retried = True
                messages.append({"role": "assistant", "content": raw_content})
                messages.append({
                    "role": "user",
                    "content": f"上一次输出未通过 JSON 校验（{exc}），请严格按要求仅输出合法 JSON 对象。",
                })
                continue

            if (
                not allow_tuning_ops
                and decision["action"] == "reply"
                and tool_calls_made == 0
                and norm_tools
                and not stall_retried
                and _STALL_PROMISE_RE.search(decision["text"])
            ):
                stall_retried = True
                messages.append({"role": "assistant", "content": raw_text})
                messages.append({
                    "role": "user",
                    "content": (
                        "禁止只说「稍等我帮您查一下」这类空头支票！"
                        "请立刻调用 `search_product_catalog` 工具查清商品价格/库存/尺码，再直接给出完整答复。"
                    ),
                })
                continue

            return decision

        raise DecisionError("llm_max_rounds_exceeded")

    # ------------------------------------------------------------------
    # 2. OpenAI `/responses` API (GPT-5 / Codex & Responses Relays)
    # ------------------------------------------------------------------

    def _generate_openai_responses(
        self,
        ep: ResolvedLLMEndpoint,
        *,
        prompt: str,
        system: str,
        media: Optional[Sequence[Dict[str, Any]]],
        category: str,
        allow_tuning_ops: bool,
        norm_tools: List[Dict[str, Any]],
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]],
        reply_limit: int,
        deadline: float,
    ) -> Dict[str, Any]:
        model = self.main_model
        safe_prompt, _ = redact_pii(prompt)
        images = _extract_media_images(media)
        user_content: List[Dict[str, Any]] = [{"type": "input_text", "text": safe_prompt}]
        for mime, b64 in images:
            user_content.append({"type": "input_image", "image_url": f"data:{mime};base64,{b64}"})

        input_items: List[Dict[str, Any]] = [{"role": "user", "content": user_content}]
        resp_tools = [
            {
                "type": "function",
                "name": item["function"]["name"],
                "description": item["function"].get("description", ""),
                "parameters": item["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for item in norm_tools
        ]

        tool_calls_made = 0
        stall_retried = False
        validation_retried = False

        for round_idx in range(self.max_tool_rounds + 3):
            phase = "initial" if round_idx == 0 else "tool_round"
            payload: Dict[str, Any] = {
                "model": model,
                "input": input_items,
                "max_output_tokens": self.max_output_tokens,
            }
            if system:
                payload["instructions"] = system
            if resp_tools and tool_calls_made < self.max_tool_rounds:
                payload["tools"] = resp_tools

            resp_url = f"{self.base_url}/responses" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/responses"
            resp, code, err_body = self._http_post_json(
                resp_url,
                payload,
                headers={"Authorization": f"Bearer {ep.api_key}"},
                proxy_route=ep.proxy_route,
                model=model,
                category=category,
                phase=phase,
                deadline=deadline,
            )
            if resp is None:
                raise DecisionError(f"llm_http_error_{code}: {err_body}")

            output_items = resp.get("output") if isinstance(resp.get("output"), list) else []
            fn_calls = [it for it in output_items if isinstance(it, dict) and it.get("type") == "function_call"]

            if fn_calls and resp_tools and tool_executor is not None and tool_calls_made < self.max_tool_rounds:
                for it in output_items:
                    if isinstance(it, dict):
                        input_items.append(it)
                for fc in fn_calls:
                    call_id = str(fc.get("call_id") or fc.get("id") or f"call_{tool_calls_made}")
                    t_name = str(fc.get("name") or "").strip()
                    out_json = self._execute_single_tool(tool_executor, t_name, fc.get("arguments") or "{}")
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": out_json,
                    })
                tool_calls_made += 1
                continue

            text_chunks: List[str] = []
            if isinstance(resp.get("output_text"), str) and resp["output_text"].strip():
                text_chunks.append(resp["output_text"])
            else:
                for it in output_items:
                    if isinstance(it, dict) and it.get("type") == "message":
                        for part in it.get("content") or ():
                            if isinstance(part, dict) and part.get("type") in ("output_text", "text") and part.get("text"):
                                text_chunks.append(str(part["text"]))

            raw_content = "\n".join(text_chunks)
            raw_text = _strip_json_fences(raw_content)
            try:
                decision = validate_decision(
                    raw_text,
                    max_len=reply_limit,
                    allow_tuning_ops=allow_tuning_ops,
                    allow_biz_fields=not allow_tuning_ops,
                )
            except DecisionError as exc:
                if validation_retried:
                    raise
                validation_retried = True
                input_items.append({"role": "assistant", "content": [{"type": "output_text", "text": raw_content or "{}"}]})
                input_items.append({
                    "role": "user",
                    "content": [{"type": "input_text", "text": f"上一次输出未通过 JSON 校验（{exc}），请严格仅输出合法 JSON 对象。"}],
                })
                continue

            if (
                not allow_tuning_ops
                and decision["action"] == "reply"
                and tool_calls_made == 0
                and resp_tools
                and not stall_retried
                and _STALL_PROMISE_RE.search(decision["text"])
            ):
                stall_retried = True
                input_items.append({"role": "assistant", "content": [{"type": "output_text", "text": raw_text}]})
                input_items.append({
                    "role": "user",
                    "content": [{"type": "input_text", "text": "禁止只说「稍等我查一下」！请立刻调用 `search_product_catalog` 查清后直接回复。"}],
                })
                continue

            return decision

        raise DecisionError("llm_max_rounds_exceeded")

    # ------------------------------------------------------------------
    # 3. Anthropic `/v1/messages` API (Claude Official & Claude Relays)
    # ------------------------------------------------------------------

    def _generate_anthropic(
        self,
        ep: ResolvedLLMEndpoint,
        *,
        prompt: str,
        system: str,
        media: Optional[Sequence[Dict[str, Any]]],
        category: str,
        allow_tuning_ops: bool,
        norm_tools: List[Dict[str, Any]],
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]],
        reply_limit: int,
        deadline: float,
    ) -> Dict[str, Any]:
        model = self.main_model
        safe_prompt, _ = redact_pii(prompt)
        images = _extract_media_images(media)
        first_blocks: List[Dict[str, Any]] = []
        for mime, b64 in images:
            first_blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": mime, "data": b64},
            })
        first_blocks.append({"type": "text", "text": safe_prompt})

        messages: List[Dict[str, Any]] = [{"role": "user", "content": first_blocks}]
        anth_tools = [
            {
                "name": item["function"]["name"],
                "description": item["function"].get("description", ""),
                "input_schema": item["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for item in norm_tools
        ]

        headers = {
            "x-api-key": ep.api_key,
            "anthropic-version": "2023-06-01",
        }
        # Third-party Claude Code relays frequently authenticate via Bearer token
        if "anthropic.com" not in self.base_url.lower():
            bearer = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip() or ep.api_key
            headers["Authorization"] = f"Bearer {bearer}"

        messages_url = f"{self.base_url}/messages" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/messages"
        tool_calls_made = 0
        stall_retried = False
        validation_retried = False

        for round_idx in range(self.max_tool_rounds + 3):
            phase = "initial" if round_idx == 0 else "tool_round"
            payload: Dict[str, Any] = {
                "model": model,
                "max_tokens": self.max_output_tokens,
                "temperature": 0.35 if allow_tuning_ops else 0.55,
                "messages": messages,
            }
            if system:
                payload["system"] = system
            if anth_tools and tool_calls_made < self.max_tool_rounds:
                payload["tools"] = anth_tools

            resp, code, err_body = self._http_post_json(
                messages_url,
                payload,
                headers=headers,
                proxy_route=ep.proxy_route,
                model=model,
                category=category,
                phase=phase,
                deadline=deadline,
            )
            if resp is None:
                raise DecisionError(f"llm_http_error_{code}: {err_body}")

            content_blocks = resp.get("content") if isinstance(resp.get("content"), list) else []
            tool_uses = [b for b in content_blocks if isinstance(b, dict) and b.get("type") == "tool_use"]

            if tool_uses and anth_tools and tool_executor is not None and tool_calls_made < self.max_tool_rounds:
                messages.append({"role": "assistant", "content": content_blocks})
                result_blocks: List[Dict[str, Any]] = []
                for tu in tool_uses:
                    t_name = str(tu.get("name") or "").strip()
                    out_json = self._execute_single_tool(tool_executor, t_name, tu.get("input") or {})
                    result_blocks.append({
                        "type": "tool_result",
                        "tool_use_id": str(tu.get("id") or f"toolu_{tool_calls_made}"),
                        "content": out_json,
                    })
                messages.append({"role": "user", "content": result_blocks})
                tool_calls_made += 1
                continue

            raw_content = "\n".join(
                str(b.get("text") or "")
                for b in content_blocks
                if isinstance(b, dict) and b.get("type") == "text"
            )
            raw_text = _strip_json_fences(raw_content)
            try:
                decision = validate_decision(
                    raw_text,
                    max_len=reply_limit,
                    allow_tuning_ops=allow_tuning_ops,
                    allow_biz_fields=not allow_tuning_ops,
                )
            except DecisionError as exc:
                if validation_retried:
                    raise
                validation_retried = True
                messages.append({"role": "assistant", "content": raw_content or "{}"})
                messages.append({
                    "role": "user",
                    "content": f"上一次输出未通过 JSON 校验（{exc}），请严格仅输出合法 JSON 对象，不要包含额外文字。",
                })
                continue

            if (
                not allow_tuning_ops
                and decision["action"] == "reply"
                and tool_calls_made == 0
                and anth_tools
                and not stall_retried
                and _STALL_PROMISE_RE.search(decision["text"])
            ):
                stall_retried = True
                messages.append({"role": "assistant", "content": raw_text})
                messages.append({
                    "role": "user",
                    "content": "禁止只说「稍等我查一下」！请立刻调用 `search_product_catalog` 查清后直接回复。",
                })
                continue

            return decision

        raise DecisionError("llm_max_rounds_exceeded")

    # ------------------------------------------------------------------
    # 4. Google Gemini `/v1beta/models/{model}:generateContent`
    # ------------------------------------------------------------------

    def _generate_gemini(
        self,
        ep: ResolvedLLMEndpoint,
        *,
        prompt: str,
        system: str,
        media: Optional[Sequence[Dict[str, Any]]],
        category: str,
        allow_tuning_ops: bool,
        norm_tools: List[Dict[str, Any]],
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]],
        reply_limit: int,
        deadline: float,
    ) -> Dict[str, Any]:
        model = self.main_model
        if model.startswith("models/"):
            model = model[len("models/") :]

        safe_prompt, _ = redact_pii(prompt)
        images = _extract_media_images(media)
        first_parts: List[Dict[str, Any]] = []
        for mime, b64 in images:
            first_parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        first_parts.append({"text": safe_prompt})

        contents: List[Dict[str, Any]] = [{"role": "user", "parts": first_parts}]
        fn_decls = [
            {
                "name": item["function"]["name"],
                "description": item["function"].get("description", ""),
                "parameters": item["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for item in norm_tools
        ]

        base = self.base_url
        if not base.endswith(("/v1beta", "/v1")):
            base = f"{base}/v1beta"
        gen_url = f"{base}/models/{urllib.parse.quote(model, safe='')}:generateContent"

        tool_calls_made = 0
        stall_retried = False
        validation_retried = False

        for round_idx in range(self.max_tool_rounds + 3):
            phase = "initial" if round_idx == 0 else "tool_round"
            active_decls = fn_decls if (fn_decls and tool_calls_made < self.max_tool_rounds) else []

            gen_cfg: Dict[str, Any] = {
                "maxOutputTokens": self.max_output_tokens,
                "temperature": 0.35 if allow_tuning_ops else 0.55,
            }
            if not active_decls:
                gen_cfg["responseMimeType"] = "application/json"

            payload: Dict[str, Any] = {
                "contents": contents,
                "generationConfig": gen_cfg,
            }
            if system:
                payload["systemInstruction"] = {"parts": [{"text": system}]}
            if active_decls:
                payload["tools"] = [{"functionDeclarations": active_decls}]

            resp, code, err_body = self._http_post_json(
                gen_url,
                payload,
                headers={"x-goog-api-key": ep.api_key},
                proxy_route=ep.proxy_route,
                model=model,
                category=category,
                phase=phase,
                deadline=deadline,
            )
            if resp is None:
                raise DecisionError(f"llm_http_error_{code}: {err_body}")

            candidates = resp.get("candidates") or []
            if not candidates or not isinstance(candidates[0], dict):
                raise DecisionError("llm_empty_choices")
            model_content = candidates[0].get("content") or {}
            raw_parts = model_content.get("parts") if isinstance(model_content.get("parts"), list) else []
            fn_parts = [p for p in raw_parts if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)]

            if fn_parts and active_decls and tool_executor is not None:
                # Echo `raw_parts` verbatim so Gemini 2.5/3 `thoughtSignature` fields stay intact
                contents.append({"role": "model", "parts": raw_parts})
                resp_parts: List[Dict[str, Any]] = []
                for p in fn_parts:
                    fc = p["functionCall"]
                    t_name = str(fc.get("name") or "").strip()
                    out_json = self._execute_single_tool(tool_executor, t_name, fc.get("args") or {})
                    try:
                        parsed_out = json.loads(out_json)
                    except ValueError:
                        parsed_out = {"raw": out_json}
                    resp_parts.append({
                        "functionResponse": {
                            "name": t_name,
                            "response": parsed_out if isinstance(parsed_out, dict) else {"result": parsed_out},
                        }
                    })
                contents.append({"role": "user", "parts": resp_parts})
                tool_calls_made += 1
                continue

            raw_content = "\n".join(
                str(p.get("text") or "")
                for p in raw_parts
                if isinstance(p, dict) and p.get("text") and not p.get("thought")
            )
            raw_text = _strip_json_fences(raw_content)
            try:
                decision = validate_decision(
                    raw_text,
                    max_len=reply_limit,
                    allow_tuning_ops=allow_tuning_ops,
                    allow_biz_fields=not allow_tuning_ops,
                )
            except DecisionError as exc:
                if validation_retried:
                    raise
                validation_retried = True
                contents.append({"role": "model", "parts": [{"text": raw_content or "{}"}]})
                contents.append({
                    "role": "user",
                    "parts": [{"text": f"上一次输出未通过 JSON 校验（{exc}），请严格仅输出合法 JSON 对象。"}],
                })
                continue

            if (
                not allow_tuning_ops
                and decision["action"] == "reply"
                and tool_calls_made == 0
                and fn_decls
                and not stall_retried
                and _STALL_PROMISE_RE.search(decision["text"])
            ):
                stall_retried = True
                contents.append({"role": "model", "parts": [{"text": raw_text}]})
                contents.append({
                    "role": "user",
                    "parts": [{"text": "禁止只说「稍等我查一下」！请立刻调用 `search_product_catalog` 查清后直接回复。"}],
                })
                continue

            return decision

        raise DecisionError("llm_max_rounds_exceeded")


# Backwards-compatible alias so existing `ArkEngine` imports continue working seamlessly
ArkEngine = UniversalLLMEngine
