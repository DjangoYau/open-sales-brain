"""Pluggable `LLMProvider` interface + China-direct Volcengine Ark / OpenAI-compatible engine."""
from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, runtime_checkable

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

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_STALL_PROMISE_RE = re.compile(
    r"(?:稍等(?:一下|片刻|我查|我帮您查)?|等我(?:查|核实|确认|看下|看一下)|"
    r"我(?:先|这就|马上|现在|帮您|帮你|给您)?(?:查一下|核实一下|确认一下|查查库存|看下库存|查下价格)|"
    r"正在帮您查询|请稍候)"
)


@runtime_checkable
class LLMProvider(Protocol):
    """Standard pluggable LLM interface for Open Sales Brain (Ark, OpenAI, DeepSeek, Claude, etc.)."""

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


def load_ark_api_key(api_key: Optional[str] = None, api_key_file: Optional[str | Path] = None) -> str:
    if api_key and str(api_key).strip():
        return str(api_key).strip()
    if api_key_file:
        p = Path(api_key_file)
        if p.is_file():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                return val
    for env_name in ("ARK_API_KEY", "VOLCENGINE_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    raise DecisionError("missing LLM API key (set ARK_API_KEY / OPENAI_API_KEY or configure ark_api_key_file)")


def _strip_json_fences(text: str) -> str:
    s = _THINK_BLOCK_RE.sub("", (text or "")).strip()
    m = _JSON_FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{"):
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            s = s[start:end + 1]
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


class ArkEngine:
    """China-direct OpenAI-compatible Chat Completions engine (Volcengine Ark / DeepSeek / Qwen)."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        api_key_file: Optional[str | Path] = None,
        base_url: str = DEFAULT_ARK_BASE_URL,
        main_model: str = DEFAULT_ARK_MAIN_MODEL,
        fast_model: str = DEFAULT_ARK_FAST_MODEL,
        thinking_mode: str = "disabled",
        timeout: float = 45.0,
        max_output_tokens: int = 2048,
        max_reply_len: int = 280,
        max_tool_rounds: int = 4,
        usage_file: Optional[str | Path] = None,
        tenant_id: str = "",
        opener: Optional[Any] = None,
    ):
        self._api_key = api_key
        self._api_key_file = api_key_file
        self.base_url = (base_url or DEFAULT_ARK_BASE_URL).rstrip("/")
        self.main_model = main_model or DEFAULT_ARK_MAIN_MODEL
        self.fast_model = fast_model or DEFAULT_ARK_FAST_MODEL
        self.thinking_mode = (thinking_mode or "disabled").strip().lower()
        self.timeout = max(5.0, float(timeout))
        self.max_output_tokens = max(256, int(max_output_tokens))
        self.max_reply_len = max(80, int(max_reply_len))
        self.max_tool_rounds = max(0, int(max_tool_rounds))
        self._usage_file = Path(usage_file) if usage_file else None
        self.tenant_id = tenant_id
        self._opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=build_tls_context()),
            RejectRedirects(),
        )
        self._lock = threading.Lock()
        self.usage = (
            ArkUsage.load_file(self._usage_file, tenant_id=tenant_id)
            if self._usage_file is not None
            else ArkUsage(tenant_id=tenant_id)
        )

    def _get_api_key(self) -> str:
        return load_ark_api_key(self._api_key, self._api_key_file)

    def _post_chat_completions(
        self,
        payload: Dict[str, Any],
        *,
        model: str,
        category: str,
        phase: str,
        deadline: float,
    ) -> Dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            raise GenerationTimeout("ark_request_timeout")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._get_api_key()}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        resp_data: Dict[str, Any] = {}
        try:
            with self._opener.open(req, timeout=min(self.timeout, remaining)) as resp:
                resp_data = json.load(resp)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:240]
            except Exception:
                pass
            self._record_usage(model=model, category=category, phase=phase, usage={}, request_bytes=len(body))
            raise DecisionError(f"ark_http_error_{exc.code}: {err_body}") from None
        except TimeoutError:
            self._record_usage(model=model, category=category, phase=phase, usage={}, request_bytes=len(body))
            raise GenerationTimeout("ark_request_timeout") from None
        except (OSError, ValueError, http.client.HTTPException) as exc:
            self._record_usage(model=model, category=category, phase=phase, usage={}, request_bytes=len(body))
            raise DecisionError(f"ark_transport_error: {exc}") from None

        usage = resp_data.get("usage") if isinstance(resp_data, dict) else {}
        self._record_usage(model=model, category=category, phase=phase, usage=usage, request_bytes=len(body))
        if not isinstance(resp_data, dict):
            raise DecisionError("ark_non_object_response")
        return resp_data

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

    @staticmethod
    def _build_user_content(prompt: str, media: Optional[Sequence[Dict[str, Any]]] = None) -> Any:
        safe_prompt, _ = redact_pii(prompt)
        image_parts: List[Dict[str, Any]] = []
        for item in media or ():
            if not isinstance(item, dict):
                continue
            mime = str(item.get("mime_type") or "image/jpeg")
            if item.get("data_b64"):
                image_parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{item['data_b64']}"},
                })
            for frame_b64 in item.get("frames_b64") or ():
                if isinstance(frame_b64, str) and frame_b64:
                    image_parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"},
                    })
        if not image_parts:
            return safe_prompt
        return [{"type": "text", "text": safe_prompt}] + image_parts[:4]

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
        deadline = time.monotonic() + self.timeout
        model = self.main_model
        reply_limit = max_reply_len if max_reply_len is not None else self.max_reply_len
        schema = OWNER_DM_SCHEMA if allow_tuning_ops else BIZ_REPLY_SCHEMA
        norm_tools = _normalize_tools(tools) if tool_executor is not None else []

        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": self._build_user_content(prompt, media)})

        tool_calls_made = 0
        stall_retried = False
        validation_retried = False

        for round_idx in range(self.max_tool_rounds + 3):
            phase = "initial" if round_idx == 0 else "tool_round"
            payload: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": self.max_output_tokens,
                "temperature": 0.35 if allow_tuning_ops else 0.55,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "owner_dm_decision" if allow_tuning_ops else "biz_reply_decision",
                        "schema": schema,
                    },
                },
            }
            if self.thinking_mode == "disabled" and "volces.com" in self.base_url.lower():
                payload["thinking"] = {"type": "disabled"}
            elif self.thinking_mode in ("low", "medium", "high"):
                payload["reasoning_effort"] = self.thinking_mode
            if norm_tools and tool_calls_made < self.max_tool_rounds:
                payload["tools"] = norm_tools
                payload["tool_choice"] = "auto"

            resp = self._post_chat_completions(
                payload,
                model=model,
                category=category,
                phase=phase,
                deadline=deadline,
            )
            choices = resp.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise DecisionError("ark_empty_choices")
            msg = choices[0].get("message") or {}
            tool_calls = msg.get("tool_calls") or []

            if tool_calls and norm_tools and tool_executor is not None and tool_calls_made < self.max_tool_rounds:
                messages.append({
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                })
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    t_name = str(fn.get("name") or "").strip()
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (ValueError, TypeError):
                        parsed_args = {}
                    try:
                        tool_res = tool_executor(t_name, parsed_args)
                    except Exception as exc:
                        tool_res = {"ok": False, "error": str(exc)[:160]}
                    safe_res, _ = redact_structure(tool_res)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{tool_calls_made}"),
                        "name": t_name,
                        "content": json.dumps(safe_res, ensure_ascii=False),
                    })
                tool_calls_made += 1
                continue

            raw_text = _strip_json_fences(str(msg.get("content") or ""))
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
                messages.append({"role": "assistant", "content": str(msg.get("content") or "")})
                messages.append({
                    "role": "user",
                    "content": f"上一次输出未通过 JSON 校验（{exc}），请严格按 Schema 仅输出合法 JSON。",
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
                        "请立刻调用 `search_product_catalog` 工具查清商品价格/库存/尺码，"
                        "再直接给出完整答复。"
                    ),
                })
                continue

            return decision

        raise DecisionError("ark_max_rounds_exceeded")
