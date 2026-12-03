"""Unit tests for universal multi-provider LLM auto-detection, 4 wire protocols, and HTTP 400 self-healing."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from open_pilot.config import load_brain_config
from open_pilot.engine_llm import UniversalLLMEngine, resolve_llm_endpoint


class _RecordingOpener:
    """Mock urllib opener supporting scripted JSON dicts and `HTTPError` responses."""

    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.requests = []

    def open(self, req, timeout=10):
        body = json.loads(req.data.decode("utf-8")) if req.data else {}
        headers = {k.lower(): v for k, v in req.header_items()}
        self.requests.append({"url": req.full_url, "headers": headers, "body": body})
        item = self._scripted.pop(0)
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], int):
            code, err_text = item
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                "Bad Request",
                hdrs=None,
                fp=io.BytesIO(err_text.encode("utf-8")),
            )

        class _Resp:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *a):
                return False

            def read(self_inner):
                return json.dumps(item).encode("utf-8")

        return _Resp()


class UniversalLLMEngineTests(unittest.TestCase):
    def test_auto_detection_across_major_providers_and_relays(self) -> None:
        # 1. OpenAI official key -> openai_chat + system proxy
        ep_oa = resolve_llm_endpoint(env={"OPENAI_API_KEY": "sk-proj-abc123"})
        self.assertEqual((ep_oa.provider, ep_oa.protocol, ep_oa.main_model, ep_oa.proxy_route), ("openai", "openai_chat", "gpt-4o", "system"))

        # 2. Anthropic official key -> anthropic /v1/messages + system proxy
        ep_ant = resolve_llm_endpoint(env={"ANTHROPIC_API_KEY": "sk-ant-api03-xyz"})
        self.assertEqual((ep_ant.provider, ep_ant.protocol, ep_ant.main_model, ep_ant.proxy_route), ("anthropic", "anthropic", "claude-sonnet-4-5", "system"))

        # 3. Claude Code custom relay (ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL)
        ep_crelay = resolve_llm_endpoint(
            env={"ANTHROPIC_AUTH_TOKEN": "sk-relay-999", "ANTHROPIC_BASE_URL": "https://relay.example.com/api"}
        )
        self.assertEqual((ep_crelay.protocol, ep_crelay.base_url), ("anthropic", "https://relay.example.com/api"))

        # 4. Google Gemini key -> gemini + system proxy
        ep_gem = resolve_llm_endpoint(env={"GEMINI_API_KEY": "AIzaSyTestKey123456789"})
        self.assertEqual((ep_gem.provider, ep_gem.protocol, ep_gem.main_model), ("gemini", "gemini", "gemini-2.5-flash"))

        # 5. Domestic DeepSeek & Qwen -> China-direct (bypass proxy)
        ep_ds = resolve_llm_endpoint(env={"DEEPSEEK_API_KEY": "sk-ds-123"})
        self.assertEqual((ep_ds.provider, ep_ds.protocol, ep_ds.proxy_route), ("deepseek", "openai_chat", "direct"))
        ep_qw = resolve_llm_endpoint(env={"DASHSCOPE_API_KEY": "sk-qw-123"})
        self.assertEqual((ep_qw.provider, ep_qw.main_model, ep_qw.proxy_route), ("qwen", "qwen-vl-max", "direct"))

        # 6. OneAPI root URL normalization (auto-appends /v1 and keeps openai_chat even with sk- key)
        ep_oneapi = resolve_llm_endpoint(
            env={"LLM_API_KEY": "sk-oneapi-token", "LLM_BASE_URL": "https://oneapi.example.org", "LLM_MODEL": "claude-sonnet-4-5"}
        )
        self.assertEqual((ep_oneapi.protocol, ep_oneapi.base_url, ep_oneapi.main_model), ("openai_chat", "https://oneapi.example.org/v1", "claude-sonnet-4-5"))

    def test_legacy_ark_template_config_auto_switches_when_non_ark_env_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "legacy.json"
            cfg_path.write_text(
                json.dumps({
                    "tenant_id": "store-legacy",
                    "store_name": "测试店",
                    "ark": {
                        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                        "main_model": "doubao-seed-2-1-pro-260915",
                    },
                }),
                encoding="utf-8",
            )
            clean_env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and not k.endswith("_AUTH_TOKEN")}
            clean_env["ANTHROPIC_API_KEY"] = "sk-ant-live-key"
            with mock.patch.dict(os.environ, clean_env, clear=True):
                cfg = load_brain_config(cfg_path)
                summary = cfg.resolve_llm_summary()
                self.assertEqual(summary["provider"], "anthropic")
                self.assertEqual(summary["protocol"], "anthropic")
                self.assertEqual(summary["model"], "claude-sonnet-4-5")

    def test_anthropic_messages_multimodal_and_tool_use_roundtrip(self) -> None:
        opener = _RecordingOpener([
            {
                "content": [
                    {"type": "tool_use", "id": "toolu_01", "name": "search_product_catalog", "input": {"query": "水鬼"}},
                ],
                "usage": {"input_tokens": 40, "output_tokens": 12},
            },
            {
                "content": [
                    {"type": "text", "text": '{"action":"reply","text":"黑盘水鬼现货零售价2680元"}'},
                ],
                "usage": {"input_tokens": 60, "output_tokens": 18},
            },
        ])
        eng = UniversalLLMEngine(
            provider="anthropic",
            api_key="sk-ant-test",
            base_url="https://claude-relay.example.com/api",
            opener=opener,
        )
        dec = eng.generate(
            "这款多少钱",
            system="你是顾问",
            media=[{"mime_type": "image/jpeg", "data_b64": "QUJD"}],
            tools=[{"name": "search_product_catalog", "description": "查商品"}],
            tool_executor=lambda name, args: {"retail_price": 2680},
        )
        self.assertEqual(dec["text"], "黑盘水鬼现货零售价2680元")
        self.assertEqual(opener.requests[0]["url"], "https://claude-relay.example.com/api/v1/messages")
        self.assertIn("authorization", opener.requests[0]["headers"])
        self.assertEqual(opener.requests[0]["headers"]["x-api-key"], "sk-ant-test")
        self.assertEqual(opener.requests[1]["body"]["messages"][-1]["content"][0]["type"], "tool_result")

    def test_gemini_generate_content_preserves_thought_signature_on_tool_call(self) -> None:
        opener = _RecordingOpener([
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{
                            "functionCall": {"name": "search_product_catalog", "args": {"query": "连衣裙"}},
                            "thoughtSignature": "sig_opaque_xyz",
                        }],
                    }
                }],
                "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 10, "thoughtsTokenCount": 5},
            },
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{"text": '{"action":"reply","text":"真丝连衣裙现货1280元"}'}],
                    }
                }],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 15},
            },
        ])
        eng = UniversalLLMEngine(provider="gemini", api_key="AIzaTest", opener=opener)
        dec = eng.generate(
            "连衣裙多少钱",
            system="你是顾问",
            tools=[{"name": "search_product_catalog", "description": "查商品"}],
            tool_executor=lambda name, args: {"retail_price": 1280},
        )
        self.assertIn("1280", dec["text"])
        model_turn = opener.requests[1]["body"]["contents"][1]
        self.assertEqual(model_turn["parts"][0]["thoughtSignature"], "sig_opaque_xyz")

    def test_openai_chat_self_heals_to_responses_api_and_handles_param_quirks(self) -> None:
        # Case A: Model on `/chat/completions` demands `/v1/responses` (e.g., Codex model)
        opener_codex = _RecordingOpener([
            (400, '{"error":{"message":"This model is only supported in v1/responses and not in v1/chat/completions."}}'),
            {
                "output": [
                    {"type": "function_call", "call_id": "fc_1", "name": "search_product_catalog", "arguments": '{"query":"表"}'},
                ],
                "usage": {"input_tokens": 20, "output_tokens": 8},
            },
            {
                "output_text": '{"action":"reply","text":"这款腕表零售价2680元"}',
                "usage": {"input_tokens": 35, "output_tokens": 12},
            },
        ])
        eng_codex = UniversalLLMEngine(provider="openai", api_key="sk-proj-test", main_model="gpt-5", opener=opener_codex)
        dec_codex = eng_codex.generate(
            "这款表多少钱",
            tools=[{"name": "search_product_catalog", "description": "查商品"}],
            tool_executor=lambda n, a: {"retail_price": 2680},
        )
        self.assertIn("2680", dec_codex["text"])
        self.assertTrue(opener_codex.requests[1]["url"].endswith("/v1/responses"))

        # Case B: Text-only model (`deepseek-chat`) self-heals when customer sends image + rejects response_format
        opener_ds = _RecordingOpener([
            (400, '{"error":{"message":"unknown variant `image_url`, expected `text`"}}'),
            (400, '{"error":{"message":"response_format type json_object is not supported"}}'),
            {"choices": [{"message": {"content": '```json\n{"action":"reply","text":"您方便发下款号文字吗？我马上帮您查！"}\n```'}}]},
        ])
        eng_ds = UniversalLLMEngine(provider="deepseek", api_key="sk-ds-test", opener=opener_ds)
        dec_ds = eng_ds.generate(
            "多少钱",
            media=[{"mime_type": "image/jpeg", "data_b64": "QUJD"}],
        )
        self.assertIn("款号", dec_ds["text"])
        self.assertIsInstance(opener_ds.requests[1]["body"]["messages"][-1]["content"], str)
        self.assertNotIn("response_format", opener_ds.requests[2]["body"])


if __name__ == "__main__":
    unittest.main()
