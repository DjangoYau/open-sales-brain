"""Unit tests for Open Sales Brain config, schema, `@register_tool`, CRM memory, PII, and ArkEngine."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from open_pilot.catalog import ProductCatalog, ToolRegistry, execute_biz_tool, register_tool
from open_pilot.config import BrainConfig, BrainConfigError, validate_brain_config
from open_pilot.engine_ark import ArkEngine
from open_pilot.memory import (
    CrmMemoryStore,
    apply_owner_tuning_ops,
    parse_owner_friend_command,
    parse_owner_handoff_command,
    parse_quick_owner_catalog_command,
)
from open_pilot.privacy import redact_pii
from open_pilot.schema import DecisionError, validate_decision

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubOpener:
    def __init__(self, responses):
        self._responses = list(responses)

    def open(self, req, timeout=10):
        item = self._responses.pop(0)

        class _Resp:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *a):
                return False

            def read(self_inner):
                return json.dumps(item).encode("utf-8")

        return _Resp()


class CoreBrainTests(unittest.TestCase):
    def test_config_validation_and_asset_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            assets.mkdir()
            (assets / "ok.jpg").write_bytes(b"img")

            cfg = BrainConfig(
                tenant_id="store-01",
                store_name="测试旗舰店",
                channel_mode="twin",
                assets_dir=assets,
            )
            validate_brain_config(cfg)
            self.assertEqual(cfg.safe_asset_path("ok.jpg"), (assets / "ok.jpg").resolve())
            with self.assertRaises(BrainConfigError):
                cfg.safe_asset_path("../outside.jpg")

            with self.assertRaises(BrainConfigError):
                validate_brain_config(BrainConfig(tenant_id="store-01", store_name="店", channel_mode="tunnel"))

    def test_custom_register_tool_decorator_and_catalog_sizing(self) -> None:
        reg = ToolRegistry()

        @register_tool(
            name="lookup_express",
            description="查询顺丰物流",
            parameters={"type": "object", "properties": {"order_no": {"type": "string"}}, "required": ["order_no"]},
            registry=reg,
        )
        def _lookup_express(args, ctx):
            return {"ok": True, "order_no": args["order_no"], "tenant": ctx.get("tenant_id"), "state": "顺丰派送中"}

        cat = ProductCatalog(REPO_ROOT / "templates" / "catalog.apparel.json")
        res_dress = execute_biz_tool(
            "search_product_catalog",
            {"query": "真丝连衣裙", "height_cm": 168, "weight_kg": 54},
            catalog=cat,
            registry=reg,
        )
        self.assertEqual(res_dress["items"][0]["size_recommendation"]["recommended_size"], "M")

        res_custom = execute_biz_tool(
            "lookup_express",
            {"order_no": "SF123456"},
            catalog=cat,
            registry=reg,
            tool_context={"tenant_id": "t-demo"},
        )
        self.assertEqual(res_custom["state"], "顺丰派送中")
        self.assertEqual(res_custom["tenant"], "t-demo")

    def test_crm_memory_owner_parsers_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = CrmMemoryStore(Path(tmp) / "crm.json")
            mem.update_customer("conv_a1b2c3", {"height_cm": 165, "weight_kg": 50, "stage": "quoting"}, display_name="林女士")
            self.assertEqual(mem.resolve_customer_ref("林女士"), "conv_a1b2c3")

            self.assertEqual(parse_owner_handoff_command("暂停接客 林女士"), ("pause", "林女士"))
            self.assertEqual(parse_owner_friend_command("通过 1", has_pending=True), ("accept", "1"))
            stock_op = parse_quick_owner_catalog_command("把黑盘水鬼改成售罄，预订等3天")
            self.assertEqual(stock_op["stock_status"], "preorder")

            apply_owner_tuning_ops([{"op": "add_rule", "rule": "满1000顺丰包邮"}], memory=mem)
            self.assertIn("满1000顺丰包邮", mem.render_store_rules_prompt())
            self.assertTrue(mem.rollback())
            self.assertEqual(mem.render_store_rules_prompt(), "")

    def test_pii_redaction_and_schema_validation(self) -> None:
        redacted, cats = redact_pii("我的手机是 13812345678，住北京市朝阳区建国路88号院2号楼1201室")
        self.assertIn("phone", cats)
        self.assertIn("address", cats)
        self.assertNotIn("13812345678", redacted)

        dec = validate_decision('{"action":"reply","text":"您好，现货2680元","crm_updates":{"stage":"quoting"}}')
        self.assertEqual(dec["crm_updates"]["stage"], "quoting")
        with self.assertRaises(DecisionError):
            validate_decision('{"action":"reply","text":"<think>leak</think>"}')

    def test_ark_engine_stall_promise_auto_rescue(self) -> None:
        responses = [
            {"choices": [{"message": {"content": '{"action":"reply","text":"稍等我帮您查一下库存"}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 8}},
            {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{"id": "c1", "function": {"name": "search_product_catalog", "arguments": '{"query":"黑盘水鬼"}'}}],
                    }
                }],
                "usage": {"prompt_tokens": 15, "completion_tokens": 10},
            },
            {"choices": [{"message": {"content": '{"action":"reply","text":"黑盘水鬼现货零售价2680元"}'}}], "usage": {"prompt_tokens": 25, "completion_tokens": 12}},
        ]
        eng = ArkEngine(api_key="test-key", opener=_StubOpener(responses))
        calls = []

        def _exec(name, args):
            calls.append(name)
            return {"ok": True, "items": [{"retail_price": 2680}]}

        dec = eng.generate(
            "黑盘水鬼有货吗",
            tools=[{"name": "search_product_catalog", "description": "查商品"}],
            tool_executor=_exec,
        )
        self.assertEqual(calls, ["search_product_catalog"])
        self.assertIn("2680", dec["text"])


if __name__ == "__main__":
    unittest.main()
