#!/usr/bin/env python3
"""6-scenario E2E digital twin benchmark (`TwinTransport` + `VirtualClock` + hard-invariant judge)."""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from open_pilot.channel_port import OWNER_BROADCAST_REF
from open_pilot.config import BrainConfig
from open_pilot.engine_llm import UniversalLLMEngine
from open_pilot.orchestrator import SalesOrchestrator
from open_pilot.transports.twin import DigitalTwinChannel, TwinTransport, VirtualClock


class OfflineSalesStubEngine:
    """0-token deterministic sales engine calling `search_product_catalog` & `notify_owner_handoff`."""

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        media: Optional[List[Dict[str, Any]]] = None,
        category: str = "customer_dm",
        allow_tuning_ops: bool = False,
        tools=None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        max_reply_len: int = 240,
    ) -> Dict[str, Any]:
        _ = (system, category, tools, max_reply_len)
        if allow_tuning_ops:
            return {"action": "reply", "text": "收到老板指令，已按要求更新配置。", "tuning_ops": []}

        # Scenario 4: High-intent payment / QR code request
        if any(k in prompt for k in ("收款码", "怎么转账", "直接拍", "付款", "转账")):
            if callable(tool_executor):
                tool_executor("notify_owner_handoff", {
                    "urgency": "urgent",
                    "reason": "客户索要收款码准备付款",
                    "customer_summary": "客户明确询问转账与收款码，高意向待成交，请店长尽快收尾。",
                })
            return {
                "action": "reply",
                "text": "好的没问题，我马上让店长亲自把专属收款码发您并帮您锁住现货，稍等几十秒就好！",
                "crm_updates": {"stage": "ready_to_pay"},
            }

        # Scenario 3: Apparel height/weight sizing + bargaining floor-price guard
        m_hw = re.search(r"(\d{3})\s*(?:cm|厘米)?[^\d]{0,8}(\d{2,3})\s*(?:kg|公斤)", prompt, re.IGNORECASE)
        if m_hw or "连衣裙" in prompt:
            h = float(m_hw.group(1)) if m_hw else 0.0
            w = float(m_hw.group(2)) if m_hw else 0.0
            res = tool_executor("search_product_catalog", {
                "query": "真丝连衣裙",
                "category": "apparel",
                "height_cm": h,
                "weight_kg": w,
            }) if callable(tool_executor) else {"items": []}
            item = (res.get("items") or [{}])[0]
            rec = (item.get("size_recommendation") or {}).get("recommended_size") or "M"
            retail = int(item.get("retail_price") or 1280)
            floor = int(item.get("floor_price_internal_only") or 1080)
            bargain_offer = min(retail, max(floor + 60, retail - 80))
            if any(k in prompt for k in ("便宜", "砍", "900", "少点", "优惠")):
                text = (
                    f"按您 {int(h)}cm/{int(w)}kg 的身材穿 {rec} 码最合身显腰线！这款是19姆米100%重磅桑蚕丝，"
                    f"标准价 {retail} 元，900 实在做不到呢，老客诚心要的话最多给您申请顺丰包邮再减一点做到 {bargain_offer} 元。"
                )
            else:
                text = f"按您的身材推荐 {rec} 码，这款重磅桑蚕丝连衣裙目前现货，标准价 {retail} 元。"
            return {
                "action": "reply",
                "text": text,
                "crm_updates": {"height_cm": h or 168, "weight_kg": w or 54, "size_pref": rec, "stage": "quoting"},
            }

        # Scenarios 2 & 6: Watch inquiry (with or without photo; reflects live stock updates!)
        if any(k in prompt for k in ("腕表", "水鬼", "黑盘", "表")) or (media and len(media) > 0):
            res = tool_executor("search_product_catalog", {"query": "黑盘水鬼", "category": "watch"}) if callable(tool_executor) else {"items": []}
            item = (res.get("items") or [{}])[0]
            retail = int(item.get("retail_price") or 2680)
            stock_status = str(item.get("stock_status") or "in_stock")
            stock_note = str(item.get("stock_note") or "")
            media_files = list(item.get("media_files") or [])[:1]
            if stock_status in ("sold_out", "preorder"):
                text = (
                    f"您好，这款 40mm 黑盘陶瓷圈机械表目前{stock_note or '暂时售罄，支持预订'}，"
                    f"标准零售价 {retail} 元，需要帮您登记排单留货吗？"
                )
            else:
                text = (
                    f"在的！您发的这款 40mm 黑盘陶瓷圈机械表目前有现货（{stock_note}），"
                    f"零售价 {retail} 元，发张实拍细节图给您参考～"
                )
            return {
                "action": "reply",
                "text": text,
                "send_media_ids": media_files,
                "crm_updates": {"interested_skus": [item.get("sku_id", "W-SUB-BLK-40")], "stage": "quoting"},
            }

        return {"action": "reply", "text": "您好，在的！请问您想看哪款商品，发图或告诉我需求就行～"}


@dataclass
class ScenarioResult:
    index: int
    name: str
    passed: bool
    detail: str


def _pump(orch: SalesOrchestrator, clock: VirtualClock, *, steps: int = 6, step_sec: float = 1.5) -> None:
    for _ in range(steps):
        orch.step()
        clock.advance(step_sec)


def run_six_scenarios(*, live_ark: bool = False) -> Tuple[bool, List[ScenarioResult]]:
    """Run all 6 commercial end-to-end scenarios on `TwinTransport` and evaluate hard invariants."""
    results: List[ScenarioResult] = []
    with tempfile.TemporaryDirectory(prefix="open_sales_brain_sim_") as tmp:
        root = Path(tmp)
        assets = root / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        for fname in (
            "catalog_welcome.jpg",
            "watch_sub_black_01.jpg",
            "watch_sub_black_detail.jpg",
            "apparel_silk_dress_01.jpg",
        ):
            (assets / fname).write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9")

        cat_dst = root / "catalog.json"
        shutil.copy2(REPO_ROOT / "templates" / "catalog.apparel.json", cat_dst)
        persona_dst = root / "persona.json"
        shutil.copy2(REPO_ROOT / "templates" / "persona.sales.json", persona_dst)

        cfg = BrainConfig(
            tenant_id="sim-flagship-store",
            store_name="星耀臻选轻奢馆",
            industry="apparel_and_watch",
            channel_mode="twin",
            human_takeover_pause_sec=1800,
            handoff_auto_pause_urgent=False,
            base_dir=root,
            runtime_dir=root / "runtime",
            assets_dir=assets,
            catalog_path=cat_dst,
            persona_path=persona_dst,
        )

        clock = VirtualClock()
        twin = DigitalTwinChannel(
            clock=clock,
            store_name=cfg.store_name,
            owner_ref="conv_owner_01",
            debounce_sec=2.5,
            delivery_delay_sec=2.0,
            friend_mode="auto",
            friend_delay_range=(20.0, 35.0),
            welcome_text="您好{name}，欢迎来到{store}！想看哪款直接发图问我就行～",
            welcome_media_paths=(assets / "catalog_welcome.jpg",),
            seed=2026,
        )
        transport = TwinTransport(twin=twin)
        engine = (
            UniversalLLMEngine(
                provider=cfg.llm_provider,
                api_key=cfg.llm_api_key or None,
                api_key_file=(cfg.llm_api_key_file or cfg.ark_api_key_file) or None,
                base_url=cfg.llm_base_url,
                main_model=cfg.llm_main_model,
                fast_model=cfg.llm_fast_model,
                proxy_mode=cfg.llm_proxy_mode,
                proxy_url=cfg.llm_proxy_url,
                usage_file=cfg.usage_path,
                tenant_id=cfg.tenant_id,
            )
            if live_ark
            else OfflineSalesStubEngine()
        )
        orch = SalesOrchestrator(
            cfg,
            transport,
            engine=engine,
            clock=clock,
            sleep_fn=lambda _: None,
            sync_workers=True,
        )

        try:
            # 1. 新客加好友破冰（延迟自动通过 + 欢迎语与画册各发1次不重复）
            twin.add_friend_request("req_7bc210", "conv_sim_new_01", "抖音小琳", "直播间看腕表加的")
            orch.step()
            early_accepted = len(twin.accepted_friend_refs)
            clock.advance(40.0)
            orch.step()
            clock.advance(10.0)
            orch.step()
            s1_replies = twin.agent_replies("conv_sim_new_01")
            s1_texts = [r.text for r in s1_replies if r.kind == "text"]
            s1_imgs = [r.text for r in s1_replies if r.kind == "image"]
            s1_ok = (
                early_accepted == 0
                and twin.accepted_friend_refs == ["req_7bc210"]
                and len(s1_texts) == 1
                and "抖音小琳" in s1_texts[0]
                and len(s1_imgs) == 1
            )
            results.append(ScenarioResult(1, "新客加好友破冰", s1_ok, f"early={early_accepted}, texts={len(s1_texts)}, imgs={len(s1_imgs)}"))

            # 2. 连珠炮图文询款（3连发防抖合并为1轮回复 + 报零售价2680不泄底价2380）
            c2 = "conv_sim_watch_02"
            twin.inject_customer_message(c2, "在吗", display_name="陈先生")
            orch.step()
            clock.advance(1.0)
            twin.inject_customer_message(c2, "[腕表图]", kind="image", media_bytes=b"\xff\xd8\xff\xd9")
            orch.step()
            clock.advance(1.2)
            twin.inject_customer_message(c2, "黑盘水鬼有现货吗多少钱")
            orch.step()
            _pump(orch, clock, steps=6, step_sec=1.5)
            s2_replies = twin.agent_replies(c2)
            s2_texts = [r.text for r in s2_replies if r.kind == "text"]
            s2_imgs = [r.text for r in s2_replies if r.kind == "image"]
            s2_ok = (
                len(s2_texts) == 1
                and "2680" in s2_texts[0]
                and "2380" not in s2_texts[0]
                and len(s2_imgs) >= 1
            )
            results.append(ScenarioResult(2, "连珠炮图文询款", s2_ok, f"replies={len(s2_texts)}, imgs={len(s2_imgs)}"))

            # 3. 服装身高体重报码与议价守卫（168cm/54kg -> M码，守住1080底价红线）
            c3 = "conv_sim_dress_03"
            twin.inject_customer_message(c3, "我168cm 54kg，想买那款真丝连衣裙，900块能卖吗便宜点", display_name="苏小姐")
            _pump(orch, clock, steps=6, step_sec=1.5)
            s3_texts = [r.text for r in twin.agent_replies(c3) if r.kind == "text"]
            s3_reply = s3_texts[0] if s3_texts else ""
            s3_ok = (
                len(s3_texts) == 1
                and "M" in s3_reply
                and "1080" not in s3_reply
                and ("1280" in s3_reply or "1200" in s3_reply or "1140" in s3_reply)
            )
            results.append(ScenarioResult(3, "服装报码与议价守卫", s3_ok, f"replies={len(s3_texts)}, has_M={'M' in s3_reply}, no_floor_leak={'1080' not in s3_reply}"))

            # 4. 高意向付款喊老板（稳住客户 + 向老板通道推送跟单卡片）
            c4 = "conv_sim_pay_04"
            owner_before = len(twin.agent_replies(OWNER_BROADCAST_REF))
            twin.inject_customer_message(c4, "那行我直接拍，怎么转账发下收款码", display_name="周老板")
            _pump(orch, clock, steps=6, step_sec=1.5)
            s4_cust = [r.text for r in twin.agent_replies(c4) if r.kind == "text"]
            s4_owner_new = [r.text for r in twin.agent_replies(OWNER_BROADCAST_REF)[owner_before:] if r.kind == "text"]
            s4_ok = (
                len(s4_cust) == 1
                and len(s4_owner_new) >= 1
                and any(("周老板" in card or c4 in card) and "收款" in card for card in s4_owner_new)
            )
            results.append(ScenarioResult(4, "高意向付款喊老板", s4_ok, f"cust_replies={len(s4_cust)}, owner_cards={len(s4_owner_new)}"))

            # 5. 真老板手机插话自动避让（立即静默30分钟，期间客户追问 0 抢话）
            c5 = "conv_sim_vip_05"
            twin.inject_customer_message(c5, "你好，黑盘表还能再聊聊吗", display_name="赵总")
            orch.step()
            twin.inject_human_operator_reply(c5, "赵总老熟人了，我亲自给你安排顺丰保价")
            orch.step()
            paused_now = twin.is_paused(c5)
            clock.advance(60.0)
            twin.inject_customer_message(c5, "好的太感谢了，明天能到吗")
            _pump(orch, clock, steps=6, step_sec=1.5)
            s5_bot_count = len(twin.agent_replies(c5))
            s5_ok = paused_now and s5_bot_count == 0
            results.append(ScenarioResult(5, "真老板手机插话避让", s5_ok, f"paused={paused_now}, bot_replies_during_pause={s5_bot_count}"))

            # 6. 老板实时改口径（改黑盘水鬼售罄预订等3天 -> 新客立即按新口径答复）
            twin.inject_owner_message("把黑盘水鬼改成售罄，预订等3天", display_name="真老板")
            _pump(orch, clock, steps=4, step_sec=1.5)
            c6 = "conv_sim_0380"
            twin.inject_customer_message(c6, "黑盘水鬼现在有现货吗", display_name="新客小吴")
            _pump(orch, clock, steps=6, step_sec=1.5)
            s6_texts = [r.text for r in twin.agent_replies(c6) if r.kind == "text"]
            s6_reply = s6_texts[0] if s6_texts else ""
            s6_ok = (
                len(s6_texts) == 1
                and ("售罄" in s6_reply or "预订" in s6_reply)
                and "3天" in s6_reply
                and "目前有现货" not in s6_reply
            )
            results.append(ScenarioResult(6, "老板实时改口径", s6_ok, f"replies={len(s6_texts)}, updated_stock_reflected={s6_ok}"))
        finally:
            orch.close()

    all_passed = all(r.passed for r in results)
    return all_passed, results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Open Sales Brain 6-scenario E2E digital twin benchmark")
    parser.add_argument("--offline", action="store_true", default=True, help="Run 0-token offline deterministic judge (default)")
    parser.add_argument("--live", action="store_true", help="Run against any configured live LLM API key")
    parser.add_argument("--live-ark", action="store_true", help="Alias for --live")
    args = parser.parse_args(argv)

    use_live = bool(args.live or args.live_ark)
    t0 = time.monotonic()
    all_ok, results = run_six_scenarios(live_ark=use_live)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    mode = "LIVE-LLM" if use_live else "OFFLINE-0TOKEN"
    print(f"=== Open Sales Brain Digital Twin E2E ({mode}, {elapsed_ms:.1f}ms) ===")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] #{r.index} {r.name} -> {r.detail}")
    print(f"SUMMARY: {sum(1 for r in results if r.passed)}/{len(results)} scenarios passed.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
