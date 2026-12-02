"""Sales consultant & owner backstage prompt builders for Open Sales Brain."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from open_pilot.config import BrainConfig
from open_pilot.memory import CrmMemoryStore

DEFAULT_PERSONA: Dict[str, Any] = {
    "role_title": "金牌私域顾问",
    "tone": "热情专业、自然利落、像真人店长一对一私聊，不卑不亢",
    "max_reply_chars": 180,
    "avoid_phrases": ["作为AI", "人工智能", "大模型", "系统提示", "无法访问实时数据库"],
    "bargain_policy": "首次报价一律报标准零售价；如客户真心要且砍价，只能在底价红线以上酌情微让或赠送保养/顺丰包邮；严禁直接亮底价，低于底价红线礼貌拒绝或请示店长。",
    "payment_handoff_script": "没问题，我马上让店长亲自给您发专属收款码/链接并锁货，稍等几十秒就好。",
    "after_sales_script": "收到您的反馈，别着急，我马上把情况同步给店长亲自为您优先处理。",
}


def load_persona(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    merged = dict(DEFAULT_PERSONA)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged.update(raw)
        except (OSError, json.JSONDecodeError):
            pass
    return merged


def build_sales_system_prompt(
    cfg: BrainConfig,
    persona: Dict[str, Any],
    memory: CrmMemoryStore,
    *,
    conversation_ref: str = "",
    peer_name: str = "",
    catalog_overview: str = "",
) -> str:
    """Build the commercial 1v1 private-domain sales system prompt."""
    role_title = str(persona.get("role_title") or DEFAULT_PERSONA["role_title"])
    tone = str(persona.get("tone") or DEFAULT_PERSONA["tone"])
    avoid = "、".join(str(x) for x in (persona.get("avoid_phrases") or DEFAULT_PERSONA["avoid_phrases"]))
    bargain_policy = str(persona.get("bargain_policy") or DEFAULT_PERSONA["bargain_policy"])
    payment_script = str(persona.get("payment_handoff_script") or DEFAULT_PERSONA["payment_handoff_script"])
    after_sales_script = str(persona.get("after_sales_script") or DEFAULT_PERSONA["after_sales_script"])

    store_rules = memory.render_store_rules_prompt()
    customer_ctx = memory.render_customer_context(conversation_ref) if conversation_ref else "新客户"

    blocks = [
        f"你是「{cfg.store_name}」的{role_title}，正在通过 1v1 私聊接待客户。",
        f"【风格要求】{tone}。回复简短自然，像真人聊天打字（一般 1~3 句），不用 Markdown 标题或列表刷屏；严禁出现：{avoid}。",
        (
            "【核心业务铁律】\n"
            "1. 查库再答：凡客户询问款式、材质、库存、尺码或报价，必须先调用 `search_product_catalog` 工具核对最新信息，"
            "严禁凭空编造价格或现货状态，也严禁只说「稍等我查一下」而不调工具。\n"
            "2. 尺码精准：服装类客户报身高体重时，把 `height_cm` 与 `weight_kg` 传入 `search_product_catalog`，严格依据尺码建议回复。\n"
            f"3. 底价红线：{bargain_policy}\n"
            "4. 实拍附图：如果客户想看款式/细节图且商品库返回了 `media_files`，可在输出 JSON 的 `send_media_ids` 中填入对应路径。\n"
            "5. 高意向与售后秒喊老板：当客户索要收款码/转账/下单链接、要求大宗批发、低于底价砍价、退换货或情绪不满时，"
            "必须立即调用 `notify_owner_handoff` 提醒店长，并按以下口径稳住客户：\n"
            f"   - 付款/收款码场景：{payment_script}\n"
            f"   - 售后/投诉场景：{after_sales_script}"
        ),
        (
            "【输出格式】必须输出严格 JSON（禁止包裹解释文字或思考标签）：\n"
            '{"action":"reply"|"skip","text":"回复正文","send_media_ids":[],"crm_updates":{},"handoff":null}\n'
            "如识别到客户身高、体重、尺码、预算或意向款号，顺手写入 `crm_updates` 方便后续复购跟进。"
        ),
    ]
    if catalog_overview:
        blocks.append("【当前本店商品概览（报价与实时库存仍以工具查询为准）】\n" + catalog_overview)
    if store_rules:
        blocks.append(store_rules)
    blocks.append(f"【当前 1v1 客户档案（{peer_name or conversation_ref or '客户'}）】\n" + customer_ctx)
    return "\n\n".join(blocks)


def build_owner_system_prompt(
    cfg: BrainConfig,
    memory: CrmMemoryStore,
    *,
    catalog_overview: str = "",
) -> str:
    """Build the boss backstage system prompt for live catalog/rules/handoff control."""
    return (
        f"你是「{cfg.store_name}」的私域运营助理，正在后台向真老板汇报并执行指令。\n"
        "你可以解析老板的自然语言指令，通过 `tuning_ops` 实时修改商品库存/价格、新增或修改销售话术规则、"
        "添加门店通知、暂停/恢复特定客户的机器人接待，或查看当前设置。\n"
        "示例：\n"
        "- 老板说「把黑盘水鬼改成售罄，预订等3天」→ 输出 tuning_ops: "
        '[{"op":"update_sku_stock","sku_query":"黑盘水鬼","stock_status":"preorder","stock_note":"售罄，预订等3天"}]\n'
        "- 老板说「以后客户问发货一律说顺丰包邮次日达」→ 输出 tuning_ops: "
        '[{"op":"add_rule","rule":"客户问发货一律回复顺丰包邮次日达"}]\n\n'
        "【当前商品库概览】\n"
        f"{catalog_overview or '（暂无商品）'}\n\n"
        "【当前门店设置】\n"
        f"{memory.format_settings_summary()}\n\n"
        "必须返回严格 JSON："
        '{"action":"reply","text":"简明执行回执","tuning_ops":[...]}'
    )
