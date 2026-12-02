"""Product catalog search, apparel sizing, floor-price guard, and `@register_tool` extensibility."""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_STOCK_LABELS = {
    "in_stock": "现货可发",
    "low_stock": "少量现货",
    "preorder": "预订排单",
    "sold_out": "暂时售罄",
}

ToolHandler = Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]


class ToolRegistry:
    """Extensible registry allowing external developers to mount custom ERP/logistics tools."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._declarations: Dict[str, Dict[str, Any]] = {}
        self._handlers: Dict[str, ToolHandler] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        if not name or not name.strip():
            raise ValueError("tool name is required")
        clean_name = name.strip()
        decl = {
            "type": "function",
            "function": {
                "name": clean_name,
                "description": description,
                "parameters": parameters,
            },
        }
        with self._lock:
            self._declarations[clean_name] = decl
            self._handlers[clean_name] = handler

    def declarations(self, extra: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._declarations.values())
        if extra:
            items.extend(extra)
        return items

    def execute(
        self,
        name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            fn = self._handlers.get(name)
        if fn is None:
            return None
        return fn(arguments, context or {})


GLOBAL_TOOL_REGISTRY = ToolRegistry()


def register_tool(
    *,
    name: str,
    description: str,
    parameters: Optional[Dict[str, Any]] = None,
    registry: Optional[ToolRegistry] = None,
) -> Callable[[ToolHandler], ToolHandler]:
    """Decorator to register a custom business tool into Open Sales Brain.

    Example:
        @register_tool(
            name="query_shipment_status",
            description="根据订单号查询顺丰物流进度",
            parameters={"type": "object", "properties": {"order_no": {"type": "string"}}, "required": ["order_no"]},
        )
        def query_shipment(args, ctx):
            return {"ok": True, "status": "派送中"}
    """
    target_reg = registry if registry is not None else GLOBAL_TOOL_REGISTRY
    schema = parameters or {"type": "object", "properties": {}}

    def _decorator(func: ToolHandler) -> ToolHandler:
        target_reg.register(name=name, description=description, parameters=schema, handler=func)
        return func

    return _decorator


BUILTIN_TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_product_catalog",
            "description": (
                "检索本店商品库中的款式、材质参数、实时库存、标准零售价、内部底价红线、"
                "服装身高体重尺码对照以及可发送的商品实拍图路径。"
                "凡涉及报价、库存、尺码推荐或商品细节，回复前必须先调用此工具核实。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "商品关键词、款号、别名或卖点（如 黑盘水鬼、真丝连衣裙、风衣、40mm）。",
                    },
                    "category": {
                        "type": "string",
                        "description": "可选品类过滤，如 watch / apparel。",
                    },
                    "height_cm": {
                        "type": "number",
                        "description": "客户身高（厘米），如 168；未知传 0。",
                    },
                    "weight_kg": {
                        "type": "number",
                        "description": "客户体重（公斤），如 54；未知传 0。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notify_owner_handoff",
            "description": (
                "向真老板发送实时跟单提醒卡片。"
                "当客户询问收款码/转账/下单链接、要求大宗批发或低于底价议价、"
                "涉及退换货售后投诉，或遇到商品库之外需要老板拍板的问题时，必须立即调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "urgency": {
                        "type": "string",
                        "enum": ["normal", "high", "urgent"],
                        "description": "紧急度：准备付款/售后投诉用 urgent，议价/批发用 high，普通咨询转交用 normal。",
                    },
                    "reason": {
                        "type": "string",
                        "description": "转交原因简述（20字以内，如 客户索要收款码准备付款）。",
                    },
                    "customer_summary": {
                        "type": "string",
                        "description": "客户当前意向、关注款式、尺码/预算与沟通摘要，方便老板秒接单。",
                    },
                },
                "required": ["urgency", "reason", "customer_summary"],
            },
        },
    },
]


def _normalize_query_tokens(query: str) -> List[str]:
    q = (query or "").strip().lower()
    if not q:
        return []
    tokens: List[str] = [q]
    for part in re.split(r"[\s,，。、/|+]+", q):
        if part and part not in tokens:
            tokens.append(part)
        zh = "".join(re.findall(r"[\u4e00-\u9fa5]+", part))
        if len(zh) >= 2:
            for i in range(len(zh) - 1):
                bg = zh[i:i + 2]
                if bg not in tokens:
                    tokens.append(bg)
    return tokens


def recommend_size(sku: Dict[str, Any], height_cm: float = 0.0, weight_kg: float = 0.0) -> Optional[Dict[str, Any]]:
    """Recommend best apparel size from a SKU's `size_chart` using height (cm) and weight (kg)."""
    chart = sku.get("size_chart")
    if not isinstance(chart, list) or not chart:
        return None
    h = float(height_cm or 0.0)
    w = float(weight_kg or 0.0)
    if h <= 0 and w <= 0:
        return None

    best_row = None
    best_score = float("inf")
    for row in chart:
        if not isinstance(row, dict) or not row.get("size"):
            continue
        penalty = 0.0
        if h > 0:
            h_min = float(row.get("height_min", 0))
            h_max = float(row.get("height_max", 300))
            if h < h_min:
                penalty += (h_min - h) * 2.5
            elif h > h_max:
                penalty += (h - h_max) * 2.5
            else:
                mid_h = (h_min + h_max) / 2.0
                penalty += abs(h - mid_h) * 0.1
        if w > 0:
            w_min = float(row.get("weight_min", 0))
            w_max = float(row.get("weight_max", 300))
            if w < w_min:
                penalty += (w_min - w) * 3.0
            elif w > w_max:
                penalty += (w - w_max) * 3.0
            else:
                mid_w = (w_min + w_max) / 2.0
                penalty += abs(w - mid_w) * 0.15
        if penalty < best_score:
            best_score = penalty
            best_row = row

    if best_row is None:
        return None
    return {
        "recommended_size": str(best_row["size"]),
        "exact_fit": best_score < 2.5,
        "height_range_cm": f"{best_row.get('height_min', '')}-{best_row.get('height_max', '')}",
        "weight_range_kg": f"{best_row.get('weight_min', '')}-{best_row.get('weight_max', '')}",
        "fit_note": str(best_row.get("fit_note") or ""),
    }


class ProductCatalog:
    """Thread-safe local merchant SKU catalog with live boss inventory/price updates."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {"store_notes": [], "products": []}
        self.reload()

    def reload(self) -> None:
        with self._lock:
            if not self.path.is_file():
                self._data = {"store_notes": [], "products": []}
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            if isinstance(raw, dict) and isinstance(raw.get("products"), list):
                self._data = raw
            elif isinstance(raw, list):
                self._data = {"store_notes": [], "products": raw}

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self.path))

    def list_products(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._data.get("products", []) if isinstance(item, dict)]

    def _score_product(self, item: Dict[str, Any], tokens: List[str], category: str) -> float:
        cat = str(item.get("category") or "").lower()
        if category and cat and category.lower() != cat:
            return -1.0
        sku_id = str(item.get("sku_id") or "").lower()
        name = str(item.get("name") or "").lower()
        aliases = [str(a).lower() for a in (item.get("aliases") or []) if isinstance(a, str)]
        highlights = " ".join(str(h).lower() for h in (item.get("highlights") or []))
        specs_blob = json.dumps(item.get("specs") or {}, ensure_ascii=False).lower()
        stock_note = str(item.get("stock_note") or "").lower()

        if not tokens:
            return 1.0

        score = 0.0
        full_q = tokens[0]
        if full_q == sku_id or full_q == name or full_q in aliases:
            score += 50.0
        if full_q in name or any(full_q in a for a in aliases):
            score += 25.0

        for tok in tokens[1:] if len(tokens) > 1 else tokens:
            if not tok:
                continue
            if tok in sku_id:
                score += 12.0
            if tok in name:
                score += 10.0
            if any(tok in a for a in aliases):
                score += 9.0
            if tok in cat:
                score += 4.0
            if tok in highlights or tok in specs_blob or tok in stock_note:
                score += 3.0
        return score

    def search(
        self,
        query: str = "",
        *,
        category: str = "",
        height_cm: float = 0.0,
        weight_kg: float = 0.0,
        limit: int = 5,
    ) -> Dict[str, Any]:
        tokens = _normalize_query_tokens(query)
        with self._lock:
            products = [dict(p) for p in self._data.get("products", []) if isinstance(p, dict)]
            store_notes = list(self._data.get("store_notes") or [])

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for item in products:
            sc = self._score_product(item, tokens, category)
            if sc > 0:
                scored.append((sc, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        matched = [item for _, item in scored[:max(1, int(limit))]]

        results: List[Dict[str, Any]] = []
        for item in matched:
            status = str(item.get("stock_status") or "in_stock")
            entry: Dict[str, Any] = {
                "sku_id": item.get("sku_id", ""),
                "name": item.get("name", ""),
                "category": item.get("category", ""),
                "retail_price": item.get("retail_price"),
                "floor_price_internal_only": item.get("floor_price"),
                "price_policy": (
                    "首轮报价必须报 retail_price；floor_price_internal_only 属于内部底价红线，"
                    "严禁主动向客户透露底价，仅在客户明确议价时在底价之上小幅松口；低于底价必须转老板。"
                ),
                "stock_status": status,
                "stock_label": _STOCK_LABELS.get(status, status),
                "stock_note": item.get("stock_note", ""),
                "highlights": item.get("highlights", []),
                "specs": item.get("specs", {}),
                "media_files": item.get("media_files", []),
            }
            if item.get("size_chart"):
                entry["available_sizes"] = [str(r.get("size")) for r in item["size_chart"] if isinstance(r, dict) and r.get("size")]
                rec = recommend_size(item, height_cm=height_cm, weight_kg=weight_kg)
                if rec:
                    entry["size_recommendation"] = rec
            results.append(entry)

        return {
            "ok": True,
            "query": query,
            "matched_count": len(results),
            "store_notes": store_notes,
            "items": results,
        }

    def update_sku_stock(self, sku_query: str, stock_status: str, *, stock_note: str = "") -> Optional[Dict[str, Any]]:
        normalized_status = (stock_status or "").strip().lower()
        alias_map = {
            "现货": "in_stock", "有货": "in_stock",
            "缺货": "sold_out", "售罄": "sold_out", "卖完了": "sold_out",
            "预订": "preorder", "预定": "preorder", "预售": "preorder",
            "少量": "low_stock",
        }
        normalized_status = alias_map.get(normalized_status, normalized_status)
        if normalized_status not in _STOCK_LABELS:
            normalized_status = "preorder" if ("预订" in stock_note or "等" in stock_note) else "sold_out"

        tokens = _normalize_query_tokens(sku_query)
        with self._lock:
            best = None
            best_score = 0.0
            for item in self._data.get("products", []):
                if not isinstance(item, dict):
                    continue
                sc = self._score_product(item, tokens, "")
                if sc > best_score:
                    best_score = sc
                    best = item
            if best is None:
                return None
            best["stock_status"] = normalized_status
            if stock_note:
                best["stock_note"] = stock_note.strip()
            self._save_locked()
            return dict(best)

    def update_sku_price(
        self,
        sku_query: str,
        *,
        retail_price: Optional[float] = None,
        floor_price: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        tokens = _normalize_query_tokens(sku_query)
        with self._lock:
            best = None
            best_score = 0.0
            for item in self._data.get("products", []):
                if not isinstance(item, dict):
                    continue
                sc = self._score_product(item, tokens, "")
                if sc > best_score:
                    best_score = sc
                    best = item
            if best is None:
                return None
            if retail_price is not None and float(retail_price) > 0:
                best["retail_price"] = round(float(retail_price), 2)
            if floor_price is not None and float(floor_price) > 0:
                best["floor_price"] = round(float(floor_price), 2)
            self._save_locked()
            return dict(best)

    def render_brief_overview(self, max_items: int = 12) -> str:
        items = self.list_products()[:max_items]
        if not items:
            return "（当前商品库为空）"
        lines = []
        for p in items:
            status = _STOCK_LABELS.get(str(p.get("stock_status") or "in_stock"), str(p.get("stock_status") or ""))
            note = f"（{p['stock_note']}）" if p.get("stock_note") else ""
            lines.append(
                f"- [{p.get('sku_id', '')}] {p.get('name', '')} | 零售价 ¥{p.get('retail_price', '?')} | {status}{note}"
            )
        return "\n".join(lines)


def format_handoff_card(
    *,
    store_name: str,
    conversation_ref: str,
    peer_name: str,
    urgency: str,
    reason: str,
    customer_summary: str,
) -> str:
    badge = {"urgent": "🔴【紧急成交/售后喊老板】", "high": "🟠【高意向跟单提醒】"}.get(urgency, "🟡【客服转交提醒】")
    label = peer_name or conversation_ref
    return (
        f"{badge}（{store_name}）\n"
        f"客户：{label}（{conversation_ref}）\n"
        f"触发原因：{reason}\n"
        f"摘要：{customer_summary}\n"
        f"提示：您在手机端直接回复该客户后，机器人将自动静默避让 30 分钟；"
        f"也可回复「恢复接客 {label}」重新交还机器人。"
    )


def all_tool_declarations(registry: Optional[ToolRegistry] = None) -> List[Dict[str, Any]]:
    reg = registry if registry is not None else GLOBAL_TOOL_REGISTRY
    return list(BUILTIN_TOOL_DECLARATIONS) + reg.declarations()


def execute_biz_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    *,
    catalog: ProductCatalog,
    on_handoff: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
    registry: Optional[ToolRegistry] = None,
    tool_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Dispatch builtin catalog/handoff tools or `@register_tool` custom extensions."""
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "search_product_catalog":
        return catalog.search(
            query=str(args.get("query") or ""),
            category=str(args.get("category") or ""),
            height_cm=float(args.get("height_cm") or 0.0),
            weight_kg=float(args.get("weight_kg") or 0.0),
        )
    if tool_name == "notify_owner_handoff":
        urgency = str(args.get("urgency") or "high").strip().lower()
        if urgency not in ("normal", "high", "urgent"):
            urgency = "high"
        reason = str(args.get("reason") or "需要老板介入").strip()[:120]
        summary = str(args.get("customer_summary") or "客户有高意向或特殊诉求").strip()[:240]
        if callable(on_handoff):
            result = on_handoff(urgency, reason, summary)
            return {"ok": True, "notified": True, **(result if isinstance(result, dict) else {})}
        return {"ok": True, "notified": False, "note": "no_handoff_callback_bound"}

    reg = registry if registry is not None else GLOBAL_TOOL_REGISTRY
    custom_res = reg.execute(tool_name, args, tool_context)
    if custom_res is not None:
        return custom_res
    return {"ok": False, "error": f"unknown_tool:{tool_name}"}
