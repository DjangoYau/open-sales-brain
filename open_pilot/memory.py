"""1v1 customer CRM memory, owner natural-language live tuning, and owner intent parsers."""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from open_pilot.catalog import ProductCatalog
from open_pilot.privacy import redact_text

_QUICK_STOCK_RE = re.compile(
    r"^(?:把|将)?(.{1,24}?)(?:改成|改为|设为|调成|标记为|更新为)"
    r"(售罄|缺货|现货|有货|预订|预定|预售|少量现货)(?:[，,、；;：:\s]*(.*))?$"
)
_PAUSE_CMD_RE = re.compile(r"^(?:暂停接客|接管客户|暂停回复|人工接管)\s+(.+)$")
_RESUME_CMD_RE = re.compile(r"^(?:恢复接客|恢复回复|交还机器人|解除接管)\s+(.+)$")
_LIST_HANDOFF_CMD_RE = re.compile(r"^(?:当前接管列表|接管列表|暂停列表|查看接管)$")

_FRIEND_LIST_RE = re.compile(r"^(?:查看|列出)?(?:待处理|未处理)?好友(?:申请|请求)?(?:列表)?$")
_FRIEND_ACCEPT_ALL_RE = re.compile(r"^(?:全部|都|一键)?(?:通过|同意|接受)(?:所有|全部)?(?:好友(?:申请|请求)?)?$")
_FRIEND_ACCEPT_RE = re.compile(r"^(通过|同意|接受)(?:好友(?:申请|请求)?)?(?:\s+(.+))?$")
_FRIEND_IGNORE_RE = re.compile(r"^(忽略|拒绝|不通过)(?:好友(?:申请|请求)?)?(?:\s+(.+))?$")


def parse_owner_handoff_command(text: str) -> Optional[Tuple[str, Optional[str]]]:
    """Parse boss commands (`pause` / `resume` / `list`) to forward as `ConversationPolicyIntent`."""
    s = (text or "").strip()
    if not s or len(s) > 80:
        return None
    if _LIST_HANDOFF_CMD_RE.match(s):
        return ("list", None)
    m_pause = _PAUSE_CMD_RE.match(s)
    if m_pause:
        target = m_pause.group(1).strip()
        return ("pause", target) if target else None
    m_resume = _RESUME_CMD_RE.match(s)
    if m_resume:
        target = m_resume.group(1).strip()
        return ("resume", target) if target else None
    return None


def parse_owner_friend_command(text: str, *, has_pending: bool = False) -> Optional[Tuple[str, Optional[str]]]:
    """Parse boss commands (`list` / `accept` / `accept_all` / `ignore`) to forward as `FriendDecisionIntent`."""
    s = (text or "").strip()
    if not s or len(s) > 40:
        return None
    if _FRIEND_LIST_RE.match(s):
        return ("list", None)
    if _FRIEND_ACCEPT_ALL_RE.match(s) and (has_pending or "好友" in s or "全部" in s):
        return ("accept_all", None)
    m_acc = _FRIEND_ACCEPT_RE.match(s)
    if m_acc:
        target = (m_acc.group(2) or "").strip() or None
        if target and any(p in target for p in ("了", "吗", "吧", "呢", "？", "?")):
            return None
        if has_pending or "好友" in s or (target and (target.isdigit() or target.startswith("req_"))):
            return ("accept", target)
        return None
    m_ign = _FRIEND_IGNORE_RE.match(s)
    if m_ign:
        target = (m_ign.group(2) or "").strip() or None
        if target and any(p in target for p in ("了", "吗", "吧", "呢", "？", "?")):
            return None
        if has_pending or "好友" in s or (target and (target.isdigit() or target.startswith("req_"))):
            return ("ignore", target)
        return None
    return None


def parse_quick_owner_catalog_command(text: str) -> Optional[Dict[str, Any]]:
    """Fast deterministic parser for concise boss stock update commands (e.g. '把黑盘水鬼改成售罄，预订等3天')."""
    s = (text or "").strip()
    if not s or len(s) > 100:
        return None
    m = _QUICK_STOCK_RE.match(s)
    if not m:
        return None
    sku_query = m.group(1).strip()
    status_word = m.group(2).strip()
    extra = (m.group(3) or "").strip()
    if not sku_query:
        return None
    status_map = {
        "售罄": "preorder" if ("预订" in extra or "预定" in extra or "等" in extra) else "sold_out",
        "缺货": "preorder" if ("预订" in extra or "预定" in extra or "等" in extra) else "sold_out",
        "现货": "in_stock",
        "有货": "in_stock",
        "预订": "preorder",
        "预定": "preorder",
        "预售": "preorder",
        "少量现货": "low_stock",
    }
    stock_note = f"{status_word}，{extra}" if extra else status_word
    return {
        "op": "update_sku_stock",
        "sku_query": sku_query,
        "stock_status": status_map.get(status_word, "sold_out"),
        "stock_note": stock_note,
    }


class CrmMemoryStore:
    """Per-tenant JSON store for 1v1 customer profiles (keyed by opaque `conversation_ref`), sales rules & FAQs."""

    def __init__(self, path: str | Path, *, max_history: int = 10):
        self.path = Path(path)
        self._max_history = max(2, int(max_history))
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {
            "rules": [],
            "corrections": [],
            "faq_notes": [],
            "customers": {},
            "next_seq": 1,
            "history": [],
        }
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(raw, dict):
            for key in ("rules", "corrections", "faq_notes", "history"):
                if isinstance(raw.get(key), list):
                    self._data[key] = raw[key]
            if isinstance(raw.get("customers"), dict):
                self._data["customers"] = raw["customers"]
            self._data["next_seq"] = max(1, int(raw.get("next_seq") or 1))

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self.path))

    def _push_history_locked(self) -> None:
        snap = {
            "rules": copy.deepcopy(self._data["rules"]),
            "corrections": copy.deepcopy(self._data["corrections"]),
            "faq_notes": copy.deepcopy(self._data["faq_notes"]),
        }
        hist = self._data.setdefault("history", [])
        hist.append(snap)
        if len(hist) > self._max_history:
            del hist[:-self._max_history]

    def _next_id_locked(self, prefix: str) -> str:
        seq = int(self._data.get("next_seq") or 1)
        self._data["next_seq"] = seq + 1
        return f"{prefix}{seq:03d}"

    def get_customer(self, conversation_ref: str) -> Dict[str, Any]:
        with self._lock:
            row = self._data["customers"].get(conversation_ref)
            return copy.deepcopy(row) if isinstance(row, dict) else {}

    def resolve_customer_ref(self, query: str) -> Optional[str]:
        q = (query or "").strip()
        if not q:
            return None
        ql = q.lower()
        with self._lock:
            if q in self._data["customers"]:
                return q
            for ref, prof in self._data["customers"].items():
                name = str((prof or {}).get("display_name") or "").lower()
                if name and (name == ql or ql in name):
                    return ref
        if q.startswith("conv_"):
            return q
        return None

    def update_customer(
        self,
        conversation_ref: str,
        updates: Optional[Dict[str, Any]] = None,
        *,
        display_name: str = "",
        inquiry_note: str = "",
    ) -> Dict[str, Any]:
        if not conversation_ref:
            return {}
        with self._lock:
            prof = self._data["customers"].setdefault(conversation_ref, {
                "conversation_ref": conversation_ref,
                "display_name": "",
                "interested_skus": [],
                "tags": [],
                "stage": "new",
                "inquiry_history": [],
            })
            if display_name and display_name.strip():
                prof["display_name"] = display_name.strip()[:64]
            if isinstance(updates, dict):
                for num_key in ("height_cm", "weight_kg"):
                    if num_key in updates and updates[num_key]:
                        prof[num_key] = round(float(updates[num_key]), 1)
                for str_key in ("size_pref", "budget_range", "stage"):
                    if updates.get(str_key):
                        prof[str_key] = str(updates[str_key]).strip()[:80]
                if updates.get("notes"):
                    prof["notes"] = redact_text(str(updates["notes"]).strip())[:160]
                for list_key in ("interested_skus", "tags"):
                    vals = updates.get(list_key)
                    if isinstance(vals, list):
                        existing = list(prof.get(list_key) or [])
                        for v in vals:
                            vs = str(v).strip()[:48]
                            if vs and vs not in existing:
                                existing.append(vs)
                        prof[list_key] = existing[-10:]
            if inquiry_note and inquiry_note.strip():
                hist = list(prof.get("inquiry_history") or [])
                clean_note = redact_text(inquiry_note.strip())[:100]
                if not hist or hist[-1] != clean_note:
                    hist.append(clean_note)
                prof["inquiry_history"] = hist[-8:]
            prof["updated_at"] = round(time.time(), 1)
            self._save_locked()
            return copy.deepcopy(prof)

    def delete_customer(self, conversation_ref: str) -> bool:
        with self._lock:
            existed = self._data["customers"].pop(conversation_ref, None) is not None
            if existed:
                self._save_locked()
            return existed

    def list_customers(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._data["customers"])

    def render_customer_context(self, conversation_ref: str) -> str:
        prof = self.get_customer(conversation_ref)
        if not prof:
            return "新客户（暂无历史画像记录）"
        parts: List[str] = []
        if prof.get("display_name"):
            parts.append(f"昵称：{prof['display_name']}")
        if prof.get("height_cm") or prof.get("weight_kg"):
            h = f"{prof['height_cm']}cm" if prof.get("height_cm") else "未知"
            w = f"{prof['weight_kg']}kg" if prof.get("weight_kg") else "未知"
            parts.append(f"身材：{h} / {w}")
        if prof.get("size_pref"):
            parts.append(f"尺码偏好：{prof['size_pref']}")
        if prof.get("budget_range"):
            parts.append(f"预算区间：{prof['budget_range']}")
        if prof.get("interested_skus"):
            parts.append("关注款式：" + "、".join(prof["interested_skus"]))
        if prof.get("stage"):
            parts.append(f"跟进阶段：{prof['stage']}")
        if prof.get("notes"):
            parts.append(f"备注：{prof['notes']}")
        if prof.get("inquiry_history"):
            parts.append("近期询价：" + "；".join(prof["inquiry_history"][-3:]))
        return "\n".join(parts)

    def add_rule(self, rule: str) -> int:
        clean = redact_text(rule.strip())[:200]
        if not clean:
            return -1
        with self._lock:
            self._push_history_locked()
            self._data["rules"].append(clean)
            self._save_locked()
            return len(self._data["rules"]) - 1

    def update_rule(self, index: int, rule: str) -> bool:
        clean = redact_text(rule.strip())[:200]
        with self._lock:
            if not clean or index < 0 or index >= len(self._data["rules"]):
                return False
            self._push_history_locked()
            self._data["rules"][index] = clean
            self._save_locked()
            return True

    def remove_rule(self, index: int) -> bool:
        with self._lock:
            if index < 0 or index >= len(self._data["rules"]):
                return False
            self._push_history_locked()
            self._data["rules"].pop(index)
            self._save_locked()
            return True

    def add_correction(self, *, good_reply: str, user_message: str = "", bad_reply: str = "", note: str = "") -> str:
        with self._lock:
            self._push_history_locked()
            eid = self._next_id_locked("s")
            self._data["corrections"].append({
                "id": eid,
                "user_message": redact_text(user_message.strip())[:160],
                "bad_reply": redact_text(bad_reply.strip())[:160],
                "good_reply": redact_text(good_reply.strip())[:240],
                "note": redact_text(note.strip())[:120],
                "created_at": round(time.time(), 1),
            })
            self._save_locked()
            return eid

    def revoke_correction(self, entry_id: str) -> bool:
        with self._lock:
            before = len(self._data["corrections"])
            kept = [c for c in self._data["corrections"] if c.get("id") != entry_id]
            if len(kept) == before:
                return False
            self._push_history_locked()
            self._data["corrections"] = kept
            self._save_locked()
            return True

    def add_faq_note(self, text: str) -> str:
        clean = redact_text(text.strip())[:240]
        if not clean:
            return ""
        with self._lock:
            self._push_history_locked()
            fid = self._next_id_locked("f")
            self._data["faq_notes"].append({"id": fid, "text": clean, "created_at": round(time.time(), 1)})
            self._save_locked()
            return fid

    def delete_faq_note(self, entry_id: str) -> bool:
        with self._lock:
            before = len(self._data["faq_notes"])
            kept = [f for f in self._data["faq_notes"] if f.get("id") != entry_id]
            if len(kept) == before:
                return False
            self._push_history_locked()
            self._data["faq_notes"] = kept
            self._save_locked()
            return True

    def rollback(self) -> bool:
        with self._lock:
            hist = self._data.get("history") or []
            if not hist:
                return False
            snap = hist.pop()
            self._data["rules"] = snap.get("rules", [])
            self._data["corrections"] = snap.get("corrections", [])
            self._data["faq_notes"] = snap.get("faq_notes", [])
            self._save_locked()
            return True

    def render_store_rules_prompt(self) -> str:
        with self._lock:
            rules = list(self._data["rules"])
            corrections = list(self._data["corrections"][-8:])
            faqs = list(self._data["faq_notes"][-10:])
        sections: List[str] = []
        if rules:
            lines = [f"{idx}. {rule}" for idx, rule in enumerate(rules)]
            sections.append("【老板设定的长期销售口径】\n" + "\n".join(lines))
        if faqs:
            lines = [f"- ({f['id']}) {f['text']}" for f in faqs]
            sections.append("【门店最新通知与 FAQ】\n" + "\n".join(lines))
        if corrections:
            lines = []
            for c in corrections:
                line = f"- ({c['id']}) 示范回复：{c['good_reply']}"
                if c.get("user_message"):
                    line = f"- ({c['id']}) 客户问「{c['user_message']}」→ 示范回复：{c['good_reply']}"
                if c.get("note"):
                    line += f"（备注：{c['note']}）"
                lines.append(line)
            sections.append("【老板话术纠偏示范】\n" + "\n".join(lines))
        return "\n\n".join(sections)

    def format_settings_summary(self) -> str:
        with self._lock:
            rules = list(self._data["rules"])
            faqs = list(self._data["faq_notes"])
            corrs = list(self._data["corrections"])
            cust_count = len(self._data["customers"])
        lines = [f"当前已建档客户：{cust_count} 位"]
        lines.append(f"长期口径规则（{len(rules)} 条）：" + ("；".join(f"[{i}]{r}" for i, r in enumerate(rules)) if rules else "无"))
        lines.append(f"门店 FAQ（{len(faqs)} 条）：" + ("；".join(f"({f['id']}){f['text']}" for f in faqs) if faqs else "无"))
        lines.append(f"话术示范（{len(corrs)} 条）")
        return "\n".join(lines)


def apply_owner_tuning_ops(
    ops: List[Dict[str, Any]],
    *,
    memory: CrmMemoryStore,
    catalog: Optional[ProductCatalog] = None,
    policy_dispatcher: Optional[Callable[[str, str, int], str]] = None,
    default_pause_sec: int = 1800,
) -> List[str]:
    """Execute structured owner tuning ops and delegate conversation policy ops via `policy_dispatcher`."""
    summaries: List[str] = []
    for item in ops or []:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "").strip()
        if op == "add_rule":
            idx = memory.add_rule(str(item.get("rule") or ""))
            summaries.append(f"已新增销售规则 #{idx}" if idx >= 0 else "规则为空，未新增")
        elif op == "update_rule":
            ok = memory.update_rule(int(item.get("index", -1)), str(item.get("rule") or ""))
            summaries.append("已更新规则" if ok else "规则编号无效")
        elif op == "remove_rule":
            ok = memory.remove_rule(int(item.get("index", -1)))
            summaries.append("已删除规则" if ok else "规则编号无效")
        elif op == "add_correction":
            eid = memory.add_correction(
                good_reply=str(item.get("good_reply") or ""),
                user_message=str(item.get("user_message") or ""),
                bad_reply=str(item.get("bad_reply") or ""),
                note=str(item.get("note") or ""),
            )
            summaries.append(f"已记录示范话术 {eid}")
        elif op == "revoke_example":
            ok = memory.revoke_correction(str(item.get("entry_id") or ""))
            summaries.append("已撤销示范" if ok else "未找到该示范编号")
        elif op == "rollback":
            ok = memory.rollback()
            summaries.append("已回滚上一次口径修改" if ok else "没有可回滚的历史记录")
        elif op == "add_faq_note":
            fid = memory.add_faq_note(str(item.get("faq_text") or item.get("note") or ""))
            summaries.append(f"已添加门店通知 {fid}" if fid else "通知内容为空")
        elif op == "delete_faq_note":
            ok = memory.delete_faq_note(str(item.get("entry_id") or ""))
            summaries.append("已删除门店通知" if ok else "未找到通知编号")
        elif op == "update_sku_stock":
            if catalog is None:
                summaries.append("未挂载商品库")
            else:
                query = str(item.get("sku_id") or item.get("sku_query") or "").strip()
                updated = catalog.update_sku_stock(
                    query,
                    str(item.get("stock_status") or "sold_out"),
                    stock_note=str(item.get("stock_note") or ""),
                )
                if updated:
                    summaries.append(
                        f"已更新商品「{updated['name']}」库存为 {updated['stock_status']}（{updated.get('stock_note', '')}）"
                    )
                else:
                    summaries.append(f"未在商品库中找到「{query}」")
        elif op == "update_sku_price":
            if catalog is None:
                summaries.append("未挂载商品库")
            else:
                query = str(item.get("sku_id") or item.get("sku_query") or "").strip()
                updated = catalog.update_sku_price(
                    query,
                    retail_price=item.get("retail_price"),
                    floor_price=item.get("floor_price"),
                )
                if updated:
                    summaries.append(
                        f"已更新「{updated['name']}」零售价 ¥{updated.get('retail_price')} / 底价红线 ¥{updated.get('floor_price')}"
                    )
                else:
                    summaries.append(f"未在商品库中找到「{query}」")
        elif op in ("pause_customer", "resume_customer", "list_handoffs") and callable(policy_dispatcher):
            action = "pause" if op == "pause_customer" else ("resume" if op == "resume_customer" else "list")
            dur = int(item.get("pause_seconds") or default_pause_sec)
            summaries.append(policy_dispatcher(action, str(item.get("peer_query") or ""), dur))
        elif op == "set_customer_profile":
            peer_q = str(item.get("peer_query") or "").strip()
            ref = memory.resolve_customer_ref(peer_q) or peer_q
            if ref:
                memory.update_customer(ref, {
                    "size_pref": item.get("size_pref"),
                    "budget_range": item.get("budget_range"),
                    "notes": item.get("customer_notes"),
                })
                summaries.append(f"已更新客户 {ref} 画像")
        elif op == "delete_customer_profile":
            peer_q = str(item.get("peer_query") or "").strip()
            ref = memory.resolve_customer_ref(peer_q) or peer_q
            if ref and memory.delete_customer(ref):
                summaries.append(f"已清除客户 {ref} 画像")
        elif op == "list_settings":
            summaries.append(memory.format_settings_summary())
    return summaries
