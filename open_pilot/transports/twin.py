"""Zero-dependency in-memory `TwinTransport` + `VirtualClock` implementing `ChannelGatewayPort`."""
from __future__ import annotations

import base64
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from open_pilot.channel_port import (
    OWNER_BROADCAST_REF,
    ChannelStatusEvent,
    ContextSnippet,
    ConversationPolicyIntent,
    FriendDecisionIntent,
    FriendRequestEvent,
    GatewayEventBatch,
    IntentOutcomeEvent,
    OutboundAction,
    ReplyIntent,
    TurnMediaItem,
    TurnReadyEvent,
)


class VirtualClock:
    """Deterministic virtual wall-clock enabling `<1.5s` offline simulation across 30-min windows."""

    def __init__(self, start: float = 1_700_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


@dataclass
class _SimMessage:
    msg_ref: str
    sender: str  # "customer" | "self" | "human_operator"
    kind: str    # "text" | "image" | "audio" | "video"
    text: str = ""
    mime_type: str = ""
    data_b64: str = ""
    filename: str = ""
    recalled: bool = False
    by_agent: bool = False


@dataclass
class _PendingTurnBuffer:
    conversation_ref: str
    role: str
    first_at: float
    last_at: float
    items: List[TurnMediaItem] = field(default_factory=list)


@dataclass
class _QueuedReply:
    intent_id: str
    intent: ReplyIntent
    ready_at: float


class DigitalTwinChannel:
    """Simulated multi-conversation messaging world driving `TwinTransport`."""

    def __init__(
        self,
        *,
        clock: Optional[VirtualClock] = None,
        store_name: str = "示范旗舰店",
        owner_ref: str = "conv_owner_01",
        debounce_sec: float = 2.0,
        delivery_delay_sec: float = 1.5,
        friend_mode: str = "auto",
        friend_delay_range: Tuple[float, float] = (20.0, 35.0),
        welcome_text: str = "",
        welcome_media_paths: Sequence[Path] = (),
        seed: int = 2026,
    ):
        self.clock = clock or VirtualClock()
        self.store_name = store_name
        self.owner_ref = owner_ref
        self.debounce_sec = max(0.0, float(debounce_sec))
        self.delivery_delay_sec = max(0.0, float(delivery_delay_sec))
        self.friend_mode = friend_mode
        self.friend_delay_range = friend_delay_range
        self.welcome_text = welcome_text
        self.welcome_media_paths = tuple(welcome_media_paths)
        self._rng = random.Random(seed)

        self._seq = 0
        self._rev_counter: Dict[str, int] = {}
        self.peer_names: Dict[str, str] = {owner_ref: "店长"}
        self.history: Dict[str, List[_SimMessage]] = {}
        self.paused_until: Dict[str, float] = {}
        self.pause_reasons: Dict[str, str] = {}

        self._pending_buffers: Dict[str, _PendingTurnBuffer] = {}
        self._queued_replies: Dict[str, _QueuedReply] = {}
        self._delivered_keys: set = set()
        self._pending_friends: Dict[str, Dict[str, Any]] = {}
        self.accepted_friend_refs: List[str] = []

        self._outbox_statuses: List[ChannelStatusEvent] = [ChannelStatusEvent(status="ONLINE")]
        self._outbox_turns: List[TurnReadyEvent] = []
        self._outbox_friends: List[FriendRequestEvent] = []
        self._outbox_outcomes: List[IntentOutcomeEvent] = []

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:06d}"

    def _bump_revision(self, conv_ref: str) -> str:
        nxt = self._rev_counter.get(conv_ref, 0) + 1
        self._rev_counter[conv_ref] = nxt
        return f"rev_{nxt:06d}"

    def current_revision(self, conv_ref: str) -> str:
        cur = self._rev_counter.get(conv_ref, 0)
        return f"rev_{cur:06d}"

    def is_paused(self, conv_ref: str) -> bool:
        until = self.paused_until.get(conv_ref, 0.0)
        if until <= 0.0:
            return False
        if self.clock() >= until:
            self.paused_until.pop(conv_ref, None)
            self.pause_reasons.pop(conv_ref, None)
            return False
        return True

    def inject_customer_message(
        self,
        conversation_ref: str,
        text: str = "",
        *,
        display_name: str = "",
        kind: str = "text",
        media_bytes: Optional[bytes] = None,
        mime_type: str = "image/jpeg",
    ) -> str:
        now = self.clock()
        if display_name:
            self.peer_names[conversation_ref] = display_name
        role = "owner" if conversation_ref == self.owner_ref else "customer"
        msg_ref = self._next_id("msg")
        b64 = base64.b64encode(media_bytes).decode("ascii") if media_bytes else ""
        self.history.setdefault(conversation_ref, []).append(
            _SimMessage(
                msg_ref=msg_ref,
                sender="customer",
                kind=kind,
                text=text,
                mime_type=mime_type if b64 else "",
                data_b64=b64,
                by_agent=False,
            )
        )
        self._bump_revision(conversation_ref)

        # Cancel any queued reply superseded by customer follow-up
        if conversation_ref in self._queued_replies:
            stale = self._queued_replies.pop(conversation_ref)
            self._outbox_outcomes.append(
                IntentOutcomeEvent(
                    intent_id=stale.intent_id,
                    status="ABORTED_SUPERSEDED",
                    idempotency_key=stale.intent.idempotency_key,
                    conversation_ref=conversation_ref,
                )
            )

        if role != "owner" and self.is_paused(conversation_ref):
            return msg_ref

        item = TurnMediaItem(
            kind=kind,
            text=text,
            mime_type=mime_type if b64 else "",
            data_b64=b64,
            item_ref=msg_ref,
        )
        buf = self._pending_buffers.get(conversation_ref)
        if buf is None:
            self._pending_buffers[conversation_ref] = _PendingTurnBuffer(
                conversation_ref=conversation_ref,
                role=role,
                first_at=now,
                last_at=now,
                items=[item],
            )
        else:
            buf.items.append(item)
            buf.last_at = now
        return msg_ref

    def inject_owner_message(self, text: str, *, display_name: str = "真老板") -> str:
        return self.inject_customer_message(self.owner_ref, text, display_name=display_name)

    def inject_human_operator_reply(
        self,
        conversation_ref: str,
        text: str,
        *,
        pause_sec: int = 1800,
    ) -> str:
        """Simulate the real store boss typing a reply on their phone (triggers instant silent yield)."""
        now = self.clock()
        msg_ref = self._next_id("op")
        self.history.setdefault(conversation_ref, []).append(
            _SimMessage(msg_ref=msg_ref, sender="human_operator", kind="text", text=text, by_agent=False)
        )
        self._bump_revision(conversation_ref)
        self.paused_until[conversation_ref] = now + max(60, int(pause_sec))
        self.pause_reasons[conversation_ref] = "human_operator_active"
        self._pending_buffers.pop(conversation_ref, None)

        if conversation_ref in self._queued_replies:
            stale = self._queued_replies.pop(conversation_ref)
            self._outbox_outcomes.append(
                IntentOutcomeEvent(
                    intent_id=stale.intent_id,
                    status="ABORTED_SUPERSEDED",
                    idempotency_key=stale.intent.idempotency_key,
                    conversation_ref=conversation_ref,
                )
            )
        return msg_ref

    def recall_message(self, conversation_ref: str, msg_ref: str) -> bool:
        for m in self.history.get(conversation_ref, []):
            if m.msg_ref == msg_ref:
                m.recalled = True
                self._bump_revision(conversation_ref)
                if conversation_ref in self._queued_replies:
                    stale = self._queued_replies.pop(conversation_ref)
                    self._outbox_outcomes.append(
                        IntentOutcomeEvent(
                            intent_id=stale.intent_id,
                            status="ABORTED_SUPERSEDED",
                            idempotency_key=stale.intent.idempotency_key,
                            conversation_ref=conversation_ref,
                        )
                    )
                return True
        return False

    def add_friend_request(
        self,
        request_ref: str,
        conversation_ref: str,
        display_name: str,
        verification_text: str,
    ) -> None:
        now = self.clock()
        delay = self._rng.uniform(self.friend_delay_range[0], self.friend_delay_range[1])
        self._pending_friends[request_ref] = {
            "request_ref": request_ref,
            "conversation_ref": conversation_ref,
            "display_name": display_name,
            "verification_text": verification_text,
            "accept_at": now + delay,
            "notified": False,
        }

    def _complete_friend_accept(self, entry: Dict[str, Any], *, auto: bool) -> None:
        req_ref = entry["request_ref"]
        conv_ref = entry["conversation_ref"]
        name = entry["display_name"]
        if req_ref in self.accepted_friend_refs:
            return
        self.accepted_friend_refs.append(req_ref)
        self.peer_names[conv_ref] = name

        if self.welcome_text:
            w_key = f"welcome:{req_ref}:text"
            if w_key not in self._delivered_keys:
                self._delivered_keys.add(w_key)
                rendered = self.welcome_text.replace("{name}", name).replace("{store}", self.store_name)
                self.history.setdefault(conv_ref, []).append(
                    _SimMessage(msg_ref=self._next_id("bot"), sender="self", kind="text", text=rendered, by_agent=True)
                )
        for idx, mpath in enumerate(self.welcome_media_paths):
            m_key = f"welcome:{req_ref}:img:{idx}"
            if m_key not in self._delivered_keys and Path(mpath).is_file():
                self._delivered_keys.add(m_key)
                raw = Path(mpath).read_bytes()
                self.history.setdefault(conv_ref, []).append(
                    _SimMessage(
                        msg_ref=self._next_id("bot_img"),
                        sender="self",
                        kind="image",
                        text=f"[image:{Path(mpath).name}]",
                        mime_type="image/jpeg",
                        data_b64=base64.b64encode(raw).decode("ascii"),
                        filename=Path(mpath).name,
                        by_agent=True,
                    )
                )

        self._outbox_friends.append(
            FriendRequestEvent(
                request_ref=req_ref,
                display_name=name,
                verification_text=entry["verification_text"],
                auto_accepted=auto,
                conversation_ref=conv_ref,
            )
        )

    def tick(self) -> None:
        """Advance internal timers: friend auto-accepts, debounce emission, and CAS reply delivery."""
        now = self.clock()

        # 1. Friend request auto-accept or owner alert
        for req_ref in list(self._pending_friends.keys()):
            entry = self._pending_friends.get(req_ref)
            if not entry:
                continue
            if self.friend_mode == "auto" and now >= entry["accept_at"]:
                self._pending_friends.pop(req_ref, None)
                self._complete_friend_accept(entry, auto=True)
            elif self.friend_mode == "owner_approve" and not entry["notified"]:
                entry["notified"] = True
                self._outbox_friends.append(
                    FriendRequestEvent(
                        request_ref=req_ref,
                        display_name=entry["display_name"],
                        verification_text=entry["verification_text"],
                        auto_accepted=False,
                        conversation_ref=entry["conversation_ref"],
                    )
                )

        # 2. Emit debounced TurnReadyEvents
        for conv_ref in list(self._pending_buffers.keys()):
            buf = self._pending_buffers[conv_ref]
            wait_needed = 0.0 if buf.role == "owner" else self.debounce_sec
            if now - buf.last_at >= wait_needed:
                self._pending_buffers.pop(conv_ref, None)
                if buf.role != "owner" and self.is_paused(conv_ref):
                    continue
                prior = self.history.get(conv_ref, [])
                item_refs = {it.item_ref for it in buf.items if it.item_ref}
                ctx_rows = [
                    ContextSnippet(
                        sender="self" if m.sender in ("self", "human_operator") else "customer",
                        text=m.text or f"[{m.kind}]",
                    )
                    for m in prior
                    if not m.recalled and m.msg_ref not in item_refs
                ][-6:]
                self._outbox_turns.append(
                    TurnReadyEvent(
                        event_id=self._next_id("evt"),
                        conversation_ref=conv_ref,
                        turn_revision=self.current_revision(conv_ref),
                        role=buf.role,
                        display_name=self.peer_names.get(conv_ref, ""),
                        items=tuple(buf.items),
                        context=tuple(ctx_rows),
                    )
                )

        # 3. Flush ready replies with 0ms atomic CAS check
        for key in list(self._queued_replies.keys()):
            q = self._queued_replies[key]
            if now < q.ready_at:
                continue
            self._queued_replies.pop(key, None)
            target_ref = self.owner_ref if q.intent.conversation_ref == OWNER_BROADCAST_REF else q.intent.conversation_ref

            if q.intent.conversation_ref != OWNER_BROADCAST_REF and target_ref != self.owner_ref:
                if "human_operator_active" in q.intent.abort_conditions and self.is_paused(target_ref):
                    self._outbox_outcomes.append(
                        IntentOutcomeEvent(
                            intent_id=q.intent_id,
                            status="ABORTED_SUPERSEDED",
                            idempotency_key=q.intent.idempotency_key,
                            conversation_ref=q.intent.conversation_ref,
                        )
                    )
                    continue
                if q.intent.expected_turn_revision != self.current_revision(target_ref):
                    self._outbox_outcomes.append(
                        IntentOutcomeEvent(
                            intent_id=q.intent_id,
                            status="ABORTED_SUPERSEDED",
                            idempotency_key=q.intent.idempotency_key,
                            conversation_ref=q.intent.conversation_ref,
                        )
                    )
                    continue

            if q.intent.idempotency_key not in self._delivered_keys:
                self._delivered_keys.add(q.intent.idempotency_key)
                for act in q.intent.actions:
                    label = act.text if act.kind == "text" else f"[{act.kind}:{act.filename or 'media'}]"
                    self.history.setdefault(target_ref, []).append(
                        _SimMessage(
                            msg_ref=self._next_id("bot"),
                            sender="self",
                            kind=act.kind,
                            text=label,
                            mime_type=act.mime_type,
                            data_b64=act.data_b64,
                            filename=act.filename,
                            by_agent=True,
                        )
                    )
            self._outbox_outcomes.append(
                IntentOutcomeEvent(
                    intent_id=q.intent_id,
                    status="DELIVERED",
                    idempotency_key=q.intent.idempotency_key,
                    conversation_ref=q.intent.conversation_ref,
                )
            )

    def agent_replies(self, conversation_ref: str) -> List[_SimMessage]:
        target = self.owner_ref if conversation_ref == OWNER_BROADCAST_REF else conversation_ref
        return [m for m in self.history.get(target, []) if m.by_agent]


class TwinTransport:
    """In-memory `ChannelGatewayPort` adapter backed by `DigitalTwinChannel`."""

    def __init__(self, *, twin: Optional[DigitalTwinChannel] = None, store_name: str = "示范旗舰店"):
        self.twin = twin if twin is not None else DigitalTwinChannel(store_name=store_name)

    def drain_events(self, *, timeout_sec: float = 0.0) -> GatewayEventBatch:
        _ = timeout_sec
        self.twin.tick()
        batch = GatewayEventBatch(
            statuses=list(self.twin._outbox_statuses),
            turns=list(self.twin._outbox_turns),
            friend_events=list(self.twin._outbox_friends),
            outcomes=list(self.twin._outbox_outcomes),
        )
        self.twin._outbox_statuses.clear()
        self.twin._outbox_turns.clear()
        self.twin._outbox_friends.clear()
        self.twin._outbox_outcomes.clear()
        return batch

    def submit_reply_intent(self, intent: ReplyIntent) -> Dict[str, Any]:
        if not intent.conversation_ref or not intent.actions:
            return {"status": "INVALID_INTENT", "intent_id": ""}
        intent_id = self.twin._next_id("int")
        is_owner_target = intent.conversation_ref in (OWNER_BROADCAST_REF, self.twin.owner_ref)
        delay = 0.0 if is_owner_target else self.twin.delivery_delay_sec
        key = f"{intent.conversation_ref}:{intent_id}" if is_owner_target else intent.conversation_ref
        self.twin._queued_replies[key] = _QueuedReply(
            intent_id=intent_id,
            intent=intent,
            ready_at=self.twin.clock() + delay,
        )
        return {"status": "QUEUED", "intent_id": intent_id}

    def set_conversation_policy(self, intent: ConversationPolicyIntent) -> Dict[str, Any]:
        now = self.twin.clock()
        if intent.action == "list":
            active = []
            for ref, until in list(self.twin.paused_until.items()):
                rem = int(until - now)
                if rem > 0:
                    active.append({
                        "conversation_ref": ref,
                        "display_name": self.twin.peer_names.get(ref, ""),
                        "remaining_sec": rem,
                    })
            if not active:
                return {"ok": True, "summary": "当前没有处于人工接管状态的客户。", "active_pauses": []}
            lines = [f"当前人工接管列表（共 {len(active)} 位）："]
            for row in active:
                mins = max(1, (row["remaining_sec"] + 59) // 60)
                lines.append(f"- {row['display_name'] or row['conversation_ref']}（{row['conversation_ref']}）：剩余约 {mins} 分钟")
            return {"ok": True, "summary": "\n".join(lines), "active_pauses": active}

        target_ref = intent.conversation_ref
        if not target_ref and intent.peer_query:
            q = intent.peer_query.strip().lower()
            for ref, name in self.twin.peer_names.items():
                if ref.lower() == q or (name and q in name.lower()):
                    target_ref = ref
                    break
        if not target_ref:
            return {"ok": False, "summary": f"未找到匹配「{intent.peer_query}」的会话。"}

        label = self.twin.peer_names.get(target_ref) or target_ref
        if intent.action == "pause":
            dur = max(60, int(intent.duration_sec))
            self.twin.paused_until[target_ref] = now + dur
            self.twin.pause_reasons[target_ref] = "manual_owner_pause"
            self.twin._pending_buffers.pop(target_ref, None)
            self.twin._queued_replies.pop(target_ref, None)
            return {"ok": True, "summary": f"已暂停接待 {label}（{target_ref}），静默 {dur // 60} 分钟。"}
        if intent.action == "resume":
            existed = self.twin.paused_until.pop(target_ref, None) is not None
            self.twin.pause_reasons.pop(target_ref, None)
            return {
                "ok": existed,
                "summary": f"已恢复机器人接待 {label}（{target_ref}）。" if existed else f"{label} 当前未处于暂停状态。",
            }
        return {"ok": False, "summary": "不支持的策略指令"}

    def decide_friend_request(self, intent: FriendDecisionIntent) -> Dict[str, Any]:
        pending = list(self.twin._pending_friends.values())
        if intent.action == "list":
            if not pending:
                return {"ok": True, "summary": "当前没有待处理的好友申请。", "items": []}
            lines = [f"待处理好友申请（共 {len(pending)} 条）："]
            for idx, item in enumerate(pending, 1):
                lines.append(f"#{idx} [{item['request_ref']}] {item['display_name']}：{item['verification_text']}")
            return {"ok": True, "summary": "\n".join(lines), "items": pending}

        if not pending:
            return {"ok": False, "summary": "当前没有待处理的好友申请。"}

        if intent.action == "accept_all":
            targets = pending
        else:
            q = intent.request_ref.strip()
            targets = [
                e for i, e in enumerate(pending, 1)
                if e["request_ref"] == q or str(i) == q or (q and q.lower() in e["display_name"].lower())
            ]
            if not targets and not q and len(pending) == 1:
                targets = [pending[0]]
        if not targets:
            return {"ok": False, "summary": f"未找到匹配「{intent.request_ref}」的好友申请。"}

        notes = []
        for entry in targets:
            self.twin._pending_friends.pop(entry["request_ref"], None)
            if intent.action == "ignore":
                notes.append(f"已忽略 {entry['display_name']}")
            else:
                self.twin._complete_friend_accept(entry, auto=False)
                notes.append(f"已通过 {entry['display_name']}")
        return {"ok": True, "summary": "；".join(notes)}

    def close(self) -> None:
        return None
