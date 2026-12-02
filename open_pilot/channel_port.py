"""ChannelGatewayPort Wire Protocol v1 — sole contract between Open Sales Brain and any transport.

Defines the 4 inbound event payloads pushed from a channel gateway to the brain:
  1. `channel.status`         (`ChannelStatusEvent`)
  2. `channel.turn_ready`     (`TurnReadyEvent`)
  3. `channel.friend_event`   (`FriendRequestEvent`)
  4. `channel.intent_outcome` (`IntentOutcomeEvent`)

And the 3 declarative outbound intents submitted by the brain to the gateway:
  1. `channel.submit_reply_intent`     (`ReplyIntent`)
  2. `channel.set_conversation_policy` (`ConversationPolicyIntent`)
  3. `channel.decide_friend_request`   (`FriendDecisionIntent`)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

# Strict protocol enumerations
CHANNEL_STATUSES = frozenset({"ONLINE", "REAUTH_REQUIRED", "INITIALIZING"})
INTENT_OUTCOME_STATUSES = frozenset({
    "DELIVERED",
    "ABORTED_SUPERSEDED",
    "RATE_DEFERRED",
    "SESSION_UNAVAILABLE",
    "INVALID_INTENT",
})
DEFAULT_ABORT_CONDITIONS: Tuple[str, ...] = (
    "customer_followup",
    "message_recalled",
    "human_operator_active",
)
# Opaque virtual target routed by the gateway to all configured store owner DMs
OWNER_BROADCAST_REF = "conv_owner_broadcast"


@dataclass(frozen=True)
class TurnMediaItem:
    """Normalized text or media item (JPEG/PNG/WAV/MP4) inside a conversation turn."""

    kind: str  # "text" | "image" | "audio" | "video"
    text: str = ""
    mime_type: str = ""
    data_b64: str = ""
    frames_b64: Tuple[str, ...] = ()
    item_ref: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"kind": self.kind}
        if self.text:
            out["text"] = self.text
        if self.mime_type:
            out["mime_type"] = self.mime_type
        if self.data_b64:
            out["data_b64"] = self.data_b64
        if self.frames_b64:
            out["frames_b64"] = list(self.frames_b64)
        if self.item_ref:
            out["item_ref"] = self.item_ref
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TurnMediaItem":
        frames = raw.get("frames_b64") or ()
        return cls(
            kind=str(raw.get("kind") or "text"),
            text=str(raw.get("text") or ""),
            mime_type=str(raw.get("mime_type") or ""),
            data_b64=str(raw.get("data_b64") or ""),
            frames_b64=tuple(str(x) for x in frames if isinstance(x, str) and x),
            item_ref=str(raw.get("item_ref") or ""),
        )


@dataclass(frozen=True)
class ContextSnippet:
    """Recent conversation turn snippet with opaque role attribution."""

    sender: str  # "customer" | "self"
    text: str

    def to_dict(self) -> Dict[str, str]:
        return {"sender": self.sender, "text": self.text}

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ContextSnippet":
        return cls(
            sender=str(raw.get("sender") or "customer"),
            text=str(raw.get("text") or ""),
        )


# ---------------------------------------------------------------------------
# 4.1 Gateway -> Brain Events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelStatusEvent:
    """`channel.status` — channel session state & optional login QR image (PNG)."""

    status: str  # "ONLINE" | "REAUTH_REQUIRED" | "INITIALIZING"
    qr_png_b64: str = ""

    def to_dict(self) -> Dict[str, Any]:
        st = self.status if self.status in CHANNEL_STATUSES else "INITIALIZING"
        out: Dict[str, Any] = {"status": st}
        if self.qr_png_b64:
            out["qr_png_b64"] = self.qr_png_b64
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ChannelStatusEvent":
        st = str(raw.get("status") or "INITIALIZING")
        if st not in CHANNEL_STATUSES:
            st = "INITIALIZING"
        return cls(status=st, qr_png_b64=str(raw.get("qr_png_b64") or ""))


@dataclass(frozen=True)
class TurnReadyEvent:
    """`channel.turn_ready` — debounced, channel-agnostic conversation turn."""

    event_id: str
    conversation_ref: str
    turn_revision: str
    role: str  # "customer" | "owner"
    display_name: str
    items: Tuple[TurnMediaItem, ...]
    context: Tuple[ContextSnippet, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "conversation_ref": self.conversation_ref,
            "turn_revision": self.turn_revision,
            "role": self.role,
            "peer_profile": {"display_name": self.display_name},
            "items": [it.to_dict() for it in self.items],
            "context": [c.to_dict() for c in self.context],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TurnReadyEvent":
        prof = raw.get("peer_profile") if isinstance(raw.get("peer_profile"), dict) else {}
        raw_items = raw.get("items") if isinstance(raw.get("items"), list) else []
        raw_ctx = raw.get("context") if isinstance(raw.get("context"), list) else []
        return cls(
            event_id=str(raw.get("event_id") or ""),
            conversation_ref=str(raw.get("conversation_ref") or ""),
            turn_revision=str(raw.get("turn_revision") or ""),
            role="owner" if raw.get("role") == "owner" else "customer",
            display_name=str(prof.get("display_name") or raw.get("display_name") or ""),
            items=tuple(TurnMediaItem.from_dict(x) for x in raw_items if isinstance(x, dict)),
            context=tuple(ContextSnippet.from_dict(x) for x in raw_ctx if isinstance(x, dict)),
        )


@dataclass(frozen=True)
class FriendRequestEvent:
    """`channel.friend_event` — incoming contact request or auto-accept notice."""

    request_ref: str
    display_name: str
    verification_text: str
    auto_accepted: bool = False
    conversation_ref: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "request_ref": self.request_ref,
            "display_name": self.display_name,
            "verification_text": self.verification_text,
            "auto_accepted": bool(self.auto_accepted),
        }
        if self.conversation_ref:
            out["conversation_ref"] = self.conversation_ref
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "FriendRequestEvent":
        return cls(
            request_ref=str(raw.get("request_ref") or ""),
            display_name=str(raw.get("display_name") or ""),
            verification_text=str(raw.get("verification_text") or ""),
            auto_accepted=bool(raw.get("auto_accepted", False)),
            conversation_ref=str(raw.get("conversation_ref") or ""),
        )


@dataclass(frozen=True)
class IntentOutcomeEvent:
    """`channel.intent_outcome` — asynchronous delivery verdict (5-enum strict)."""

    intent_id: str
    status: str  # DELIVERED | ABORTED_SUPERSEDED | RATE_DEFERRED | SESSION_UNAVAILABLE | INVALID_INTENT
    idempotency_key: str = ""
    conversation_ref: str = ""

    def to_dict(self) -> Dict[str, Any]:
        st = self.status if self.status in INTENT_OUTCOME_STATUSES else "SESSION_UNAVAILABLE"
        return {
            "intent_id": self.intent_id,
            "status": st,
            "idempotency_key": self.idempotency_key,
            "conversation_ref": self.conversation_ref,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "IntentOutcomeEvent":
        st = str(raw.get("status") or "SESSION_UNAVAILABLE")
        if st not in INTENT_OUTCOME_STATUSES:
            st = "SESSION_UNAVAILABLE"
        return cls(
            intent_id=str(raw.get("intent_id") or ""),
            status=st,
            idempotency_key=str(raw.get("idempotency_key") or ""),
            conversation_ref=str(raw.get("conversation_ref") or ""),
        )


# ---------------------------------------------------------------------------
# 4.2 Brain -> Gateway Declarative Intents
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OutboundAction:
    """Single message action inside a ReplyIntent (text or standard media payload)."""

    kind: str  # "text" | "image" | "audio" | "video"
    text: str = ""
    mime_type: str = ""
    data_b64: str = ""
    filename: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"kind": self.kind}
        if self.text:
            out["text"] = self.text
        if self.mime_type:
            out["mime_type"] = self.mime_type
        if self.data_b64:
            out["data_b64"] = self.data_b64
        if self.filename:
            out["filename"] = self.filename
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "OutboundAction":
        return cls(
            kind=str(raw.get("kind") or "text"),
            text=str(raw.get("text") or ""),
            mime_type=str(raw.get("mime_type") or ""),
            data_b64=str(raw.get("data_b64") or ""),
            filename=str(raw.get("filename") or ""),
        )


@dataclass(frozen=True)
class ReplyIntent:
    """`channel.submit_reply_intent` — conditional declarative reply submission."""

    idempotency_key: str
    conversation_ref: str
    expected_turn_revision: str
    actions: Tuple[OutboundAction, ...]
    abort_conditions: Tuple[str, ...] = DEFAULT_ABORT_CONDITIONS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key,
            "conversation_ref": self.conversation_ref,
            "expected_turn_revision": self.expected_turn_revision,
            "abort_conditions": list(self.abort_conditions),
            "actions": [a.to_dict() for a in self.actions],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ReplyIntent":
        raw_actions = raw.get("actions") if isinstance(raw.get("actions"), list) else []
        raw_aborts = raw.get("abort_conditions")
        aborts = (
            tuple(str(x) for x in raw_aborts if isinstance(x, str))
            if isinstance(raw_aborts, list)
            else DEFAULT_ABORT_CONDITIONS
        )
        return cls(
            idempotency_key=str(raw.get("idempotency_key") or ""),
            conversation_ref=str(raw.get("conversation_ref") or ""),
            expected_turn_revision=str(raw.get("expected_turn_revision") or ""),
            actions=tuple(OutboundAction.from_dict(x) for x in raw_actions if isinstance(x, dict)),
            abort_conditions=aborts,
        )


@dataclass(frozen=True)
class ConversationPolicyIntent:
    """`channel.set_conversation_policy` — human operator pause/resume/list control."""

    action: str  # "pause" | "resume" | "list"
    conversation_ref: str = ""
    peer_query: str = ""
    duration_sec: int = 1800

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "conversation_ref": self.conversation_ref,
            "peer_query": self.peer_query,
            "duration_sec": int(self.duration_sec),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ConversationPolicyIntent":
        return cls(
            action=str(raw.get("action") or "list"),
            conversation_ref=str(raw.get("conversation_ref") or ""),
            peer_query=str(raw.get("peer_query") or ""),
            duration_sec=int(raw.get("duration_sec") or 1800),
        )


@dataclass(frozen=True)
class FriendDecisionIntent:
    """`channel.decide_friend_request` — owner friend request approval/ignore/list."""

    action: str  # "accept" | "accept_all" | "ignore" | "list"
    request_ref: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "request_ref": self.request_ref,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "FriendDecisionIntent":
        return cls(
            action=str(raw.get("action") or "list"),
            request_ref=str(raw.get("request_ref") or ""),
        )


@dataclass
class GatewayEventBatch:
    """Drained batch of inbound gateway events for a single orchestrator cycle."""

    statuses: List[ChannelStatusEvent] = field(default_factory=list)
    turns: List[TurnReadyEvent] = field(default_factory=list)
    friend_events: List[FriendRequestEvent] = field(default_factory=list)
    outcomes: List[IntentOutcomeEvent] = field(default_factory=list)


@runtime_checkable
class ChannelGatewayPort(Protocol):
    """Abstract transport port implemented by `TwinTransport` and `TunnelTransport`."""

    def drain_events(self, *, timeout_sec: float = 0.0) -> GatewayEventBatch:
        """Drain any newly arrived gateway events."""
        ...

    def submit_reply_intent(self, intent: ReplyIntent) -> Dict[str, Any]:
        """Submit a conditional reply intent; immediately returns `{'status': 'QUEUED', 'intent_id': ...}`."""
        ...

    def set_conversation_policy(self, intent: ConversationPolicyIntent) -> Dict[str, Any]:
        """Pause, resume, or list human-taken-over conversations."""
        ...

    def decide_friend_request(self, intent: FriendDecisionIntent) -> Dict[str, Any]:
        """List, accept, or ignore pending friend requests."""
        ...

    def close(self) -> None:
        """Release underlying transport resources."""
        ...
