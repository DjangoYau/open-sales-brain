"""Pure event-driven business sales orchestrator consuming `ChannelGatewayPort`."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from open_pilot.catalog import (
    GLOBAL_TOOL_REGISTRY,
    ProductCatalog,
    ToolRegistry,
    all_tool_declarations,
    execute_biz_tool,
    format_handoff_card,
)
from open_pilot.channel_port import (
    OWNER_BROADCAST_REF,
    ChannelGatewayPort,
    ConversationPolicyIntent,
    FriendDecisionIntent,
    OutboundAction,
    ReplyIntent,
    TurnReadyEvent,
)
from open_pilot.config import BrainConfig, load_brain_config
from open_pilot.engine_llm import LLMProvider, UniversalLLMEngine
from open_pilot.media import extract_video_keyframes, sniff_image_mime
from open_pilot.memory import (
    CrmMemoryStore,
    apply_owner_tuning_ops,
    parse_owner_friend_command,
    parse_owner_handoff_command,
    parse_quick_owner_catalog_command,
)
from open_pilot.privacy import redact_text
from open_pilot.schema import DecisionError
from open_pilot.style import build_owner_system_prompt, build_sales_system_prompt, load_persona
from open_pilot.voice import VoiceBridge


class SalesOrchestrator:
    """Platform-agnostic 1v1 private-domain sales brain driven solely by `ChannelGatewayPort`."""

    def __init__(
        self,
        cfg: BrainConfig,
        gateway: ChannelGatewayPort,
        *,
        engine: Optional[LLMProvider] = None,
        tool_registry: Optional[ToolRegistry] = None,
        clock: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        sync_workers: bool = False,
        asr_callable: Optional[Callable[[bytes], Optional[str]]] = None,
    ):
        self.cfg = cfg
        self.cfg.ensure_runtime_dirs()
        self.gateway = gateway
        self._clock = clock
        self._sleep = sleep_fn
        self._sync_workers = sync_workers
        self._stop_event = threading.Event()

        self.catalog = ProductCatalog(cfg.catalog_path)
        self.memory = CrmMemoryStore(cfg.crm_memory_path)
        self.persona = load_persona(cfg.persona_path)
        self.tool_registry = tool_registry if tool_registry is not None else GLOBAL_TOOL_REGISTRY
        self.voice = VoiceBridge(cfg, asr_callable=asr_callable)
        self.engine: LLMProvider = engine if engine is not None else UniversalLLMEngine(
            provider=cfg.llm_provider,
            api_key=cfg.llm_api_key or None,
            api_key_file=(cfg.llm_api_key_file or cfg.ark_api_key_file) or None,
            base_url=cfg.llm_base_url or (cfg.ark_base_url if cfg.ark_base_url != "https://ark.cn-beijing.volces.com/api/v3" else ""),
            main_model=cfg.llm_main_model or (cfg.ark_main_model if cfg.ark_main_model != "doubao-seed-2-1-pro-260915" else ""),
            fast_model=cfg.llm_fast_model or cfg.ark_fast_model,
            thinking_mode=cfg.llm_thinking or cfg.ark_thinking,
            proxy_mode=cfg.llm_proxy_mode,
            proxy_url=cfg.llm_proxy_url,
            timeout=cfg.llm_timeout_sec,
            usage_file=cfg.usage_path,
            tenant_id=cfg.tenant_id,
        )

        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = (
            None if sync_workers else concurrent.futures.ThreadPoolExecutor(max_workers=cfg.worker_threads)
        )
        self._inflight: Dict[str, Tuple[TurnReadyEvent, concurrent.futures.Future]] = {}
        self._pending_friend_refs: Dict[str, str] = {}
        self.channel_status: str = "INITIALIZING"
        self._interactive_cli: bool = False
        self._last_qr_sha256: str = ""
        self._last_announced_status: str = ""
        self._started_at: float = self._clock()
        self._stats: Dict[str, int] = {
            "turns_received": 0,
            "intents_queued": 0,
            "outcomes_delivered": 0,
            "outcomes_aborted_superseded": 0,
            "outcomes_rate_deferred": 0,
            "outcomes_unavailable": 0,
            "owner_handoffs_sent": 0,
            "friend_events_seen": 0,
            "errors": 0,
        }

    def close(self) -> None:
        self._stop_event.set()
        if self._executor is not None:
            self._executor.shutdown(wait=False)
        self.gateway.close()

    def _build_turn_prompt(self, turn: TurnReadyEvent) -> Tuple[str, List[Dict[str, Any]]]:
        media_items: List[Dict[str, Any]] = []
        lines: List[str] = []

        if turn.context:
            lines.append("【近期对话上下文】")
            for ctx_row in turn.context[-6:]:
                speaker = "我方" if ctx_row.sender == "self" else "客户"
                lines.append(f"{speaker}：{redact_text(ctx_row.text)}")

        lines.append("【客户本轮连续发来的消息】")
        for idx, item in enumerate(turn.items):
            if item.kind == "image":
                if item.data_b64:
                    media_items.append({
                        "kind": "image",
                        "mime_type": item.mime_type or "image/jpeg",
                        "data_b64": item.data_b64,
                    })
                lines.append(f"客户发来{item.text or '[图片]'}")
            elif item.kind == "video":
                frames = list(item.frames_b64)
                if not frames and item.data_b64:
                    try:
                        frames = extract_video_keyframes(base64.b64decode(item.data_b64), max_frames=3)
                    except Exception:
                        frames = []
                if frames:
                    media_items.append({"kind": "video", "frames_b64": frames})
                lines.append(f"客户发来{item.text or '[视频]'}")
            elif item.kind == "audio":
                transcript: Optional[str] = None
                if item.data_b64:
                    try:
                        wav_bytes = base64.b64decode(item.data_b64)
                        ref_key = item.item_ref or f"{turn.event_id}:{idx}"
                        transcript = self.voice.transcribe_audio(ref_key, wav_bytes)
                    except Exception:
                        transcript = None
                lines.append(f"客户语音：{transcript or item.text or '[语音消息]'}")
            else:
                lines.append(f"客户：{redact_text(item.text)}")
        return "\n".join(lines), media_items

    def _dispatch_policy(self, action: str, peer_query: str, duration_sec: int) -> str:
        resolved_ref = self.memory.resolve_customer_ref(peer_query) or ""
        res = self.gateway.set_conversation_policy(
            ConversationPolicyIntent(
                action=action,
                conversation_ref=resolved_ref,
                peer_query=peer_query,
                duration_sec=duration_sec,
            )
        )
        return str(res.get("summary") or ("已执行策略操作" if res.get("ok") else "策略操作未生效"))

    def _run_owner_turn(self, turn: TurnReadyEvent) -> Dict[str, Any]:
        combined_text = "\n".join(it.text.strip() for it in turn.items if it.text.strip()).strip()

        # 1. Friend request approval commands
        f_cmd = parse_owner_friend_command(combined_text, has_pending=bool(self._pending_friend_refs))
        if f_cmd is not None:
            act, target = f_cmd
            res = self.gateway.decide_friend_request(
                FriendDecisionIntent(action=act, request_ref=target or "")
            )
            if act in ("accept", "accept_all", "ignore") and res.get("ok"):
                if act == "accept_all":
                    self._pending_friend_refs.clear()
                elif target:
                    self._pending_friend_refs.pop(target, None)
            return {"action": "reply", "text": str(res.get("summary") or "已处理好友申请指令。")}

        # 2. Human operator pause / resume / list commands
        h_cmd = parse_owner_handoff_command(combined_text)
        if h_cmd is not None:
            act, target = h_cmd
            summary = self._dispatch_policy(act, target or "", self.cfg.human_takeover_pause_sec)
            return {"action": "reply", "text": summary}

        # 3. Zero-latency deterministic stock update
        quick_stock = parse_quick_owner_catalog_command(combined_text)
        if quick_stock is not None:
            audit = apply_owner_tuning_ops(
                [quick_stock],
                memory=self.memory,
                catalog=self.catalog,
                policy_dispatcher=self._dispatch_policy,
                default_pause_sec=self.cfg.human_takeover_pause_sec,
            )
            return {"action": "reply", "text": "；".join(audit) if audit else "已处理库存更新。"}

        # 4. General natural-language owner tuning via LLMProvider
        system_prompt = build_owner_system_prompt(
            self.cfg,
            self.memory,
            catalog_overview=self.catalog.render_brief_overview(),
        )
        decision = self.engine.generate(
            combined_text,
            system=system_prompt,
            category="owner_dm",
            allow_tuning_ops=True,
        )
        ops = decision.get("tuning_ops") or []
        if ops:
            apply_owner_tuning_ops(
                ops,
                memory=self.memory,
                catalog=self.catalog,
                policy_dispatcher=self._dispatch_policy,
                default_pause_sec=self.cfg.human_takeover_pause_sec,
            )
        return decision

    def _notify_owners(self, idempotency_key: str, card_text: str) -> None:
        intent = ReplyIntent(
            idempotency_key=idempotency_key,
            conversation_ref=OWNER_BROADCAST_REF,
            expected_turn_revision="owner_broadcast",
            actions=(OutboundAction(kind="text", text=card_text),),
            abort_conditions=(),
        )
        self.gateway.submit_reply_intent(intent)
        self._stats["owner_handoffs_sent"] += 1

    def _run_customer_turn(self, turn: TurnReadyEvent) -> Dict[str, Any]:
        if turn.display_name:
            self.memory.update_customer(turn.conversation_ref, display_name=turn.display_name)

        prompt, media_items = self._build_turn_prompt(turn)
        system_prompt = build_sales_system_prompt(
            self.cfg,
            self.persona,
            self.memory,
            conversation_ref=turn.conversation_ref,
            peer_name=turn.display_name,
            catalog_overview=self.catalog.render_brief_overview(),
        )
        handoff_notified = False
        urgent_handoff = False

        def _on_handoff(urgency: str, reason: str, customer_summary: str) -> Dict[str, Any]:
            nonlocal handoff_notified, urgent_handoff
            card = format_handoff_card(
                store_name=self.cfg.store_name,
                conversation_ref=turn.conversation_ref,
                peer_name=turn.display_name,
                urgency=urgency,
                reason=reason,
                customer_summary=customer_summary,
            )
            self._notify_owners(f"handoff:{turn.conversation_ref}:{turn.turn_revision}", card)
            handoff_notified = True
            if urgency == "urgent":
                urgent_handoff = True
            return {"owners_notified": 1}

        def _tool_exec(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            return execute_biz_tool(
                name,
                args,
                catalog=self.catalog,
                on_handoff=_on_handoff,
                registry=self.tool_registry,
                tool_context={
                    "conversation_ref": turn.conversation_ref,
                    "display_name": turn.display_name,
                    "tenant_id": self.cfg.tenant_id,
                },
            )

        decision = self.engine.generate(
            prompt,
            system=system_prompt,
            media=media_items,
            category="customer_dm",
            allow_tuning_ops=False,
            tools=all_tool_declarations(self.tool_registry),
            tool_executor=_tool_exec,
            max_reply_len=int(self.persona.get("max_reply_chars") or 240),
        )

        if not handoff_notified and isinstance(decision.get("handoff"), dict):
            h = decision["handoff"]
            _on_handoff(h["urgency"], h["reason"], h["customer_summary"])

        crm_upd = decision.get("crm_updates")
        inquiry_snippet = " / ".join(it.text for it in turn.items if it.text)[:80]
        self.memory.update_customer(
            turn.conversation_ref,
            crm_upd if isinstance(crm_upd, dict) else None,
            display_name=turn.display_name,
            inquiry_note=inquiry_snippet,
        )
        decision["_urgent_handoff"] = urgent_handoff
        return decision

    def _submit_decision(self, turn: TurnReadyEvent, decision: Dict[str, Any]) -> None:
        if decision.get("action") != "reply":
            return
        reply_text = str(decision.get("text") or "").strip()
        if not reply_text:
            return

        actions: List[OutboundAction] = [OutboundAction(kind="text", text=reply_text)]

        if decision.get("voice_reply") and self.cfg.tts_enabled:
            try:
                wav_bytes = self.voice.synthesize_reply_wav_bytes(reply_text)
                actions.append(
                    OutboundAction(
                        kind="audio",
                        mime_type="audio/wav",
                        data_b64=base64.b64encode(wav_bytes).decode("ascii"),
                        filename="reply.wav",
                    )
                )
            except Exception:
                pass

        for rel_media in decision.get("send_media_ids") or ():
            try:
                asset_path = self.cfg.safe_asset_path(rel_media)
            except Exception:
                continue
            if asset_path.is_file():
                raw = asset_path.read_bytes()
                if raw:
                    actions.append(
                        OutboundAction(
                            kind="image",
                            mime_type=sniff_image_mime(raw),
                            data_b64=base64.b64encode(raw).decode("ascii"),
                            filename=asset_path.name,
                        )
                    )

        intent = ReplyIntent(
            idempotency_key=f"reply:{turn.conversation_ref}:{turn.turn_revision}",
            conversation_ref=turn.conversation_ref,
            expected_turn_revision=turn.turn_revision,
            actions=tuple(actions),
        )
        res = self.gateway.submit_reply_intent(intent)
        if res.get("status") == "QUEUED":
            self._stats["intents_queued"] += 1

        if decision.get("_urgent_handoff") and self.cfg.handoff_auto_pause_urgent:
            self.gateway.set_conversation_policy(
                ConversationPolicyIntent(
                    action="pause",
                    conversation_ref=turn.conversation_ref,
                    duration_sec=self.cfg.human_takeover_pause_sec,
                )
            )

    def _collect_inflight(self) -> None:
        done_refs = [ref for ref, (_, fut) in self._inflight.items() if fut.done()]
        for ref in done_refs:
            turn, fut = self._inflight.pop(ref)
            if fut.cancelled():
                continue
            try:
                dec = fut.result()
            except Exception as exc:
                self._stats["errors"] += 1
                self._last_error = f"{type(exc).__name__}: {str(exc)[:180]}"
                if self._interactive_cli:
                    print(f"[Open Sales Brain] 处理轮次异常: {self._last_error}", flush=True)
                continue
            self._submit_decision(turn, dec)

    def write_status_heartbeat(self) -> None:
        now = self._clock()
        payload = {
            "tenant_id": self.cfg.tenant_id,
            "store_name": self.cfg.store_name,
            "channel_mode": self.cfg.channel_mode,
            "channel_status": self.channel_status,
            "pid": os.getpid(),
            "started_at": round(self._started_at, 1),
            "heartbeat_at": round(now, 1),
            "inflight_workers": len(self._inflight),
            "catalog_sku_count": len(self.catalog.list_products()),
            "crm_customer_count": len(self.memory.list_customers()),
            "last_error": getattr(self, "_last_error", ""),
            "stats": dict(self._stats),
        }
        self.cfg.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cfg.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self.cfg.status_path))

    def step(self, *, timeout_sec: float = 0.0) -> Dict[str, Any]:
        """Run a single non-blocking orchestration cycle."""
        batch = self.gateway.drain_events(timeout_sec=timeout_sec)

        for st_ev in batch.statuses:
            self.channel_status = st_ev.status
            qr_file = self.cfg.runtime_dir / "login-qr.png"
            if st_ev.qr_png_b64:
                try:
                    qr_bytes = base64.b64decode(st_ev.qr_png_b64)
                    qr_file.write_bytes(qr_bytes)
                    digest = hashlib.sha256(qr_bytes).hexdigest()
                    if digest != self._last_qr_sha256:
                        self._last_qr_sha256 = digest
                        if self._interactive_cli:
                            print(f"[Open Sales Brain] 请扫码完成通道登录，二维码已生成: {qr_file}", flush=True)
                            if sys.platform == "darwin" and os.environ.get("OPEN_PILOT_NO_OPEN_QR") != "1":
                                try:
                                    subprocess.Popen(
                                        ["open", str(qr_file)],
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                    )
                                except Exception:
                                    pass
                except Exception:
                    pass
            if st_ev.status == "INITIALIZING" and self._last_announced_status == "ONLINE":
                if self._interactive_cli:
                    print("[Open Sales Brain] 网关连接中断，正在自动重连...", flush=True)
            if st_ev.status == "ONLINE" and self._last_announced_status != "ONLINE":
                self._last_qr_sha256 = ""
                try:
                    if qr_file.is_file():
                        qr_file.unlink()
                except OSError:
                    pass
                if self._interactive_cli:
                    print("[Open Sales Brain] 通道已上线 (ONLINE)，正在监听 1v1 私聊咨询...", flush=True)
            self._last_announced_status = st_ev.status

        for fr_ev in batch.friend_events:
            self._stats["friend_events_seen"] += 1
            if not fr_ev.auto_accepted:
                self._pending_friend_refs[fr_ev.request_ref] = fr_ev.display_name
            elif fr_ev.conversation_ref and fr_ev.display_name:
                self.memory.update_customer(fr_ev.conversation_ref, display_name=fr_ev.display_name)

        for out_ev in batch.outcomes:
            if out_ev.status == "DELIVERED":
                self._stats["outcomes_delivered"] += 1
            elif out_ev.status == "ABORTED_SUPERSEDED":
                self._stats["outcomes_aborted_superseded"] += 1
            elif out_ev.status == "RATE_DEFERRED":
                self._stats["outcomes_rate_deferred"] += 1
            else:
                self._stats["outcomes_unavailable"] += 1

        for turn in batch.turns:
            self._stats["turns_received"] += 1
            # Cancel any superseded in-flight worker on the same conversation_ref
            if turn.conversation_ref in self._inflight:
                _, prev_fut = self._inflight.pop(turn.conversation_ref)
                prev_fut.cancel()

            if self._sync_workers or self._executor is None:
                try:
                    dec = self._run_owner_turn(turn) if turn.role == "owner" else self._run_customer_turn(turn)
                    self._submit_decision(turn, dec)
                except (DecisionError, Exception):
                    self._stats["errors"] += 1
            else:
                def _worker(t: TurnReadyEvent = turn) -> Dict[str, Any]:
                    return self._run_owner_turn(t) if t.role == "owner" else self._run_customer_turn(t)

                self._inflight[turn.conversation_ref] = (turn, self._executor.submit(_worker))

        self._collect_inflight()
        self.write_status_heartbeat()
        return {"stats": dict(self._stats), "channel_status": self.channel_status}

    def run_forever(self) -> None:
        def _handle_sig(_signum, _frame):
            self._stop_event.set()

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)
        try:
            while not self._stop_event.is_set():
                try:
                    self.step(timeout_sec=self.cfg.poll_interval_sec)
                except Exception:
                    self._stats["errors"] += 1
                    self._sleep(self.cfg.poll_interval_sec)
        finally:
            self.close()


def build_default_gateway(cfg: BrainConfig) -> ChannelGatewayPort:
    if cfg.channel_mode == "tunnel":
        from open_pilot.transports.tunnel import TunnelTransport

        return TunnelTransport(
            gateway_url=cfg.gateway_url,
            api_key=cfg.gateway_api_key,
            ca_file=cfg.gateway_ca_file or None,
            tenant_id=cfg.tenant_id,
        )
    from open_pilot.transports.twin import TwinTransport

    return TwinTransport(store_name=cfg.store_name)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Open Sales Brain 1v1 private-domain orchestrator")
    parser.add_argument("--config", required=True, help="Path to tenant/brain JSON configuration")
    parser.add_argument("--once", action="store_true", help="Run a single step cycle and exit")
    args = parser.parse_args(argv)

    cfg = load_brain_config(args.config)
    llm_info = cfg.resolve_llm_summary()
    print(
        f"[Open Sales Brain] 门店={cfg.store_name} | 模型={llm_info['provider']}/{llm_info['model']} "
        f"({llm_info['protocol']}, 路由={llm_info['proxy_route']}, 密钥={llm_info['key_source']})",
        flush=True,
    )
    if not llm_info["key_configured"]:
        print(
            "[Open Sales Brain] 警告: 尚未检测到任何大模型 API Key！请设置环境变量 "
            "(LLM_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY / DEEPSEEK_API_KEY / ARK_API_KEY) "
            "或在配置文件 `llm.api_key` 中填写。",
            flush=True,
        )
    gw = build_default_gateway(cfg)
    orch = SalesOrchestrator(cfg, gw)
    orch._interactive_cli = True
    if args.once:
        orch.step(timeout_sec=0.1)
        orch.close()
        return 0
    orch.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
