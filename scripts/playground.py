#!/usr/bin/env python3
"""Local interactive sales tuning workbench (split-screen Web UI + CLI simulator)."""
from __future__ import annotations

import argparse
import http.server
import json
import shutil
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from open_pilot.channel_port import OWNER_BROADCAST_REF
from open_pilot.config import BrainConfig
from open_pilot.engine_llm import UniversalLLMEngine
from open_pilot.orchestrator import SalesOrchestrator
from open_pilot.transports.twin import DigitalTwinChannel, TwinTransport, VirtualClock
from scripts.sim_e2e import OfflineSalesStubEngine

_HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Open Sales Brain — 私域销冠本地调参台</title>
<style>
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif; background:#f3f4f6; color:#111827; display:flex; height:100vh; }
  .col { flex:1; display:flex; flex-direction:column; padding:16px; box-sizing:border-box; }
  .chat-box { flex:1; background:#ededed; border-radius:12px; padding:14px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:75%; padding:10px 14px; border-radius:10px; line-height:1.45; font-size:14px; white-space:pre-wrap; }
  .cust { align-self:flex-start; background:#ffffff; }
  .self { align-self:flex-end; background:#95ec69; }
  .op { align-self:flex-end; background:#fde68a; border:1px solid #f59e0b; }
  .bar { display:flex; gap:8px; margin-top:10px; }
  input, select, button { padding:9px 12px; border-radius:8px; border:1px solid #d1d5db; font-size:14px; }
  input { flex:1; }
  button { background:#111827; color:#fff; cursor:pointer; border:none; }
  .card { background:#fff; border-radius:12px; padding:14px; margin-bottom:12px; box-shadow:0 1px 2px rgba(0,0,0,.05); overflow:auto; }
  h3 { margin:0 0 8px 0; font-size:15px; }
  pre { margin:0; font-size:12px; white-space:pre-wrap; color:#374151; }
</style>
</head>
<body>
  <div class="col" style="border-right:1px solid #e5e7eb;">
    <h3>1:1 私聊对话模拟窗（conv_demo_01 · 王姐）</h3>
    <div id="chat" class="chat-box"></div>
    <div class="bar">
      <select id="actor">
        <option value="customer">客户发消息</option>
        <option value="operator">真老板手机插话（触发30m避让）</option>
        <option value="owner_dm">老板后台改库存/口径</option>
      </select>
      <input id="txt" placeholder="输入消息，如：我168cm 54kg 真丝连衣裙900卖吗 / 黑盘水鬼多少钱"/>
      <button onclick="sendMsg()">发送</button>
    </div>
  </div>
  <div class="col">
    <div class="card" style="flex:1;">
      <h3>实时 1v1 客户 CRM 画像 & 接管状态</h3>
      <pre id="crm">等待对话...</pre>
    </div>
    <div class="card" style="flex:1;">
      <h3>老板后台收到的跟单提醒卡片</h3>
      <pre id="alerts">暂无高意向弹窗</pre>
    </div>
    <div class="card" style="flex:1;">
      <h3>实时商品库快照（含内部底价红线）</h3>
      <pre id="cat"></pre>
    </div>
  </div>
<script>
async function refresh() {
  const r = await fetch('/api/state');
  const d = await r.json();
  const chat = document.getElementById('chat');
  chat.innerHTML = '';
  for (const m of d.messages) {
    const div = document.createElement('div');
    div.className = 'msg ' + (m.sender === 'customer' ? 'cust' : (m.sender === 'human_operator' ? 'op' : 'self'));
    div.textContent = (m.sender === 'human_operator' ? '[真老板手机插话] ' : '') + m.text;
    chat.appendChild(div);
  }
  chat.scrollTop = chat.scrollHeight;
  document.getElementById('crm').textContent = JSON.stringify({paused: d.paused, profile: d.profile}, null, 2);
  document.getElementById('alerts').textContent = d.owner_alerts.join('\\n\\n---\\n\\n') || '暂无高意向弹窗';
  document.getElementById('cat').textContent = JSON.stringify(d.catalog, null, 2);
}
async function sendMsg() {
  const actor = document.getElementById('actor').value;
  const text = document.getElementById('txt').value.trim();
  if (!text) return;
  document.getElementById('txt').value = '';
  await fetch('/api/send', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({actor, text})});
  await refresh();
}
document.getElementById('txt').addEventListener('keydown', e => { if (e.key === 'Enter') sendMsg(); });
refresh();
</script>
</body>
</html>
"""


class PlaygroundWorkbench:
    def __init__(self, *, live_ark: bool = False):
        self._tmp = tempfile.TemporaryDirectory(prefix="open_sales_playground_")
        root = Path(self._tmp.name)
        assets = root / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        for fname in ("watch_sub_black_01.jpg", "apparel_silk_dress_01.jpg"):
            (assets / fname).write_bytes(b"\xff\xd8\xff\xd9")
        cat_dst = root / "catalog.json"
        shutil.copy2(REPO_ROOT / "templates" / "catalog.apparel.json", cat_dst)
        persona_dst = root / "persona.json"
        shutil.copy2(REPO_ROOT / "templates" / "persona.sales.json", persona_dst)

        self.cfg = BrainConfig(
            tenant_id="local-playground",
            store_name="星耀臻选轻奢馆",
            industry="apparel_and_watch",
            channel_mode="twin",
            base_dir=root,
            runtime_dir=root / "runtime",
            assets_dir=assets,
            catalog_path=cat_dst,
            persona_path=persona_dst,
        )
        self.clock = VirtualClock()
        self.twin = DigitalTwinChannel(
            clock=self.clock,
            store_name=self.cfg.store_name,
            debounce_sec=0.0,
            delivery_delay_sec=0.0,
        )
        engine = (
            UniversalLLMEngine(
                provider=self.cfg.llm_provider,
                api_key=self.cfg.llm_api_key or None,
                api_key_file=(self.cfg.llm_api_key_file or self.cfg.ark_api_key_file) or None,
                base_url=self.cfg.llm_base_url,
                main_model=self.cfg.llm_main_model,
                fast_model=self.cfg.llm_fast_model,
                proxy_mode=self.cfg.llm_proxy_mode,
                proxy_url=self.cfg.llm_proxy_url,
                tenant_id=self.cfg.tenant_id,
            )
            if live_ark
            else OfflineSalesStubEngine()
        )
        self.orch = SalesOrchestrator(
            self.cfg,
            TwinTransport(twin=self.twin),
            engine=engine,
            clock=self.clock,
            sleep_fn=lambda _: None,
            sync_workers=True,
        )
        self.demo_ref = "conv_demo_01"

    def interact(self, actor: str, text: str) -> Dict[str, Any]:
        if actor == "operator":
            self.twin.inject_human_operator_reply(self.demo_ref, text)
        elif actor == "owner_dm":
            self.twin.inject_owner_message(text)
        else:
            self.twin.inject_customer_message(self.demo_ref, text, display_name="王姐")
        self.orch.step()
        self.clock.advance(1.0)
        self.orch.step()
        return self.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        msgs = [
            {"sender": m.sender, "kind": m.kind, "text": m.text}
            for m in self.twin.history.get(self.demo_ref, [])
        ]
        alerts = [m.text for m in self.twin.agent_replies(OWNER_BROADCAST_REF)]
        return {
            "messages": msgs,
            "paused": self.twin.is_paused(self.demo_ref),
            "profile": self.orch.memory.get_customer(self.demo_ref),
            "owner_alerts": alerts,
            "catalog": self.orch.catalog.list_products(),
        }

    def close(self) -> None:
        self.orch.close()
        self._tmp.cleanup()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Open Sales Brain local tuning playground")
    parser.add_argument("--web", action="store_true", help="Start local split-screen browser playground")
    parser.add_argument("--port", type=int, default=8899, help="Local HTTP port for --web (default: 8899)")
    parser.add_argument("--live", action="store_true", help="Use real configured LLM API key")
    parser.add_argument("--live-ark", action="store_true", help="Alias for --live")
    args = parser.parse_args(argv)

    wb = PlaygroundWorkbench(live_ark=bool(args.live or args.live_ark))
    try:
        if args.web:
            class _Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt, *a):
                    return

                def do_GET(self):
                    path = urllib.parse.urlsplit(self.path).path
                    if path == "/api/state":
                        body = json.dumps(wb.snapshot(), ensure_ascii=False).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)

                def do_POST(self):
                    n = int(self.headers.get("Content-Length") or "0")
                    raw = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                    snap = wb.interact(str(raw.get("actor") or "customer"), str(raw.get("text") or ""))
                    body = json.dumps(snap, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)

            srv = http.server.HTTPServer(("127.0.0.1", args.port), _Handler)
            print(f"Open Sales Brain Playground running at http://127.0.0.1:{args.port}")
            srv.serve_forever()
            return 0

        print("=== Open Sales Brain CLI Playground (type 'quit' to exit, prefix '/op ' for boss phone, '/owner ' for boss DM) ===")
        while True:
            line = input("You> ").strip()
            if line in ("quit", "exit"):
                break
            if not line:
                continue
            if line.startswith("/op "):
                snap = wb.interact("operator", line[4:])
            elif line.startswith("/owner "):
                snap = wb.interact("owner_dm", line[7:])
            else:
                snap = wb.interact("customer", line)
            if snap["messages"]:
                print("Bot>", snap["messages"][-1]["text"])
    finally:
        wb.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
