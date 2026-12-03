# Open Sales Brain — AI Agent & Developer Guide

1. **Read First**: Start every task by reading `CODEBASE_MAP.md` (~45 lines). Locate symbols with `rg -n` instead of reading entire files unnecessarily.
2. **Architecture Boundary**:
   - `open_pilot/` owns multimodal sales reasoning, SKU sizing/floor-price guardrails, 1v1 CRM memory, owner natural-language live tuning, and PII redaction.
   - `open_pilot/channel_port.py` is the **sole** boundary between the brain and any messaging transport (`TwinTransport` for offline simulation, `TunnelTransport` for outbound TLS WebSocket gateway streaming).
   - Keep `open_pilot/` channel-agnostic so the same sales brain runs unchanged across `TwinTransport`, `TunnelTransport`, and future omnichannel gateways.
3. **One-Line Verification Commands** (Python 3.9.6+ `/usr/bin/python3`, always pass `-q`):
   - Full unit & security test suite: `/usr/bin/python3 -m unittest discover -s tests -q`
   - 6-scenario digital twin benchmark (`<1.5s`, 0 tokens): `/usr/bin/python3 scripts/sim_e2e.py`
   - Live LLM connectivity probe: `/usr/bin/python3 scripts/diag.py --config templates/tenant.example.json --test-llm`
   - Live LLM 6-scenario verification: `/usr/bin/python3 scripts/sim_e2e.py --live`
   - Interactive local tuning playground: `/usr/bin/python3 scripts/playground.py --web`
4. **Extension Slots for Secondary Development (Codex / Claude Code)**:
   - **Custom Business Tools**: Decorate functions with `@register_tool(name=..., description=..., parameters=...)` in `open_pilot/catalog.py` (or import your module before starting `SalesOrchestrator`).
   - **Universal LLM Configuration**: `UniversalLLMEngine` (`open_pilot/engine_llm.py`) auto-detects OpenAI Chat/Responses, Anthropic Claude, Google Gemini, Volcengine Ark, DeepSeek, Qwen, Kimi, GLM, OpenRouter, OneAPI relays, and Ollama. Custom backends can also implement the `LLMProvider` protocol.
   - **Sales Persona & Catalog**: Edit `templates/persona.sales.json` and `templates/catalog.apparel.json`; run `scripts/sim_e2e.py` after prompt edits to ensure floor-price (`floor_price`) and owner-handoff invariants stay green.
5. **Compatibility & Network Rules**:
   - Maintain Python 3.9+ compatibility (`from __future__ import annotations`; no backslashes inside `{...}` f-string expressions).
   - `TunnelTransport` and domestic China API endpoints bypass system proxies directly (`ProxyHandler({})` / direct socket), while overseas LLM endpoints (`openai.com`, `anthropic.com`, `googleapis.com`, `openrouter.ai`) respect system/configured proxies automatically (`llm.proxy_mode = "auto"`).
