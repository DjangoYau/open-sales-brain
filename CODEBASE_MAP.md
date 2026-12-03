# Open Sales Brain — Codebase Map

> Multimodal 1v1 private-domain sales brain with universal LLM compatibility, pluggable tools, live owner tuning, and zero-dependency digital twin verification. Runtime: Python 3.9+ (`python3`).

## 1. Standard Commands

| Task | Command |
| --- | --- |
| Offline unit + boundary guard suite | `/usr/bin/python3 -m unittest discover -s tests -q` |
| 6-scenario digital twin E2E (`<1.5s`, 0 tokens) | `/usr/bin/python3 scripts/sim_e2e.py` |
| Live E2E with any configured LLM key | `/usr/bin/python3 scripts/sim_e2e.py --live` |
| 1-turn live LLM key & network probe | `/usr/bin/python3 scripts/diag.py --config templates/tenant.example.json --test-llm` |
| Interactive local web/CLI playground | `/usr/bin/python3 scripts/playground.py --web` |
| Run brain against tunnel or twin config | `/usr/bin/python3 -m open_pilot.orchestrator --config templates/tenant.example.json` |

## 2. Module Responsibilities & Entrypoints

| File | Responsibility & Key Symbols |
| --- | --- |
| `open_pilot/channel_port.py` | Wire Protocol v1 dataclasses & `ChannelGatewayPort` interface (`TurnReadyEvent`, `ReplyIntent`, `IntentOutcomeEvent`) |
| `open_pilot/config.py` | Runtime & universal multi-provider `llm` configuration (`BrainConfig`, `load_brain_config`; `twin` / `tunnel` modes) |
| `open_pilot/schema.py` | Structured JSON schemas & validators (`BIZ_REPLY_SCHEMA`, `OWNER_DM_SCHEMA`, `validate_decision`) |
| `open_pilot/style.py` | Sales consultant & owner backstage prompt builders (`build_sales_system_prompt`, `load_persona`) |
| `open_pilot/catalog.py` | SKU search, height/weight sizing, floor-price guard, `@register_tool` registry (`ProductCatalog`, `ToolRegistry`) |
| `open_pilot/memory.py` | 1v1 customer CRM profiles, owner live tuning ops & handoff command parser (`CrmMemoryStore`, `parse_owner_handoff_command`) |
| `open_pilot/privacy.py` | Bidirectional local PII & secret redaction (`redact_pii`, `redact_text`, `redact_structure`) |
| `open_pilot/media.py` | Standard JPEG/PNG/WebP, 16kHz WAV, and MP4 keyframe readers (`prepare_image_bytes`, `extract_video_keyframes`) |
| `open_pilot/voice.py` | Domestic Aliyun ASR cache & MiniMax cloned TTS synthesis (`VoiceBridge`) |
| `open_pilot/usage.py` | Per-tenant token & request accounting across all LLM protocols (`ArkUsage`, `normalize_usage`) |
| `open_pilot/engine_llm.py` | `LLMProvider` + adaptive multi-protocol `UniversalLLMEngine` (OpenAI Chat/Responses, Anthropic, Gemini, Ark, DeepSeek, Qwen, Kimi, GLM, OneAPI, Ollama) |
| `open_pilot/engine_ark.py` | Backwards-compatible re-export shim (`ArkEngine = UniversalLLMEngine`) |
| `open_pilot/orchestrator.py` | Async/event-driven sales orchestrator consuming `ChannelGatewayPort` (`SalesOrchestrator`) |
| `open_pilot/transports/twin.py` | Zero-dependency in-memory `DigitalTwinChannel` + `VirtualClock` (`TwinTransport`) |
| `open_pilot/transports/tunnel.py` | Outbound-only direct TLS 1.3 WebSocket JSON-RPC 2.0 client (`TunnelTransport`) |
| `scripts/sim_e2e.py` | 6-scenario commercial E2E digital twin sandbox & hard-invariant judge |
| `scripts/diag.py` | Redacted runtime diagnostic card & `--test-llm` connectivity probe |
| `scripts/playground.py` | Local browser & CLI sales tuning workbench (customer chat + live CRM/handoff inspector) |
