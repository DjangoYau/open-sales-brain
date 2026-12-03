# Open Sales Brain

**Open Sales Brain** is an Apache-2.0 licensed, multimodal 1v1 private-domain sales & customer-consulting agent engine built for rapid secondary customization with Codex / Claude Code.

## Key Capabilities

- **Universal Zero-Dependency LLM Engine**: Plug in **any** API key out of the box (`open_pilot/engine_llm.py`) — auto-detects and speaks native OpenAI (`/chat/completions` & `/responses` for GPT-4o / GPT-5 / Codex), Anthropic Claude (`/v1/messages` & Claude Code relays), Google Gemini (`generateContent`), Volcengine Ark (Doubao), DeepSeek, Alibaba Bailian/Qwen, Moonshot/Kimi, Zhipu GLM, SiliconFlow, OpenRouter, OneAPI/NewAPI relays, and local Ollama/vLLM.
- **Multimodal SKU Consulting**: Vision inquiry matching, height/weight apparel size recommendation, and strict `retail_price` vs `floor_price` bargaining guardrails (`open_pilot/catalog.py`).
- **1v1 Customer CRM & Live Boss Tuning**: Automatic per-customer profile extraction (`height_cm`, `weight_kg`, `size_pref`, `budget_range`, `stage`) and real-time natural-language inventory/rule updates from the store owner (`open_pilot/memory.py`).
- **Zero-Dependency Digital Twin Sandbox**: Run all 6 commercial end-to-end scenarios offline in `<0.1s` using `TwinTransport` + `VirtualClock`, or connect outbound over TLS 1.3 WebSocket via `TunnelTransport` (`ChannelGatewayPort` Wire Protocol v1).

## Quick Start

```bash
# 1. Run the 6-scenario offline digital twin benchmark (0 tokens, <0.1s)
python3 scripts/sim_e2e.py

# 2. Run the full unit & transport test suite
python3 -m unittest discover -s tests -q

# 3. Launch the local split-screen web tuning workbench
python3 scripts/playground.py --web --port 8899
```

## Using Any LLM API Key (`provider: "auto"`)

Leave `"llm": {"provider": "auto"}` in your config JSON and pass whichever API key you have — protocol, endpoint, model defaults, and China-direct vs system-proxy routing are resolved automatically:

| Provider / Relay | Environment Variables | Default Endpoint & Model |
| --- | --- | --- |
| **OpenAI / GPT / Codex** | `OPENAI_API_KEY` (+ optional `OPENAI_BASE_URL`, `OPENAI_MODEL`) | `https://api.openai.com/v1` (`gpt-4o` / `/responses` for Codex) |
| **Anthropic Claude / Relay** | `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` (+ optional `ANTHROPIC_BASE_URL`) | `https://api.anthropic.com/v1` (`claude-sonnet-4-5`) |
| **Google Gemini** | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `https://generativelanguage.googleapis.com/v1beta` (`gemini-2.5-flash`) |
| **Volcengine Ark (火山方舟)** | `ARK_API_KEY` | `https://ark.cn-beijing.volces.com/api/v3` (`doubao-seed-2-1-pro-260915`) |
| **DeepSeek 官方** | `DEEPSEEK_API_KEY` | `https://api.deepseek.com` (`deepseek-chat`) |
| **阿里百炼 / 通义千问** | `DASHSCOPE_API_KEY` | `https://dashscope.aliyuncs.com/compatible-mode/v1` (`qwen-vl-max`) |
| **Moonshot Kimi / 智谱 / 硅基流动** | `MOONSHOT_API_KEY` / `ZHIPUAI_API_KEY` / `SILICONFLOW_API_KEY` | Auto-matched official endpoint & vision model |
| **OpenRouter / OneAPI / 中转站** | `LLM_API_KEY` + `LLM_BASE_URL` + `LLM_MODEL` | Any OpenAI-compatible or Anthropic relay |

Verify your key & network in one command before starting:

```bash
python3 scripts/diag.py --config templates/tenant.example.json --test-llm
```

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
