# Open Sales Brain

**Open Sales Brain** is an Apache-2.0 licensed, multimodal 1v1 private-domain sales & customer-consulting agent engine built for rapid secondary customization with Codex / Claude Code.

## Key Capabilities

- **Multimodal SKU Consulting**: Vision inquiry matching, height/weight apparel size recommendation, and strict `retail_price` vs `floor_price` bargaining guardrails (`open_pilot/catalog.py`).
- **1v1 Customer CRM & Live Boss Tuning**: Automatic per-customer profile extraction (`height_cm`, `weight_kg`, `size_pref`, `budget_range`, `stage`) and real-time natural-language inventory/rule updates from the store owner (`open_pilot/memory.py`).
- **Pluggable Tools & Models**: Mount custom ERP, order, or shipment lookup functions with `@register_tool`, or swap LLM backends via the `LLMProvider` protocol (`open_pilot/engine_ark.py`).
- **Zero-Dependency Digital Twin Sandbox**: Run all 6 commercial end-to-end scenarios offline in `<0.1s` using `TwinTransport` + `VirtualClock`, or connect outbound over TLS 1.3 WebSocket via `TunnelTransport` (`ChannelGatewayPort` Wire Protocol v1).

## Quick Start

```bash
# 1. Run the 6-scenario offline digital twin benchmark (0 tokens, <0.1s)
/usr/bin/python3 scripts/sim_e2e.py

# 2. Run the full unit & security test suite
/usr/bin/python3 -m unittest discover -s tests -q

# 3. Launch the local split-screen web tuning workbench
/usr/bin/python3 scripts/playground.py --web --port 8899
```

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
