# Tarmac

Hardware-aware local LLM fleet router, scheduler, and GPU/RAM lease coordinator.

Tarmac sits in front of heterogeneous local machines (mixed AMD/NVIDIA GPUs, custom bare-metal engines like `llama.cpp`, `Maya`, `Strata`, and `FNFL`, plus non-LLM GPU workloads like `ComfyUI` and eval runners) and routes requests by **predicted completion time**, **KV-cache warmth**, **guaranteed capability envelopes**, and **priority QoS**.

See [docs/DESIGN.md](docs/DESIGN.md) for the full architecture and v1 specification.

## Status

- **Milestone 0** — Pure-function scheduler core, config/recipe schemas, request envelope extractor, and deterministic multi-node scenario simulator (`in progress`).
- **Milestone 1** — Pure router & OpenAI/Anthropic passthrough proxy over `external` backends.
- **Milestone 2** — Node agents, desired-state reconciliation, and whole-card GPU/RAM leases.

## Quick Dev Commands

```bash
mise exec -- go test -race -v ./...
```
