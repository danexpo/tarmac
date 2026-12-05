# Tarmac

Hardware-aware local LLM fleet router, scheduler, and GPU/RAM lease coordinator.

Tarmac sits in front of heterogeneous local machines (mixed AMD/NVIDIA GPUs, bare-metal engines like `llama.cpp`, `Chinook`/`FNFL`, `Maya`, and `Strata`, plus non-LLM GPU services like `ComfyUI`) and routes requests by **predicted completion time**, **KV-cache prefix warmth**, **guaranteed capability envelopes**, and **priority QoS**.

See [docs/DESIGN.md](docs/DESIGN.md) for the full architecture and specification.

## Features

- **Hardware-aware scheduling:** Ranks candidate instances across nodes using concurrency-bucketed EWMA prefill/decode telemetry, pooled KV-cache headroom, sticky prefix-hash affinity (HMAC-SHA256 cumulative prompt hashing), and cache-value eviction decay.
- **Guaranteed capability envelopes:** Enforces required context window, vision, and tool-calling constraints per logical model and alias so oversized or multimodal turns never hit an under-provisioned backend.
- **Priority QoS & aging queue:** `interactive`, `agent`, and `batch` priority classes with interactive slot reservation, global aging queue, and first-byte failover with automatic unhealthy-instance quarantine.
- **Heterogeneous node agents:** Probes AMD DRM/KFD (PCI → ROCm index mapping) and NVIDIA (`nvidia-smi` with `/proc/driver/nvidia` fallback) plus host RAM/load. Manages backend lifecycles via `systemd-scope` (with `MemoryMax`/`MemorySwapMax` and GPU isolation), `systemd-unit`, or `external` attach.
- **Whole-card GPU/RAM leases:** Reserve one GPU, all GPUs, or a specific PCI device on any node for benchmarks, kernel profiling, or training runs — Tarmac drains/unloads conflicting models and blocks new routes until the command exits or the lease is released/expires.
- **Protocol & service support:** OpenAI Chat Completions, stateless OpenAI Responses, Anthropic Messages + `count_tokens`, HTTP+WebSocket service passthrough (`/upstream/<service>/*`), and `llama-swap`-compatible status/pause endpoints.
- **Zero-downtime config reload:** Atomic hot-reload via `tarmac reload` or `SIGHUP`. Single static Go binary (`CGO_ENABLED=0`, sole dependency `gopkg.in/yaml.v3`).

## Status

- **Milestone 0 (complete)** — Pure-function scheduler core, strict config/recipe schemas, request envelope extractor, and deterministic multi-node scenario tests.
- **Milestone 1 (complete)** — OpenAI/Anthropic streaming passthrough proxy, EWMA telemetry & SSE timings sniffing, sticky-hash persistence, and `external` backend routing.
- **Milestone 2 (complete)** — Multi-node coordinator + node agents, desired-state reconciliation & restart adoption, `systemd-scope` / `systemd-unit` drivers, `/upstream/<service>/*` HTTP+WebSocket passthrough, and GPU/RAM leases (`lease`, `unlease`, TTL reaping).

## Build & Test

Requires Go 1.24+ (toolchain pinned in `mise.toml`):

```bash
# Run full test suite with race detector
mise exec -- go test -race -count=1 ./...

# Include host-level hardware/systemd checks on Linux
TARMAC_REAL_HOST=1 mise exec -- go test -race -count=1 ./...

# Build static Linux binary
CGO_ENABLED=0 mise exec -- go build -trimpath -o bin/tarmac ./cmd/tarmac
```

## Quickstart

### Single-node (`tarmac up`)

Run coordinator + embedded local agent in one process:

```bash
tarmac validate --config ./coordinator.yaml --recipes ./recipes
tarmac up --config ./coordinator.yaml --recipes ./recipes --node my-box
```

### Multi-node (`coordinator` + `agent`)

1. Start the coordinator on a lightweight host:
   ```bash
   tarmac coordinator --config /path/to/coordinator.yaml
   ```
2. Start a node agent on each GPU host (using the shared `cluster.key`):
   ```bash
   tarmac agent \
     --node gpu-node-1 \
     --coordinator http://<coordinator-host>:8092 \
     --cluster-key /path/to/cluster.key \
     --recipes /path/to/recipes \
     --listen 0.0.0.0:8190 \
     --data-addr http://<gpu-node-1-ip>:8190 \
     --state /var/lib/tarmac/agent.json
   ```

## CLI Reference

Set `TARMAC_URL` and `TARMAC_KEY_FILE` (or pass `--url` and `--key-file`) for control-plane commands:

```bash
tarmac status [--json]                             # Fleet nodes, GPUs, instances, speeds, leases
tarmac budget --model <id> [--priority ...]        # Live available concurrency & headroom
tarmac explain <req-id> [--json]                   # Routing trace for a request ID
tarmac lease --node <id> [--all-gpus | --gpu-count N | --gpu PCI] \
             [--for label] [--ttl S] [--restore] [--scope] [-- <cmd...>]
tarmac unlease <lease-id> | --all                  # Release persistent lease(s)
tarmac leases                                      # List active leases
tarmac pin <model> <recipe|@node|recipe@node>      # Pin a logical model
tarmac unpin <model>                               # Clear a model pin
tarmac drain <node-id> / tarmac undrain <node-id>  # Maintenance drain/undrain
tarmac reload                                      # Hot-reload coordinator.yaml
tarmac env claude --config <yaml> --model <id>     # Print Claude Code env vars for a model
tarmac validate --config <yaml> [--recipes <dir>]  # Validate config & recipes
tarmac version                                     # Print build info
```

## HTTP API Summary

- **Data plane:** `POST /v1/chat/completions`, `POST /v1/responses` (stateless), `GET /v1/models`, `POST /v1/messages`, `POST /v1/messages/count_tokens`
- **Services:** `/upstream/<service>/*` (HTTP + WebSocket passthrough with on-demand startup)
- **Control plane (admin key):** `/v1/tarmac/status`, `/v1/tarmac/budget`, `/v1/tarmac/explain/<req-id>`, `/v1/tarmac/pins`, `/v1/tarmac/nodes/<id>/drain`, `/v1/tarmac/leases`, `/v1/tarmac/reload`
- **Compatibility & stats:** `/running`, `/api/models/pause|resume|unload`, `/upstream/<model>/health`, `/api/stats`, `/api/dashboard`, and embedded live web dashboard at `/` (`/ui`) on `stats_listen`
