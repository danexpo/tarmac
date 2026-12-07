<p align="center">
  <img src="media/tarmac-hero.png" alt="Tarmac — Hardware-aware local LLM fleet router, scheduler, and GPU lease coordinator for NVIDIA CUDA, AMD ROCm HIP, and Intel Arc Vulkan" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NVIDIA_CUDA-5B6E84?style=flat-square&labelColor=171C25&logo=nvidia&logoColor=EDE7DA" alt="NVIDIA CUDA">
  <img src="https://img.shields.io/badge/AMD_ROCm_HIP-D95B32?style=flat-square&labelColor=171C25&logo=amd&logoColor=EDE7DA" alt="AMD ROCm HIP">
  <img src="https://img.shields.io/badge/Intel_Arc_Vulkan-5FA8A0?style=flat-square&labelColor=171C25&logo=intel&logoColor=EDE7DA" alt="Intel Arc Vulkan">
  <img src="https://img.shields.io/badge/Apple_Metal-6EA887?style=flat-square&labelColor=171C25&logo=apple&logoColor=EDE7DA" alt="Apple Silicon Metal">
  <img src="https://img.shields.io/badge/Go-1.24+-283140?style=flat-square&labelColor=171C25&logo=go&logoColor=EDE7DA" alt="Go 1.24+">
  <img src="https://img.shields.io/badge/License-MIT-283140?style=flat-square&labelColor=171C25" alt="MIT License">
</p>

<p align="center">
  <strong>Turn every spare GPU on your home network into one smart local AI API.</strong><br>
  Pool mixed <strong>NVIDIA</strong>, <strong>AMD</strong>, <strong>Intel Arc</strong>, and <strong>Apple Silicon</strong> machines behind one OpenAI + Anthropic endpoint. Tarmac wakes models on demand, routes each turn to whichever GPU will finish fastest, keeps prompt caches warm, and gets out of the way the instant you launch a game or benchmark.
</p>

<p align="center">
  <a href="#why-tarmac">Why Tarmac?</a> ·
  <a href="#live-dashboard">Dashboard</a> ·
  <a href="#under-the-hood">Under the Hood</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#gpu-leases--gaming-pc-handoff">GPU Leases</a> ·
  <a href="#cli-reference">CLI</a> ·
  <a href="docs/DESIGN.md">Architecture</a>
</p>

---

## Why Tarmac?

If you run local models across more than one box — say an old server with NVIDIA cards, a Linux workstation with AMD GPUs, and a gaming PC with an Intel Arc or RTX card — you usually end up juggling ports, manually starting and stopping `llama-server`, fighting OOMs, and killing models by hand before launching a game.

Tarmac replaces that glue with a single lightweight Go binary:

- **Mix any GPUs, no Docker or Kubernetes required:** Run bare-metal `llama.cpp`, [Chinook](https://github.com/danexpo/chinook), `vLLM`, `Ollama`, or `ComfyUI` across NVIDIA CUDA, AMD ROCm HIP, Intel Arc Vulkan/SYCL, and Apple Silicon Metal machines as one fleet — with or without `systemd`.
- **Routes by real speed & cache warmth, not round-robin:** Measures live prompt-processing and token-generation speed on every host and pins multi-turn conversations to the GPU that already has your prompt cached.
- **Your gaming PC & workstation stay yours:** Idle models unload automatically, Tarmac backs off if another app grabs VRAM, and `tarmac lease` clears a GPU in seconds (even straight from a Steam launch option) and hands it back when you exit.
- **Built for local chat + parallel coding agents:** Speaks OpenAI and Anthropic out of the box, lets interactive chat jump ahead of background agents, and tells agent orchestrators how many parallel workers your fleet can actually run (`tarmac budget`).

---

## Live Dashboard

Tarmac includes a built-in, zero-dependency web dashboard on `http://<coordinator>:8099/` streamed in real time over **Server-Sent Events (`/api/events`)** with automatic polling fallback. Watch active chat & coding sessions (`Generating` vs `Tooling`), per-node rolling throughput/utilization/VRAM **sparklines**, live GPU temperatures & power draw, and **click any turn** to open a slide-over routing trace showing every candidate's ETA breakdown.

The dashboard is **read-only by default** for safe LAN viewing. Click **Admin** in the top bar and enter an admin-scope API key (kept in `sessionStorage` for the current tab only) to unlock one-click **Drain / Undrain**, **Lease / Release GPUs**, **Unload Instance**, and **Reload Config** controls. *(Put a TLS reverse proxy in front of `:8099` if you unlock admin controls over an untrusted network.)*

<p align="center">
  <img src="media/tarmac-dashboard.png" alt="Tarmac embedded live fleet dashboard across NVIDIA CUDA, AMD ROCm HIP, and Intel Arc Vulkan nodes" width="100%">
</p>

---

## Under the Hood

- **ETA & KV-cache-aware scheduling (balanced & throughput modes):** Ranks warm and cold placements across nodes by predicted completion time using per-slot concurrency-bucketed EWMA prefill/decode telemetry, live overrun-aware queue wait estimation, pooled KV-cache headroom, sticky cumulative prefix-hash affinity (HMAC-SHA256), and cache-value eviction decay. Set `routing_mode: throughput` (globally, per model/alias, or via `X-Tarmac-Routing-Mode`) to maximize aggregate fleet tok/s across all eligible quants while keeping sessions sticky to their warm node.
- **Guaranteed capability envelopes:** Enforces required context window, vision, and tool-calling constraints per logical model and alias so oversized or multimodal turns never hit an under-provisioned backend.
- **Priority QoS, fallback cascading & rate limits:** `interactive`, `agent`, and `batch` priority classes with interactive slot reservation, global aging queue, first-byte failover, `fallback_models` cascading (with cycle validation & `X-Tarmac-Fallback-From`), and per-API-key RPM/TPM rate limits + UTC daily token budgets.
- **Cross-platform 4-vendor node agents:**
  - **NVIDIA (CUDA):** `nvidia-smi` on Linux & Windows (with `/proc/driver/nvidia` fallback on Linux) and `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
  - **AMD (ROCm HIP):** DRM sysfs + KFD topology PCI-to-ROCm index mapping (`ROCR_VISIBLE_DEVICES`, never polluting `CUDA_VISIBLE_DEVICES`).
  - **Intel Arc (Vulkan / SYCL):** Discrete `i915`/`xe` DRM BAR + `hwmon` temp/energy delta probing (`GGML_VK_VISIBLE_DEVICES` / `ONEAPI_DEVICE_SELECTOR`).
  - **Apple Silicon (Metal):** Unified-memory probing via `sysctl` / `vm_stat` / `ioreg` (`IOAccelerator`) on macOS.
  - Manages backend lifecycles via `systemd-scope` (Linux cgroups + `MemoryMax`/`MemorySwapMax`), **`process`** (zero-systemd direct process-group runner for containers, macOS, Windows, and minimal Linux with PID start-time validation and graceful `stop_timeout_s` teardown), `systemd-unit`, or `external` attach, plus `foreign_busy` protection for unmanaged GPU workloads.
- **Whole-card GPU/RAM leases:** Reserve one GPU, all GPUs, or a specific PCI device on any node — Tarmac drains/unloads conflicting models and blocks new routes until the command exits or the lease is released/expires.
- **Protocol & service support:** OpenAI Chat Completions, Completions, Embeddings, stateless OpenAI Responses, Anthropic Messages + `count_tokens`, HTTP+WebSocket service passthrough (`/upstream/<service>/*` for ComfyUI, etc.), and `llama-swap`-compatible status/pause endpoints.
- **Zero-config LAN onboarding, fleet calibration & quality gate:** `tarmac init` scaffolds keys & starter recipes, `tarmac discover` / `tarmac join` pairs new GPU nodes over the LAN with single-use join tokens, `tarmac bench --write-priors` calibrates recipe priors in place, and `tarmac gate` runs a fast ~3-min correctness, tool-calling, thinking-effort, KV-cache, needle-recall, and cross-recipe parity (`--ref`) gate with an append-only JSONL ledger & `tarmac gate diff`.
- **Engine agnostic + Prometheus & Grafana:** Recipes can launch `llama-server`, [Chinook](https://github.com/danexpo/chinook), `vLLM`, `SGLang`, `Ollama`, or any OpenAI-compatible HTTP backend (`/slots` automatically backs off cleanly on 404/405/501), and the coordinator exports native Prometheus gauges on `/metrics` with a ready-to-import 23-panel [Grafana dashboard](examples/grafana/tarmac-fleet-dashboard.json).
- **Single static binary:** `CGO_ENABLED=0` Go binary with one external dependency (`gopkg.in/yaml.v3`) and zero-downtime `tarmac reload` / `SIGHUP` config hot-reload.

---

## Install & Build

**Prebuilt binaries** for **Linux (`amd64`/`arm64`)**, **macOS (`arm64`/`amd64`)**, and **Windows (`amd64`)** are attached to each [GitHub Release](https://github.com/danexpo/tarmac/releases):

```bash
# Linux x86_64 (swap for tarmac-linux-arm64, tarmac-darwin-arm64, or tarmac-windows-amd64.exe)
curl -fsSL https://github.com/danexpo/tarmac/releases/latest/download/tarmac-linux-amd64 -o tarmac
chmod +x tarmac
```

Or install / build from source with Go 1.24+:

```bash
# Install directly with Go
go install github.com/danexpo/tarmac/cmd/tarmac@latest

# Or clone, test with race detector, and build a static binary
go vet ./...
go test -race -count=1 ./...
CGO_ENABLED=0 go build -trimpath -o bin/tarmac ./cmd/tarmac

# Optional: include live Linux host hardware/systemd checks
TARMAC_REAL_HOST=1 go test -race -count=1 ./...
```

---

## Quick Start

Sample configurations, multi-vendor recipes (`CUDA`, `ROCm`, `Arc Vulkan`, `Apple Metal`, `vLLM`, `Ollama`, `ComfyUI`), [`examples/docker/`](examples/docker/) (Compose + Prometheus + Grafana), [`examples/systemd/`](examples/systemd/), [`examples/launchd/`](examples/launchd/) (macOS), and [`examples/windows/`](examples/windows/) live in [`examples/`](examples/).

### 1. Single-node (`tarmac init` + `tarmac up`)

Auto-detect your GPUs, generate `0600` secret keys, scaffold a validated `coordinator.yaml` and starter recipe, and launch in two commands:

```bash
tarmac init --dir ./tarmac-config
# Edit ./tarmac-config/recipes/starter-llm.yaml with your llama-server & .gguf paths, then:
tarmac up --config ./tarmac-config/coordinator.yaml --recipes ./tarmac-config/recipes
```

Open the live dashboard at `http://localhost:8099/` and point OpenAI / Anthropic clients at `http://localhost:8092/v1`.

### 2. Multi-node (`coordinator` + `agent`)

1. Start the coordinator on any always-on host (even a low-power CPU box):
   ```bash
   tarmac coordinator --config /etc/tarmac/coordinator.yaml
   ```
2. Add any GPU host on your LAN in two commands with a one-time join token (auto-discovers the coordinator on UDP `8093`, verifies its fingerprint, installs `0600` `cluster.key`, and scaffolds a GPU-matched recipe):
   ```bash
   # On the coordinator (or admin laptop):
   tarmac join --mint

   # On the new Linux / macOS / Windows GPU host (paste the printed command):
   tarmac join --token tmj_... --dir ./tarmac-agent
   ```
3. Or start `tarmac agent` manually (`--node`, `--coordinator`, `--cluster-key`, `--recipes`, `--listen 0.0.0.0:8190`, `--data-addr`). Point OpenAI / Anthropic clients at `http://10.0.0.1:8092/v1` and open the live dashboard at `http://10.0.0.1:8099/`.

See [`examples/systemd/`](examples/systemd/), [`examples/launchd/`](examples/launchd/), [`examples/windows/`](examples/windows/), and [`examples/docker/`](examples/docker/) for service & container setups.

---

## GPU Leases & Gaming PC Handoff

Use `tarmac lease` to claim GPUs exclusively for benchmarks, profiling, or off-hours gaming PCs:

```bash
# Reserve all GPUs on a node for the duration of a command (auto-releases on exit)
tarmac lease --node node-rocm --all-gpus --for bench -- ./run-bench.sh

# Steam Launch Option on an off-hours gaming PC (evicts idle LLM on launch, hands GPU back on exit)
tarmac lease --node gaming-pc --all-gpus --for steam -- %command%

# Reserve a single card (lets 1-GPU recipes keep running on the other card)
tarmac lease --node node-rocm --gpu-count 1 --for eval -- ./eval.sh

# Persistent lease with TTL, released manually
tarmac lease --node node-rocm --all-gpus --ttl 3600 --for debug
tarmac leases
tarmac unlease <lease-id>   # or: tarmac unlease --all
```

---

## CLI Reference

Set `TARMAC_URL` and `TARMAC_KEY_FILE` (or pass `--url` and `--key-file`):

```bash
tarmac init [--dir <path>] [--mode single|coordinator|agent] [--node <id>] [--force]
                                                   # Auto-detect GPUs, generate 0600 keys & starter config
tarmac discover [--timeout 3s] [--json]            # Discover Tarmac coordinators on the LAN
tarmac join --mint [--ttl 10m]                     # Mint a one-time join token on the coordinator
tarmac join --token <tok> [--coordinator URL]      # Pair a new GPU host automatically
tarmac bench --model <id> [--concurrency N] [--write-priors <dir>] [--json]
                                                   # Benchmark nodes & calibrate recipe priors in place
tarmac gate --model <id> [--recipe NAME] [--node ID] [--ref RECIPE[@NODE]] [--ledger PATH]
                                                   # Fast correctness, tool/thinking/cache/needle/parity gate
tarmac gate diff [--ledger PATH] [--model ID] [--fail-on-regression]
                                                   # Compare two gate runs & flag regressions/metric deltas
tarmac gate history [--ledger PATH] [--last 20]    # View recent gate runs from the JSONL ledger
tarmac status [--json]                             # Fleet nodes, GPUs, instances, speeds, leases
tarmac budget --model <id> [--priority agent|batch|interactive] [--min-context N]
                                                   # Live concurrency, guaranteed_concurrency & recommended_subagents
tarmac explain <req-id> [--json]                   # Full routing decision trace for a request ID
tarmac lease --node <id> [--all-gpus | --gpu-count N | --gpu PCI] \
             [--for label] [--ttl S] [--restore] [--scope] [-- <cmd...>]
tarmac unlease <lease-id> | --all                  # Release persistent lease(s)
tarmac leases                                      # List active leases
tarmac pin <model> <recipe|@node|recipe@node>      # Pin a logical model
tarmac unpin <model>                               # Clear a model pin
tarmac drain <node-id> / tarmac undrain <node-id>  # Maintenance drain / undrain
tarmac reload                                      # Zero-downtime hot-reload of coordinator.yaml
tarmac env claude (--config <yaml> | --url URL) (--model <id> | --list)
                                                   # Print Claude Code context/haiku env vars or allowlist
tarmac export <pi|t3|claude|inventory> --config <yaml> [flags]
                                                   # Generate Pi models.json, T3 customModels, Claude manifest, or fleet inventory
tarmac validate --config <yaml> [--recipes <dir>] [--allow-missing-secrets]
                                                   # Validate coordinator config & recipes
tarmac version                                     # Print build info
```

---

## HTTP API Summary

- **Data plane (`:8092`):** `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings`, `POST /v1/responses` (stateless), `GET /v1/models`, `POST /v1/messages`, `POST /v1/messages/count_tokens`
- **Services (`:8092`):** `/upstream/<service>/*` (HTTP + WebSocket passthrough with on-demand startup)
- **Control plane (`:8092`, admin key):** `/v1/tarmac/status`, `/v1/tarmac/catalog` (any valid key), `/v1/tarmac/dashboard`, `/v1/tarmac/metrics`, `/v1/tarmac/budget`, `/v1/tarmac/explain/<req-id>`, `/v1/tarmac/pins`, `/v1/tarmac/nodes/<id>/drain`, `/v1/tarmac/leases`, `/v1/tarmac/join-token`, `/v1/tarmac/join`, `/v1/tarmac/reload`
- **Observability & dashboard (`:8099`):** `/` (`/ui`) embedded dashboard, `/api/events` (SSE push), `/api/dashboard`, `/api/explain/<req-id>`, `/api/stats`, `/metrics` (Prometheus), `/health`, plus admin-authenticated `/api/admin/{auth,nodes/*,leases,unload,reload}`
- **`llama-swap` compatibility (`:8092`):** `/running`, `/api/models/pause|resume|unload`, `/upstream/<model>/health`

---

## Documentation & License

- [docs/DESIGN.md](docs/DESIGN.md) — Full architecture, scheduling equations, invariants, and protocol specification.
- [LICENSE](LICENSE) — MIT License.
