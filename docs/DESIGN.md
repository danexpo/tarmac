# Tarmac (`tarmac`) — Architecture & v1 Design Spec

**Date:** 2026-12-04  
**Version:** v0.2 (revised after architectural review)  
**Target:** Local-first heterogeneous GPU fleet router, scheduler, and resource coordinator. Built as a standalone, open-source-ready Go binary (`/home/danexpo/Work/tarmac`), with personal fleet configs kept separately under `/home/danexpo/Work/localai/tarmac/`.

---

## 1. Thesis & Differentiators

Existing local LLM routers sit at two extremes:
- **Single-node swappers (`llama-swap`):** Flat swap groups break down across multiple machines, single-GPU packing, non-LLM GPU jobs (`ComfyUI`, `clipd`, evals), and the same logical model runnable on different hardware.
- **Enterprise K8s stacks (`llm-d`, `AIBrix`, `HAMi`):** Built for homogeneous vLLM/SGLang pods in Kubernetes — overkill for bare-metal custom engines (`llama.cpp` forks, `Maya`, `Strata`, `FNFL`) and CPU-offloaded MoEs.

**`tarmac`** is a single-binary, hardware-aware router and scheduler for heterogeneous local fleets:
1. **ETA-driven routing** — Scores candidates by predicted completion time (`queue + load + uncached_prefill + decode`) using live concurrency-bucketed speeds, balancing KV-cache reuse against queue wait.
2. **Cache-value eviction economics** — Prices evicting a warm engine by its expected KV re-read rebuild cost decayed by idle age, protecting deep agent contexts (e.g., 400K XS sessions) automatically.
3. **Guaranteed capability envelopes** — Logical models map to heterogeneous recipes with an explicit guaranteed minimum envelope (context, vision, tools, behavior), preventing mid-session 400 failures.
4. **Zero-wait spillover + safe background warmup** — Serves Turn 1 on a warm fallback while waking an optimal cold node into *free* capacity (singleflight, never evicting) for Turn 2+.
5. **Whole-card GPU & RAM leasing** — GPUs and system RAM are leasable across LLMs, `ComfyUI`, `clipd`, and `eval/run.sh`, with local-scope liveness so a coordinator restart never drops a lease under a live job.
6. **Priority QoS & swarm capacity negotiation** — 3 priority classes (`interactive`, `agent`, `batch`), slot reservations, and `GET /v1/tarmac/budget` so swarms size concurrency dynamically.
7. **Explainable decisions** — Every request produces a structured score breakdown via `tarmac explain`.

### Explicit Non-Goals / Deferred to v2
- Distributed cross-node tensor/pipeline splitting (`llama-rpc` / Ray).
- Automated weight syncing over LAN.
- `auto:*` cross-model semantic/tier routing (switching models mid-conversation breaks agent behavior & templates).
- Fractional GPU sharing within a single card (v1 allocates **whole cards**; VRAM telemetry acts as a pre-start safety gate and foreign-busy detector).
- OpenAI ↔ Anthropic body translation (v1 is native metadata-inspecting passthrough for both protocols).
- Built-in HTML dashboard UI (v1 exposes `/api/stats` JSON compatible with `monitor.py`; rich UI is v2).
- `docker` lifecycle driver, `vllm`/`ollama` telemetry adapters, mTLS, gRPC, desktop idle detection, power/quiet-hours budgets (all v2).

### Core Invariants
1. **Never kill an in-flight turn** during normal scheduling or leasing — stop admission under lock, wait for active turns to finish (re-scoring waiting requesters against other candidates if drain takes long), then stop.
2. **Zero prompt/reply capture by default** — Only metadata (token estimate, vision flag, keyed prefix hashes, timings, scores) is held in memory/logs.
3. **Coordinator restarts are survivable; config changes are hot-reloaded** — Editing config never kills 25-minute streams; node agents own durable engine & lease state and reconcile on reconnect; sticky session hashes persist on disk.
4. **No SSH glue & no remote code execution** — Coordinator ↔ agent runs over authenticated HTTP/2 + control stream, and recipes are **node-local** (referenced by name only).
5. **Single-node simplicity** — `tarmac up` runs coordinator + local agent in one process so a 1-box setup takes 60 seconds and scales to N boxes without redesign.

---

## 2. System Topology, State Ownership & Security

### Packaging
Single static Go binary (`tarmac`):
- `tarmac up` — Coordinator + embedded local agent (single-node mode).
- `tarmac coordinator` — API proxy, scheduler, compatibility shim, control API.
- `tarmac agent` — Hardware telemetry, desired-state reconciler, local lease enforcement.
- `tarmac status | explain | lease | pin | drain | reload | env` — Operator CLI.

### State Ownership & Crash Recovery
| State | Authoritative Owner | Durability & Recovery |
|---|---|---|
| Running engines & PIDs/scopes | **Node Agent** | Deterministic systemd unit names (`tarmac-inst-<recipe>.scope`) + local state JSON. Agent re-adopts on restart; coordinator rebuilds from first heartbeat. |
| Active GPU/RAM leases | **Node Agent** | Local evidence: CLI leases run child inside a `tarmac-lease-<id>.scope` (released only when scope is empty *and* VRAM drops); programmatic leases (`clipd`) track owner PID or explicit release + long TTL. Coordinator restart never drops a live lease. |
| Admission, queues & in-flight counts | **Coordinator** | Single per-instance lock guards dispatch + drain-marking. Never relies on 1 Hz heartbeats for concurrency counts. |
| Sticky session → instance LRU | **Coordinator** | Periodically persisted to local SQLite/JSON file (keyed hashes + token watermarks only, zero text). |
| Configuration | **Coordinator & Agents** | `SIGHUP` / `POST /v1/tarmac/reload` hot-reloads models, aliases, keys, and scheduler parameters without dropping active HTTP streams. |

### Security Boundaries
- **Node-local recipes:** Coordinator can only request recipes already defined on the target agent by name — compromising the coordinator or cluster secret cannot execute arbitrary commands on worker nodes.
- **Scoped API keys:** Distinct `data` vs `control` (admin) scopes. Each data key defines:
  - `default_priority` and `max_priority` (caps `X-Tarmac-Priority`).
  - `allow_pin` (caps `X-Tarmac-Pin`).
  - `allowed_models` and `allowed_services` (so `/upstream/comfyui` is never exposed to untrusted keys).
- **Authenticated observability:** `/v1/tarmac/explain/*` and `/v1/tarmac/status` require an authorized key (only aggregate `/api/stats` may be exposed on LAN if explicitly enabled).
- **Key hygiene:** All keys loaded from `key_file` paths outside tracked git repos; rotate existing keys at cutover.

---

## 3. Coordinator ↔ Agent Protocol (Desired-State Reconciliation)

Instead of fragile long-running imperative RPCs (`StartInstance` timing out during a 2-minute load and causing double-starts), Tarmac uses **revisioned desired-state reconciliation**:

1. **Agent → Coordinator (1 Hz heartbeat + event push):**
   - Agents dial out to the coordinator (so worker IP changes don't break config) and advertise their data-plane proxy address.
   - Reports **durations** (e.g., `uptime_ms`, `idle_ms`), never relying on synchronized wall clocks; coordinator stamps freshness with its own monotonic clock.
   - Heartbeat freshness uses a 2-step state machine: `healthy` (< 5s) → `suspect` (5–15s, stop new admissions, keep in-flight) → `offline` (> 15s), avoiding mass reroutes on transient LAN/Wi-Fi blips.
   - Reports per-GPU state keyed by **stable PCI bus address / UUID** (plus backend-mapped device index for `ROCR_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES`), total/used VRAM, temp, power, PCIe gen/max-gen (surfaced in status, not noisy scoring), host RAM total/avail, observed instances (with uniform telemetry), active leases, and available local recipe names.
2. **Coordinator → Agent (Desired State Sync):**
   - Coordinator pushes `{ epoch, revision, desired_instances: [...], desired_leases: [...] }`.
   - `epoch` fences out stale coordinators; `revision` ensures idempotency.
   - Agent reconciles toward `desired_instances`: starts missing recipes (with `startup_retries` for ROCm early-load faults), leaves running ones untouched, stops removed ones cleanly (and waits for VRAM release before marking the card `free`).
   - Coordinator enforces **drain-before-remove**: it marks an instance `draining` under its admission lock, waits for `in_flight == 0`, and only *then* removes it from `desired_instances`.

---

## 4. Data Model & Configuration

### 4.1 Hardware Identity & Allocation Unit
- **Whole-card allocation in v1:** Each recipe claims `1` card (any matching free card) or an **explicit ordered set of cards** for multi-GPU recipes (e.g., `devices: ["0000:0f:00.0", "0000:0c:00.0"]` so uneven splits and desktop-card layout stay deterministic, and runtime card vanish like VM passthrough is handled cleanly).
- **Pre-start VRAM safety gate & foreign-busy detector:** Before starting a recipe on a card, the agent verifies free VRAM $\ge$ `min_free_vram_gb` (avoiding races with desktop use or unmanaged processes). If a free card shows sustained unmanaged VRAM above threshold (`foreign_busy_gb`, e.g., 2 GB), the card is marked `foreign_busy` and skipped.
- **System RAM:** Hard pre-start constraint (`ram_avail_gb >= recipe.requires.ram_gb + node.ram_headroom_gb`).

### 4.2 Logical Models & Guaranteed Envelopes (`coordinator.yaml`)

```yaml
listen: "0.0.0.0:8090"
stats_listen: "127.0.0.1:8099"     # /api/stats JSON for monitor.py / Omarchy bar
cluster_secret_file: "./secrets/cluster.key"
state_dir: "./state"               # persisted sticky session hashes

api_keys:
  - name: open-webui
    key_file: "./secrets/webui.key"
    scope: data
    default_priority: interactive
    max_priority: interactive
    allowed_models: ["*"]
    allowed_services: ["comfyui", "clipbox"]
  - name: claude-code
    key_file: "./secrets/claude.key"
    scope: data
    default_priority: agent
    max_priority: agent
    allow_pin: true
    allowed_models: ["*"]
    allowed_services: []
  - name: swarm-workers
    key_file: "./secrets/swarm.key"
    scope: data
    default_priority: batch
    max_priority: batch
    allowed_models: ["qwen4", "inkling-2-mini", "deepseek-v4.1-flash-1017"]
    allowed_services: []
  - name: admin
    key_file: "./secrets/admin.key"
    scope: admin
    default_priority: interactive
    max_priority: interactive
    allow_pin: true
    allowed_models: ["*"]
    allowed_services: ["*"]

scheduler:
  global_idle_ttl_s: 1800
  speculative_warmup: true         # free-capacity only, never evicts, singleflight
  warmup_cooldown_s: 180
  warmup_unused_ttl_s: 300         # unload unused speculative warmups promptly
  sticky_hysteresis_pct: 20        # require >=20% AND >=5s gain to leave warm sticky slot
  sticky_hysteresis_s: 5.0
  send_loading_state: true         # OpenAI streaming only (never Anthropic)

models:
  qwen4:
    display_name: "Qwen4 35B-A3B"
    listed: true
    # Guaranteed envelope reachable across either box (V100 FNFL 262K+vision; PC llama.cpp fallback 131K+vision).
    # Short text turns (<=32K, no image) also qualify for ultra-fast qwen4-pc-fnfl (202 t/s, 4 GB RAM, 2-4 slots).
    guaranteed:
      context: 131072
      vision: true
      tools: true
    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-pc-q4"]
    aliases:
      qwen4-v100:    { pin_recipe: "qwen4-v100-fnfl", context_override: 262144 }
      qwen4-pc-fnfl: { pin_recipe: "qwen4-pc-fnfl",   context_override: 32768 }
      qwen4-35b-a3b: { pin_recipe: "qwen4-pc-q4" }

  deepseek-v4.1-flash-1017:        # preserved primary ID so Open WebUI chats stay intact
    display_name: "DeepSeek V4.1 Flash 1017"
    listed: true
    guaranteed:
      context: 524288
      vision: true
      tools: true
    quality_order: ["deepseek-pc-xs"]
    aliases:
      deepseek:  {}
      xs-agents:
        priority_override: batch
        extra_recipes: ["deepseek-v100-xs"]  # opt-in to 80K text-only box spill
      xs-box:
        pin_recipe: "deepseek-v100-xs"

  qwen3.8-flash-next:
    display_name: "Qwen3.8 Flash Next"
    listed: true
    guaranteed: { context: 262144, vision: true, tools: true }
    quality_order: ["flash-next-v100"]
    aliases:
      flash-next: {}
```

### 4.3 Node-Local Recipes (`node-recipes/*.yaml`)

```yaml
# Fast PC recipe: unified fnfl-qwen4 on 2x RX 6900 XT (HIP VMM KV pool, 100% VRAM-resident)
# Ideal for <=32K text turns and parallel swarm lanes; >32K or vision auto-routes to qwen4-v100-fnfl / qwen4-pc-q4.
recipe: qwen4-pc-fnfl
model: qwen4
capabilities:
  context: 32768                   # verified up to 49152 single-slot (44.6K tested)
  max_pool_context: 32768          # paged 2 MiB VMM KV pool
  vision: false                    # not yet live-tested on HIP
  tools: true
  slots: 2                         # -np 2 or -np 4 supported
  interactive_reserved_slots: 1    # reserve 1 slot when running -np 4 so batch never starves chat
  template_fingerprint: "qwen4-fnfl"
requires:
  devices: ["0000:0f:00.0", "0000:0c:00.0"]   # explicit PCI IDs for multi-GPU; or `gpu_count: 1` for single-GPU
  min_free_vram_gb: 15
  ram_gb: 4                        # 100% VRAM-resident (~11 GiB/card), no 20B RAM engram
  files:
    - "/home/danexpo/Work/localai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    - "/home/danexpo/Work/localai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
priors:
  cold_load_s: 8
  prefill_tps: 1884                # 1,821-1,884 t/s across 3K-20K ctx
  decode_tps: 202                  # 202-208 t/s code; 238 edit; 146-181/slot at -np 4
lifecycle:
  driver: systemd-scope            # systemd-scope | systemd-unit | external
  command:
    - "/home/danexpo/Work/localai/engines/fnfl-qwen4/build-fnfl-hip/bin/llama-server"
    - "-m"
    - "/home/danexpo/Work/localai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    - "-c"
    - "32768"
    - "-np"
    - "2"
    - "--fnfl-draft-max"
    - "4"
    - "--fnfl-lookup"
    - "6"
    - "--port"
    - "${PORT}"
  env:
    HSA_ENABLE_SDMA: "0"
    HSA_USERPTR_FOR_PAGED_MEM: "0"
  systemd_props: ["MemoryMax=12G"]
  startup_retries: 1
  health_url: "http://127.0.0.1:${PORT}/health"
  health_timeout_s: 60
telemetry:
  adapter: json-metrics            # llamacpp | json-metrics | comfyui-queue | proxy-only
  url: "http://127.0.0.1:${PORT}/metrics"
protocol:
  adapter: llm-api                 # llm-api | http-passthrough
  upstream: "http://127.0.0.1:${PORT}"
```
*(Longer-context PC fallback `qwen4-pc-q4` keeps the stock `llama.cpp` `serve.sh qwen4` recipe at 131K ctx + vision, 24 GB RAM, ~75 t/s decode, `llamacpp` telemetry adapter — see [FNFL-HIP-RECIPE.md](/home/danexpo/Work/localai/notes/2026-12-research/fleet-router/FNFL-HIP-RECIPE.md) for full HIP benchmark details.)*

*(Note on `comfyui`: uses `telemetry.adapter: comfyui-queue` polling ComfyUI's `/queue` endpoint so an idle browser WebSocket doesn't falsely pin the GPU, while a WebSocket upgrade still triggers cold startup.)*

---

## 5. Scheduler Design: Serialized Filter → Score → Reserve

All placement mutations on a node go through a **serialized coordinator-side reservation step** (preventing double-booking and stampedes across concurrent arrivals). Starts are deduplicated via **singleflight keyed by `(node, recipe)`**.

### Stage 1: Request Envelope Extraction
- **Protocol:** OpenAI (`/v1/chat/completions`, stateless `/v1/responses` — reject `previous_response_id` with 400) or Anthropic (`/v1/messages`, plus `/v1/messages/count_tokens`).
- **Token estimation (`T_prompt`):**
  - Strip base64 `image_url`, `image`, and `document` payloads before counting bytes (add fixed visual-token constant per image, e.g., ~1024 tokens).
  - Scan **all nested content blocks**, including inside `tool_result`, for `has_image`.
  - Apply per-session byte-to-token ratio calibrated from actual engine `usage.prompt_tokens` once Turn 1 completes.
  - Hard-filter out a recipe only when `T_prompt > 1.15 * recipe.context` (in the grey zone, route and let the engine decide rather than false-rejecting).
- **Expected output (`T_out`):** Per-session EWMA of actual completion tokens (seeded by priority: `interactive=400`, `agent=700`, `batch=600`), **not** `max_tokens`.
- **Priority (`P`):** 3 levels — `interactive` (100), `agent` (70), `batch` (20), capped by key's `max_priority` and overridable downward by model alias (e.g., `xs-agents` → `batch`).
- **Session / Prefix Key (`K_sess`):**
  1. Explicit `X-Tarmac-Session` header, or client-supplied stable session ID if present.
  2. Otherwise, **HMAC-SHA256** (keyed per-cluster + namespaced by API key name) over cumulative prefix boundaries: `[tools_schema, system_prompt, msg_0, msg_1, ...]` — supporting longest-prefix match so both Anthropic top-level `system` + `tools` and OpenAI message arrays match accurately and explain logs leak zero prompt entropy.

### Stage 2: Hard Filter
Keep `(node, recipe)` candidates where:
1. Node state is `healthy` (not `suspect`, `offline`, or `draining`).
2. Recipe exists in `node.available_recipes` and is permitted by the logical model / alias / key allow-list.
3. Context fits (above grey-zone bound) and `has_image => recipe.vision`.
4. Recipe is not in crash-loop quarantine (circuit breaker).
5. **Slot eligibility:** If `P == batch`, candidate must respect `recipe.interactive_reserved_slots` when interactive/agent work is active or reserved.
6. Either already running, OR required cards + RAM are currently free or occupied only by **idle, non-leased** instances.

### Stage 3: ETA & Cache-Value Scoring

For each candidate $c = (\text{node}, \text{recipe})$:

$$\text{ETA}(c) = t_{\text{queue}}(c) + t_{\text{load}}(c) + \frac{T_{\text{uncached}}(c)}{R_{\text{prefill}}(c, k)} + \frac{T_{\text{out}}}{R_{\text{decode}}(c, k)}$$

- **$k$ (active concurrency bucket):** EWMA `prefill_tps` and `decode_tps` are tracked **per `(recipe, active_slots_bucket)`** (e.g., `k=1`, `k=2`, `k=3+`), because FNFL runs ~286 t/s solo vs ~85 t/s per stream at 4-way.
- **$T_{\text{uncached}}(c)$:** Each warm instance tracks an **LRU of recent sessions sized by `slots`** (and updated from actual `reused` / `prompt_tokens` telemetry where engines report it). If `K_sess` is in the instance's LRU and within pooled KV headroom (`sum(active_ctx) <= max_pool_context`), `T_uncached = max(0, T_prompt - last_cached_tokens)`; else full `T_prompt`.
- **$t_{\text{queue}}(c)$:** Computed from **coordinator-owned in-flight counts**, not lagged heartbeats. If all eligible slots are full, estimates wait from remaining decode/prefill time of the earliest finishing active request.

Total score (in equivalent seconds, lower is better):

$$\text{Score}(c) = \text{ETA}(c) + \text{EvictCost}(c) - \text{QualityBonus}(c)$$

- **$\text{EvictCost}(c)$ (unified cache-value eviction term):**
  - `0` if warm or fits on free cards/RAM.
  - If evicting idle victim instance(s) $V$, sum over $v \in V$:
    $$\text{EvictCost}(v) = \left(t_{\text{reload}}(v) + \frac{\text{cached\_tokens}(v)}{R_{\text{prefill}}(v)}\right) \cdot e^{-\text{idle\_age}(v) / \tau}$$
    *(with decay constant $\tau \approx 300\text{s}$ and a small floor of `10s` for freshly loaded empty instances).*
  - **Why this single term works:** A warm 400K-token XS session that went idle 15s ago while a subagent runs has an eviction cost of hundreds of seconds — so the subagent automatically spills elsewhere instead of nuking the parent's cache. An empty or 20-minute-idle instance costs almost nothing to evict.
- **$\text{QualityBonus}(c)$:** Small ordered preference derived solely from `quality_order` (e.g., `+3s` per rank step) — breaks ties in favor of Q8 over Q4 without causing stalls.
- **Sticky Hysteresis:** If the session's current sticky instance $c_{\text{sticky}}$ is still valid, switch away only if $\text{Score}(c_{\text{best}}) < \text{Score}(c_{\text{sticky}}) \cdot (1 - 0.20)$ **and** $\text{Score}(c_{\text{sticky}}) - \text{Score}(c_{\text{best}}) \ge 5\text{s}$.

### Stage 4: Execution, Failure Recovery & Queuing
1. **Warm + free eligible slot:** Reserve slot immediately under coordinator lock and proxy.
2. **Cold optimal + warm fallback available:** Route immediately to warm fallback. If `speculative_warmup` is on, optimal node has **completely free** cards + RAM (never evicts for warmup), and singleflight + cooldown pass → add optimal recipe to desired state with `warmup_unused_ttl_s`.
3. **Cold / eviction required:** Reserve target cards on coordinator, drain idle victim(s) (never preempting active turns or active leases), push updated desired state, wait for `ready`.
   - Stream SSE keepalives (`: tarmac waiting\n\n`) during queue/load waits so clients don't time out.
   - Stream loading lines into reasoning **only** for OpenAI streams (never mutate Anthropic content-block indices).
4. **All valid candidates busy or blocked by leases:** Enqueue into **one global priority queue with aging** (prevents permanent batch starvation). Whenever any turn finishes, instance becomes ready, or lease releases, re-run `Decide` for queued requests. Requests with `X-Tarmac-Max-Wait-Ms` (or blocked by a lease longer than max wait) return a clean protocol-native 503 with `Retry-After`.
5. **Mid-request failures & disconnects:**
   - Client disconnect cancels both coordinator→agent and agent→engine contexts immediately so no zombie prefill blocks drains.
   - If an engine dies **before first response byte**, mark instance unhealthy, trip circuit-breaker counter, and transparently retry once on the next best candidate. After first byte, emit protocol-native stream error and terminate cleanly.

---

## 6. Leases, Compatibility Shim & API Surface

### 6.1 Hardware Leases (CLI + Programmatic API)
- **Non-preemptible once granted**; priority orders only the acquisition queue.
- **CLI (local scope liveness):**
  ```bash
  tarmac lease --node 5900xoma --all-gpus --for eval -- ./eval/run.sh
  tarmac lease --node 5900xoma --gpu-count 1 --ram 16G --for artgen -- ./bin/artgen ...
  tarmac lease --node 5900xoma --gpu 0000:0c:00.0 --for bench -- ./bench.sh
  ```
  The local agent runs the command inside `tarmac-lease-<id>.scope` with mapped `ROCR_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` and releases only when the scope exits **and** VRAM drops.
- **Programmatic API** (`POST /v1/tarmac/leases`, `DELETE /v1/tarmac/leases/<id>`): Allows `clipd.py` (and `eval/run.sh` scripts) to acquire/release GPUs cleanly without SSH or `systemctl stop` hacks. Optional `restore_previous: true` re-warms previously resident recipes when the lease ends (replacing `router-warm.sh`).

### 6.2 `llama-swap` Compatibility Shim (Zero Script Breakage)
Supported directly on `:8090` so existing tooling works unmodified during and after cutover:
- `GET /running` → returns currently loaded instances across the fleet (`claude-router`, `swarm-wave`, `router-warm.sh`, `monitor.py`).
- `POST /api/models/pause`, `/api/models/resume`, `/api/models/unload` → maps cleanly to node drain / lease / unload (`gpu-run.sh`, `eval/run.sh`).
- `GET /upstream/<model>/health` → triggers warm-load if idle (for `router-warm.sh`).

### 6.3 Endpoints & CLI
- **Data Plane:** `/v1/chat/completions`, `/v1/responses` (stateless), `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models` (advertises guaranteed envelopes), `/upstream/<service>/*`.
- **Control Plane (admin key):** `/v1/tarmac/status`, `/v1/tarmac/budget`, `/v1/tarmac/explain/<req-id>`, `/v1/tarmac/leases`, `/v1/tarmac/pins`, `/v1/tarmac/nodes/<id>/drain`, `/v1/tarmac/reload`.
- **Stats Plane:** `GET /api/stats` JSON (compatible with existing `monitor.py` / Omarchy bar).
- **CLI Helper:** `tarmac env claude --model <id>` prints the exact `CLAUDE_CODE_MAX_CONTEXT_TOKENS` / `AUTO_COMPACT_WINDOW` / `MAX_OUTPUT_TOKENS` derived from the model's guaranteed envelope (eliminating hardcoded `if [ "$model" = ... ]` tables in [claude-router](/home/danexpo/Work/localai/bin/claude-router)).

---

## 7. Phased Implementation & Zero-Downtime Migration

### Milestone 0 — Repo Scaffold & Pure Scheduler Simulator
- Initialize standalone repo `/home/danexpo/Work/tarmac` with Go (`mise.toml`).
- Implement pure-function `internal/scheduler` (`Decide(FleetState, Request) -> Plan`) with serialized reservations, LRU slot/KV modeling, concurrency-bucketed EWMAs, cache-value eviction decay, hysteresis, and global priority queue.
- Table-driven deterministic test suite proving all 6 core scenarios:
  1. `qwen4` during V100 `clipd` lease → immediate PC spillover + free-capacity warmup → Turn 3 migration.
  2. 120K-token warm coding session stays on busy warm box rather than paying full re-read.
  3. Parent agent on 400K PC XS + subagent call → cache-value decay protects parent XS from eviction.
  4. 4-worker `batch` swarm yields via slot reservation + priority queue to `interactive` chat & `ComfyUI` without killing in-flight turns.
  5. Single-GPU packing (`qwen3.5-9b` on card A + `artgen` on card B) + RAM hard-limit rejection.
  6. 8-worker simultaneous stampede → singleflight warmup + zero double-booking.

### Milestone 1 — Pure Router & Proxy over `external` Backends (Retires `xs-balance.py`)
- Build `tarmac coordinator` + `external` backend adapter (polling `llama-swap` on PC and `fnfl-qwen4` / `sfnx-flash` on `svr6800k`).
- Implement OpenAI + Anthropic native streaming passthrough, `/v1/messages/count_tokens`, SSE keepalives, disconnect cancellation, first-byte failover, `llama-swap` compat endpoints, `/v1/tarmac/budget`, `tarmac status`, `tarmac explain`, config hot-reload, and persisted sticky table.
- **Validation:** Shadow on `:8092` alongside `llama-swap`, verify with Pi, T3, `claude-router`, and `pi_wave.py` with **zero lifecycle risk**. Retires `xs-balance.py`.

### Milestone 2 — Node Agent, Desired-State Lifecycle & Leases (Full Cutover)
- Build `tarmac agent`: DRM sysfs + NVML GPU telemetry (PCI/UUID keyed), `/proc/meminfo`, `systemd-scope` + `systemd-unit` drivers, `llamacpp` + `json-metrics` + `comfyui-queue` telemetry adapters, desired-state reconciliation, local-scope `tarmac lease` + programmatic lease API, and `/api/stats` export.
- Convert `clipd.py` to a programmatic lease client; strip `systemd Conflicts=` / `ExecStopPost` hacks on `svr6800k`.
- **Cutover:** Deploy `tarmac agent` on `5900xOMA` and `svr6800k`, switch coordinator to `:8090`, rotate keys, retire `llama-swap`, `launch-box-*.py`, and `ai-status`.

### Milestone 3 — Open-Source & v2 Polish
- `vllm` & `ollama` telemetry adapters, `docker` & `process` (macOS) lifecycle drivers.
- Zero-config LAN/Tailscale discovery, opportunistic desktop yielding, page-cache warmth estimation, power/quiet-hours budgets, and optional built-in web UI.
