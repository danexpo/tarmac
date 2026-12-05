# FNFL HIP Recipe — Dual RX 6900 XT (`qwen4-pc-fnfl`)

**Updated:** 2026-12-04  
**Repo:** `/home/danexpo/Work/localai/engines/fnfl-qwen4` (branch `qwen4-35b-a3b`, commit `d685389`, unified `-DFNFL_HIP=ON/OFF` build)  
**Binary:** `/home/danexpo/Work/localai/engines/fnfl-qwen4/build-fnfl-hip/bin/llama-server`  
**Model:** `/home/danexpo/Work/localai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (+ shard 2; bundled MTP `blk.40.*`, no separate `-md` needed)

## Drop-in `fleet` Recipe (replaces stock `qwen4-pc-q4` on `5900xOMA`)

```yaml
recipe: qwen4-pc-fnfl
model: qwen4
nodes: ["5900xOMA"]
capabilities:
  context: 32768            # verified up to 49152 single-slot (44.6K tested)
  vision: false             # --mmproj/--fnfl-vision-host exists in binary, not yet live-tested on HIP
  tools: true
  slots: 2                  # -np 2 or -np 4 verified via ROCm 2 MiB VMM KV pool
  quant: "UD-Q4_K_XL"
  quality_score: 0.90
requires:
  gpus: { count: 2, min_vram_gb: 15, backend: rocm }
  ram_gb: 4                 # weights fit 100% in 2x16 GB VRAM (~11 GB/card), no 20B RAM engram needed
  host_mem_bw: low
  files:
    - "/home/danexpo/Work/localai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    - "/home/danexpo/Work/localai/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
priors:
  cold_load_s: 8
  prefill_tps: 1884         # 1,821-1,884 t/s across 3K-20K ctx; 1,709 t/s at 44.6K
  decode_tps: 202           # 202-208 t/s code; 238 t/s code edit; 145 t/s at 44.6K; 146-181 t/s per slot at -np 4
lifecycle:
  driver: systemd-scope
  env:
    HSA_ENABLE_SDMA: "0"
    HSA_USERPTR_FOR_PAGED_MEM: "0"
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
  health_url: "http://127.0.0.1:${PORT}/health"
  health_timeout_s: 60
telemetry:
  adapter: json-metrics
  url: "http://127.0.0.1:${PORT}/metrics"
protocol:
  adapter: llm-api
  upstream: "http://127.0.0.1:${PORT}"
```

## Operational Notes for the Router
1. **Mandatory ROCm env vars:** Always set `HSA_ENABLE_SDMA=0` and `HSA_USERPTR_FOR_PAGED_MEM=0` for 2× RX 6900 XT P2P stability.
2. **VRAM & Context Envelope:** Weights (~21.7 GiB total, ~11 GiB/card) sit 100% in VRAM; remaining ~5 GiB/card supports `-c 32768 -np 2` or `-np 4` (paged VMM KV pool with live eviction) or up to `-c 49152 -np 1`. Longer contexts (>48K) should still route to `qwen4-v100-fnfl` (262K ctx, UD-Q8_K_XL, ~349 t/s 4-way / ~280 t/s 1-way).
3. **API / Metrics Parity:** Exact same unified `fnfl-qwen4` `llama-server` binary as `qwen4-v100-fnfl` (`/health`, `/metrics`, OpenAI + Anthropic endpoints).
4. **Correctness:** Verified 100% character-for-character greedy parity against stock `llama.cpp` `src-qwen4`.
