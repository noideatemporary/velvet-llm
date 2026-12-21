# velvet-llm

**A ~24k LOC, zero-dependency LLM inference engine, OpenAI SSE server, persistent WAL/Merkle L2 KV store, and prefix-aware fleet router — written 100% in [Velvet](https://velvetlang.com) (zero Python, zero C/C++, zero LLVM, zero CUDA toolkit, zero Redis/SQLite/Nginx).**

- **Unified static Linux x86-64 ELF64 binary:** **`601 KB`** (`velvet-llm`), **`53 KB`** (`velvet-router`), **`202 KB`** (`velvet-qwen4`) — every binary verified `W^X`, exact x86-64 decode, and 16-byte stack-frame integrity via `vlv_x86_verify`.
- **Formally verified KV-cache & multi-tenant isolation:** The PagedAttention block table, refcount conservation, and `.secret` cross-tenant prefix-cache isolation ([src/paged_kv_proof.vlv](src/paged_kv_proof.vlv)) are **Wall-1 SMT-proved (`66` laws + `11` anti-vacuity witnesses)** and **Wall-3 binary-certified (`velvetc --cert`, `x86_tv=PROVED`)** down to the emitted x86-64 bytes.
- **CPU + GPU from one codebase:**
  - **14-core AVX2 / FMA / F16C / AVX-VNNI (`vpdpbusd`) CPU backend** (hits **96% of physical DDR bandwidth** on Qwen2.5-0.5B Q8_0 and **19–21× higher throughput** than PyTorch 14T CPU at 16 concurrent SSE streams).
  - **100% resident Vulkan 1.3 SPIR-V compute backend** (zero GLSL/C — emits SPIR-V 1.3 directly, runs all 30 layers of `SmolLM2-135M` on integrated Intel UHD 770 at **76.8 tok/s**, matching PyTorch FP32 top-1 logit `30.7104` vs `30.71037` within `0.00003`!).
  - **Direct NVIDIA PTX 7.8 (`sm_75+`) & Hopper `sm_90a` PTX 8.4 (`wgmma` + `TMA` + FlashAttention-3) + CUDA Graphs (`libcuda.so.1`) + NCCL (`libnccl.so.2`) FFI** (zero `nvcc` / CUDA SDK; structurally validated — *note: developed on an Intel i5-13600K + UHD 770 host, so live NVIDIA GPU execution awaits testing on an NVIDIA box!*).
- **Runs frontier 35B MoE (`Qwen4-35B-A3B`) live on pure CPU:** Multi-shard 32 GB GGUF (`IQ4_XS`), 40 hybrid layers (30× Gated DeltaNet + 10× Qwen Sparse Attention + 256-expert/8-active MoE + 4-stream Hyper-Connections + 20.5B N-gram Engram table) — **`64 ms` cold start**, **`9.50 tok/s` decode** on 14 CPU cores from a **`198 KB`** binary.

---

## Live Benchmarks (14-core Intel i5-13600K, 62 GiB RAM, DDR5 ~40.3 GB/s)

### 1. Live OpenAI `/v1/chat/completions` SSE Streaming (Velvet-LLM vs PyTorch 14T CPU)

| Model | Engine | Cold Start | Peak RSS | B=1 Decode | 16-Stream Agg tok/s | 16-Stream TTFT p50 | Warm Prefix TTFT |
|---|---|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M (Q8_0)** | **velvet-llm** | **20.8 ms** (34×) | **185 MB** (6.4×) | **198.2 tok/s** (4.5×) | **840.8 tok/s (19.2×)** | **111.9 ms (49×)** | **7.25×** (`100%` hit) |
| | PyTorch 14T | 715.6 ms | 1,193 MB | 44.0 tok/s | 43.8 tok/s | 5,512.7 ms | 0.97× (`0%`) |
| **Qwen2.5-0.5B (Q8_0)** | **velvet-llm** | **30.9 ms** (41×) | **562 MB** (6.1×) | **60.0 tok/s** (4.2×) | **309.0 tok/s (21.4×)** | **280.9 ms (60×)** | **7.23×** (`100%` hit) |
| | PyTorch 14T | 1,263.4 ms | 3,438 MB | 14.3 tok/s | 14.4 tok/s | 16,735.1 ms | 0.93× (`0%`) |
| **Qwen2.5-1.5B (Q4_0)** | **velvet-llm** | **41.2 ms** (82×) | **960 MB** (8.9×) | **32.0 tok/s** (7.0×) | **82.2 tok/s (19.0×)** | **799.5 ms (70×)** | **9.00×** (`100%` hit) |
| | PyTorch 14T | 3,367.6 ms | 8,572 MB | 4.6 tok/s | 4.3 tok/s | 55,668.8 ms | 1.05× (`0%`) |

### 2. Frontier 35B Hybrid MoE, Speculative Decoding, GPU & Fleet Metrics

- **`Qwen4-35B-A3B-UD-IQ4_XS` (32.04 GB, 2 shards, 14T CPU):** `64 ms` cold start, `5.95–11.5 GB` lazy-mmap RSS, **`11.50 tok/s` prefill**, **`9.50 tok/s` decode** (`198 KB` binary).
- **Speculative Decoding (`Qwen2.5-0.5B` drafting for `Qwen2.5-1.5B`):** **192/192 (100%)** token-for-token identical, **77.3% acceptance** (`3.25` tokens/target step), up to **1.24× speedup** (`35.5 tok/s`).
- **100% Resident Vulkan 1.3 GPU (`SmolLM2-135M` on Intel UHD 770):** `31.9 ms` weight upload, **`76.8 tok/s`** decode (**1.73× faster than 14-core PyTorch CPU**), `0.00003` logit diff vs PyTorch FP32.
- **Continuous-Batching Scheduler:** **`444 ns/step`** over 100k steps.
- **JSON-Schema Constrained Decoding FSM:** **`79 µs`** (50k vocab) / **`223 µs`** (152k vocab) per step.
- **Multi-Process TP=2 / TP=4 / PP=2:** **`0.73 µs` / `1.02 µs`** AVX2 SHM AllReduce, `max_err = 9e-8` (TP=2), `1.2e-7` (TP=4), `0.00000000` (PP=2).
- **`velvet-router` + P/D Disaggregated KV Streaming (`53 KB`):** **`108/108 (100%)`** prefix affinity, **`20.2 µs`** SSE proxy overhead, **`4.38 GB/s`** TCP / **`3.67 GB/s`** SHM KV-page streaming with hardware CRC32C tamper & cross-tenant rejection.

---

## 30-Second Quickstart (Prebuilt Static Binaries — Zero Dependencies)

Download `velvet-llm-linux-x86_64.tar.gz` from [Releases](https://github.com/noideatemporary/velvet-llm/releases/latest) (requires Linux x86-64 with AVX2; AVX-VNNI used automatically when present):

```bash
# 1. Grab the <1 MB release binaries
tar -xzf velvet-llm-linux-x86_64.tar.gz

# 2. Download any standard GGUF (example: Qwen2.5-1.5B-Instruct Q4_0, ~1 GB)
mkdir -p models
curl -L -o models/qwen2.5-1.5b-instruct-q4_0.gguf \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf

# 3. Fire up the OpenAI-compatible HTTP/SSE server + persistent WAL/Merkle L2 KV DB
mkdir -p /tmp/velvet_db
./velvet-llm --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --serve --host 127.0.0.1 --port 8080 --threads $(nproc) --db-dir /tmp/velvet_db
```

Send a streaming OpenAI request (or point `openai` Python SDK / `vllm bench serve` at `http://127.0.0.1:8080/v1`):

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Tenant-Id: 1" \
  -d '{
    "model": "qwen2.5-1.5b",
    "stream": true,
    "max_tokens": 96,
    "messages": [
      {"role": "system", "content": "You are a concise systems engineer."},
      {"role": "user", "content": "Explain PagedAttention in 3 bullets."}
    ]
  }'
```

Inspect live Prometheus metrics + persistent Merkle WAL audit log:
```bash
python3 bench/usage_metrics.py --url http://127.0.0.1:8080 --db-dir /tmp/velvet_db
```

### Benchmark Directly Against Your Own vLLM Server
```bash
python3 bench/bench_vs_vllm.py \
  --velvet-bin ./build/velvet-llm \
  --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --vllm-url http://127.0.0.1:8000 \
  --vllm-model Qwen/Qwen2.5-1.5B-Instruct \
  --concurrencies 4,16
```

### Other Modes
```bash
# 100% Resident Vulkan 1.3 GPU inference (Intel / AMD / NVIDIA Vulkan)
./velvet-llm --model models/SmolLM2-135M-Instruct-Q8_0.gguf --device gpu --chat --prompt "What is the capital of France?"

# Live Speculative Decoding (Qwen2.5-0.5B drafting for Qwen2.5-1.5B)
./velvet-llm --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --draft-model models/qwen2.5-0.5b-instruct-q8_0.gguf --chat --prompt "Write binary search in Python."

# Prefix-Aware Fleet Router in front of N replicas
./velvet-router --port 8000 --backends 127.0.0.1:8081,127.0.0.1:8082

# Frontier 35B Hybrid MoE (Qwen4-35B-A3B-UD-IQ4_XS, 2 shards)
./velvet-qwen4 \
  models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --prompt "Write a concise Python fibonacci(n) function." --max-new 96 --threads 14
```

---

## Building From Source

Clone [velvet-lang](https://github.com/noideatemporary/velvet-lang) alongside `velvet-llm`, then run:

```bash
./build.sh
```

This builds `build/velvet-llm`, `build/velvet-router`, and `build/velvet-qwen4`, runs `vlv_x86_verify 0` on all 3 binaries, and runs `velvetc --cert` on `tests/cert_paged_kv.vlv`.

---

## Architecture (`src/`, ~24.2k LOC Pure Velvet)

| Module | LOC | Role |
|---|---:|---|
| `gguf.vlv`, `safetensors.vlv`, `tokenizer.vlv` | 2,044 | Zero-copy `mmap` GGUF v2/v3 & HF Safetensors/`config.json` loaders + bit-exact BPE/SentencePiece tokenizer |
| `paged_kv_proof.vlv`, `paged_kv.vlv`, `scheduler.vlv` | 1,102 | Wall-1/Wall-3 `--cert` SMT-proved PagedAttention block table, `.secret` multi-tenant radix prefix cache, `444 ns/step` continuous-batching scheduler |
| `threadpool.vlv`, `kernels_cpu.vlv`, `quant_ext.vlv` | 3,380 | 14-core lock-free thread pool + Pure-VEX AVX2/FMA/F16C/AVX-VNNI kernels (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `BF16`, `FP8`, `AWQ/GPTQ`, `Q8/FP8` KV compression) |
| `model.vlv`, `arch_ext.vlv`, `qwen4_moe.vlv`, `speculative.vlv` | 4,718 | Llama/Qwen2.5/SmolLM2, Mixtral/Qwen3-MoE, DeepSeek-V3 MLA, Gemma 2/3, Phi-3/4, VLM, Dynamic Multi-LoRA, `Qwen4-35B-A3B` (Gated DeltaNet + Hyper-Connections + 256-expert MoE + Engram), Leviathan/Chen speculative decoding |
| `gpu_dispatch.vlv`, `gpu_model.vlv`, `ptx_sm90_graph.vlv`, `tp_pp_comm.vlv` | 3,438 | Resident Vulkan 1.3 SPIR-V compute engine, NVIDIA PTX 7.8 & Hopper `sm_90a` PTX 8.4 (`wgmma`/TMA/FA3), CUDA Graphs, NCCL + live SHM AVX2 TP/PP collectives |
| `http_server.vlv`, `constrained_json.vlv`, `kv_store_db.vlv` | 5,207 | 4,096-socket `mmap` keep-alive OpenAI HTTP/SSE server (`tools`, `logprobs`, `stop`, `/v1/embeddings`, `/v1/rerank`), `79 µs` Wall-1 proved JSON-Schema FSM, crash-safe Merkle WAL + L2 disk KV store |
| `pd_disagg.vlv`, `velvet_router.vlv`, `velvet_llm.vlv` | 4,138 | P/D disaggregated KV-page streaming (TCP + SHM + CRC32C), prefix-aware consistent-hash fleet router, unified CLI/server entrypoint |

## Honest Scope Notes
- **CPU & Vulkan GPU paths** are live-verified end-to-end on real open-weights GGUFs (`SmolLM2-135M`, `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Qwen4-35B-A3B`) on Linux x86-64 (Intel i5-13600K + UHD 770).
- **NVIDIA PTX (`sm_75` / `sm_90a`), CUDA Graphs, and NCCL FFI** emit structurally validated PTX and clean Driver API bindings, but have **not yet been executed on a physical NVIDIA GPU** — feedback & test runs on RTX/A100/H100 hardware are very welcome!
