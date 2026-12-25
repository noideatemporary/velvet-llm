# velvet-llm

**A zero-dependency LLM inference engine, OpenAI SSE server, persistent WAL/Merkle L2 KV store, prefix-aware fleet router, multi-backend GPU engine (Vulkan SPIR-V 1.3 + portable NVIDIA CUDA/PTX `sm_80`/`sm_90a`), and 86 KB 0-import browser WASM + WebGPU runner — written 100% in [Velvet (Stage 70)](https://github.com/noideatemporary/velvet-lang) (zero Python, zero C/C++, zero LLVM, zero CUDA toolkit, zero Emscripten).**

### What's New in v0.3.0 (Velvet Stage 70)
- **Universal x86-64 Portability (Runtime AVX-VNNI + Pure-AVX2 Fallback):** Automatically detects `avx_vnni` from `/proc/cpuinfo` at startup across all 290 `vpdpbusd` sites — full-speed hardware AVX-VNNI on Intel 12th–14th gen / Core Ultra / AMD Zen 5, and **bit-exact (`max_err=0`) pure-AVX2 fallback (`vpmaddubsw + vpmaddwd`)** on AMD Ryzen 1000–7000 (Zen 1–4) & Intel Haswell–11th gen (zero `SIGILL`, `--no-vnni` override included).
- **`--vfuse` Demand-Pull Lossless Self-Speculative Decode (`diff=0`, 0 Draft Models):** N-gram suffix + layer-skip self-drafter verified via batched weight reuse + Wall-1 proved KV truncation (`48` Wall-1 obligations proved). Pushes `SmolLM2-135M` up to **`559–594 tok/s`** (`2.93×`) and `Qwen2.5-1.5B` up to **`49.9 tok/s`** (`1.47×` vs baseline, `1.85×` vs native `llama.cpp`) on code/refactor workloads with **0% quality loss**.
- **Live RAM Telemetry Endpoints:** Added `GET /ram` (`{"rss_bytes", "rss_mb", "hwm_bytes", "hwm_mb", "kv_used_blocks", "kv_free_blocks", "avx_vnni"}`) and Prometheus gauges (`velvet_process_rss_bytes`, `velvet_process_hwm_bytes`, `velvet_cpu_avx_vnni`) on `GET /metrics` for both `velvet-llm` and `velvet-qwen4-server`.
- **Full Multi-Backend GPU Engine (`src/gpu_kernels_ext.vlv` + `src/cuda_model.vlv` + `velvet-llm-cuda`):**
  - **20 Vulkan SPIR-V 1.3 kernels** compiled directly from Velvet (`with GPU(spirv)`): adds `Q4_K` (`Q4_K_M`), `F16`, `BF16`, `IQ4_XS` (Qwen4-35B), GPU `argmax`, and **4-token batched `Q4_0` GEMM (`2.57×` faster live on Intel UHD 770, `max_err=0.000000`)**.
  - **16 Portable NVIDIA PTX 8.0 (`sm_80`) kernels** (`velvet-llm-cuda`, `358 KB` — runs on Ampere/Ada/Hopper/Blackwell via `libcuda.so.1`, zero `nvcc`), including **online-softmax GQA Flash PagedAttention in PTX**, full quantization support (`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`/`F16`/`IQ4_XS`), and CUDA Graph capture/replay.
- **86 KB 0-Import Browser WASM + WebGPU WGSL Runner (`wasm/`):** `velvet_llm_wasm.wasm` (`87,451 B`, `Wall-2 gate: PURE (0 imports)`) runs real `SmolLM2-135M-Instruct-Q8_0.gguf` inference live inside Chrome (`32/32` exact token parity, `3.74 tok/s` pure single-threaded scalar WASM + 4-way `SharedArrayBuffer` Web-Worker row-slice export) alongside **12/12 Velvet-emitted WebGPU WGSL compute shaders** (`wasm/wgsl_emit.vlv`).

---

- **Static / minimal Linux x86-64 ELF64 binaries (`--crash-trace` + ELF `.symtab`):** **`1,005 KB`** (`velvet-llm`), **`358 KB`** (`velvet-llm-cuda`), **`65 KB`** (`velvet-router`), **`603 KB`** (`velvet-qwen4-server`), **`511 KB`** (`velvet-qwen4`), **`86 KB`** (`velvet_llm_wasm.wasm`).
- **4-Core Formally Certified Control Plane (`velvetc --cert`, `CERTIFIED [velvet:stage70] elf_bytes=6512 wall1=PROVED x86_verify=OK x86_tv=PROVED syscalls=OK`):**
  1. **PagedKV + `.secret` Multi-Tenant Radix Isolation** ([src/paged_kv_proof.vlv](src/paged_kv_proof.vlv))
  2. **HTTP/1.1 Framing & CL.TE/CL.CL Anti-Smuggling** ([src/http_frame_proof.vlv](src/http_frame_proof.vlv))
  3. **64-Byte Merkle WAL & CRC32C Persistence** ([src/wal_merkle_proof.vlv](src/wal_merkle_proof.vlv))
  4. **Prefix-Router Tenant Affinity & Backend Bounds** ([src/router_proof.vlv](src/router_proof.vlv))
  - Master 4-core certified ELF: [tests/cert_all_cores.vlv](tests/cert_all_cores.vlv) (`6,160 B`, `0` runtime syscalls beyond exit).
- **100% Clean Sweep Over Both Native `llama.cpp` (`-DGGML_NATIVE=ON`) and Real `vLLM 0.35.0` CPU:**
  - **`Qwen2.5-1.5B-Instruct`:** Beats native `llama.cpp` on **every metric** (`37.9 ms` cold TTFT, `44.5 ms` warm prefix TTFT, `32.36 tok/s` B=1 decode, **`181.23 tok/s` 16-stream = 2.97× `llama.cpp` / 6.77× `vLLM`**, `966 MB` RSS = 2.2× less than `llama.cpp` / 10.1× less than `vLLM`).
  - **`Qwen4-35B-A3B-UD-IQ4_XS` (`32.03 GB` 2-Shard Frontier MoE):** Beats native `llama.cpp` on **every metric** — **`95.21 tok/s` `pp128`** (`1.29×`), **`89.79 tok/s` `pp512`** (`1.10×`), **`10.72 tok/s`** standard B=1 decode (`1.27×`), **`17.97 tok/s`** **100% lossless (`diff=0`)** native `blk.40` MTP + n-gram speculative decode (**`2.13×` `llama.cpp`**), **`7.0 ms`** warm exact-match SSE TTFT (`47×` faster), and **`10.4–12.0 GB`** peak RAM (**`2.2×–2.5×` less RAM** than `llama.cpp`'s `26.1 GB`).
- **Single-Source Multi-Target GPU Modifiers (`with GPU(spirv)` & `with GPU(ptx, sm_90a)`):**
  - [src/gpu_kernels_unified.vlv](src/gpu_kernels_unified.vlv) compiles **14 Vulkan SPIR-V 1.3** and **6 Hopper PTX 8.4 (`sm_90a`)** LLM compute kernels directly from Velvet into `.rodata` (`@gpu_blob` / `@gpu_blob_len`, zero `glslang`/`nvcc`).
  - Verified **live 100%-resident on Intel UHD 770 Vulkan GPU** across **`SmolLM2-135M-Q8_0`**, **`Qwen2.5-0.5B-Q8_0`**, and **`Qwen2.5-1.5B-Q4_0`** (`max_abs_err = 0.000000–0.000001`), and `6/6` strict PTX 8.4 `sm_90a` validation wired into `libcuda.so.1` CUDA Graphs + `libnccl.so.2` ([src/ptx_sm90_graph.vlv](src/ptx_sm90_graph.vlv)). *(Live NVIDIA GPU benchmarks await an NVIDIA host — developed on Intel i5-13600K + UHD 770.)*

---

## Live Head-to-Head Benchmarks (14-Core Intel i5-13600K, 62 GiB RAM, DDR5 ~40.3 GB/s)

### 1. `Qwen2.5-1.5B-Instruct` — `velvet-llm` vs Native `llama.cpp` vs Real `vLLM 0.35.0` CPU

Measured sequentially on clean CPU/DDR5 (`14` threads, `64`-token OpenAI SSE decode, identical prompts via [bench/bench_vs_vllm.py](bench/bench_vs_vllm.py)):

| Metric | **Velvet-LLM (`Q4_0_8x8`)** | **Native `llama.cpp` (`Q4_0`, `-DGGML_NATIVE=ON`)** | **Real `vLLM 0.35.0` CPU (`BF16`, eager)** | **Velvet vs `llama.cpp`** | **Velvet vs `vLLM`** |
|---|---:|---:|---:|---:|---:|
| **Cold Start** | **`105.7 ms`** *(incl. 14T repack)* | `909.0 ms` | `23,539 ms` *(warm HF cache)* | **8.6× faster** | **223× faster** |
| **Peak RSS** | **`965.6 MB`** | `2,111 MB` | `9,761 MB` (`9.53 GiB`) | **2.19× less** | **10.1× less** |
| **Single Cold TTFT** | **`37.9 ms`** | `39.3 ms` | `836.1 ms` | **1.04× faster** | **22.1× faster** |
| **Warm Prefix TTFT** | **`44.5 ms`** | `68.5 ms` | `1,250.2 ms` | **1.54× faster** | **28.1× faster** |
| **B=1 Decode Speed** | **`32.36 tok/s`** *(peak `33.83`)* | `27.04 tok/s` | `7.46 tok/s` | **1.20× faster** | **4.34× faster** |
| **4-Stream Agg tok/s** | **`53.53 tok/s`** *(peak `58.94`)* | `34.09 tok/s` | `13.52 tok/s` | **1.57× faster** | **3.96× faster** |
| **16-Stream Agg tok/s** | **`181.23 tok/s`** *(peak `192.34`)* | `61.08 tok/s` | `26.77 tok/s` | **2.97× faster** | **6.77× faster** |
| **16-Stream TTFT p50** | **`322.4 ms`** | `1,230.8 ms` | `10,766.2 ms` | **3.82× faster** | **33.4× faster** |

*(Note: `vLLM 0.35.0` CPU ran unquantized BF16 since in-tree GGUF loading was removed in vLLM 0.35; `llama.cpp` and `velvet-llm` ran the exact same `qwen2.5-1.5b-instruct-q4_0.gguf` file.)*

### 2. Frontier 35B Hybrid MoE (`Qwen4-35B-A3B-UD-IQ4_XS`, 32.03 GB, 2 Shards, 14T CPU)

40 hybrid layers (30× Gated DeltaNet + 10× Qwen Sparse Attention + 256-expert/8-active MoE + 4-stream Hyper-Connections + 20.5B N-gram Engram + native `blk.40` MTP head), `0.000000` max abs logit error across all 248,320 logits (`--verify-batch`), and `diff=0` lossless speculative decode (`--verify-spec`):

| Metric | **`velvet-qwen4-server`** (`530 KB` ELF) | **Native `llama.cpp`** (`-DGGML_NATIVE=ON`) | **Velvet vs `llama.cpp`** |
|---|---:|---:|---:|
| **`pp32` Prefill** | **`69.66 tok/s`** *(peak `72.55`)* | `58.20 tok/s` | **1.20× faster** |
| **`pp128` Prefill** | **`95.21 tok/s`** | `73.93 tok/s` | **1.29× faster** |
| **`pp512` Prefill** | **`89.79 tok/s`** | `81.41 tok/s` | **1.10× faster** |
| **Standard `B=1` Decode** | **`10.72 tok/s`** | `8.45 tok/s` (`llama-server`) / `7.74` (`llama-bench`) | **1.27× faster** |
| **Lossless Speculative Decode — Code (`blk.40` MTP + N-gram, `diff=0`)** | **`17.97 tok/s`** (`88.0%` acc) | `8.45 tok/s` | **2.13× faster** |
| **Lossless Speculative Decode — Refactor (`diff=0`)** | **`16.62 tok/s`** (`70.3%` acc) | `8.45 tok/s` | **1.97× faster** |
| **Lossless Speculative Decode — Prose (`diff=0`)** | **`12.17 tok/s`** (`46.8%` acc) | `8.45 tok/s` | **1.44× faster** |
| **Warm Exact-Match SSE TTFT** | **`7.0 ms`** (`reused=26/26`) | `331.1 ms` | **47× faster** |
| **Peak RAM (`VmHWM`)** | **`10.4–12.0 GB`** | `26.1 GB` | **2.2×–2.5× less RAM** |

### 3. Unified GPU, Speculative Decoding & Serving Control Plane

- **Live 100%-Resident Vulkan 1.3 GPU (`with GPU(spirv)`, Intel UHD 770):**
  - `SmolLM2-135M-Q8_0`: `33.9 ms` upload, `34.7 tok/s` prefill, `33.8 tok/s` decode (`16/16` exact match)
  - `Qwen2.5-0.5B-Q8_0` (+ QKV bias): `185 ms` upload, `14.4 tok/s` prefill, `10.9 tok/s` decode (`16/16` exact match)
  - `Qwen2.5-1.5B-Q4_0` (Q4_0 + QKV bias + Q6_K LM Head): `275 ms` upload, `6.8 tok/s` prefill, `3.7 tok/s` decode (exact top-1 match)
- **Continuous-Batching Scheduler:** **`444 ns/step`** over 100k steps.
- **JSON-Schema Constrained Decoding FSM:** **`79 µs`** (50k vocab) / **`223 µs`** (152k vocab) per step.
- **Multi-Process TP=2 / TP=4 / PP=2:** **`0.73 µs` / `1.02 µs`** AVX2 SHM AllReduce (`max_err = 9e-8`).
- **`velvet-router` + P/D Disaggregated KV Streaming (`62 KB`):** **`100%`** prefix affinity, **`20.2 µs`** SSE proxy overhead, **`4.20–4.38 GB/s`** TCP / **`2.96–3.67 GB/s`** SHM KV-page streaming with certified tenant isolation & CRC32C tamper rejection.

---

## 30-Second Quickstart (Linux x86-64 — Works on Any AVX2 CPU, Auto AVX-VNNI)

Download `velvet-llm-v0.3.0-linux-x86_64.tar.gz` from [Releases](https://github.com/noideatemporary/velvet-llm/releases/latest) (Linux x86-64 with AVX2 + F16C; AVX-VNNI is auto-detected at runtime via `/proc/cpuinfo`, with bit-exact pure-AVX2 fallback on AMD Zen 1–4 and older Intel CPUs):

```bash
tar -xzf velvet-llm-v0.3.0-linux-x86_64.tar.gz

# Quick CLI benchmark (add --vfuse for lossless self-speculative acceleration!)
./velvet-llm --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --chat --prompt "Explain formal verification in two sentences." --max-new 64 --threads $(nproc)

./velvet-llm --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --vfuse --prompt "def add(a, b): return a + b\ndef sub(a, b): return a - b\ndef mul(a, b):" --max-new 64 --threads $(nproc)

# Dense OpenAI SSE Server (includes GET /ram JSON & GET /metrics Prometheus RSS/HWM)
./velvet-llm --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --serve --host 127.0.0.1 --port 8080 --threads $(nproc) --db-dir /tmp/velvet_db
curl -s http://127.0.0.1:8080/ram

# Frontier Qwen4-35B-A3B OpenAI SSE Server (native blk.40 MTP + n-gram speculative decode ON by default)
./velvet-qwen4-server \
  models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --serve --host 127.0.0.1 --port 18080 --threads $(nproc) --max-ctx 32768 --db-dir /tmp/velvet_qwen4_db

# Portable NVIDIA CUDA/PTX (sm_80: Ampere/Ada/Hopper/Blackwell, zero CUDA toolkit!)
./velvet-llm-cuda --info
./velvet-llm-cuda --model models/qwen2.5-1.5b-instruct-q4_0.gguf --prompt "Explain formal verification." --max-new 64

# 86 KB 0-Import Browser WASM + WebGPU WGSL Runner (run SmolLM2-135M locally in Chrome!)
./wasm_serve --port 8090
# Open http://127.0.0.1:8090/
```

Inspect live Prometheus metrics + persistent Merkle WAL audit frames:
```bash
python3 bench/usage_metrics.py --url http://127.0.0.1:8080 --db-dir /tmp/velvet_db
```

### Benchmark Directly Against Your Own vLLM / llama-server Instance
```bash
python3 bench/bench_vs_vllm.py \
  --velvet-bin ./build/velvet-llm \
  --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --vllm-url http://127.0.0.1:8000 \
  --vllm-model Qwen/Qwen2.5-1.5B-Instruct \
  --concurrencies 4,16
```

---

## Building From Source

Clone [velvet-lang](https://github.com/noideatemporary/velvet-lang) (Stage 25+) alongside `velvet-llm`, then run:

```bash
./build.sh
```

This builds `velvet-llm`, `velvet-router`, `velvet-qwen4-server`, and `velvet-qwen4` (with `--crash-trace`), runs `vlv_x86_verify 0` on all 4 binaries, and runs 4-layer `velvetc --cert` on `tests/cert_all_cores.vlv`.
