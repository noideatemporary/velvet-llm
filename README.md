# velvet-llm

A fast, standalone LLM inference engine and OpenAI-compatible server written in Velvet.

No Python, no C/C++, no CUDA toolkit, and no runtime dependencies — just a `<1 MB` Linux x86-64 binary that runs GGUF models directly on CPU, Vulkan GPU, NVIDIA CUDA GPU, or in the browser via WebGPU / WebAssembly.

---

## Benchmarks

Measured on a 14-core Intel i5-13600K (DDR5, 14 threads) running the exact same `.gguf` files against native `llama.cpp` (`-DGGML_NATIVE=ON`).

### `Qwen2.5-1.5B-Instruct` (`Q4_0`)

| Metric | `velvet-llm` | `llama.cpp` | Speedup |
|---|---:|---:|---:|
| Binary size | **1.0 MB** | — | — |
| Cold start | **108 ms** | 909 ms | **8.4× faster** |
| Peak RAM | **950 MB** | 2,111 MB | **2.2× less RAM** |
| Single-stream decode (CPU) | **36.9 tok/s** | 27.0 tok/s | **1.37× faster** |
| Single-stream (`--vfuse`, code/refactor) | **59.0 tok/s** *(lossless)* | 27.0 tok/s | **2.18× faster** |
| 16 concurrent streams (CPU) | **181.2 tok/s** | 61.1 tok/s | **3.0× faster** |
| Integrated Vulkan GPU (`-ngl 99`, UHD 770) | **16.1 tok/s** *(SmolLM2: **102.7 tok/s**)* | — | — |

### `Qwen4-35B-A3B` (`UD-IQ4_XS`, 32 GB 2-shard MoE)

| Metric | `velvet-qwen4-server` | `llama.cpp` | Speedup |
|---|---:|---:|---:|
| Binary size | **603 KB** | — | — |
| Peak RAM | **9.2–12.0 GB** | 26.1 GB | **2.2–2.8× less RAM** |
| Prefill (`pp128`) | **95.2 tok/s** | 73.9 tok/s | **1.3× faster** |
| Standard decode | **10.7 tok/s** | 8.5 tok/s | **1.3× faster** |
| Speculative decode (code, lossless) | **18.0 tok/s** | 8.5 tok/s | **2.1× faster** |
| Warm cached prompt TTFT | **7.0 ms** | 331.1 ms | **47× faster** |

---

## Quickstart (Linux x86-64)

Download the prebuilt release bundle from [Releases](https://github.com/noideatemporary/velvet-llm/releases/latest) and extract it:

```bash
tar -xzf velvet-llm-v0.6.0-linux-x86_64.tar.gz
```

Download a GGUF model (for example `Qwen2.5-1.5B-Instruct`):

```bash
mkdir -p models
curl -L -o models/qwen2.5-1.5b-instruct-q4_0.gguf \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf
```

### 1. Run from the CLI

```bash
# Standard generation (also supports llama.cpp-style -m, -p, -n, -t, -ngl)
./velvet-llm -m models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --chat -p "Explain formal verification in two sentences." -n 64 -t $(nproc)

# Faster lossless speculative mode (no extra draft model needed)
./velvet-llm -m models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --vfuse -p "def add(a, b): return a + b\ndef sub(a, b):" -n 64 -t $(nproc)

# Run on Vulkan GPU
./velvet-llm -m models/qwen2.5-1.5b-instruct-q4_0.gguf \
  -ngl 99 -p "Explain formal verification in two sentences." -n 64
```

### 2. Run as an OpenAI-Compatible Server

```bash
./velvet-llm --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --serve --host 127.0.0.1 --port 8080 --threads $(nproc)
```

Test it with `curl`:

```bash
# Chat completion
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Say hello in 5 words."}],"max_tokens":32}'

# Live memory usage (JSON) and Prometheus metrics
curl http://127.0.0.1:8080/ram
curl http://127.0.0.1:8080/metrics
```

### 3. Run Qwen4-35B-A3B

```bash
./velvet-qwen4-server \
  models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --serve --host 127.0.0.1 --port 18080 --threads $(nproc) --max-ctx 32768
```

### 4. Run on NVIDIA GPU (No CUDA Toolkit Needed)

```bash
# Verify all 55 PTX kernels + 18 live GPU math checks (no model needed)
./velvet-llm-cuda --selftest

# Load-time model-specialized JIT PTX + CUDA Graphs (2-row dp4a + fused QKV)
./velvet-llm-cuda --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --jit --graph --chat --prompt "Explain formal verification." --max-new 64

# 1-launch full-model persistent decode megakernel (entire model in 1 GPU launch/token)
./velvet-llm-cuda --model models/qwen2.5-1.5b-instruct-q4_0.gguf \
  --persistent --chat --prompt "Explain formal verification." --max-new 64

# Benchmark all 6 modes (standard, mega, turbo_dp4a, jit_2row, turbo+vfuse, persistent_1)
./velvet-llm-cuda --model models/qwen2.5-1.5b-instruct-q4_0.gguf --bench --graph
```

*(Note: `velvet-llm-cuda` compiles 55 PTX 8.0/8.4 kernels directly from Velvet without `nvcc` — including load-time model-specialized JIT PTX and a 1-launch full-model persistent megakernel — and passes full pre-flight ABI, alignment, and shadow-math verification, but was developed on an Intel-only machine. Test reports and `--bench` numbers on RTX 3090 / 4090 / H100 are very welcome.)*

### 5. Run Locally in Your Browser (WebGPU + WebAssembly)

```bash
./wasm_serve --port 8090
# Open http://127.0.0.1:8090/ in Chrome (select WebGPU or WASM mode)
```

---

## Supported Models & Endpoints

- **Models:** `Llama 2/3/3.1/3.2`, `Mistral`, `SmolLM2`, `Qwen2` / `Qwen2.5`, `Qwen3`, `Gemma 2/3`, `Phi-3/4`, `Mixtral` / `Qwen-MoE` / `DeepSeek-MoE`, and `Qwen4-35B-A3B`.
- **Server endpoints:** `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings`, `POST /v1/rerank`, `GET /v1/models`, `GET /health`, `GET /ram`, `GET /metrics`.
- **Requirements:** Linux x86-64 (works on both Intel and AMD CPUs).

---

## Status & Notes

- **Prebuilt binaries** for Linux x86-64 (Intel & AMD) are in [Releases](https://github.com/noideatemporary/velvet-llm/releases/latest).
- **Source & compiler:** All engine code in `src/`, `tests/`, and `wasm/` is pure Velvet (`.vlv`). The `velvetc` compiler repo is not public yet, so use the prebuilt release binaries to benchmark right now.
- **Platforms:** Linux x86-64 only (no macOS / Windows builds yet).

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution details.
