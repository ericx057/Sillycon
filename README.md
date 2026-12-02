# Sillycon

**Metal-native LLM inference engine and harness built for Apple Silicon.**

Sillycon is written in C++20 and Objective-C++ with zero third-party C++ dependencies (linking only Apple's `Metal` and `Foundation` frameworks). It is designed for single-user, unified-memory Macs with a focus on decode latency, zero-copy weight loading, and architecture-agnostic Metal kernels.

---

## Quick Start

**Requirements**: Apple Silicon Mac (M1+), macOS 15+, Xcode 16+ (or Command Line Tools), CMake 3.22+.

```bash
# Check prerequisites, build in Release mode, run all tests, and install `sillycon` globally
./setup.sh

# Verify device detection from anywhere
sillycon info
```

Options: `./setup.sh --debug` (Debug build), `./setup.sh --no-test` (skip tests), `./setup.sh --no-install` (skip global install), `./setup.sh --bin-dir <dir>` (custom install directory), `./setup.sh --uninstall` (remove global command).

<details>
<summary>Manual CMake build</summary>

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./setup.sh --install-only
```

</details>

---

## Benchmarks

Measured on **Apple M4 Pro (24 GB)**, greedy decoding of 128 tokens, throughput in **tok/s** (higher is better).

### 512-Token Prompt (Random)

Full data: [benchmark/results.md](benchmark/results.md).

**Decode (tok/s)**

| Model | Sillycon | llama.cpp | Ollama | vs llama.cpp | vs Ollama |
|---|---:|---:|---:|---:|---:|
| Inkling-2-Mini (MoE 128x1.8B, Q4_K_M) | **32.88** | 26.05 | 27.31 | **+26.2%** | **+20.4%** |
| Qwen3-0.6B (Q8_0) | **244.26** | 217.27 | 211.39 | **+12.4%** | **+15.5%** |
| Llama-3.2-1B (Q8_0) | **163.84** | 156.74 | 154.31 | **+4.5%** | **+6.2%** |
| Granite-3.1-1B-A400M (MoE, Q8_0) | **292.81** | 216.70 | 213.14 | **+35.1%** | **+37.4%** |

**Prefill (tok/s)**

| Model | Sillycon | llama.cpp | Ollama | vs llama.cpp | vs Ollama |
|---|---:|---:|---:|---:|---:|
| Inkling-2-Mini (MoE 128x1.8B, Q4_K_M) | **365.92** | 265.68 | 204.32 | **+37.7%** | **+79.1%** |
| Qwen3-0.6B (Q8_0) | **5264.89** | 4944.23 | 4648.31 | **+6.5%** | **+13.3%** |
| Llama-3.2-1B (Q8_0) | **2711.97** | 2694.82 | 2576.16 | **+0.6%** | **+5.3%** |
| Granite-3.1-1B-A400M (MoE, Q8_0) | **5343.62** | 5203.06 | 4676.69 | **+2.7%** | **+14.3%** |

<p>
<img src="benchmark/charts/prefill_random.svg" width="49%" alt="Prefill throughput, 512 random tokens">
<img src="benchmark/charts/decode_random.svg" width="49%" alt="Decode throughput after random prompt">
</p>

### Real Story Prompt (494-576 Tokens, Chat Template)

Full data: [benchmark/results_story.md](benchmark/results_story.md).

**Decode (tok/s)**

| Model | Sillycon | llama.cpp | Ollama | vs llama.cpp | vs Ollama |
|---|---:|---:|---:|---:|---:|
| Inkling-2-Mini (MoE 128x1.8B, Q4_K_M) | **33.84** | 21.51 | 27.05 | **+57.3%** | **+25.1%** |
| Qwen3-0.6B (Q8_0) | **246.83** | 212.03 | 209.00 | **+16.4%** | **+18.1%** |
| Llama-3.2-1B (Q8_0) | **165.60** | 159.32 | 155.95 | **+3.9%** | **+6.2%** |
| Granite-3.1-1B-A400M (MoE, Q8_0) | **291.22** | 214.87 | 211.96 | **+35.5%** | **+37.4%** |

**Prefill (tok/s)**

| Model | Sillycon | llama.cpp | Ollama | vs llama.cpp | vs Ollama |
|---|---:|---:|---:|---:|---:|
| Inkling-2-Mini (MoE 128x1.8B, Q4_K_M) | **291.69** | 223.69 | 175.25 | **+30.4%** | **+66.4%** |
| Qwen3-0.6B (Q8_0) | **5204.36** | 4416.97 | 4757.09 | **+17.8%** | **+9.4%** |
| Llama-3.2-1B (Q8_0) | **2697.08** | 2511.33 | 2386.66 | **+7.4%** | **+13.0%** |
| Granite-3.1-1B-A400M (MoE, Q8_0) | **4809.27** | 4555.81 | 4727.08 | **+5.6%** | **+1.7%** |

<p>
<img src="benchmark/charts/prefill_story.svg" width="49%" alt="Prefill throughput, real story prompt">
<img src="benchmark/charts/decode_story.svg" width="49%" alt="Decode throughput after story prompt">
</p>

Reproduce with `bench/run.sh`; compare logits with `bench/compare_logits.py` (requires Python 3 + `numpy`).

---

## Features

### Models & Quantization
- **Zero-copy loading**: GGUF files mapped directly via `mmap` into `MTLBuffer`s pinned in a Metal residency set, plus MLX safetensors support.
- **Architectures**: Generic decoder for `llama`, `mistral`, `granite`, `granitemoe`, `olmoe`, `phi3`, `qwen2`, `qwen2moe`, `qwen3`, and `qwen3moe` (dense and MoE), plus `inkling2_loop`.
- **In-kernel weight formats**:
  - Direct GGUF runner (`run`): `F32`, `F16`, `BF16`, `Q8_0`, `Q5_K`, `MXFP4`, `NVFP4`.
  - Engine runner (`generate`, `serve`, `bench`): `FP16`, `BF16`, `FP8_E4M3`, `FP4_E2M1`, `MLX_AFFINE_Q4`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.

### Metal Kernels & Memory
- **Architecture-agnostic kernels**: Function-constant specialized multi-matrix GEMV, fused SwiGLU GEMV, batched prefill GEMM, indirect grouped MoE GEMM, split-K and flash attention (with sliding-window ring buffer), fused head norm + RoPE + KV write, and MoE top-k routing.
- **Runtime micro-compiler**: Generates specialized MSL pipelines on demand with an in-memory PSO fast table and Metal binary archive cache.
- **KV cache compression**:
  - `f16` or TurboQuant 4-bit (`tq4`: random-sign Hadamard rotation, per-vector norm, 16-level Lloyd-Max codebook, ~3.8x smaller than `f16`).
  - Paged KV cache with `fp16` / `fp8` (`--kv-fp8`), block-hash prefix caching, and automatic idle-slot eviction.
- **Zero-allocation decode path**: Warm pre-reserved activation pool (`first-fit` or `best-fit` with fragmentation stats), bitmap slab allocator, and fence-deferred JIT garbage collection.

### Serving & Runtime
- **Continuous batching**: Chunked prefill and varlen batching scheduler.
- **Speculative decoding**: Adaptive n-gram drafting or optional draft model (`--draft-model`).
- **Residual tool routing**: Calibrated linear probe on intermediate hidden states (`calibrate-tools`) for early-exit tool dispatch.
- **Local HTTP server**: OpenAI-compatible API (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`) with SSE token streaming, tool calling, chunked transfer decoding, and automatic OpenCode configuration (`--opencode`), bound to `127.0.0.1` by default.

---

## Usage

### Direct GGUF Runner

```bash
# Run a GGUF model (prints prefill_tps, decode_tps, decode_gpu_tps, and pool stats)
sillycon run --model model.gguf --tokens "1 2 3" --gen 128

# Use 4-bit TurboQuant KV cache and best-fit activation placement
sillycon run --model model.gguf --tokens "1 2 3" --gen 128 --kv tq4 --best-fit

# Dump step logits for reference comparison
sillycon run --model model.gguf --tokens "1 2 3" --gen 32 --logits-out logits.bin
```

### Engine Runner & Server

```bash
# Inspect Metal device and optional model metadata
sillycon info --model model.gguf

# Generate text from a model directory or GGUF
sillycon generate --model /path/to/model --prompt "Hello" --max-tokens 128

# Start local OpenAI-compatible HTTP server
sillycon serve --model /path/to/model --host 127.0.0.1 --port 8080

# Run a model benchmark
sillycon bench --model /path/to/model --prompt-len 64 --gen-len 64

# Calibrate a residual-stream tool probe
sillycon calibrate-tools --model /path/to/model --tools tools.json --out probe.safetensors

# Print version
sillycon --version
```

### Plugging Directly into OpenCode

`sillycon serve` implements an OpenAI-compatible API with SSE streaming, multi-part messages, tool calling, chunked HTTP requests, and automatic model chat-template detection (`ChatML` / `Llama-3`).

Start the server with `--opencode` (writes/merges `./opencode.json`) or `--opencode-global` (writes/merges `~/.config/opencode/opencode.json` while preserving existing providers):

```bash
# Start Sillycon and configure OpenCode automatically
sillycon serve --model /path/to/model.gguf --opencode

# Or configure OpenCode globally and increase context window
sillycon serve --model /path/to/model.gguf --ctx 16384 --kv-fp8 --opencode-global
```

Then run OpenCode in another terminal:

```bash
opencode
```

You can also generate or merge `opencode.json` without starting the server:

```bash
# Print config to stdout
sillycon opencode-config --model /path/to/model.gguf --port 8080

# Write/merge directly into ~/.config/opencode/opencode.json
sillycon opencode-config --model /path/to/model.gguf --global
```

<details>
<summary>Manual opencode.json and other OpenAI-compatible clients</summary>

By default `sillycon serve` derives the model ID from the model filename or directory name (override with `--model-name`). Add the provider to `~/.config/opencode/opencode.json` or `./opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "sillycon/my-model",
  "provider": {
    "sillycon": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Sillycon (Local)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "sillycon"
      },
      "models": {
        "my-model": {
          "name": "my-model",
          "tool_call": true,
          "limit": {
            "context": 8192,
            "output": 4096
          }
        }
      }
    }
  }
}
```

Other OpenAI-compatible clients (Aider, Continue, Cline, or the OpenAI SDKs) can connect using base URL `http://127.0.0.1:8080/v1`, the served model ID from `GET /v1/models`, and any placeholder API key. Verify streaming directly with `curl`:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128,
    "stream": true
  }'
```

</details>

---

## Project Layout

| Path | Contents |
|---|---|
| `setup.sh` | Prerequisite check, Release build, and test runner |
| `include/sillycon/` | Public C++20 headers |
| `src/metal/` | Metal device wrapper, micro-compiler, and MSL kernels (`src/metal/kernels/`) |
| `src/memory/` | Activation pool allocator, first-slot slab allocator, and JIT GC |
| `src/model/` | GGUF/MLX loaders, tokenizer, weight binding, and model graphs |
| `src/runtime/`, `src/server/` | Engine, paged KV cache, scheduler, speculative decoding, HTTP server |
| `src/cli/` | CLI entrypoint and `run` subcommand |
| `tests/` | Unit and integration tests |
| `bench/` | Benchmark and logit-comparison scripts |
| `benchmark/` | Recorded benchmark results and charts |

## Documentation & License

- [CONTRIBUTING.md](CONTRIBUTING.md)
- [SECURITY.md](SECURITY.md)
- [CHANGELOG.md](CHANGELOG.md)
- [LICENSE](LICENSE)

Copyright (C) 2026 Eric Xu. Licensed under the [GNU Affero General Public License v3.0 or later](LICENSE) (`AGPL-3.0-or-later`). Source code is available at <https://github.com/ericx057/Sillycon>.
