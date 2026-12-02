# Sillycon

Sillycon is an Apple Silicon-focused, Metal-native LLM inference engine and harness designed for single-user, unified-memory Macs. Written in C++20 and Objective-C++ with zero third-party C++ dependencies (linking only Apple's `Metal` and `Foundation` frameworks), it targets decode-first latency, zero-copy weight loading, and architecture-agnostic Metal kernels.

## Features

- **Zero-copy model loading**: Direct GGUF loading via `mmap` into `MTLBuffer`s pinned in a Metal residency set, plus MLX safetensors loading in the engine runner.
- **Supported architectures**:
  - Generic decoder (`sillycon run`): `llama`, `mistral`, `granite`, `granitemoe`, `olmoe`, `phi3`, `qwen2`, `qwen2moe`, `qwen3`, `qwen3moe` (dense and MoE).
  - `inkling2_loop`: looped layers, sliding-window attention (SWA) ring buffer, relative position bias, short conv, residual state mix, MoE, and logit softcapping.
- **In-kernel weight decoding**:
  - Direct GGUF runner (`run`): `F32`, `F16`, `BF16`, `Q8_0`, `Q5_K`, `MXFP4`, `NVFP4`.
  - Engine runner (`generate`, `serve`, `bench`, `calibrate-tools`): `FP16`, `BF16`, `FP8_E4M3`, `FP4_E2M1`, `MLX_AFFINE_Q4`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Architecture-agnostic Metal kernels & micro-compiler**:
  - Batched multi-matrix GEMV specialized per weight format via function constants, fused SwiGLU GEMV, batched prefill GEMM, and indirect grouped MoE GEMM.
  - Split-K attention decode and flash attention prefill with sliding-window ring-buffer support, fused head norm + RoPE + KV write, and MoE top-k router.
  - Runtime MSL micro-compiler with in-memory PSO fast table and Metal binary archive caching.
- **KV cache compression & prefix caching**:
  - Direct GGUF runner: `f16` or TurboQuant 4-bit (`tq4`) using random-sign Hadamard rotation, per-vector norm, and a 16-level Lloyd-Max codebook (~3.8x smaller than `f16`).
  - Engine runner: paged KV cache supporting `fp16` and `fp8` (`--kv-fp8`) with block-hash prefix caching and automatic idle-slot eviction.
- **Zero-allocation hot-path memory management**:
  - Warm pre-reserved activation pool (`first-fit` or `best-fit`) with fragmentation and internal-waste stats.
  - Bitmap slab allocator (`FirstSlotAllocator`) with fence-deferred JIT garbage collection and idle tail-slab purging.
- **Serving & inference runtime**:
  - Continuous batching scheduler with chunked prefill and varlen batching.
  - Speculative decoding via adaptive n-gram drafting or an optional draft model (`--draft-model`).
  - Residual-stream linear tool-call probe (`calibrate-tools`) for early-exit tool dispatch.
  - Local OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`), bound to `127.0.0.1` by default.

## Requirements

See [SECURITY.md](SECURITY.md#supported-versions) for supported versions.

- Apple Silicon Mac (M1 or later)
- macOS 15 or later
- Xcode 16 or later (Metal toolchain)
- CMake 3.22 or later
- Optional: Python 3 + `numpy` for logit comparison (`bench/compare_logits.py`)

## Setup

Run the setup script to verify prerequisites, build in Release mode, and run the full test suite:

```bash
./setup.sh
```

Options: `./setup.sh --debug` (Debug build), `./setup.sh --no-test` (skip `ctest`).

Or build and test manually with CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Usage

```bash
# Inspect Metal device and optional model config
./build/sillycon info
./build/sillycon info --model model.gguf

# Direct GGUF runner (dense & MoE)
./build/sillycon run --model model.gguf --tokens "1 2 3" --gen 128
./build/sillycon run --model model.gguf --tokens "1 2 3" --gen 128 --kv tq4 --best-fit
./build/sillycon run --model model.gguf --tokens "1 2 3" --gen 32 --logits-out logits.bin

# Engine runner: text generation, synthetic/model benchmark, and local OpenAI-compatible server
./build/sillycon generate --model /path/to/model --prompt "Hello" --max-tokens 128
./build/sillycon bench --quant fp4 --layers 8 --hidden 1024 --prompt-len 64 --gen-len 64
./build/sillycon serve --model /path/to/mlx-model --host 127.0.0.1 --port 8080

# Residual-stream tool probe calibration
./build/sillycon calibrate-tools --model /path/to/model --tools tools.json --out probe.safetensors

# Print version
./build/sillycon --version
```

`run` prints `prefill_tps`, `decode_tps`, `decode_gpu_tps` and activation pool statistics.

## Benchmarks

Apple M4 Pro, 24 GB. Prefill: 512-token prompt. Decode: 128 tokens, greedy. tok/s. Full data: [benchmark/results.md](benchmark/results.md).

| Model | Prefill Sillycon | Prefill llama.cpp | Prefill Ollama | Decode Sillycon | Decode llama.cpp | Decode Ollama |
|---|---|---|---|---|---|---|
| Inkling-2-Mini (MoE 128x1.8B, Q4_K_M) | 365.92 | 265.68 | 204.32 | 32.88 | 26.05 | 27.31 |
| Qwen3-0.6B (Q8_0) | 5264.89 | 4944.23 | 4648.31 | 244.26 | 217.27 | 211.39 |
| Llama-3.2-1B (Q8_0) | 2711.97 | 2694.82 | 2576.16 | 163.84 | 156.74 | 154.31 |
| Granite-3.1-1B-A400M (MoE, Q8_0) | 5343.62 | 5203.06 | 4676.69 | 292.81 | 216.70 | 213.14 |

<p>
<img src="benchmark/charts/prefill_random.svg" width="49%" alt="Prefill throughput, 512 random tokens">
<img src="benchmark/charts/decode_random.svg" width="49%" alt="Decode throughput after random prompt">
</p>

Real prompt: a story-continuation request in each model's chat template (494-576 tokens), 128 generated tokens. Full data: [benchmark/results_story.md](benchmark/results_story.md).

| Model | Prefill Sillycon | Prefill llama.cpp | Prefill Ollama | Decode Sillycon | Decode llama.cpp | Decode Ollama |
|---|---|---|---|---|---|---|
| Inkling-2-Mini (MoE 128x1.8B, Q4_K_M) | 291.69 | 223.69 | 175.25 | 33.84 | 21.51 | 27.05 |
| Qwen3-0.6B (Q8_0) | 5204.36 | 4416.97 | 4757.09 | 246.83 | 212.03 | 209.00 |
| Llama-3.2-1B (Q8_0) | 2697.08 | 2511.33 | 2386.66 | 165.60 | 159.32 | 155.95 |
| Granite-3.1-1B-A400M (MoE, Q8_0) | 4809.27 | 4555.81 | 4727.08 | 291.22 | 214.87 | 211.96 |

<p>
<img src="benchmark/charts/prefill_story.svg" width="49%" alt="Prefill throughput, real story prompt">
<img src="benchmark/charts/decode_story.svg" width="49%" alt="Decode throughput after story prompt">
</p>

Reproduce with `bench/run.sh`; compare logits with `bench/compare_logits.py`.

## Layout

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

## Contributing and Security

- Contribution guidelines: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)

## License

See [LICENSE](LICENSE).
