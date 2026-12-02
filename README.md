# Sillycon

Metal-native LLM inference engine for Apple Silicon. Single-user, unified-memory, decode-first.

## Features

- GGUF loading via zero-copy `mmap` into `MTLBuffer`s held in a Metal residency set.
- Generic decoder graph for `llama`, `mistral`, `granite`, `granitemoe`, `olmoe`, `phi3`, `qwen2`, `qwen2moe`, `qwen3`, `qwen3moe` (dense and MoE), plus the `inkling2_loop` architecture.
- Weight formats decoded in-kernel: `F32`, `F16`, `BF16`, `Q8_0`, `Q5_K`, `MXFP4`, `NVFP4` (GGUF runner); `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, MLX `FP4`/`FP8`/`Q4` (engine runner).
- Architecture-agnostic kernels: batched multi-matrix GEMV specialized per weight type via function constants, split-K attention decode with ring-buffer (sliding window) support, fused head norm + RoPE + KV write, MoE router top-k, expert GEMV by id.
- KV cache: `f16` or TurboQuant-style 4-bit (`tq4`): random-sign Hadamard rotation, per-vector norm, 16-level Lloyd-Max codebook. About 3.8x smaller than `f16`.
- Warm pre-reserved activation pool with selectable first-fit or best-fit placement and fragmentation stats.
- OpenAI-compatible local HTTP server and residual-stream tool-call probe (engine runner).

## Requirements

See [SECURITY.md](SECURITY.md#supported-versions) for supported versions.

- Apple Silicon Mac (M1 or later)
- macOS 15 or later
- Xcode 16 or later (Metal toolchain)
- CMake 3.22 or later

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Usage

```bash
./build/sillycon run --model model.gguf --tokens "1 2 3" --gen 128
./build/sillycon run --model model.gguf --tokens "1 2 3" --gen 128 --kv tq4 --best-fit
./build/sillycon run --model model.gguf --tokens "1 2 3" --gen 32 --logits-out logits.bin
./build/sillycon serve --model /path/to/mlx-model --host 127.0.0.1 --port 8080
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
| `include/sillycon/` | Public headers |
| `src/metal/kernels/` | Metal kernels |
| `src/model/` | GGUF parsing, weight binding, model graphs |
| `src/runtime/`, `src/server/` | Engine, scheduler, HTTP server |
| `tests/` | Unit and integration tests |
| `bench/` | Benchmark scripts |
| `benchmark/` | Benchmark results |

## License

See [LICENSE](LICENSE).
