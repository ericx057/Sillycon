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

Apple M4 Pro, 24 GB. Decode tok/s, 128 tokens, greedy. Full data: [benchmark/results.md](benchmark/results.md).

| Model | Sillycon | llama.cpp | Ollama |
|---|---|---|---|
| Inkling-2-Mini (MoE 128x1.8B, Q4_K_M) | 38.46 | 26.28 | 28.03 |
| Qwen3-0.6B (MXFP4) | 215.08 | 284.45 | 271.20 |
| Llama-3.2-1B (MXFP4) | 165.54 | 212.11 | 207.68 |
| Granite-3.1-1B-A400M (MoE, MXFP4) | 261.20 | 282.58 | 277.07 |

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
