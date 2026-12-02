# Benchmark Results

## Environment

| Field | Value |
|---|---|
| Hardware | Apple M4 Pro, 24 GB unified memory |
| OS | macOS 27.2.1 |
| Sillycon | 5cbff77 + working-tree kernel changes |
| llama.cpp | 94be107 (llama-bench) |
| Ollama | 0.40.19 |
| Sampling | greedy (temperature 0) |
| Context | Sillycon 1024, llama.cpp/Ollama 4096 |
| Decode length | 128 tokens |
| Runs | 3, median reported |

## Models

| Model | Architecture | Type | Layers | Embedding | Heads (q/kv) | Head dim | Experts (total/active) | Weight precision |
|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini | inkling2_loop | MoE | 24 | 2304 | 24/8 | 128 | 128/8 | Q4_K_M (UD) |
| Qwen3-0.6B | qwen3 | dense | 28 | 1024 | 16/8 | 128 | - | Q8_0 |
| Llama-3.2-1B | llama | dense | 16 | 2048 | 32/8 | 64 | - | Q8_0 |
| Granite-3.1-1B-A400M | granitemoe | MoE | 24 | 1024 | 16/8 | 64 | 32/8 | Q8_0 |

## Method

Runs are sequential, one engine at a time. After every run: engine process exits, Ollama model unloaded, 20 s idle. 3 runs per engine per model, median reported. Sillycon prefill per run is the median of 3 in-process reps. Ollama: one warm-up request before each measured request; Inkling-2-Mini completed 2 of 7 requests (HTTP 500 after generation on the rest), median of the 2; Llama-3.2-1B completed 2 of 3 (HTTP 500 on the other), median of the 2. llama.cpp prefill is pp512; llama.cpp decode is tg128 at depth 512 (`-d 512`); Sillycon and Ollama decode follow the ~512-token prompt. Inkling-2-Mini rows are from the previous build, with llama.cpp tg128 from an empty context; not re-run.

## Decode throughput (tok/s, 128 tokens)

| Model | Sillycon | llama.cpp | Ollama | Speedup vs llama.cpp | Speedup vs Ollama |
|---|---|---|---|---|---|
| Inkling-2-Mini | 32.88 | 26.05 | 27.31 | 1.26x | 1.20x |
| Qwen3-0.6B | 244.26 | 217.27 | 211.39 | 1.12x | 1.16x |
| Llama-3.2-1B | 163.84 | 156.74 | 154.31 | 1.05x | 1.06x |
| Granite-3.1-1B-A400M | 292.81 | 216.70 | 213.14 | 1.35x | 1.37x |

## Prefill throughput (tok/s, 512-token prompt)

| Model | Sillycon | llama.cpp (pp512) | Ollama (~500-558 tok prompt) | Speedup vs llama.cpp | Speedup vs Ollama |
|---|---|---|---|---|---|
| Inkling-2-Mini | 365.92 | 265.68 | 204.32 | 1.38x | 1.79x |
| Qwen3-0.6B | 5264.89 | 4944.23 | 4648.31 | 1.06x | 1.13x |
| Llama-3.2-1B | 2711.97 | 2694.82 | 2576.16 | 1.01x | 1.05x |
| Granite-3.1-1B-A400M | 5343.62 | 5203.06 | 4676.69 | 1.03x | 1.14x |

## Batched prefill correctness (logits vs serial prefill, 600-token prompt, 8 steps)

| Model | Max KL | Top-1 match |
|---|---|---|
| Inkling-2-Mini | 1.099e-03 | 8/8 |
| Qwen3-0.6B | 1.967e-06 | 8/8 |
| Llama-3.2-1B | 8.894e-07 | 8/8 |
| Granite-3.1-1B-A400M | 4.172e-05 | 8/8 |

## Correctness vs llama.cpp reference logits (f16 KV, 31-32 greedy steps)

| Model | Max KL | Mean KL | Top-1 match |
|---|---|---|---|
| Inkling-2-Mini | 3.338e-07 | 1.222e-08 | 32/32 |
| Qwen3-0.6B | 2.087e-06 | 7.464e-07 | 31/31 |
| Llama-3.2-1B | 2.823e-06 | 9.841e-07 | 31/31 |
| Granite-3.1-1B-A400M | 5.765e-06 | 1.468e-06 | 30/31 (step 30 near-tie: 22.450 vs 22.453) |

## KV cache: f16 vs TurboQuant 4-bit (tq4)

| Model | KV bytes per token per layer (f16) | (tq4) | Compression | Step-0 KL tq4 vs f16 | Step-0 KL llama.cpp q4_0 KV vs f16 |
|---|---|---|---|---|---|
| Inkling-2-Mini | 4096 | 1056 | 3.88x | 0.0079 | - |
| Qwen3-0.6B | 4096 | 1056 | 3.88x | 0.7253 | 0.3736 |
| Llama-3.2-1B | 2048 | 544 | 3.76x | 0.0120 | 0.0157 |
| Granite-3.1-1B-A400M | 2048 | 544 | 3.76x | 0.0517 | 0.0362 |

| Model | Decode length | f16 tok/s | tq4 tok/s |
|---|---|---|---|
| Inkling-2-Mini | 128 | 38.46 | 37.59 |
| Inkling-2-Mini | 1000 | 34.93 | 34.10 |
| Qwen3-0.6B | 3000 | 152.98 | 142.41 |

## Activation pool: first-fit vs best-fit

| Model | Policy | Pool used (bytes) | Internal waste (bytes) | External fragmentation | Decode tok/s |
|---|---|---|---|---|---|
| Inkling-2-Mini | first-fit | 1858560 | 1368 | 0 | 38.46 |
| Inkling-2-Mini | best-fit | 1858560 | 1368 | 0 | 38.20 |
| Qwen3-0.6B | first-fit | 953088 | 1260 | 0 | 215.08 |
| Qwen3-0.6B | best-fit | 953088 | 1260 | 0 | 214.11 |
| Llama-3.2-1B | first-fit | 936192 | 1260 | 0 | 165.54 |
| Llama-3.2-1B | best-fit | 936192 | 1260 | 0 | 165.22 |
| Granite-3.1-1B-A400M | first-fit | 439808 | 1324 | 0 | 261.20 |
| Granite-3.1-1B-A400M | best-fit | 439808 | 1324 | 0 | 261.05 |
