# Benchmark Results

## Environment

| Field | Value |
|---|---|
| Hardware | Apple M4 Pro, 24 GB unified memory |
| OS | macOS 27.2.1 |
| Sillycon | init |
| llama.cpp | a1973da (llama-bench) |
| Ollama | 0.40.19 |
| Sampling | greedy (temperature 0) |
| Context | 4096 |
| Decode length | 128 tokens |
| Runs | 3, median reported |

## Models

| Model | Architecture | Type | Layers | Embedding | Heads (q/kv) | Head dim | Experts (total/active) | Weight precision |
|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini | inkling2_loop | MoE | 24 | 2304 | 24/8 | 128 | 128/8 | Q4_K_M (UD) |
| Qwen3-0.6B | qwen3 | dense | 28 | 1024 | 16/8 | 128 | - | MXFP4 |
| Llama-3.2-1B | llama | dense | 16 | 2048 | 32/8 | 64 | - | MXFP4 |
| Granite-3.1-1B-A400M | granitemoe | MoE | 24 | 1024 | 16/8 | 64 | 32/8 | MXFP4 |

## Decode throughput (tok/s)

| Model | Sillycon | llama.cpp | Ollama | Speedup vs llama.cpp | Speedup vs Ollama |
|---|---|---|---|---|---|
| Inkling-2-Mini | 38.46 | 26.28 | 28.03 | 1.46x | 1.37x |
| Qwen3-0.6B | 215.08 | 284.45 | 271.20 | 0.76x | 0.79x |
| Llama-3.2-1B | 165.54 | 212.11 | 207.68 | 0.78x | 0.80x |
| Granite-3.1-1B-A400M | 261.20 | 282.58 | 277.07 | 0.92x | 0.94x |

## Prefill throughput (tok/s)

| Model | Prompt tokens | Sillycon | llama.cpp | Ollama |
|---|---|---|---|---|
| Inkling-2-Mini | 5 | 33.41 | 72.75 (pp16) | 177.00 |
| Qwen3-0.6B | 14 | 216.62 | 1850.56 (pp14) | - |
| Llama-3.2-1B | 15 | 164.46 | 1300.65 (pp14) | - |
| Granite-3.1-1B-A400M | 15 | 261.29 | 667.03 (pp14) | - |

Sillycon prefill is token-by-token decode (no batched prefill). Ollama small-model prefill omitted: repeated runs hit its prompt cache.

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
