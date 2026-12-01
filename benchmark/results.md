# Benchmark Results

## Environment

| Field | Value |
|---|---|
| Hardware | Apple M4 Pro, 24 GB unified memory |
| OS | macOS 27.2.1 |
| Sillycon | 6a5a7d2 |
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

## Decode throughput (tok/s, 128 tokens after a 512-token prompt)

| Model | Sillycon | llama.cpp | Ollama | Speedup vs llama.cpp | Speedup vs Ollama |
|---|---|---|---|---|---|
| Inkling-2-Mini | 33.84 | 25.99 | - | 1.30x | - |
| Qwen3-0.6B | 181.60 | 228.47 | 201.96 | 0.79x | 0.90x |
| Llama-3.2-1B | 132.44 | 160.17 | 150.34 | 0.83x | 0.88x |
| Granite-3.1-1B-A400M | 205.87 | 219.17 | 209.27 | 0.94x | 0.98x |

## Prefill throughput (tok/s, 512-token prompt)

| Model | Sillycon batched | Sillycon serial | llama.cpp (pp512) | Ollama (~500-tok prompt) | Speedup vs llama.cpp | Speedup vs Ollama |
|---|---|---|---|---|---|---|
| Inkling-2-Mini | 312.97 | 35.85 | 259.74 | - | 1.20x | - |
| Qwen3-0.6B | 4183.77 | 202 | 4939.38 | 4693.34 | 0.85x | 0.89x |
| Llama-3.2-1B | 2282.21 | 138 | 2677.05 | 2575.72 | 0.85x | 0.89x |
| Granite-3.1-1B-A400M | 4221.77 | 222 | 5209.14 | 4665.06 | 0.81x | 0.90x |

Ollama Inkling-2-Mini: not run (insufficient disk for model import). Sillycon context 1024, llama.cpp/Ollama context 4096.

## Batched prefill correctness (step-0 logits vs serial prefill)

| Model | Max KL | Top-1 match |
|---|---|---|
| Inkling-2-Mini | 2.712e-03 | 8/8 |
| Llama-3.2-1B | 7e-07 | 1/1 |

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
