# Real-prompt benchmark

Prompt: a ~400-word story opening followed by "Continue the story. Write the next chapter...", wrapped in each model's chat template. Generation: 128 tokens, temperature 0, end-of-text ignored. Three sequential runs per engine, caches cleared between runs; values are medians in tokens/s.

Engines: Sillycon `run`, llama.cpp `llama-completion`, Ollama `/api/generate` (raw prompt).

## Prefill

| Model | Prompt tokens | Sillycon | llama.cpp | Ollama | vs llama.cpp | vs Ollama |
|---|---|---|---|---|---|---|
| Inkling-2-Mini (MoE, Q4_K_M) | 542 | 291.69 | 223.69 | 175.25 | +30.4% | +66.4% |
| Qwen3-0.6B (Q8_0) | 494 | 5204.36 | 4416.97 | 4757.09 | +17.8% | +9.4% |
| Llama-3.2-1B (Q8_0) | 496 | 2697.08 | 2511.33 | 2386.66 | +7.4% | +13.0% |
| Granite-3.1-1B-A400M (MoE, Q8_0) | 576 | 4809.27 | 4555.81 | 4727.08 | +5.6% | +1.7% |

## Decode

| Model | Sillycon | llama.cpp | Ollama | vs llama.cpp | vs Ollama |
|---|---|---|---|---|---|
| Inkling-2-Mini (MoE, Q4_K_M) | 33.84 | 21.51 | 27.05 | +57.3% | +25.1% |
| Qwen3-0.6B (Q8_0) | 246.83 | 212.03 | 209.00 | +16.4% | +18.1% |
| Llama-3.2-1B (Q8_0) | 165.60 | 159.32 | 155.95 | +3.9% | +6.2% |
| Granite-3.1-1B-A400M (MoE, Q8_0) | 291.22 | 214.87 | 211.96 | +35.5% | +37.4% |

## Raw runs (prefill / decode)

| Model | Sillycon | llama.cpp | Ollama |
|---|---|---|---|
| Inkling | 292.97/34.62, 291.69/33.84, 287.91/33.39 | 218.44/21.27, 223.69/21.51, 224.37/21.51 | 175.34/27.09, 173.85/27.05, 175.25/27.05 |
| Qwen3 | 5209.30/247.32, 5195.34/246.38, 5204.36/246.83 | 4319.29/215.02, 4427.12/211.63, 4416.97/212.03 | 4278.72/205.56, 4758.97/222.38, 4757.09/209.00 |
| Llama | 2697.08/165.60, 2697.30/164.11, 2696.49/165.63 | 2510.40/159.26, 2514.41/159.32, 2511.33/159.43 | 2379.11/155.86, 2570.63/156.17, 2386.66/155.95 |
| Granite | 4809.27/291.71, 4808.13/291.22, 4824.10/290.68 | 4575.13/213.95, 4555.81/216.14, 4484.48/214.87 | 4818.07/215.65, 4727.08/211.96, 4713.20/211.73 |
