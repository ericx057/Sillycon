#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: bench/run.sh <model.gguf> \"<prompt token ids>\" [n_gen]" >&2
    echo "env: SILLYCON (default build/sillycon), LLAMA_BENCH, OLLAMA_MODEL, OLLAMA_PROMPT" >&2
    exit 1
fi

model="$1"
tokens="$2"
n_gen="${3:-128}"
n_prompt=$(wc -w <<<"$tokens" | tr -d ' ')

echo "== sillycon"
"${SILLYCON:-build/sillycon}" run --model "$model" --tokens "$tokens" --gen "$n_gen" >/dev/null

if [[ -n "${LLAMA_BENCH:-}" ]]; then
    echo "== llama.cpp"
    "$LLAMA_BENCH" -m "$model" -p "$n_prompt" -n "$n_gen" -r 3
fi

if [[ -n "${OLLAMA_MODEL:-}" ]]; then
    echo "== ollama"
    python3 "$(dirname "$0")/ollama_bench.py" "$OLLAMA_MODEL" "${OLLAMA_PROMPT:?set OLLAMA_PROMPT}" "$n_gen"
fi
