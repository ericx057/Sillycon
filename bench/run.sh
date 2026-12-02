#!/usr/bin/env bash
# Sillycon - Metal-native LLM inference engine for Apple Silicon.
# Copyright (C) 2026 Eric Xu
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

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
