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

import json
import sys
import urllib.request

HOST = "http://127.0.0.1:11434"
RUNS = 3


def generate(model, prompt, n, keep_alive=None):
    body = {"model": model, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": 0, "num_predict": n, "num_ctx": 4096, "seed": 0}}
    if keep_alive is not None:
        body = {"model": model, "keep_alive": keep_alive}
    req = urllib.request.Request(f"{HOST}/api/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: ollama_bench.py <model> <prompt> <n_predict>")
    model, prompt, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for run in range(RUNS):
        r = generate(model, f"{run} {prompt}", n)
        if "error" in r:
            sys.exit(r["error"])
        print(f"run={run} prompt_tokens={r['prompt_eval_count']} "
              f"prefill_tps={r['prompt_eval_count'] / r['prompt_eval_duration'] * 1e9:.2f} "
              f"decode_tokens={r['eval_count']} decode_tps={r['eval_count'] / r['eval_duration'] * 1e9:.2f}")
    generate(model, "", 0, keep_alive=0)


if __name__ == "__main__":
    main()
