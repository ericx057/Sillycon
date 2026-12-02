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

import sys

import numpy as np


def softmax(a):
    e = np.exp(a - a.max())
    return e / e.sum()


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: compare_logits.py <reference.logits> <candidate.logits> <n_vocab>")
    n_vocab = int(sys.argv[3])
    ref = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, n_vocab)
    out = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, n_vocab)
    steps = min(len(ref), len(out))
    kl = [float((softmax(a) * (np.log(softmax(a) + 1e-30) - np.log(softmax(b) + 1e-30))).sum())
          for a, b in zip(ref[:steps], out[:steps])]
    top1 = sum(int(a.argmax() == b.argmax()) for a, b in zip(ref[:steps], out[:steps]))
    print(f"steps={steps} max_kl={max(kl):.3e} mean_kl={np.mean(kl):.3e} top1_match={top1}/{steps}")


if __name__ == "__main__":
    main()
