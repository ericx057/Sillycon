# Contributing

## Setup

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Rules

- Kernels in `src/metal/kernels/` must stay architecture-agnostic. Model-specific logic belongs in host graphs under `src/model/`.
- No allocation in the decode hot path. Buffers are reserved at load time.
- Every kernel change needs a test in `tests/` and a logits check against a reference (`bench/compare_logits.py`): max KL below 1e-4 and matching top-1 on the f16 KV path.
- Performance changes must include before/after numbers from `bench/run.sh`. Record results in `benchmark/` as data only.
- Do not commit model weights, local paths, credentials or generated build output.

## Commits and pull requests

- Conventional commits: `feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `docs:`, `ci:`, `chore:`.
- Keep pull requests small and focused; CI must pass.
