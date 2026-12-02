# Changelog

All notable changes to Sillycon are documented in this file.

## [0.1.0] - 2026-12-01

### Added
- Direct zero-copy GGUF inference runner (`sillycon run`) using `mmap` into `MTLBuffer`s pinned in a Metal residency set.
- Generic decoder architecture support for `llama`, `mistral`, `granite`, `granitemoe`, `olmoe`, `phi3`, `qwen2`, `qwen2moe`, `qwen3`, and `qwen3moe` (dense and MoE), plus `inkling2_loop`.
- Architecture-agnostic Metal kernels: batched multi-matrix GEMV specialized via function constants, fused SwiGLU GEMV, batched prefill GEMM, indirect grouped MoE GEMM, split-K and flash attention with sliding-window ring buffer, fused head norm + RoPE + KV write, and MoE top-k routing.
- In-kernel weight decoding for `F32`, `F16`, `BF16`, `Q8_0`, `Q5_K`, `MXFP4`, `NVFP4` (GGUF runner) and `FP16`, `BF16`, `FP8_E4M3`, `FP4_E2M1`, `MLX_AFFINE_Q4`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` (engine runner).
- KV cache compression: `f16` and TurboQuant 4-bit (`tq4`) with random-sign Hadamard rotation and 16-level Lloyd-Max codebook, plus `fp8` paged KV cache with block-hash prefix caching.
- Warm pre-reserved activation pool (`first-fit` and `best-fit`) and bitmap slab allocator with fence-deferred JIT garbage collection.
- Engine runner (`info`, `generate`, `bench`, `serve`, `calibrate-tools`) with runtime Metal micro-compiler, continuous batching scheduler, speculative decoding (adaptive n-gram and draft model), residual-stream tool-call probe, and local OpenAI-compatible HTTP server.
- Repository `setup.sh` bootstrap script and `--version` CLI flag.

### Fixed
- Metal residency set teardown in `DecoderRunner` and `Inkling2Runner` destructors and `@autoreleasepool` scoping during runner creation.
- Prefix-cache idle slot eviction and partial allocation rollback in `PagedKVCache`.
- RAII sequence release and draft KV garbage collection across all exit paths in `InferenceEngine`.
- Slab pointer stability in `FirstSlotAllocator` (`std::deque` storage) and overflow queue handling in `JitGarbageCollector`.
- Bounds validation in `TransformerRunner::forward`, GGUF `general.alignment` validation, socket lifecycle and `SO_NOSIGPIPE` handling in `LocalHttpServer`, and RAII cleanup for CLI logit files and benchmark temp directories.
