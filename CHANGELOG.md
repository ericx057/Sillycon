# Changelog

All notable changes to Sillycon are documented in this file.

## [0.2.0-beta.1] - 2026-12-17

### Added
- Multi-file split-GGUF loading (`split.count > 1`) with lockless parallel `pread()` demand paging for large CPU-gathered embedding tables (`IQ4_NL` and `Q8_0` PLE tables, enabling 27 GB models like `Qwen4-35B-A3B-Ora-3.5bpw` on 24 GiB unified-memory Macs).
- In-kernel Metal dequantization and fused GEMV/GEMM pipelines for `Q4_K`, `Q6_K`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and `IQ4_XS` with constant-memory GGML grid tables (`src/metal/kernels/quant_tables.metal`).
- Full `qwen4exp` hybrid architecture runner (`Qwen4ExpRunner`) with fused Metal kernels (`src/metal/kernels/qwen4.metal`): Hyper-Connections (width 4, rank 256, fused `k_hc_post_norm` and specialized `Q8_0` `half4` `k_hc_up_pre`), threadgroup-tiled Gated DeltaNet (`k_gdn_step_tiled` + `k_gdn_norm_gate`), partial NeoX RoPE full attention, Per-Layer Embeddings (PLE) with CPU-GPU overlapped `pread()` + dilated depthwise conv1d (`F16`/`BF16`/`F32`), and 8-TG parallel MoE + gated shared experts.
- Lossless Native MTP (`blk.40` with populated KV cache) + 4-bit `NVFP4` speculative draft LM head (`k_q6k_to_nvfp4`, 229 GB/s) + zero-cost 6-gram prompt-lookup hybrid drafting, single-dequant `k_gemv2`/`k_gemv3` verification, dedicated in-kernel `T=2` MoE expert deduplication (`k_gemv_dedup`), and zero-recompute `state_bak` rollback.
- Recurrent-safe prefix caching (`live` + `snap` state snapshots) and streaming per-command-buffer residency (`tight_mem`, 2 GiB weight chunks) for models near `recommendedMaxWorkingSetSize`.
- O(1) direct pipeline LUTs (`kMaxWeightType = 48`), zero per-layer heap allocations in decode hot paths, and half-width prefill activation sizing.

### Benchmarks (Apple M4 Pro, 24 GiB, `Qwen4-35B-A3B-Ora-3.5bpw`, lossless greedy-exact)
- `pp512`: `537.76` (peak `539.86`) tok/s vs `llama.cpp b13368` `521.27` tok/s (`+3.2%` to `+3.6%`).
- OpenCode short prefill (66-128 tok): `260.9` to `349.0` tok/s vs `llama.cpp` `132.2` tok/s (`+97.4%` to `+164.0%`).
- Raw `tg128` decode (no MTP): `49.46` wall / `49.88` GPU tok/s vs `llama.cpp` `48.71` tok/s (`+1.5%` wall / `+2.4%` GPU).
- OpenCode MTP decode (short refactor): `66.80` tok/s (`83.5%-85.0%` acceptance) vs `llama.cpp` `63.15` tok/s (`+5.8%`).
- OpenCode MTP decode (real 1.3K-tok codebase audit): `70.85` (peak `71.52`) tok/s vs `llama.cpp` `63.15` tok/s (`+12.2%` to `+13.3%`, `+45.5%` to `+46.8%` vs `ollama 0.40.19` without MTP).
- Native FP4 (`qwen4-35b-a3b-mxfp4_native.gguf`, `18.17 GiB` GPU weights vs `18.62 GiB` Metal working set limit): exceeds 24 GiB RAM on both `llama.cpp` (OOM at `-ngl 99`, `8.44` tok/s at `-ngl 35`) and Sillycon (OOM with standard residency, `< 1` tok/s SSD swap with streaming residency).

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
