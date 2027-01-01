# `qw3n-rs`

A **zero-dependency, pure-Rust** inference engine for the **Qwen model family** — from **Qwen2.5** through **Qwen3**, **Qwen3-MoE**, **Qwen3.5-35B-A3B**, and **Qwen4-35B-A3B** — with **CPU (AVX2/FMA/F16C & ARM64 NEON/`dotprod`)**, **NVIDIA CUDA (NVRTC JIT)**, **Apple Metal**, and **Vulkan 1.1** compute acceleration.

Built from scratch with zero external Cargo dependencies (`[dependencies]` is empty), applying the performance playbook from `../gemma/docs/performance-playbook.md`.

## Supported Architectures

| Generation | Model Types | Key Features Supported |
|---|---|---|
| **Qwen2.5** | `qwen2`, `qwen2_moe` | GQA, Q/K/V biases, standard RMSNorm, RoPE, SwiGLU MLP / MoE, tied or untied `lm_head` |
| **Qwen3** | `qwen3`, `qwen3_moe` | Per-head QK-Norm, GQA, RoPE, SwiGLU dense & Top-K MoE (`norm_topk_prob`), per-expert & packed 3D weights |
| **Qwen3.5** | `qwen3_5`, `qwen3_5_moe` (e.g. `35B-A3B`) | Zero-centered RMSNorm, 3:1 hybrid **Gated DeltaNet** (causal depthwise Conv1d + L2-norm Q/K + `A_log`/`dt_bias`/`beta` recurrent state + `RMSNormGated`) + **Gated Full Attention** (partial RoPE + sigmoid output gate), MoE + gated Shared Expert |
| **Qwen4** | `qwen4_exp`, `qwen4_moe` (e.g. `35B-A3B`) | Everything in Qwen3.5-MoE + **4-stream Hyper-Connections** (grouped zero-centered RMSNorm, low-rank stream mixing, `2*sigmoid` residual injection, final `hyper_connection_mixer`) + **Qwen Sparse Attention (QSA) Indexer** (block-pooled key scoring, top-`block_topk` sparse mask) + **Per-Layer N-Gram Embedding (PLE)** (SplitMix64 prime hashing, sharded `ngram_embedding.shard_*.weight` loading, dilated depthwise Conv1d) |

## Formats & Backends

- **Formats**: Zero-copy POSIX `mmap` (`SharedBytes`) for HuggingFace SafeTensors (single & sharded) and GGUF (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K), plus built-in GPT-2 byte-level & SentencePiece BPE tokenizer.
- **CPU (`x86_64` / `aarch64`)**: Runtime ISA dispatch (`AVX2+FMA+F16C` `Q8_0` pre-quantized `vpmaddubsw` 4-col unrolled / 4-row tiled GEMM; `ARM64` NEON & `vdotq_s32` `dotprod`), physical/P-core auto-detection, lock-free 64B-padded spin-then-park thread pool, fused SwiGLU MLP, L1-tiled `argmax_linear`, KV-head-grouped 64-token L1-tiled Split-KV GQA attention.
- **NVIDIA CUDA**: Dynamic `dlopen` (`libcuda.so.1` + `libnvrtc.so`), exact-SM NVRTC JIT, `Q8_1` `__dp4a` 4-row/warp + cross-projection activation caching, 128-bit SMEM exact-F32 & 8-token tiled batch GEMM, fused `rmsnorm_rope_kv` (F16/Q8_0), FlashDecoding Split-KV, fused packed-3D MoE, 4-byte two-stage `argmax`, pinned DMA, CUDA Graph capture/replay.
- **Apple Metal**: Dynamic `dlopen` (`libobjc.A.dylib` + `Metal.framework`), `AutoreleasePoolGuard`, 16 KB page-aligned zero-copy `mmap` (`newBufferWithBytesNoCopy:`), single-command-buffer `MetalSession`, simdgroup reductions, `half4` Split-KV & isolated Q8_0 KV, 8-token tiled batch GEMM, 4-byte `argmax`.
- **Vulkan 1.1**: Dynamic `dlopen` (`libvulkan.so.1` / MoltenVK), zero Vulkan extensions, build-time `glslc`/`glslangValidator` SPIR-V compilation, `DEVICE_LOCAL` staging, 2D workgroup folding (>65,535 vocab), interleaved F16/padded-Q8_0 KV with IEEE-754 RTE F16, FlashDecoding Split-KV, single-command-buffer `VulkanSession`, 4-byte `argmax`.

## Build & Usage

```bash
# Build optimized release binary (compiles Vulkan SPIR-V shaders if glslc/glslangValidator is present)
cargo build --release

# Pull a model from HuggingFace via built-in alias (cached in ~/.cache/qw3n/models)
./target/release/qw3n pull qwen3-8b
./target/release/qw3n pull qwen3.5-35b-a3b
./target/release/qw3n pull qwen4-35b-a3b:Q4_K_M

# Inspect model architecture (accepts local path, alias, or org/repo[:QUANT])
./target/release/qw3n info --model qwen3-8b

# Interactive multi-turn ChatML REPL (with /image, /think, /reset, /stats)
./target/release/qw3n chat --model qwen3-8b --think

# Run single-shot generation (with optional image input, sidecar --mmproj / --mtp-model, and --mtp)
./target/release/qw3n run \
  --model qwen4-35b-a3b \
  --prompt "Describe this image." \
  --image /path/to/photo.jpg \
  --mtp 3 \
  --device auto \
  --kv-type f16 \
  --max-tokens 128
```

## Testing & Cross-Validation

```bash
# Rust unit + CPU/GPU parity tests
cargo test

# Cross-validate dummy Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5-35B-A3B, and Qwen4-35B-A3B
# against official HuggingFace `transformers` PyTorch on both CPU and Vulkan GPU
python3 scripts/cross_validate.py

# Cross-validate Multimodal Vision + 3D mRoPE (Qwen3.5-VL & Qwen4-VL) and lossless MTP
python3 scripts/cross_validate_multimodal_mtp.py
```
