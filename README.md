# `qw3n-rs`

A **zero-dependency, pure-Rust** inference engine for the **Qwen model family** — from **Qwen2.5** through **Qwen3**, **Qwen3-MoE**, **Qwen3.5-35B-A3B**, and **Qwen4-35B-A3B** — with **CPU (AVX2/FMA/F16C & ARM64 NEON/`dotprod`)**, **NVIDIA CUDA (NVRTC JIT + `dp4a`)**, **Apple Metal**, and **Vulkan 1.1** compute acceleration.

Built from scratch with zero external Cargo dependencies (`[dependencies]` is empty).

## Documentation

- **[Model Architectures](docs/architectures.md)** — Detailed breakdown of Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5 (Gated DeltaNet + Gated Full Attention), Qwen4 (4-stream Hyper-Connections, QSA Sparse Indexer, SplitMix64 PLE N-Gram Embeddings), Vision ViT + 3D mRoPE, and lossless MTP.
- **[Quantization, Split GGUF & Memory Optimization](docs/quantization-and-memory.md)** — All 16 GGML quant types (down to `Q2_K`, `IQ3_S`, `Q3_K`, `IQ4_XS`), multi-shard GGUFs, and running 35B-A3B models in < 24 GB VRAM (`--cpu-moe`, `--n-cpu-moe`, automatic CUDA VRAM spill).
- **[Compute Backends & Performance](docs/backends-and-performance.md)** — CPU AVX2/NEON, NVIDIA CUDA NVRTC/`dp4a`, Apple Metal, and Vulkan 1.1 SPIR-V internals.
- **[CLI, Model Hub & Interactive Chat](docs/cli-and-chat.md)** — Built-in HuggingFace aliases, ChatML + `--think`/`--raw` templating, sampling flags, multimodal `--image`/`--mmproj`, and `qw3n chat` REPL commands.

## Supported Architectures

| Generation | Model Types | Key Features Supported |
|---|---|---|
| **Qwen2.5** | `qwen2`, `qwen2_moe` | GQA, Q/K/V biases, standard RMSNorm, RoPE, SwiGLU MLP / MoE, tied or untied `lm_head` |
| **Qwen3** | `qwen3`, `qwen3_moe` | Per-head QK-Norm, GQA, RoPE, SwiGLU dense & Top-K MoE (`norm_topk_prob`), per-expert & packed 3D weights |
| **Qwen3.5** | `qwen3_5`, `qwen3_5_moe` (e.g. `9B`, `35B-A3B`) | Zero-centered RMSNorm, 3:1 hybrid **Gated DeltaNet** (causal Conv1d + L2-norm Q/K + recurrent delta state + `RMSNormGated`, grouped SafeTensors & tiled GGUF V-heads) + **Gated Full Attention** (partial 3D mRoPE + sigmoid output gate), MoE + gated Shared Expert |
| **Qwen4** | `qwen4_exp`, `qwen4_moe` (e.g. `35B-A3B`) | Everything in Qwen3.5-MoE + **4-stream Hyper-Connections** + **Qwen Sparse Attention (QSA) Indexer** + **Per-Layer N-Gram Embedding (PLE)** (SplitMix64 prime hashing, sharded `ngram_embedding`, dilated Conv1d) |
| **Multimodal & MTP** | `Qwen3.5-VL`, `Qwen4-VL`, MTP drafters | Pure-Rust JPEG/PNG/BMP/PPM vision ViT + 3D mRoPE (`--image`, `--mmproj`) and lossless `K+1` MTP speculative decoding (`--mtp`, `--mtp-model`) |

## Quick Start

```bash
# Install with curl (downloads prebuilt release if available, or builds from source via cargo)
curl -fsSL https://raw.githubusercontent.com/elvin-mark/qw3n-rs/master/install.sh | sh

# Or build locally from a clone (compiles Vulkan SPIR-V shaders if glslc/glslangValidator is present)
cargo build --release

# Run directly via built-in HuggingFace alias (auto-downloads, caches in ~/.cache/qw3n/models, applies ChatML)
./target/release/qw3n run --model qwen3-0.6b --prompt "Hello, how are you?"
./target/release/qw3n run --model qwen3.5-9b --prompt "Explain Gated DeltaNet briefly."

# Run 35B-A3B in < 24 GB VRAM (100% GPU with IQ4_XS, or Q4_K_M with auto/manual MoE CPU offload)
./target/release/qw3n run --model qwen3.5-35b-a3b:IQ4_XS --kv-type q8_0 --no-mmproj --prompt "Hello!"
./target/release/qw3n run --model qwen3.5-35b-a3b --cpu-moe --no-mmproj --prompt "Hello!"

# Interactive multi-turn ChatML REPL (with /image, /think, /reset, /stats)
./target/release/qw3n chat --model qwen3.5-9b --think

# Inspect model architecture & metadata
./target/release/qw3n info --model qwen3.5-9b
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
