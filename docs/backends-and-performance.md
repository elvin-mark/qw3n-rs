# Compute Backends & Performance

`qw3n-rs` ships four zero-dependency compute backends selected via `--device auto|cpu|gpu|cuda|metal|vulkan`.

## Backend Auto-Selection Order
When `--device auto` is used: **CUDA → Metal → Vulkan → CPU**.

---

## 1. CPU Backend (`src/backend/cpu/`)

- **Zero-Copy Memory Mapping**: GGUF and SafeTensors weights stay `mmap`-backed via `SharedBytes` (no startup copies).
- **Runtime ISA Dispatch**:
  - **x86_64 (`AVX2 + FMA + F16C`)**:
    - Pre-quantizes input activations once into `Q8_0` (`QuantizedInputQ8`) with precomputed bias sums (`8 * sum(4 qx)`).
    - Uses integer `vpmaddubsw` (`_mm256_maddubs_epi16`) kernels for `Q4_0` (4-col unrolled), `Q5_0` (4-col unrolled + 4-way packed F16C scales), `Q8_0`, `Q6_K`, `Q3_K`, and `vpshufb`-LUT `IQ4_NL` / `IQ4_XS`.
    - Direct F16C + AVX2+FMA kernels for `F16`, `BF16`, `Q4_K`, and `Q5_K`.
  - **ARM64 (`aarch64`)**: NEON and `vdotq_s32` (`dotprod`) quantized GEMV/GEMM.
- **Persistent Thread Pool**: Lock-free 64-byte cache-line-padded spin-then-park pool with automatic physical/P-core detection (overridable via `--threads N`).
- **Operator Fusion**:
  - `mlp_gate_up_geglu_quantized`: Quantizes input once and fuses `gate`, `up`, and `SiLU`/`GeGLU` into a single parallel dispatch.
  - `argmax_matvec_quantized`: L1-tiled 256-vocab greedy `lm_head` projection with zero logits allocation.
  - `causal_gqa_attention_kv`: KV-head-grouped, 64-token L1-tiled Split-KV attention supporting F32, F16, and Q8_0 KV caches.

---

## 2. NVIDIA CUDA Backend (`src/backend/cuda/`)

- **Zero Build-Time CUDA Dependency**: Dynamically loads `libcuda.so.1` and `libnvrtc.so` via `dlopen` and JIT-compiles `src/backend/cuda/kernels.cu` at startup for the GPU's exact `compute_XX` SM architecture (e.g. `sm_75` T4, `sm_89` L4, `sm_80` A100, `sm_90` H100).
- **Hardware `dp4a` Quantized GEMV**:
  - Quantizes single-token activations into `BlockQ8_1` (`SCRATCH_XQ8`) and caches the pointer across back-to-back projections sharing the same input (e.g. Q/K/V, gate/up).
  - 4-row-per-warp `matvec_q8_1_dp4a_4row` and fused `mlp_gate_up_geglu_dp4a` cover `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ3_S`, and `IQ4_XS`.
- **Prefill Batch GEMM**: 128-bit coalesced shared-memory tiled 8-token batch kernels (`matvec_q4_0_smem_batch`, `matvec_q8_0_smem_batch`, `mlp_gate_up_geglu_q4_0_smem_batch`) read each weight row once per 8 tokens.
- **Single-Stream `CudaSession`**: Chains RMSNorm → QKV → fused `rmsnorm_rope_kv` (F32/F16/Q8_0) → FlashDecoding 4-warp Split-KV GQA → O-proj → residual → fused MLP/MoE → two-stage 4-byte `argmax` with zero host syncs per layer.
- **VRAM Management**: Queries `cuMemGetInfo_v2` for automatic MoE CPU offload budgeting; uses linear 512-token KV cache growth to avoid power-of-two VRAM spikes.

---

## 3. Apple Metal Backend (`src/backend/metal/`)

- **Dynamic Objective-C Runtime**: Loads `libobjc.A.dylib` + `Metal.framework` with RAII `AutoreleasePoolGuard` (zero Rust Metal crates).
- **Unified Memory Zero-Copy**: Uses 16 KB page-aligned `newBufferWithBytesNoCopy:` directly over `mmap` pages when aligned.
- **Single-Command-Buffer `MetalSession`**: Encodes the entire transformer pass into one `MTLCommandBuffer` using simdgroup reductions, `half4` Split-KV & Q8_0 KV attention, 8-token tiled batch GEMM, and 4-byte GPU `argmax`.

---

## 4. Vulkan 1.1 Backend (`src/backend/vulkan/`, `shaders/*.comp`)

- **Portable GPU Acceleration**: Works on AMD (RADV), NVIDIA, Intel, and Apple (MoltenVK) using core Vulkan 1.1 with **zero extensions**.
- **Build-Time SPIR-V**: `build.rs` compiles all 14 GLSL compute shaders in `shaders/` via `glslc` or `glslangValidator`.
- **Single-Command-Buffer `VulkanSession`**:
  - `DEVICE_LOCAL` weight staging, 2D workgroup folding for large vocabularies (`> 65,535` rows), IEEE-754 RTE F16 / padded Q8_0 KV cache, FlashDecoding Split-KV attention, batched MoE, and two-stage 4-byte GPU `argmax`.

---

## Cross-Validation & Testing

```bash
# Rust unit tests + CPU/GPU compute parity tests
cargo test

# Cross-validate all 5 text architectures against HuggingFace `transformers` PyTorch
python3 scripts/cross_validate.py

# Cross-validate Qwen3.5-VL / Qwen4-VL multimodal vision + 3D mRoPE and lossless MTP
python3 scripts/cross_validate_multimodal_mtp.py
```
