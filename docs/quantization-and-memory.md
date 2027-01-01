# Quantization, Split GGUF & Memory Optimization

`qw3n-rs` supports native quantized storage and direct quantized matvec/GEMM kernels on CPU and GPU — weights are never dequantized to full FP32 matrices in memory.

## Supported GGML Quantization Types

| GGML Type | ID | Block Size | Bytes / Block | Bits / Weight | CPU AVX2+FMA+F16C | CUDA `dp4a` / Warp | Vulkan / Metal |
|---|---|---|---|---|---|---|---|
| `F32` | 0 | 1 | 4 | 32.0 | AVX2 FMA | `float4` | Native |
| `F16` | 1 | 1 | 2 | 16.0 | F16C AVX2 | `uint4` vec | Native |
| `BF16` | 30 | 1 | 2 | 16.0 | AVX2 shift | `uint4` vec | Native |
| `Q8_0` | 8 | 32 | 34 | 8.50 | `vpmaddubsw` Q8×Q8 | `dp4a` + SMEM batch | Native |
| `Q6_K` | 14 | 256 | 210 | 6.56 | `vpmaddubsw` Q6×Q8 | `dp4a` 1/4-row | Native |
| `Q5_K` | 13 | 256 | 176 | 5.50 | F16C AVX2 | `dp4a` 1/4-row | Native |
| `Q5_1` | 7 | 32 | 24 | 6.00 | Scalar fallback | Warp F32 | Native |
| `Q5_0` | 6 | 32 | 22 | 5.50 | `vpmaddubsw` Q5×Q8 | Warp F32 | Native |
| `Q4_K` | 12 | 256 | 144 | 4.50 | F16C AVX2 | `dp4a` 1/4-row | Native |
| `Q4_1` | 3 | 32 | 20 | 5.00 | Scalar fallback | Warp F32 | Native |
| `Q4_0` | 2 | 32 | 18 | 4.50 | `vpmaddubsw` Q4×Q8 | `dp4a` + SMEM batch | Native |
| `IQ4_NL` | 20 | 32 | 18 | 4.50 | `vpshufb` + `vpmaddubsw` | `dp4a` 1/4-row | CPU SIMD fallback |
| `IQ4_XS` | 23 | 256 | 136 | 4.25 | `vpshufb` + `vpmaddubsw` | `dp4a` 1/4-row | CPU SIMD fallback |
| `Q3_K` | 11 | 256 | 110 | 3.44 | `vpmaddubsw` Q3×Q8 | `dp4a` 1/4-row | CPU SIMD fallback |
| `IQ3_S` | 21 | 256 | 110 | 3.44 | Scalar fallback | `dp4a` 1/4-row | CPU SIMD fallback |
| `Q2_K` | 10 | 256 | 84 | 2.63 | Scalar fallback | `dp4a` 1/4-row | CPU SIMD fallback |

> All **Unsloth Dynamic (`UD-*`)** mixed-precision GGUFs (e.g. `UD-IQ4_XS` mixing `IQ4_XS`, `IQ3_S`, `Q4_K`, `Q5_K`, `Q6_K`) are supported natively on CUDA.

---

## Multi-Shard (Split) GGUF Support

Large GGUFs on HuggingFace are often split into numbered shards such as:
`qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` and `qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf`.

- **`qw3n pull` / `qw3n run` / `qw3n chat`**: Automatically detects the `-NNNNN-of-MMMMM.gguf` naming pattern, downloads every shard `1..=M`, and verifies all shards exist in cache before reusing a cached model.
- **`GgufFile::open`**: Transparently discovers and `mmap`s all sibling shards in the same directory, routing each tensor lookup to its exact shard with zero copies.

---

## Running 35B-A3B Models in Under 24 GB VRAM

`Qwen3.5-35B-A3B` and `Qwen4-35B-A3B` have **35B total parameters** but only **~3B active per token**: ~92% of weights belong to routed MoE experts, while attention, Gated DeltaNet, shared experts, routers, and norms total only ~2.5 GB.

### Option 1: Fit 100% in 22–24 GB VRAM (`IQ4_XS` / `Q3_K_M`)
Use a sub-4-bit quant with Q8_0 KV cache (and `--no-mmproj` for text-only runs to save ~1 GB):

```bash
qw3n run --model qwen3.5-35b-a3b:IQ4_XS --kv-type q8_0 --no-mmproj --prompt "Hello!"
```

### Option 2: Automatic CUDA VRAM-Budget Offload (Default)
At model load time, `qw3n` queries free VRAM via `cuMemGetInfo_v2`. If loading the next MoE layer's routed experts would leave less than **1.5 GiB** of free VRAM headroom (for remaining attention/DeltaNet layers, `lm_head`, KV cache, and scratch), those experts automatically stay zero-copy `mmap`'d in CPU RAM and run on multi-threaded AVX2+FMA+F16C SIMD:

```bash
# Works out of the box even on 16 GB or 22.5 GB L4 GPUs:
qw3n run --model qwen3.5-35b-a3b --kv-type q8_0 --no-mmproj --prompt "Hello!"
```

Pass `--no-auto-offload` to disable automatic spilling.

### Option 3: Manual Hybrid MoE CPU Offload (`--cpu-moe` / `--n-cpu-moe N`)
Explicitly control how many MoE layers stay in CPU RAM while keeping attention, DeltaNet, shared experts, norms, routers, and `lm_head` on GPU:

```bash
# Keep all routed MoE experts in CPU RAM (~3 GB VRAM total — works on 4–8 GB GPUs):
qw3n run --model qwen3.5-35b-a3b --cpu-moe --no-mmproj --prompt "Hello!"

# Offload only the last 12 MoE layers to CPU RAM (~15 GB VRAM on an L4):
qw3n run --model qwen3.5-35b-a3b --n-cpu-moe 12 --kv-type q8_0 --no-mmproj --prompt "Hello!"
```

### KV Cache Precision (`--kv-type`)
- `--kv-type f16` *(default)*: 2 bytes/element, half the memory of F32 with negligible quality loss.
- `--kv-type q8_0`: ~1.06 bytes/element (34 bytes per 32-element block), halves KV cache VRAM again for long contexts.
- `--kv-type f32`: Full 32-bit precision for debugging/cross-validation.

Note that `embed_tokens` always remains zero-copy `mmap` on CPU RAM (never uploaded to VRAM unless tied to `lm_head`).
