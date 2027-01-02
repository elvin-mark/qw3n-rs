# Supported Model Architectures

`qw3n-rs` implements the full Qwen lineage from **Qwen2.5** through **Qwen4-35B-A3B**, plus **Qwen Vision (ViT + 3D mRoPE)** and **Multi-Token Prediction (MTP)** speculative decoding, from scratch in zero-dependency Rust.

## Architecture Evolution Overview

```mermaid
flowchart LR
    Q25["Qwen2.5\nGQA + QKV Bias\nSwiGLU / MoE"]
    Q3["Qwen3 / Qwen3-MoE\nPer-Head QK-Norm\nTop-K MoE (norm_topk_prob)"]
    Q35["Qwen3.5 / 35B-A3B\n3:1 Gated DeltaNet + Gated Full Attn\nPartial RoPE + Zero-Centered RMSNorm\nMoE + Gated Shared Expert"]
    Q4["Qwen4-35B-A3B\n4-Stream Hyper-Connections\nQSA Sparse Indexer\nSplitMix64 PLE N-Gram Embedding"]

    Q25 --> Q3 --> Q35 --> Q4
```

| Generation | `model_type` / GGUF `arch` | Attention / Token Mixer | Feed-Forward | Normalization & RoPE |
|---|---|---|---|---|
| **Qwen2.5** | `qwen2`, `qwen2_moe` (`qwen2`, `qwen2moe`) | GQA with Q/K/V biases, optional sliding window | Dense SwiGLU or MoE + Shared Expert | Standard RMSNorm, full NeoX RoPE |
| **Qwen3** | `qwen3`, `qwen3_moe` (`qwen3`, `qwen3moe`) | GQA with per-head **QK-Norm** (no QKV bias) | Dense SwiGLU or Top-K MoE (`norm_topk_prob`) | Standard RMSNorm, full NeoX RoPE (`theta=1e6`) |
| **Qwen3.5 / 3.6** | `qwen3_5`, `qwen3_5_moe` (`qwen35`, `qwen35moe`, `qwen3next`) | **3:1 Hybrid**: 3× **Gated DeltaNet** (linear/recurrent) + 1× **Gated Full Attention** (per-head sigmoid output gate) | Dense SwiGLU (`9B`/`27B`) or 256-expert Top-8 MoE + Gated Shared Expert (`35B-A3B`) | Zero-centered RMSNorm (`1 + w`), partial 3D mRoPE (`0.25`, `mrope_section=[11,11,10]`) |
| **Qwen3.8 / Qwen4** | `qwen4_exp`, `qwen4_moe` (`qwen4exp`, `qwen4`, `qwen4moe`, `qwen4_exp`) | **3:1 Hybrid**: Gated DeltaNet (sigmoid output gate) + **QSA Indexed Full Attention** + **4-Stream Hyper-Connections** + **PLE N-Gram Embeddings** | Top-K MoE + Gated Shared Expert | Zero-centered grouped RMSNorm, partial 3D mRoPE |

All 5 architectures are cross-validated against official HuggingFace `transformers` PyTorch checkpoints via `scripts/cross_validate.py` (`cos = 1.000000`, `max_diff <= 1.46e-6`, exact argmax on CPU and GPU).

## Complete Supported Models & Built-in Aliases

Any Hugging Face repo or local `.gguf` / SafeTensors checkpoint matching one of the architectures below works directly via `--model org/repo[:QUANT]` or `--model /path/to/model`.

| Model Family | Supported Models | Built-in Aliases (`--model`) | Format & Fast Path |
|---|---|---|---|
| **Qwen2 / Qwen2.5 Dense** (`qwen2`) | Qwen2 / Qwen2.5 (`0.5B`, `1.5B`, `3B`, `7B`, `14B`, `32B`, `72B`), **Qwen2.5-Coder**, **Qwen2.5-Math**, **QwQ-32B** | `qwen2.5-0.5b`, `qwen2.5-3b`, `qwen2.5-7b` | SafeTensors & GGUF |
| **Qwen2-MoE** (`qwen2_moe` / `qwen2moe`) | Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B | *(pass `org/repo[:QUANT]`)* | SafeTensors & GGUF, `--cpu-moe` / auto VRAM spill |
| **Qwen3 Dense** (`qwen3`) | Qwen3 (`0.6B`, `1.7B`, `4B`, `8B`, `14B`, `32B` — Base, Instruct, Thinking) | `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b` | SafeTensors & GGUF; single-stream GPU-resident **CUDA / Metal / Vulkan** |
| **Qwen3-MoE** (`qwen3_moe` / `qwen3moe`) | Qwen3-30B-A3B, Qwen3-235B-A22B, Qwen3-Coder-30B-A3B / 480B-A35B | `qwen3-30b-a3b` | SafeTensors & GGUF; single-stream GPU-resident **CUDA / Metal / Vulkan** + `--cpu-moe` |
| **Qwen3.5 & Qwen3.6 Dense** (`qwen3_5` / `qwen35`) | Qwen3.5 / Qwen3.6 Dense (`0.8B`, `2B`, `4B`, `9B`, `27B`) | `qwen3.5-9b` | SafeTensors & GGUF |
| **Qwen3.5, Qwen3.6 & Qwen3-Next MoE** (`qwen3_5_moe`, `qwen3_next` / `qwen35moe`, `qwen3next`) | Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, 122B-A10B, 397B-A17B, Qwen3-Next-80B-A3B | `qwen3.5-35b-a3b` | SafeTensors & GGUF; fused CUDA MoE + `--cpu-moe` / auto VRAM spill |
| **Qwen3.8 & Qwen4** (`qwen4_exp`, `qwen4_moe` / `qwen4exp`) | **Qwen4-35B-A3B** (e.g. `unsloth/Qwen4-35B-A3B-GGUF` split GGUF), **Qwen3.8-Flash-Next** | `qwen4-35b-a3b` (`qwen4`, `4-35b-a3b`, `qwen4-moe`) | SafeTensors & GGUF; single-stream GPU-resident **CUDA**, zero-copy CPU mmap PLE, auto VRAM spill, embedded `blk.40` MTP |
| **Multimodal Vision (`--image`, `--mmproj`)** | **Qwen2-VL**, **Qwen2.5-VL**, **Qwen3-VL** (Dense & MoE, DeepStack), **Qwen3.5-VL**, **Qwen3.6-VL**, **Qwen3.8-VL**, **Qwen4-VL** | Auto-attaches companion `mmproj` | Pure-Rust JPEG/PNG/BMP/PPM ViT (patch-14/16, windowed SwiGLU, DeepStack, 3D mRoPE) |
| **MTP Speculative Decoding (`--mtp K`)** | Qwen3 / Qwen3.5 (`--mtp-model`) & Qwen4 (`blk.40` embedded `nextn`) | `--mtp K` | Lossless `K+1` verification with recurrent DeltaNet/PLE rollback |

---

## 1. Qwen2.5 (`qwen2`, `qwen2_moe`)

Standard pre-norm decoder transformer:

1. **Input RMSNorm**: $\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}} \odot w$.
2. **Grouped-Query Attention (GQA)** with additive `q_bias`, `k_bias`, `v_bias` (no `o_bias`), NeoX half-split RoPE, and $1/\sqrt{d_h}$ query scaling.
3. **SwiGLU MLP**: $\text{down}(\text{SiLU}(\text{gate}(x)) \odot \text{up}(x))$, or `qwen2_moe` Top-K MoE with optional gated shared expert.
4. **Tied or untied `lm_head`**: When `output.weight` / `lm_head.weight` is absent, `embed_tokens` is shared zero-copy via `EmbeddingTable::to_shared_weight_matrix`.

---

## 2. Qwen3 & Qwen3-MoE (`qwen3`, `qwen3_moe`)

Refines Qwen2.5 for stability and sparse scaling:

- **Per-Head QK-Norm**: Applies RMSNorm independently to each Q head (`attn_q_norm`) and K head (`attn_k_norm`) of dimension `head_dim` (e.g. `128`) *before* RoPE. No Q/K/V biases.
- **Explicit `head_dim`**: `num_attention_heads * head_dim` can exceed `hidden_size` (e.g. Qwen3-0.6B has `hidden_size=1024`, `16 × 128 = 2048`).
- **Qwen3-MoE (`30B-A3B`)**:
  - Top-K softmax routing over `num_local_experts` (e.g. 128 experts, top-8 active) with optional `norm_topk_prob` renormalization.
  - Supports both packed 3D expert tensors (`gate_up_proj`, `down_proj` / `ffn_gate_up_exps.weight`) and per-expert tensors (`experts.{e}.{gate,up,down}_proj.weight` / `ffn_{gate,up}_exps.weight`).
- **GPU-Resident Fast Path**: Runs entirely inside a single CUDA stream, Metal command buffer, or Vulkan command buffer with zero host round-trips per layer.

---

## 3. Qwen3.5 & Qwen3.5-35B-A3B (`qwen3_5`, `qwen3_5_moe`)

Introduces a **3:1 Hybrid Recurrent + Attention** backbone that keeps KV cache memory constant across 75% of layers:

```mermaid
flowchart TD
    IN["Hidden State h"] --> NORM1["Input RMSNorm (1 + w)"]
    NORM1 --> MIX{"Layer (l+1) % 4 == 0?"}
    MIX -- "No (3/4 layers)" --> GDN["Gated DeltaNet\nQKV + Z + alpha/beta\nCausal Conv1d + SiLU\nL2-Norm Q/K -> Recurrent State S\nRMSNormGated(out, z) -> out_proj"]
    MIX -- "Yes (1/4 layers)" --> FATTN["Gated Full Attention\nq_proj -> split (Q, gate)\nQK-Norm -> Partial 3D mRoPE (25%)\nGQA -> * sigmoid(gate) -> o_proj"]
    GDN --> ADD1["Residual Add"]
    FATTN --> ADD1
    ADD1 --> NORM2["Post-Attn RMSNorm (1 + w)"]
    NORM2 --> FFN["Dense SwiGLU (9B)\nor 256-Expert Top-8 MoE + Gated Shared Expert (35B-A3B)"]
    FFN --> ADD2["Residual Add"]
```

### Gated DeltaNet (`LinearAttention`)
Each linear-attention layer maintains two constant-size per-layer recurrent states in `LayerCache`:
- **Causal Conv1d State**: `[conv_dim, kernel_size]` (typically `kernel_size = 4`, `conv_dim = 2 * key_dim + value_dim`).
- **Recurrent State Matrix**: $S \in \mathbb{R}^{H_v \times d_k \times d_v}$.

Per token step $t$:
1. Project `mixed_qkv = in_proj_qkv(x)`, `z = in_proj_z(x)`, `b = in_proj_b(x)`, `a = in_proj_a(x)`.
2. Run causal depthwise `Conv1d` + `SiLU` over `mixed_qkv`, then split into $Q, K, V$.
3. L2-normalize $Q$ and $K$ per head ($\epsilon = 10^{-6}$) and scale $Q$ by $1/\sqrt{d_k}$.
4. Compute gates: $\beta_t = \sigma(b_t)$ and decay $\gamma_t = \exp(-\exp(A_{\text{log}}) \cdot \text{softplus}(a_t + \text{dt\_bias}))$.
5. Recurrent Delta Rule update per value head $v_h$:
   - Decay & read: $S \leftarrow \gamma_t S$, $m = S^T k_t$
   - Delta write: $S \leftarrow S + \beta_t \, k_t (v_t - m)^T$
   - Query read: $o_t = S^T q_t$
6. Apply **RMSNormGated** (1-centered `norm_weight`, NOT `+1` shifted): $\text{RMSNorm}(o_t) \odot \text{SiLU}(z_t)$, followed by `out_proj`.

### Important SafeTensors vs. GGUF Conventions for Qwen3.5
- **Zero-Centered RMSNorm**: SafeTensors stores zero-centered norm weights (pre-shifted `+1.0` on load); `llama.cpp` GGUFs already bake `+1.0` into the weights during conversion.
- **Decay Parameter (`ssm_a`)**: SafeTensors stores `A_log`; `llama.cpp` GGUF stores `ssm_a = -exp(A_log)`. `qw3n` recovers `A_log = ln(-ssm_a)` on GGUF load.
- **V-Head Ordering (`linear_v_heads_tiled`)**: HuggingFace SafeTensors stores DeltaNet V heads grouped by K head (`kh = vh / v_per_k`). `llama.cpp` (`_LinearAttentionVReorderBase`) reorders V-indexed tensors into tiled order (`kh = vh % num_k_heads`). `qw3n` automatically selects grouped mapping for SafeTensors and tiled mapping for GGUF.
- **Post-Attention Norm Name**: GGUF uses `blk.{i}.post_attention_norm.weight` (falling back from `blk.{i}.ffn_norm.weight`).

### Gated Full Attention
On every 4th layer:
- `q_proj` outputs `[seq_len, num_heads, 2 * head_dim]`, split per head into `(Q, gate)`.
- Applies QK-Norm, **partial 3D mRoPE** (first `rotary_dim = head_dim * 0.25` dims rotated; remaining 75% pass through untouched), GQA attention, then modulates the attention output by $\sigma(\text{gate})$ before `o_proj`.

---

## 4. Qwen4-35B-A3B (`qwen4_exp`, `qwen4_moe`)

Builds on Qwen3.5-35B-A3B with three architectural extensions:

### 4.1 Four-Stream Hyper-Connections (`hc_count = 4`)
Instead of a single residual stream $h \in \mathbb{R}^{d}$, Qwen4 maintains $C = 4$ parallel residual streams $H \in \mathbb{R}^{C \times d}$:
- **Stream Mixing (`run_hc_mix`)**: Grouped zero-centered RMSNorm across each stream → low-rank projection (`input_mix_weight_down` → `input_mix_weight_up`) producing a $C \times C$ mixing matrix (normalized by $1/C$) and stream-collapse weights to form the single-stream input to attention or FFN, plus a $2 \cdot \sigma(\text{block\_inject\_weight})$ per-stream injection vector for writing the sub-layer output back into all $C$ streams.
- **Final Mixer (`final_hc_mixer`)**: Collapses the $C$ streams back to $[seq\_len, d]$ before `lm_head`.

### 4.2 Qwen Sparse Attention (QSA) Indexer
On full-attention layers (`LayerType::IndexedAttention`), a lightweight indexer selects a sparse key budget before GQA:
- Projects input through `index_qk_proj` → `q_layernorm` / `k_layernorm` → partial RoPE.
- Pools keys into compressed blocks (`indexer_compress_ratio`), scores query-vs-block relevance, and keeps the top `indexer_budget` blocks (plus local causal window) as a sparse attention mask.

### 4.3 Per-Layer N-Gram Embedding (PLE)
Selected layers (`ple_layer_ids`) inject token n-gram context directly into the multi-stream hidden state:
- Computes EOS-aware right-shifted token n-grams (`ngram_size`, `heads_per_ngram`) hashed with deterministic **SplitMix64** prime-modulus tables (`ngram_vocab_size_base`, `seed`).
- Looks up embeddings from single or sharded (`ngram_embedding.shard_{i}.weight`) tables, projects `key_proj` / `value_proj`, gates with signed-square-root attention ($\sigma(\text{sign}(g)\sqrt{|g|})$), and applies a **dilated causal depthwise Conv1d + SiLU** before adding to the residual streams.

> **Format & GPU note**: Full Qwen4 / Qwen3.8 (`qwen4exp`) is supported in both **SafeTensors** and **GGUF** (including multi-shard GGUFs like `unsloth/Qwen4-35B-A3B-GGUF`). GGUF loading supports merged/split Hyper-Connections (`hc_{attn,ffn}_down_inject`), merged/split DeltaNet (`attn_qkv_gate`, `ssm_beta_alpha`), separate QSA indexer (`indexer.{q,k}_proj`), **zero-copy CPU mmap** for the multi-GB `per_layer_token_embd.weight` PLE table (0 VRAM), a **single-stream GPU-resident CUDA forward pass** with automatic partial CPU-MoE spill, and auto-loading of the embedded `blk.{n}.nextn.*` MTP drafter.

---

## 5. Multimodal Vision (ViT + 3D mRoPE) & MTP Speculative Decoding

### Vision Encoder (`src/model/vision.rs`)
- Pure-Rust image decoding (JPEG baseline/progressive, PNG, BMP, PPM) and patchification (`patch_size=14` for Qwen2/2.5-VL, `patch_size=16` for Qwen3/3.5/3.6/3.8/4-VL; `temporal_patch_size=2`, `spatial_merge_size=2`).
- Supports all Qwen VL ViT variants in both SafeTensors and `llama.cpp` `mmproj-*.gguf`:
  - **Qwen2-VL**: LayerNorm, QuickGELU MLP, pure 2D RoPE.
  - **Qwen2.5-VL**: RMSNorm, SwiGLU MLP, pure 2D RoPE, and windowed attention (`window_size=112`, `fullatt_block_indexes` / `n_wa_pattern`).
  - **Qwen3-VL** (Dense & MoE): LayerNorm, GELU MLP, bilinearly interpolated learned `pos_embed`, 2D RoPE, and **DeepStack** intermediate ViT taps injected into early decoder layers.
  - **Qwen3.5-VL / Qwen3.6-VL / Qwen3.8-VL / Qwen4-VL**: LayerNorm, GELU MLP, learned `pos_embed`, 2D RoPE, `2×2` spatial patch merger.
- Scatters visual tokens into `<|vision_start|> ... <|vision_end|>` spans and computes 3D `[T, H, W]` mRoPE coordinates matching HuggingFace `get_rope_index`.

### Lossless MTP Speculative Decoding (`src/model/mtp.rs`, `src/model/generate.rs`)
- Implements Qwen3 / Qwen3.5 / Qwen4 Multi-Token Prediction drafters (`pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `fc`, transformer block(s), final `norm`, shared `lm_head`).
- Drafts $K$ candidate tokens (`--mtp K`), verifies all $K+1$ positions in a single target-model forward pass, and rolls back KV/recurrent state cleanly on mismatch — **bit-identical** to standard greedy decoding.
- Supports embedded MTP weights and sidecar `--mtp-model` (`.gguf`, `.safetensors`, or directory).
