pub mod cache;
pub mod config;
pub mod cuda_forward;
pub mod embedding;
pub mod forward;
pub mod generate;
pub mod loader;
pub mod metal_forward;
pub mod mtp;
pub mod vision;
pub mod vulkan_forward;

use crate::backend::cuda::CudaBuffer;
use crate::backend::metal::MetalBuffer;
use crate::backend::vulkan::GpuBuffer;
use crate::backend::{Backend, WeightMatrix};
use crate::error::Result;
use crate::model::config::QwenConfig;
use crate::model::embedding::EmbeddingTable;

/// A 1D F32 vector (RMSNorm weights, biases, RoPE `inv_freq`) with optional GPU-resident mirror.
pub struct GpuVec {
    pub host: Vec<f32>,
    pub cuda: Option<CudaBuffer>,
    pub metal: Option<MetalBuffer>,
    pub vulkan: Option<GpuBuffer>,
}

impl GpuVec {
    pub fn new(host: Vec<f32>, backend: &Backend) -> Result<Self> {
        let cuda = match backend {
            Backend::Cuda(cu) => Some(cu.create_buffer_f32(&host)?),
            _ => None,
        };
        let metal = match backend {
            Backend::Metal(mt) => Some(mt.create_buffer_f32(&host)?),
            _ => None,
        };
        let vulkan = match backend {
            Backend::Vulkan(vk) => Some(vk.create_buffer_with_data(&host)?),
            _ => None,
        };
        Ok(Self {
            host,
            cuda,
            metal,
            vulkan,
        })
    }
}

/// Qwen4 QSA indexer projection: packed `index_qk_proj` (SafeTensors) or separate `q_proj` + `k_proj` (GGUF).
pub enum QsaIndexerProj {
    Packed(WeightMatrix),
    Separate {
        q_proj: WeightMatrix,
        k_proj: WeightMatrix,
    },
}

/// Qwen4 QSA block-pooled token indexer.
pub struct QsaIndexerLayer {
    pub proj: QsaIndexerProj,
    pub q_layernorm: Vec<f32>, // already +1 shifted
    pub k_layernorm: Vec<f32>, // already +1 shifted
}

/// Standard or gated Grouped-Query Attention (Qwen2.5, Qwen3, Qwen3.5, Qwen4).
pub struct FullAttnLayer {
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub q_bias: Option<GpuVec>,
    pub k_bias: Option<GpuVec>,
    pub v_bias: Option<GpuVec>,
    pub q_norm: Option<GpuVec>,
    pub k_norm: Option<GpuVec>,
    pub indexer: Option<QsaIndexerLayer>,
}

/// Gated DeltaNet linear attention (Qwen3.5 / Qwen4).
pub struct LinearAttnLayer {
    pub in_proj_qkv: WeightMatrix,
    pub in_proj_z: WeightMatrix,
    pub in_proj_b: WeightMatrix,
    pub in_proj_a: WeightMatrix,
    pub conv1d_weight: Vec<f32>, // [conv_dim, conv_kernel_size]
    pub dt_bias: Vec<f32>,       // [num_v_heads]
    pub a_log: Vec<f32>,         // [num_v_heads]
    pub norm_weight: Vec<f32>,   // [head_v_dim] (1-centered, NOT +1 shifted)
    pub out_proj: WeightMatrix,
}

pub enum TokenMixer {
    FullAttn(FullAttnLayer),
    LinearAttn(LinearAttnLayer),
}

/// Dense SwiGLU MLP.
pub struct DenseMlpLayer {
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

/// Routed expert storage: either packed `gate_up_proj` `[2*inter, hidden]` per expert or separate `gate` + `up`.
pub enum ExpertGateUp {
    Packed(Vec<WeightMatrix>),
    Separate {
        gate: Vec<WeightMatrix>,
        up: Vec<WeightMatrix>,
    },
}

/// Sparse Mixture-of-Experts MLP with optional gated shared expert.
pub struct MoeMlpLayer {
    pub router: WeightMatrix, // [num_experts, hidden]
    pub gate_up: ExpertGateUp,
    pub down_exps: Vec<WeightMatrix>,
    pub shared_expert: Option<DenseMlpLayer>,
    pub shared_expert_gate: Option<WeightMatrix>, // [1, hidden]
}

pub enum FeedForward {
    Dense(DenseMlpLayer),
    Moe(MoeMlpLayer),
}

/// Qwen4 Gated Residual / Hyper-Connection stream mixer.
pub struct HyperConnectionLayer {
    pub hc_norm: Vec<f32>, // [hc_count * hidden], already +1 shifted
    pub input_mix_weight_down: WeightMatrix, // [hc_lowrank, hc_count * hidden]
    pub input_mix_weight_up: WeightMatrix,   // [hc_count * hidden, hc_lowrank]
    pub block_inject_weight: Option<WeightMatrix>, // [hc_count, hc_count * hidden]
}

/// Qwen4 Per-Layer N-Gram Embedding (PLE).
pub struct PleLayer {
    pub ngram_embedding: EmbeddingTable, // [padded_vocab_size, head_dim_per_ngram]
    pub embedding_scale: f32,            // optional per-tensor scale (1.0 for standard/quantized tables)
    pub layer_multipliers: Vec<i64>,     // [ngram_size]
    pub head_vocab_sizes: Vec<i64>,      // [ngram_heads]
    pub head_offsets: Vec<i64>,          // [ngram_heads]
    pub key_proj: WeightMatrix,          // [hc_hidden, ple_embed_dim]
    pub value_proj: WeightMatrix,        // [hidden, ple_embed_dim]
    pub norm_key: Vec<f32>,              // [hc_hidden], already +1 shifted
    pub norm_query: Vec<f32>,            // [hc_hidden], already +1 shifted
    pub norm_conv: Vec<f32>,             // [hc_hidden], already +1 shifted
    pub conv1d_weight: Vec<f32>,         // [hc_hidden, ple_conv_kernel_size]
}

/// One decoder block in any Qwen architecture (Qwen2.5 → Qwen4).
pub struct DecoderLayer {
    pub input_layernorm: Option<GpuVec>,
    pub post_attention_layernorm: Option<GpuVec>,
    pub attn_hc: Option<HyperConnectionLayer>,
    pub mlp_hc: Option<HyperConnectionLayer>,
    pub ple: Option<PleLayer>,
    pub mixer: TokenMixer,
    pub ffn: FeedForward,
}

/// Unified Qwen family causal language model.
pub struct QwenModel {
    pub config: QwenConfig,
    pub backend: Backend,
    pub embed_tokens: EmbeddingTable,
    pub layers: Vec<DecoderLayer>,
    pub final_norm: Option<GpuVec>,
    pub final_hc_mixer: Option<HyperConnectionLayer>,
    pub lm_head: WeightMatrix,
    pub inv_freq: GpuVec,
    pub vision: Option<vision::QwenVisionModel>,
    pub mtp: Option<mtp::QwenMtpDrafter>,
}

impl QwenModel {
    pub fn new_cache(&self, kv_type: cache::KvCacheType, max_ctx_len: usize) -> cache::QwenCache {
        cache::QwenCache::new(&self.config, kv_type, max_ctx_len)
    }
}
