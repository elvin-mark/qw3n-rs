use std::path::Path;

use crate::error::{Error, Result};
use crate::formats::gguf::GgufFile;
use crate::formats::json::JsonValue;

/// Supported Qwen architecture generations (Qwen2.5 through Qwen4-35B-A3B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenArch {
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Qwen3_5,
    Qwen3_5Moe,
    Qwen4Exp,
}

impl QwenArch {
    pub fn name(self) -> &'static str {
        match self {
            QwenArch::Qwen2 => "qwen2",
            QwenArch::Qwen2Moe => "qwen2_moe",
            QwenArch::Qwen3 => "qwen3",
            QwenArch::Qwen3Moe => "qwen3_moe",
            QwenArch::Qwen3_5 => "qwen3_5",
            QwenArch::Qwen3_5Moe => "qwen3_5_moe",
            QwenArch::Qwen4Exp => "qwen4_exp",
        }
    }

    pub fn is_zero_centered_rmsnorm(self) -> bool {
        matches!(
            self,
            QwenArch::Qwen3_5 | QwenArch::Qwen3_5Moe | QwenArch::Qwen4Exp
        )
    }

    pub fn has_qk_norm(self) -> bool {
        matches!(
            self,
            QwenArch::Qwen3
                | QwenArch::Qwen3Moe
                | QwenArch::Qwen3_5
                | QwenArch::Qwen3_5Moe
                | QwenArch::Qwen4Exp
        )
    }

    pub fn has_attn_output_gate(self) -> bool {
        matches!(
            self,
            QwenArch::Qwen3_5 | QwenArch::Qwen3_5Moe | QwenArch::Qwen4Exp
        )
    }

    pub fn is_moe_arch(self) -> bool {
        matches!(
            self,
            QwenArch::Qwen2Moe | QwenArch::Qwen3Moe | QwenArch::Qwen3_5Moe | QwenArch::Qwen4Exp
        )
    }
}

/// Per-layer token mixer type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    /// Standard or gated Grouped-Query Attention.
    FullAttention,
    /// Gated DeltaNet recurrent/chunked linear attention with causal depthwise Conv1d.
    LinearAttention,
    /// Qwen4 Qwen Sparse Attention (QSA) with block-pooled key indexer.
    IndexedAttention,
}

/// Vision encoder configuration for Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5-VL, and Qwen4-VL.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub rope_theta: f64,
    /// `true` for Qwen2.5-VL (RMSNorm without bias); `false` for LayerNorm (Qwen2/3/3.5/4-VL).
    pub norm_is_rms: bool,
    /// `true` for Qwen2-VL (`QuickGELU`); `false` for `gelu_pytorch_tanh` (Qwen3/3.5/4-VL) or SwiGLU.
    pub use_quick_gelu: bool,
    /// Windowed attention window size in pixels (`0` = full attention; `112` for Qwen2.5-VL).
    pub window_size: usize,
    /// Layer indices that use full attention when `window_size > 0` (Qwen2.5-VL).
    pub fullatt_block_indexes: Vec<usize>,
    /// Intermediate ViT layer indices tapped for Qwen3-VL DeepStack injection into decoder layers `0..K`.
    pub deepstack_visual_indexes: Vec<usize>,
}

/// Unified model configuration for Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5, Qwen3.5-MoE, and Qwen4.
#[derive(Debug, Clone)]
pub struct QwenConfig {
    pub arch: QwenArch,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,

    // RoPE
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub mrope_section: [usize; 3],

    // Multimodal Vision (Qwen3.5 / Qwen4)
    pub vision_config: Option<VisionConfig>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,

    // Attention
    pub attention_bias: bool,
    pub has_qk_norm: bool,
    pub has_attn_output_gate: bool,
    pub zero_centered_rmsnorm: bool,
    pub sliding_window: Option<usize>,
    pub layer_types: Vec<LayerType>,

    // Gated DeltaNet (Qwen3.5 / Qwen4 linear_attention)
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    /// True for llama.cpp GGUF checkpoints where V heads are reordered from grouped
    /// (`vh / v_per_k`) to tiled (`vh % num_k_heads`) order for `ggml_repeat` broadcast.
    pub linear_v_heads_tiled: bool,
    pub output_gate_is_sigmoid: bool,

    // Mixture of Experts (Qwen2-MoE / Qwen3-MoE / Qwen3.5-MoE / Qwen4)
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub has_shared_expert_gate: bool,
    pub norm_topk_prob: bool,
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,

    // Qwen4 Hyper-Connections (hc_count == 1 for non-Qwen4)
    pub hc_count: usize,
    pub hc_lowrank: usize,

    // Qwen4 Sparse Attention (QSA) Indexer
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,

    // Qwen4 Per-Layer N-Gram Embedding (PLE)
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub seed: u64,

    // Special token IDs
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
}

impl QwenConfig {
    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f64) * self.partial_rotary_factor) as usize
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if self.num_experts == 0 {
            return false;
        }
        if self.mlp_only_layers.contains(&layer_idx) {
            return false;
        }
        let step = self.decoder_sparse_step.max(1);
        (layer_idx + 1) % step == 0
    }

    pub fn has_qsa(&self) -> bool {
        self.indexer_n_heads > 0 && self.indexer_head_dim > 0 && self.indexer_budget > 0
    }

    pub fn has_hyper_connections(&self) -> bool {
        self.hc_count > 1
    }

    pub fn ple_layer_index(&self, layer_idx: usize) -> Option<usize> {
        let one_based = layer_idx + 1;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }

    /// True when the entire model can execute on the pure GPU-resident session fast path
    /// (standard GQA + SwiGLU dense/MoE without recurrent DeltaNet/HC/QSA/PLE).
    pub fn supports_gpu_resident_session(&self) -> bool {
        !self.has_hyper_connections()
            && !self.has_qsa()
            && self.ple_layer_ids.is_empty()
            && !self.has_attn_output_gate
            && self.shared_expert_intermediate_size == 0
            && self
                .layer_types
                .iter()
                .all(|&lt| lt == LayerType::FullAttention)
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Config(format!("failed to read {}: {e}", path.display())))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let root = JsonValue::parse(text)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let raw_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| tc.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("qwen2");

        let arch = match raw_type {
            "qwen2" | "qwen2_vl" | "qwen2_5_vl" => QwenArch::Qwen2,
            "qwen2_moe" => QwenArch::Qwen2Moe,
            "qwen3" | "qwen3_vl" | "qwen3_vl_text" => QwenArch::Qwen3,
            "qwen3_moe" | "qwen3_vl_moe" | "qwen3_vl_moe_text" => QwenArch::Qwen3Moe,
            "qwen3_5" | "qwen3_5_text" => QwenArch::Qwen3_5,
            "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_next" => QwenArch::Qwen3_5Moe,
            "qwen4_exp" | "qwen4_exp_text" | "qwen4_moe" | "qwen4" => QwenArch::Qwen4Exp,
            other => {
                return Err(Error::Config(format!(
                    "unsupported Qwen model_type '{other}'"
                )));
            }
        };

        let get_usize = |key: &str, default: usize| -> usize {
            tc.get(key)
                .or_else(|| root.get(key))
                .and_then(|v| v.as_usize())
                .unwrap_or(default)
        };
        let get_f64 = |key: &str, default: f64| -> f64 {
            tc.get(key)
                .or_else(|| root.get(key))
                .and_then(|v| v.as_f64())
                .unwrap_or(default)
        };
        let get_bool = |key: &str, default: bool| -> bool {
            tc.get(key)
                .or_else(|| root.get(key))
                .and_then(|v| v.as_bool())
                .unwrap_or(default)
        };

        let vocab_size = get_usize("vocab_size", 151936);
        let hidden_size = get_usize("hidden_size", 2048);
        let num_hidden_layers = get_usize("num_hidden_layers", 24);
        let num_attention_heads = get_usize("num_attention_heads", 16);
        let num_key_value_heads = get_usize("num_key_value_heads", num_attention_heads);
        let head_dim = get_usize("head_dim", hidden_size / num_attention_heads.max(1));
        let intermediate_size = get_usize("intermediate_size", hidden_size * 4);
        let max_position_embeddings = get_usize("max_position_embeddings", 32768);
        let rms_norm_eps = get_f64("rms_norm_eps", 1e-6) as f32;
        let tie_word_embeddings = get_bool("tie_word_embeddings", false);

        // RoPE theta & partial_rotary_factor (may live at top level or inside rope_parameters)
        let rope_params = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| get_f64("rope_theta", 1_000_000.0));
        let default_prf = if matches!(
            arch,
            QwenArch::Qwen3_5 | QwenArch::Qwen3_5Moe | QwenArch::Qwen4Exp
        ) {
            0.25
        } else {
            1.0
        };
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| get_f64("partial_rotary_factor", default_prf));

        let mrope_section = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 3)
            .map(|a| {
                [
                    a[0].as_usize().unwrap_or(11),
                    a[1].as_usize().unwrap_or(11),
                    a[2].as_usize().unwrap_or(10),
                ]
            })
            .unwrap_or([11, 11, 10]);

        let vision_config = root.get("vision_config").and_then(|vc| {
            let depth = vc.get("depth").and_then(|v| v.as_usize())?;
            let v_hidden = vc
                .get("hidden_size")
                .or_else(|| vc.get("embed_dim"))
                .and_then(|v| v.as_usize())
                .unwrap_or(1152);
            let v_inter = vc
                .get("intermediate_size")
                .and_then(|v| v.as_usize())
                .unwrap_or(4304);
            let v_heads = vc
                .get("num_heads")
                .or_else(|| vc.get("num_attention_heads"))
                .and_then(|v| v.as_usize())
                .unwrap_or(16);
            let in_channels = vc
                .get("in_channels")
                .or_else(|| vc.get("in_chans"))
                .and_then(|v| v.as_usize())
                .unwrap_or(3);
            let patch_size = vc.get("patch_size").and_then(|v| v.as_usize()).unwrap_or(16);
            let spatial_merge_size = vc
                .get("spatial_merge_size")
                .and_then(|v| v.as_usize())
                .unwrap_or(2);
            let temporal_patch_size = vc
                .get("temporal_patch_size")
                .and_then(|v| v.as_usize())
                .unwrap_or(2);
            let out_hidden_size = vc
                .get("out_hidden_size")
                .and_then(|v| v.as_usize())
                .unwrap_or(hidden_size);
            let num_position_embeddings = vc
                .get("num_position_embeddings")
                .and_then(|v| v.as_usize())
                .unwrap_or(if matches!(raw_type, "qwen2_vl" | "qwen2_5_vl") {
                    0
                } else {
                    2304
                });
            let v_theta = vc
                .get("rope_parameters")
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .unwrap_or(10000.0);
            let fullatt_block_indexes: Vec<usize> = vc
                .get("fullatt_block_indexes")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|e| e.as_usize()).collect())
                .unwrap_or_default();
            let window_size = vc
                .get("window_size")
                .and_then(|v| v.as_usize())
                .unwrap_or(0);
            let deepstack_visual_indexes: Vec<usize> = vc
                .get("deepstack_visual_indexes")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|e| e.as_usize()).collect())
                .unwrap_or_default();
            let norm_is_rms = raw_type == "qwen2_5_vl" || !fullatt_block_indexes.is_empty();
            let use_quick_gelu = raw_type == "qwen2_vl"
                || vc
                    .get("hidden_act")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| s == "quick_gelu");
            Some(VisionConfig {
                depth,
                hidden_size: v_hidden,
                intermediate_size: v_inter,
                num_heads: v_heads,
                in_channels,
                patch_size,
                spatial_merge_size,
                temporal_patch_size,
                out_hidden_size,
                num_position_embeddings,
                rope_theta: v_theta,
                norm_is_rms,
                use_quick_gelu,
                window_size,
                fullatt_block_indexes,
                deepstack_visual_indexes,
            })
        });
        let image_token_id = get_usize("image_token_id", 248056) as u32;
        let video_token_id = get_usize("video_token_id", 248057) as u32;
        let vision_start_token_id = get_usize("vision_start_token_id", 248053) as u32;
        let vision_end_token_id = get_usize("vision_end_token_id", 248054) as u32;

        let attention_bias = get_bool(
            "attention_bias",
            matches!(arch, QwenArch::Qwen2 | QwenArch::Qwen2Moe),
        );
        let has_qk_norm = arch.has_qk_norm();
        let has_attn_output_gate = arch.has_attn_output_gate();
        let zero_centered_rmsnorm = arch.is_zero_centered_rmsnorm();

        let use_sliding = get_bool("use_sliding_window", false);
        let sliding_window = if use_sliding {
            tc.get("sliding_window")
                .or_else(|| root.get("sliding_window"))
                .and_then(|v| v.as_usize())
        } else {
            None
        };

        // Layer types
        let full_attn_interval = get_usize("full_attention_interval", 4);
        let indexer_n_heads = get_usize("indexer_n_heads", 0);
        let indexer_kv_heads = get_usize("indexer_kv_heads", 0);
        let indexer_head_dim = get_usize("indexer_head_dim", 0);
        let indexer_budget = get_usize("indexer_budget", 0);
        let indexer_compress_ratio = get_usize("indexer_compress_ratio", 0);
        let has_qsa = indexer_n_heads > 0 && indexer_head_dim > 0 && indexer_budget > 0;

        let layer_types = if let Some(arr) = tc
            .get("layer_types")
            .or_else(|| root.get("layer_types"))
            .and_then(|v| v.as_array())
        {
            arr.iter()
                .map(|v| match v.as_str().unwrap_or("full_attention") {
                    "linear_attention" => LayerType::LinearAttention,
                    "indexed_attention" => LayerType::IndexedAttention,
                    "full_attention" if arch == QwenArch::Qwen4Exp && has_qsa => {
                        LayerType::IndexedAttention
                    }
                    _ => LayerType::FullAttention,
                })
                .collect()
        } else if matches!(
            arch,
            QwenArch::Qwen3_5 | QwenArch::Qwen3_5Moe | QwenArch::Qwen4Exp
        ) {
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % full_attn_interval != 0 {
                        LayerType::LinearAttention
                    } else if arch == QwenArch::Qwen4Exp && has_qsa {
                        LayerType::IndexedAttention
                    } else {
                        LayerType::FullAttention
                    }
                })
                .collect()
        } else {
            vec![LayerType::FullAttention; num_hidden_layers]
        };

        // Gated DeltaNet params
        let linear_conv_kernel_dim = get_usize("linear_conv_kernel_dim", 4);
        let linear_key_head_dim = get_usize("linear_key_head_dim", 128);
        let linear_value_head_dim = get_usize("linear_value_head_dim", 128);
        let linear_num_key_heads = get_usize("linear_num_key_heads", 16);
        let linear_num_value_heads = get_usize("linear_num_value_heads", 32);
        let output_gate_is_sigmoid = tc
            .get("output_gate_type")
            .and_then(|v| v.as_str())
            .map(|s| s == "sigmoid")
            .unwrap_or(false);

        // MoE params (Qwen3-MoE uses "num_local_experts", Qwen3.5/Qwen4 use "num_experts")
        let num_experts = if arch.is_moe_arch() {
            let ne = get_usize("num_experts", 0);
            if ne > 0 {
                ne
            } else {
                get_usize("num_local_experts", 0)
            }
        } else {
            0
        };
        let num_experts_per_tok = get_usize("num_experts_per_tok", 8);
        let moe_intermediate_size = get_usize("moe_intermediate_size", intermediate_size);
        let shared_expert_intermediate_size = get_usize("shared_expert_intermediate_size", 0);
        let has_shared_expert_gate = shared_expert_intermediate_size > 0;
        let norm_topk_prob = get_bool(
            "norm_topk_prob",
            matches!(arch, QwenArch::Qwen3_5Moe | QwenArch::Qwen4Exp),
        );
        let decoder_sparse_step = get_usize("decoder_sparse_step", 1);
        let mlp_only_layers = tc
            .get("mlp_only_layers")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_usize()).collect())
            .unwrap_or_default();

        // Qwen4 Hyper-Connections
        let hc_count = if arch == QwenArch::Qwen4Exp {
            get_usize("hc_count", 4)
        } else {
            1
        };
        let hc_lowrank = get_usize("hc_lowrank", 320);

        // Qwen4 PLE N-Gram Embedding
        let mut ple_layer_ids: Vec<usize> = tc
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_usize()).collect())
            .unwrap_or_default();
        ple_layer_ids.sort_unstable();
        ple_layer_ids.dedup();
        let ple_embed_dim = get_usize("ple_embed_dim", hidden_size);
        let ple_conv_kernel_size = get_usize("ple_conv_kernel_size", 4);
        let ngram_size = get_usize("ngram_size", 3);
        let heads_per_ngram = get_usize("heads_per_ngram", 8);
        let ngram_vocab_size_base = get_usize("ngram_vocab_size_base", 20_000_000);
        let make_ngram_vocab_size_divisible_by =
            get_usize("make_ngram_vocab_size_divisible_by", 128);
        let seed = get_usize("seed", 1234) as u64;

        // Special tokens
        let bos_token_id = tc
            .get("bos_token_id")
            .or_else(|| root.get("bos_token_id"))
            .and_then(|v| v.as_usize())
            .map(|v| v as u32);
        let eos_val = tc.get("eos_token_id").or_else(|| root.get("eos_token_id"));
        let eos_token_ids = match eos_val {
            Some(JsonValue::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_usize().map(|x| x as u32))
                .collect(),
            Some(v) => v
                .as_usize()
                .map(|x| vec![x as u32])
                .unwrap_or_else(|| vec![151645]),
            None => vec![151645],
        };
        let pad_token_id = tc
            .get("pad_token_id")
            .or_else(|| root.get("pad_token_id"))
            .and_then(|v| v.as_usize())
            .map(|v| v as u32)
            .unwrap_or_else(|| eos_token_ids.first().copied().unwrap_or(151643));

        Ok(Self {
            arch,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            rope_theta,
            partial_rotary_factor,
            mrope_section,
            vision_config,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
            attention_bias,
            has_qk_norm,
            has_attn_output_gate,
            zero_centered_rmsnorm,
            sliding_window,
            layer_types,
            linear_conv_kernel_dim,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_v_heads_tiled: false,
            output_gate_is_sigmoid,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            has_shared_expert_gate,
            norm_topk_prob,
            decoder_sparse_step,
            mlp_only_layers,
            hc_count,
            hc_lowrank,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by,
            seed,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
        })
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch_str = gguf
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen2");
        let arch = match arch_str {
            "qwen2" | "qwen2vl" | "qwen25vl" => QwenArch::Qwen2,
            "qwen2moe" => QwenArch::Qwen2Moe,
            "qwen3" | "qwen3vl" => QwenArch::Qwen3,
            "qwen3moe" | "qwen3vlmoe" => QwenArch::Qwen3Moe,
            "qwen35" => QwenArch::Qwen3_5,
            "qwen35moe" | "qwen3next" => QwenArch::Qwen3_5Moe,
            "qwen4" | "qwen4moe" | "qwen4_exp" | "qwen4exp" => QwenArch::Qwen4Exp,
            other => {
                return Err(Error::Config(format!(
                    "unsupported GGUF architecture '{other}'"
                )));
            }
        };
        let p = arch_str;
        let meta_usize = |suffix: &str, default: usize| -> usize {
            gguf.get_meta(&format!("{p}.{suffix}"))
                .and_then(|v| v.as_usize())
                .unwrap_or(default)
        };
        let meta_f64 = |suffix: &str, default: f64| -> f64 {
            gguf.get_meta(&format!("{p}.{suffix}"))
                .and_then(|v| v.as_f64())
                .unwrap_or(default)
        };

        let vocab_size = gguf
            .get_meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or_else(|| meta_usize("vocab_size", 151936));
        let hidden_size = meta_usize("embedding_length", 2048);
        let total_block_count = meta_usize("block_count", 24);
        let nextn_predict_layers = meta_usize("nextn_predict_layers", 0);
        let num_hidden_layers = total_block_count.saturating_sub(nextn_predict_layers);
        let num_attention_heads = meta_usize("attention.head_count", 16);
        let num_key_value_heads = meta_usize("attention.head_count_kv", num_attention_heads);
        let head_dim = meta_usize(
            "attention.key_length",
            hidden_size / num_attention_heads.max(1),
        );
        let intermediate_size = meta_usize("feed_forward_length", hidden_size * 4);
        let max_position_embeddings = meta_usize("context_length", 32768);
        let rms_norm_eps = meta_f64("attention.layer_norm_rms_epsilon", 1e-6) as f32;
        let rope_theta = meta_f64("rope.freq_base", 1_000_000.0);
        let rope_dims = meta_usize("rope.dimension_count", head_dim);
        let partial_rotary_factor = (rope_dims as f64) / (head_dim.max(1) as f64);
        let tie_word_embeddings = !gguf.contains("output.weight");

        let num_experts = meta_usize("expert_count", 0);
        let num_experts_per_tok = meta_usize("expert_used_count", 8);
        let moe_intermediate_size = meta_usize("expert_feed_forward_length", intermediate_size);
        let shared_expert_intermediate_size = meta_usize("expert_shared_feed_forward_length", 0);

        let attention_bias = gguf.contains("blk.0.attn_q.bias");
        let has_qk_norm = gguf.contains("blk.0.attn_q_norm.weight")
            || arch.has_qk_norm();
        let has_attn_output_gate = arch.has_attn_output_gate();
        // GGUF stores already-shifted RMSNorm weights (1 + w baked in during conversion)
        let zero_centered_rmsnorm = false;

        let bos_token_id = gguf
            .get_meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .map(|v| v as u32);
        let ple_eos_token_id = gguf
            .get_meta(&format!("{p}.ple.eos_token_id"))
            .and_then(|v| v.as_usize())
            .map(|v| v as u32);
        let eos_token_id = ple_eos_token_id.unwrap_or_else(|| {
            gguf.get_meta("tokenizer.ggml.eos_token_id")
                .and_then(|v| v.as_usize())
                .unwrap_or(151645) as u32
        });
        let pad_token_id = gguf
            .get_meta("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(eos_token_id as usize) as u32;
        let image_token_id = gguf
            .get_meta(&format!("{p}.ple.image_token_id"))
            .and_then(|v| v.as_usize())
            .map(|v| v as u32)
            .unwrap_or(248056);

        let mrope_section = gguf
            .get_meta(&format!("{p}.rope.dimension_sections"))
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                if arr.len() >= 3 {
                    Some([
                        arr[0].as_usize()?,
                        arr[1].as_usize()?,
                        arr[2].as_usize()?,
                    ])
                } else {
                    None
                }
            })
            .unwrap_or([11, 11, 10]);

        // Qwen4 Hyper-Connections
        let has_hc_tensors = gguf.contains("blk.0.hc_attn_norm.weight")
            || gguf.contains("output_hc_norm.weight");
        let hc_count = gguf
            .get_meta(&format!("{p}.hyper_connection.count"))
            .and_then(|v| v.as_usize())
            .unwrap_or_else(|| if arch == QwenArch::Qwen4Exp || has_hc_tensors { 4 } else { 1 });
        let hc_lowrank = meta_usize("hyper_connection.low_rank", 320);

        // Qwen4 Sparse Attention (QSA) Indexer
        let indexer_n_heads = meta_usize("attention.indexer.head_count", 0);
        let indexer_head_dim = meta_usize("attention.indexer.key_length", 0);
        let indexer_budget = meta_usize("attention.indexer.top_k", 0);
        let indexer_kv_heads = if indexer_n_heads > 0 { 1 } else { 0 };
        let indexer_compress_ratio = gguf
            .get_meta(&format!("{p}.attention.compress_ratios"))
            .and_then(|v| match v.as_array() {
                Some(arr) => arr.iter().filter_map(|e| e.as_usize()).find(|&r| r > 0),
                None => v.as_usize(),
            })
            .or_else(|| {
                gguf.get_meta(&format!("{p}.attention.indexer.kpool"))
                    .and_then(|v| v.as_usize())
            })
            .unwrap_or(0);
        let has_qsa = indexer_n_heads > 0 && indexer_head_dim > 0 && indexer_budget > 0;

        // Qwen4 Per-Layer N-Gram Embedding (PLE)
        // llama.cpp stores 0-based layer indices in `{p}.ple.layers`, while QwenConfig uses 1-based `ple_layer_ids`.
        let mut ple_layer_ids: Vec<usize> = gguf
            .get_meta(&format!("{p}.ple.layers"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|e| e.as_usize().map(|il| il + 1))
                    .collect()
            })
            .unwrap_or_default();
        ple_layer_ids.sort_unstable();
        ple_layer_ids.dedup();
        let ngram_size = meta_usize("ple.ngram_size", 3);
        let heads_per_ngram = meta_usize("ple.heads_per_ngram", 8);
        let ple_conv_kernel_size = meta_usize("ple.conv_kernel", 4);
        let ngram_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
        let ple_embed_dim = gguf
            .get_meta(&format!("{p}.embedding_length_per_layer_input"))
            .and_then(|v| v.as_usize())
            .filter(|&d| d > 0 && ngram_heads > 0)
            .map(|head_dim| head_dim * ngram_heads)
            .unwrap_or(hidden_size);

        let recurrent_meta: Option<Vec<bool>> = gguf
            .get_meta(&format!("{p}.attention.recurrent_layers"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().map(|e| e.as_bool().unwrap_or(false)).collect());
        let full_attn_interval = gguf
            .get_meta(&format!("{p}.full_attention_interval"))
            .and_then(|v| v.as_usize())
            .filter(|&n| n > 0);
        let layer_types: Vec<LayerType> = (0..num_hidden_layers)
            .map(|i| {
                let is_linear = gguf.contains(&format!("blk.{i}.ssm_out.weight"))
                    || gguf.contains(&format!("blk.{i}.ssm_conv1d.weight"))
                    || gguf.contains(&format!("blk.{i}.attn_qkv_gate.weight"))
                    || recurrent_meta
                        .as_ref()
                        .and_then(|r| r.get(i).copied())
                        .unwrap_or_else(|| {
                            full_attn_interval.is_some_and(|interval| !(i + 1).is_multiple_of(interval))
                        });
                if is_linear {
                    LayerType::LinearAttention
                } else if (arch == QwenArch::Qwen4Exp && has_qsa)
                    || gguf.contains(&format!("blk.{i}.indexer.q_proj.weight"))
                    || gguf.contains(&format!("blk.{i}.indexer.proj.weight"))
                {
                    LayerType::IndexedAttention
                } else {
                    LayerType::FullAttention
                }
            })
            .collect();
        let linear_conv_kernel_dim = meta_usize("ssm.conv_kernel", 4);
        let linear_key_head_dim = meta_usize("ssm.state_size", 128);
        let linear_num_key_heads = meta_usize("ssm.group_count", 16);
        let linear_num_value_heads = meta_usize("ssm.time_step_rank", 32);
        let ssm_inner_size = meta_usize("ssm.inner_size", linear_num_value_heads * linear_key_head_dim);
        let linear_value_head_dim = if linear_num_value_heads > 0 {
            ssm_inner_size / linear_num_value_heads
        } else {
            linear_key_head_dim
        };

        Ok(Self {
            arch,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            rope_theta,
            partial_rotary_factor,
            mrope_section,
            vision_config: None,
            image_token_id,
            video_token_id: 248057,
            vision_start_token_id: 248053,
            vision_end_token_id: 248054,
            attention_bias,
            has_qk_norm,
            has_attn_output_gate,
            zero_centered_rmsnorm,
            sliding_window: None,
            layer_types,
            linear_conv_kernel_dim,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_v_heads_tiled: true,
            output_gate_is_sigmoid: arch == QwenArch::Qwen4Exp,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            has_shared_expert_gate: shared_expert_intermediate_size > 0,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            mlp_only_layers: Vec::new(),
            hc_count,
            hc_lowrank,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base: 20_000_000,
            make_ngram_vocab_size_divisible_by: 128,
            seed: 1234,
            bos_token_id,
            eos_token_ids: vec![eos_token_id],
            pad_token_id,
        })
    }
}
