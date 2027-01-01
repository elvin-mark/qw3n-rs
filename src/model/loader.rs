use std::path::Path;

use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::formats::gguf::{GgmlType, GgufFile};
use crate::formats::safetensors::SafeTensors;
use crate::model::config::{LayerType, QwenConfig};
use crate::model::embedding::EmbeddingTable;
use crate::model::mtp::QwenMtpDrafter;
use crate::model::vision::QwenVisionModel;
use crate::model::{
    DecoderLayer, DenseMlpLayer, ExpertGateUp, FeedForward, FullAttnLayer, GpuVec,
    HyperConnectionLayer, LinearAttnLayer, MoeMlpLayer, PleLayer, QsaIndexerLayer, QwenModel,
    TokenMixer,
};
use crate::tokenizer::Tokenizer;

/// Options controlling hybrid GPU/CPU weight placement during model loading.
#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    /// Keep all routed MoE experts in CPU RAM (zero-copy mmap), keeping attention/DeltaNet/shared/lm_head on GPU.
    pub cpu_moe: bool,
    /// Keep the last `N` layers' routed MoE experts in CPU RAM.
    pub n_cpu_moe: Option<usize>,
    /// Automatically spill routed MoE expert layers to CPU RAM when free CUDA VRAM drops below headroom.
    pub auto_vram_offload: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            cpu_moe: false,
            n_cpu_moe: None,
            auto_vram_offload: true,
        }
    }
}

/// Reserve at least 1.5 GiB of free CUDA VRAM for non-expert weights, KV cache, and scratch buffers.
const AUTO_OFFLOAD_VRAM_RESERVE_BYTES: usize = 1536 * 1024 * 1024;

/// Load a Qwen model + tokenizer from either a HuggingFace SafeTensors directory or a GGUF file.
pub fn load_model_and_tokenizer(
    path: &Path,
    backend: Backend,
) -> Result<(QwenModel, Tokenizer)> {
    load_model_and_tokenizer_with_options(path, backend, LoadOptions::default())
}

/// Load a Qwen model + tokenizer with explicit hybrid GPU/CPU MoE offload options.
pub fn load_model_and_tokenizer_with_options(
    path: &Path,
    backend: Backend,
    opts: LoadOptions,
) -> Result<(QwenModel, Tokenizer)> {
    if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("gguf") {
        let gguf = GgufFile::open(path)?;
        let config = QwenConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let model = load_from_gguf(&gguf, config, backend, opts)?;
        Ok((model, tokenizer))
    } else if path.is_dir() {
        let config = QwenConfig::from_dir(path)?;
        let tokenizer = Tokenizer::from_dir(
            path,
            config.bos_token_id,
            config.eos_token_ids.clone(),
            config.pad_token_id,
        )?;
        let st = SafeTensors::load_dir(path)?;
        let model = load_from_safetensors(&st, config, backend, opts)?;
        Ok((model, tokenizer))
    } else {
        Err(Error::Model(format!(
            "model path '{}' must be a directory (SafeTensors) or a .gguf file",
            path.display()
        )))
    }
}

fn build_inv_freq(cfg: &QwenConfig) -> Vec<f32> {
    let rotary_dim = cfg.rotary_dim();
    let half = rotary_dim / 2;
    (0..half)
        .map(|i| {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            (1.0 / cfg.rope_theta.powf(exp)) as f32
        })
        .collect()
}

// ============================================================================
// SplitMix64 & Prime Vocabulary Derivation (Qwen4 PLE N-Gram Embedding)
// ============================================================================

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

pub(crate) fn build_ple_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let limit = (value as f64).sqrt() as usize;
    let mut d = 3usize;
    while d <= limit {
        if value % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn find_nth_prime_after(start: usize, count: usize) -> usize {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

// ============================================================================
// SafeTensors Loader (Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5, Qwen4)
// ============================================================================

fn detect_text_prefix(st: &SafeTensors) -> &'static str {
    if st.contains("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else if st.contains("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else {
        "model"
    }
}

fn load_st_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let (_, data) = st.load_f32(name)?;
    Ok(data)
}

fn load_st_norm(st: &SafeTensors, name: &str, zero_centered: bool) -> Result<Vec<f32>> {
    let mut w = load_st_f32(st, name)?;
    if zero_centered {
        for x in &mut w {
            *x += 1.0;
        }
    }
    Ok(w)
}

fn load_st_matrix(
    st: &SafeTensors,
    name: &str,
    backend: &Backend,
) -> Result<WeightMatrix> {
    let (shape, data) = st.load_f32(name)?;
    if shape.len() != 2 {
        return Err(Error::Model(format!(
            "expected 2D tensor for '{name}', got shape {shape:?}"
        )));
    }
    WeightMatrix::new(shape[0], shape[1], data, backend)
}

fn load_st_hc(
    st: &SafeTensors,
    prefix: &str,
    use_combine: bool,
    backend: &Backend,
) -> Result<HyperConnectionLayer> {
    let hc_norm = load_st_norm(st, &format!("{prefix}.hc_norm.weight"), true)?;
    let input_mix_weight_down =
        load_st_matrix(st, &format!("{prefix}.input_mix_weight_down.weight"), backend)?;
    let input_mix_weight_up =
        load_st_matrix(st, &format!("{prefix}.input_mix_weight_up.weight"), backend)?;
    let block_inject_weight = if use_combine {
        Some(load_st_matrix(
            st,
            &format!("{prefix}.block_inject_weight.weight"),
            backend,
        )?)
    } else {
        None
    };
    Ok(HyperConnectionLayer {
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
        block_inject_weight,
    })
}

fn load_st_ple(
    st: &SafeTensors,
    lp: &str,
    cfg: &QwenConfig,
    ple_layer_index: usize,
    backend: &Backend,
) -> Result<PleLayer> {
    let pp = format!("{lp}.ple");
    let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
    let mut head_offsets = Vec::with_capacity(ngram_heads);
    let mut total_vocab = 0usize;
    for h in 0..ngram_heads {
        let global_h = ple_layer_index * ngram_heads + h;
        let sz = find_nth_prime_after(cfg.ngram_vocab_size_base - 1, global_h + 1);
        head_vocab_sizes.push(sz as i64);
        head_offsets.push(total_vocab as i64);
        total_vocab += sz;
    }
    let layer_multipliers =
        build_ple_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed);

    let emb_name = format!("{pp}.ple_embedding.ngram_embedding.weight");
    let ngram_embedding = if st.contains(&emb_name) {
        let (emb_shape, emb_data) = st.load_f32(&emb_name)?;
        EmbeddingTable::from_f32(emb_data, emb_shape[0], emb_shape[1])
    } else {
        // Real Qwen4 checkpoints shard ngram_embedding along dim 0 as `ngram_embedding.shard_{i}.weight`.
        let mut total_rows = 0usize;
        let mut emb_dim = 0usize;
        let mut all_data = Vec::new();
        let mut shard_idx = 0usize;
        loop {
            let sname = format!("{pp}.ple_embedding.ngram_embedding.shard_{shard_idx}.weight");
            if !st.contains(&sname) {
                break;
            }
            let (shape, data) = st.load_f32(&sname)?;
            total_rows += shape[0];
            emb_dim = shape[1];
            all_data.extend_from_slice(&data);
            shard_idx += 1;
        }
        if total_rows == 0 {
            return Err(Error::Safetensors(format!(
                "missing PLE n-gram embedding '{emb_name}' (and shard_0)"
            )));
        }
        EmbeddingTable::from_f32(all_data, total_rows, emb_dim)
    };

    let key_proj = load_st_matrix(st, &format!("{pp}.key_proj.weight"), backend)?;
    let value_proj = load_st_matrix(st, &format!("{pp}.value_proj.weight"), backend)?;
    let norm_key = load_st_norm(st, &format!("{pp}.norm_key.weight"), true)?;
    let norm_query = load_st_norm(st, &format!("{pp}.norm_query.weight"), true)?;
    let norm_conv = load_st_norm(st, &format!("{pp}.norm_conv.weight"), true)?;
    let conv1d_weight = load_st_f32(st, &format!("{pp}.conv1d.weight"))?;

    Ok(PleLayer {
        ngram_embedding,
        layer_multipliers,
        head_vocab_sizes,
        head_offsets,
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv1d_weight,
    })
}

fn load_st_dense_mlp(
    st: &SafeTensors,
    mp: &str,
    backend: &Backend,
) -> Result<DenseMlpLayer> {
    Ok(DenseMlpLayer {
        gate_proj: load_st_matrix(st, &format!("{mp}.gate_proj.weight"), backend)?,
        up_proj: load_st_matrix(st, &format!("{mp}.up_proj.weight"), backend)?,
        down_proj: load_st_matrix(st, &format!("{mp}.down_proj.weight"), backend)?,
    })
}

fn pack_f32_slices_to_weights(
    num_experts: usize,
    out_f: usize,
    in_f: usize,
    data: &[f32],
    backend: &Backend,
) -> Result<Vec<WeightMatrix>> {
    let raw: &[u8] = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
    };
    WeightMatrix::from_quantized_packed_slices(
        num_experts,
        out_f,
        in_f,
        GgmlType::F32,
        raw,
        backend,
    )
}

fn load_st_moe(
    st: &SafeTensors,
    mp: &str,
    cfg: &QwenConfig,
    backend: &Backend,
    expert_backend: &Backend,
) -> Result<MoeMlpLayer> {
    let router = load_st_matrix(st, &format!("{mp}.gate.weight"), backend)?;
    let packed_gu_name = format!("{mp}.experts.gate_up_proj");
    let packed_dn_name = format!("{mp}.experts.down_proj");

    let (gate_up, down_exps) = if st.contains(&packed_gu_name) {
        let (gu_shape, gu_data) = st.load_f32(&packed_gu_name)?;
        let (dn_shape, dn_data) = st.load_f32(&packed_dn_name)?;
        let gu = pack_f32_slices_to_weights(
            gu_shape[0],
            gu_shape[1],
            gu_shape[2],
            &gu_data,
            expert_backend,
        )?;
        let dn = pack_f32_slices_to_weights(
            dn_shape[0],
            dn_shape[1],
            dn_shape[2],
            &dn_data,
            expert_backend,
        )?;
        (ExpertGateUp::Packed(gu), dn)
    } else {
        // Per-expert SafeTensors (e.g. Qwen3-MoE / Qwen2-MoE): pack into contiguous gate_up + down
        // buffers so GPU-resident MoE kernels work identically across all MoE architectures!
        let ne = cfg.num_experts;
        let inter = cfg.moe_intermediate_size;
        let hidden = cfg.hidden_size;
        let mut gu_all = Vec::with_capacity(ne * 2 * inter * hidden);
        let mut dn_all = Vec::with_capacity(ne * hidden * inter);
        for e in 0..ne {
            let (_, g) = st.load_f32(&format!("{mp}.experts.{e}.gate_proj.weight"))?;
            let (_, u) = st.load_f32(&format!("{mp}.experts.{e}.up_proj.weight"))?;
            let (_, d) = st.load_f32(&format!("{mp}.experts.{e}.down_proj.weight"))?;
            gu_all.extend_from_slice(&g);
            gu_all.extend_from_slice(&u);
            dn_all.extend_from_slice(&d);
        }
        let gu = pack_f32_slices_to_weights(ne, 2 * inter, hidden, &gu_all, expert_backend)?;
        let dn = pack_f32_slices_to_weights(ne, hidden, inter, &dn_all, expert_backend)?;
        (ExpertGateUp::Packed(gu), dn)
    };

    let shared_prefix = format!("{mp}.shared_expert");
    let shared_expert = if st.contains(&format!("{shared_prefix}.gate_proj.weight")) {
        Some(load_st_dense_mlp(st, &shared_prefix, backend)?)
    } else {
        None
    };
    let shared_gate_name = format!("{mp}.shared_expert_gate.weight");
    let shared_expert_gate = if st.contains(&shared_gate_name) {
        Some(load_st_matrix(st, &shared_gate_name, backend)?)
    } else {
        None
    };

    Ok(MoeMlpLayer {
        router,
        gate_up,
        down_exps,
        shared_expert,
        shared_expert_gate,
    })
}

fn load_from_safetensors(
    st: &SafeTensors,
    cfg: QwenConfig,
    backend: Backend,
    opts: LoadOptions,
) -> Result<QwenModel> {
    let p = detect_text_prefix(st);
    let zc = cfg.zero_centered_rmsnorm;
    let cpu_offload_backend = Backend::Cpu { num_threads: 1 };
    let mut offloaded_moe_layers = 0usize;
    let mut total_moe_layers = 0usize;

    let emb_name = format!("{p}.embed_tokens.weight");
    let (emb_shape, emb_data) = st.load_f32(&emb_name)?;
    let embed_tokens = EmbeddingTable::from_f32(emb_data, emb_shape[0], emb_shape[1]);

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{p}.layers.{l}");
        let lt = cfg.layer_types[l];

        let (input_layernorm, post_attention_layernorm, attn_hc, mlp_hc) =
            if cfg.has_hyper_connections() {
                (
                    None,
                    None,
                    Some(load_st_hc(
                        st,
                        &format!("{lp}.attn_hyper_connection"),
                        true,
                        &backend,
                    )?),
                    Some(load_st_hc(
                        st,
                        &format!("{lp}.mlp_hyper_connection"),
                        true,
                        &backend,
                    )?),
                )
            } else {
                (
                    Some(GpuVec::new(
                        load_st_norm(st, &format!("{lp}.input_layernorm.weight"), zc)?,
                        &backend,
                    )?),
                    Some(GpuVec::new(
                        load_st_norm(st, &format!("{lp}.post_attention_layernorm.weight"), zc)?,
                        &backend,
                    )?),
                    None,
                    None,
                )
            };

        let ple = if let Some(ple_idx) = cfg.ple_layer_index(l) {
            Some(load_st_ple(st, &lp, &cfg, ple_idx, &backend)?)
        } else {
            None
        };

        let mixer = match lt {
            LayerType::LinearAttention => {
                let ap = format!("{lp}.linear_attn");
                let in_proj_qkv = load_st_matrix(st, &format!("{ap}.in_proj_qkv.weight"), &backend)?;
                let in_proj_z = load_st_matrix(st, &format!("{ap}.in_proj_z.weight"), &backend)?;
                let in_proj_b = load_st_matrix(st, &format!("{ap}.in_proj_b.weight"), &backend)?;
                let in_proj_a = load_st_matrix(st, &format!("{ap}.in_proj_a.weight"), &backend)?;
                let conv1d_weight = load_st_f32(st, &format!("{ap}.conv1d.weight"))?;
                let dt_bias = load_st_f32(st, &format!("{ap}.dt_bias"))?;
                let a_log = load_st_f32(st, &format!("{ap}.A_log"))?;
                // Note: RMSNormGated uses 1-centered weight (NOT +1 shifted)
                let norm_weight = load_st_f32(st, &format!("{ap}.norm.weight"))?;
                let out_proj = load_st_matrix(st, &format!("{ap}.out_proj.weight"), &backend)?;
                TokenMixer::LinearAttn(LinearAttnLayer {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv1d_weight,
                    dt_bias,
                    a_log,
                    norm_weight,
                    out_proj,
                })
            }
            LayerType::FullAttention | LayerType::IndexedAttention => {
                let ap = format!("{lp}.self_attn");
                let q_proj = load_st_matrix(st, &format!("{ap}.q_proj.weight"), &backend)?;
                let k_proj = load_st_matrix(st, &format!("{ap}.k_proj.weight"), &backend)?;
                let v_proj = load_st_matrix(st, &format!("{ap}.v_proj.weight"), &backend)?;
                let o_proj = load_st_matrix(st, &format!("{ap}.o_proj.weight"), &backend)?;

                let q_bias = if st.contains(&format!("{ap}.q_proj.bias")) {
                    Some(GpuVec::new(
                        load_st_f32(st, &format!("{ap}.q_proj.bias"))?,
                        &backend,
                    )?)
                } else {
                    None
                };
                let k_bias = if st.contains(&format!("{ap}.k_proj.bias")) {
                    Some(GpuVec::new(
                        load_st_f32(st, &format!("{ap}.k_proj.bias"))?,
                        &backend,
                    )?)
                } else {
                    None
                };
                let v_bias = if st.contains(&format!("{ap}.v_proj.bias")) {
                    Some(GpuVec::new(
                        load_st_f32(st, &format!("{ap}.v_proj.bias"))?,
                        &backend,
                    )?)
                } else {
                    None
                };

                let q_norm = if st.contains(&format!("{ap}.q_norm.weight")) {
                    Some(GpuVec::new(
                        load_st_norm(st, &format!("{ap}.q_norm.weight"), zc)?,
                        &backend,
                    )?)
                } else {
                    None
                };
                let k_norm = if st.contains(&format!("{ap}.k_norm.weight")) {
                    Some(GpuVec::new(
                        load_st_norm(st, &format!("{ap}.k_norm.weight"), zc)?,
                        &backend,
                    )?)
                } else {
                    None
                };

                let indexer = if lt == LayerType::IndexedAttention && cfg.has_qsa() {
                    let ip = format!("{ap}.indexer");
                    Some(QsaIndexerLayer {
                        index_qk_proj: load_st_matrix(
                            st,
                            &format!("{ip}.index_qk_proj.weight"),
                            &backend,
                        )?,
                        q_layernorm: load_st_norm(st, &format!("{ip}.q_layernorm.weight"), true)?,
                        k_layernorm: load_st_norm(st, &format!("{ip}.k_layernorm.weight"), true)?,
                    })
                } else {
                    None
                };

                TokenMixer::FullAttn(FullAttnLayer {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    indexer,
                })
            }
        };

        let mp = format!("{lp}.mlp");
        let ffn = if cfg.is_moe_layer(l) {
            total_moe_layers += 1;
            let est_bytes = cfg.num_experts * 3 * cfg.moe_intermediate_size * cfg.hidden_size * 4;
            let offload = backend.is_gpu()
                && (opts.cpu_moe
                    || opts
                        .n_cpu_moe
                        .is_some_and(|n| l >= cfg.num_hidden_layers.saturating_sub(n))
                    || (opts.auto_vram_offload
                        && backend.free_vram_bytes().is_some_and(|free| {
                            free < est_bytes.saturating_add(AUTO_OFFLOAD_VRAM_RESERVE_BYTES)
                        })));
            let exp_be = if offload {
                offloaded_moe_layers += 1;
                &cpu_offload_backend
            } else {
                &backend
            };
            FeedForward::Moe(load_st_moe(st, &mp, &cfg, &backend, exp_be)?)
        } else {
            FeedForward::Dense(load_st_dense_mlp(st, &mp, &backend)?)
        };

        layers.push(DecoderLayer {
            input_layernorm,
            post_attention_layernorm,
            attn_hc,
            mlp_hc,
            ple,
            mixer,
            ffn,
        });
    }
    if offloaded_moe_layers > 0 {
        eprintln!(
            "Offloaded {offloaded_moe_layers}/{total_moe_layers} MoE expert layers to CPU RAM"
        );
    }

    let (final_norm, final_hc_mixer) = if cfg.has_hyper_connections() {
        (
            None,
            Some(load_st_hc(
                st,
                &format!("{p}.hyper_connection_mixer"),
                false,
                &backend,
            )?),
        )
    } else {
        (
            Some(GpuVec::new(
                load_st_norm(st, &format!("{p}.norm.weight"), zc)?,
                &backend,
            )?),
            None,
        )
    };

    let lm_head = if cfg.tie_word_embeddings || !st.contains("lm_head.weight") {
        embed_tokens.to_shared_weight_matrix(&backend)?
    } else {
        load_st_matrix(st, "lm_head.weight", &backend)?
    };

    let inv_freq = GpuVec::new(build_inv_freq(&cfg), &backend)?;

    // Optional Vision Encoder (Qwen3.5 / Qwen4 multimodal)
    let vision = if let Some(vcfg) = cfg.vision_config.clone() {
        if st.contains("model.visual.patch_embed.proj.weight")
            || st.contains("visual.patch_embed.proj.weight")
        {
            Some(QwenVisionModel::load_safetensors(st, vcfg, &backend)?)
        } else {
            None
        }
    } else {
        None
    };

    // Optional Multi-Token Prediction (MTP) drafter (`mtp.*`)
    let mtp = if st.contains("mtp.fc.weight") {
        Some(load_st_mtp(st, &cfg, &backend)?)
    } else {
        None
    };

    Ok(QwenModel {
        config: cfg,
        backend,
        embed_tokens,
        layers,
        final_norm,
        final_hc_mixer,
        lm_head,
        inv_freq,
        vision,
        mtp,
    })
}

// ============================================================================
// GGUF Loader (Quantized Qwen2.5, Qwen3, Qwen3-MoE)
// ============================================================================

fn load_gguf_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let (_, data) = gguf.load_f32(name)?;
    Ok(data)
}

fn load_gguf_matrix(gguf: &GgufFile, name: &str, backend: &Backend) -> Result<WeightMatrix> {
    let (info, shared) = gguf.tensor_shared(name)?;
    let in_f = *info
        .dims
        .first()
        .ok_or_else(|| Error::Gguf(format!("empty dims for GGUF matrix '{name}'")))?;
    let out_f = info.dims.get(1).copied().unwrap_or(1);
    if info.ggml_type == GgmlType::F32 {
        let data = load_gguf_f32(gguf, name)?;
        WeightMatrix::new(out_f, in_f, data, backend)
    } else {
        WeightMatrix::from_shared_quantized(out_f, in_f, info.ggml_type, shared, backend)
    }
}

fn load_gguf_3d_slices(gguf: &GgufFile, name: &str, backend: &Backend) -> Result<Vec<WeightMatrix>> {
    let (info, shared) = gguf.tensor_shared(name)?;
    if info.dims.len() != 3 {
        return Err(Error::Gguf(format!(
            "expected 3D tensor for '{name}', got dims {:?}",
            info.dims
        )));
    }
    let in_f = info.dims[0] as usize;
    let out_f = info.dims[1] as usize;
    let num_slices = info.dims[2] as usize;
    WeightMatrix::from_shared_quantized_packed_slices(
        num_slices,
        out_f,
        in_f,
        info.ggml_type,
        shared,
        backend,
    )
}

fn load_from_gguf(
    gguf: &GgufFile,
    cfg: QwenConfig,
    backend: Backend,
    opts: LoadOptions,
) -> Result<QwenModel> {
    let (emb_info, emb_shared) = gguf.tensor_shared("token_embd.weight")?;
    let emb_dim = emb_info.dims[0] as usize;
    let emb_vocab = emb_info.dims[1] as usize;
    let embed_tokens = if emb_info.ggml_type == GgmlType::F32 {
        EmbeddingTable::from_f32(load_gguf_f32(gguf, "token_embd.weight")?, emb_vocab, emb_dim)
    } else {
        EmbeddingTable::from_quantized(emb_shared, emb_info.ggml_type, emb_vocab, emb_dim)
    };

    let cpu_offload_backend = Backend::Cpu { num_threads: 1 };
    let mut offloaded_moe_layers = 0usize;
    let mut total_moe_layers = 0usize;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("blk.{l}");
        let input_layernorm = Some(GpuVec::new(
            load_gguf_f32(gguf, &format!("{lp}.attn_norm.weight"))?,
            &backend,
        )?);
        let post_norm_name = if gguf.contains(&format!("{lp}.ffn_norm.weight")) {
            format!("{lp}.ffn_norm.weight")
        } else {
            format!("{lp}.post_attention_norm.weight")
        };
        let post_attention_layernorm = Some(GpuVec::new(
            load_gguf_f32(gguf, &post_norm_name)?,
            &backend,
        )?);

        let mixer = match cfg.layer_types[l] {
            LayerType::LinearAttention => {
                let in_proj_qkv =
                    load_gguf_matrix(gguf, &format!("{lp}.attn_qkv.weight"), &backend)?;
                let in_proj_z =
                    load_gguf_matrix(gguf, &format!("{lp}.attn_gate.weight"), &backend)?;
                let in_proj_b =
                    load_gguf_matrix(gguf, &format!("{lp}.ssm_beta.weight"), &backend)?;
                let in_proj_a =
                    load_gguf_matrix(gguf, &format!("{lp}.ssm_alpha.weight"), &backend)?;
                let conv1d_weight = load_gguf_f32(gguf, &format!("{lp}.ssm_conv1d.weight"))?;
                let dt_bias = load_gguf_f32(gguf, &format!("{lp}.ssm_dt.bias"))?;
                // llama.cpp convert_hf_to_gguf.py stores `ssm_a = -exp(A_log)`; recover `A_log`.
                let a_log = load_gguf_f32(gguf, &format!("{lp}.ssm_a"))?
                    .into_iter()
                    .map(|v| (-v).max(1e-30).ln())
                    .collect();
                let norm_weight = load_gguf_f32(gguf, &format!("{lp}.ssm_norm.weight"))?;
                let out_proj =
                    load_gguf_matrix(gguf, &format!("{lp}.ssm_out.weight"), &backend)?;
                TokenMixer::LinearAttn(LinearAttnLayer {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv1d_weight,
                    dt_bias,
                    a_log,
                    norm_weight,
                    out_proj,
                })
            }
            LayerType::FullAttention | LayerType::IndexedAttention => {
                let q_proj = load_gguf_matrix(gguf, &format!("{lp}.attn_q.weight"), &backend)?;
                let k_proj = load_gguf_matrix(gguf, &format!("{lp}.attn_k.weight"), &backend)?;
                let v_proj = load_gguf_matrix(gguf, &format!("{lp}.attn_v.weight"), &backend)?;
                let o_proj =
                    load_gguf_matrix(gguf, &format!("{lp}.attn_output.weight"), &backend)?;

                let q_bias = if gguf.contains(&format!("{lp}.attn_q.bias")) {
                    Some(GpuVec::new(
                        load_gguf_f32(gguf, &format!("{lp}.attn_q.bias"))?,
                        &backend,
                    )?)
                } else {
                    None
                };
                let k_bias = if gguf.contains(&format!("{lp}.attn_k.bias")) {
                    Some(GpuVec::new(
                        load_gguf_f32(gguf, &format!("{lp}.attn_k.bias"))?,
                        &backend,
                    )?)
                } else {
                    None
                };
                let v_bias = if gguf.contains(&format!("{lp}.attn_v.bias")) {
                    Some(GpuVec::new(
                        load_gguf_f32(gguf, &format!("{lp}.attn_v.bias"))?,
                        &backend,
                    )?)
                } else {
                    None
                };

                let q_norm = if gguf.contains(&format!("{lp}.attn_q_norm.weight")) {
                    Some(GpuVec::new(
                        load_gguf_f32(gguf, &format!("{lp}.attn_q_norm.weight"))?,
                        &backend,
                    )?)
                } else {
                    None
                };
                let k_norm = if gguf.contains(&format!("{lp}.attn_k_norm.weight")) {
                    Some(GpuVec::new(
                        load_gguf_f32(gguf, &format!("{lp}.attn_k_norm.weight"))?,
                        &backend,
                    )?)
                } else {
                    None
                };

                TokenMixer::FullAttn(FullAttnLayer {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    indexer: None,
                })
            }
        };

        let ffn = if cfg.is_moe_layer(l) && gguf.contains(&format!("{lp}.ffn_gate_inp.weight")) {
            total_moe_layers += 1;
            let router = load_gguf_matrix(gguf, &format!("{lp}.ffn_gate_inp.weight"), &backend)?;
            let gu_name = format!("{lp}.ffn_gate_up_exps.weight");
            let g_name = format!("{lp}.ffn_gate_exps.weight");
            let u_name = format!("{lp}.ffn_up_exps.weight");
            let dn_name = format!("{lp}.ffn_down_exps.weight");
            let mut moe_bytes = gguf
                .tensors
                .get(&dn_name)
                .map(|t| t.byte_size())
                .unwrap_or(0);
            if let Some(t) = gguf.tensors.get(&gu_name) {
                moe_bytes = moe_bytes.saturating_add(t.byte_size());
            } else {
                moe_bytes = moe_bytes
                    .saturating_add(gguf.tensors.get(&g_name).map(|t| t.byte_size()).unwrap_or(0))
                    .saturating_add(gguf.tensors.get(&u_name).map(|t| t.byte_size()).unwrap_or(0));
            }
            let offload = backend.is_gpu()
                && (opts.cpu_moe
                    || opts
                        .n_cpu_moe
                        .is_some_and(|n| l >= cfg.num_hidden_layers.saturating_sub(n))
                    || (opts.auto_vram_offload
                        && backend.free_vram_bytes().is_some_and(|free| {
                            free < moe_bytes.saturating_add(AUTO_OFFLOAD_VRAM_RESERVE_BYTES)
                        })));
            let exp_be = if offload {
                offloaded_moe_layers += 1;
                &cpu_offload_backend
            } else {
                &backend
            };
            let gate_up = if gguf.contains(&gu_name) {
                ExpertGateUp::Packed(load_gguf_3d_slices(gguf, &gu_name, exp_be)?)
            } else {
                let gate = load_gguf_3d_slices(gguf, &g_name, exp_be)?;
                let up = load_gguf_3d_slices(gguf, &u_name, exp_be)?;
                ExpertGateUp::Separate { gate, up }
            };
            let down_exps = load_gguf_3d_slices(gguf, &dn_name, exp_be)?;
            let shared_expert = if gguf.contains(&format!("{lp}.ffn_gate_shexp.weight")) {
                Some(DenseMlpLayer {
                    gate_proj: load_gguf_matrix(
                        gguf,
                        &format!("{lp}.ffn_gate_shexp.weight"),
                        &backend,
                    )?,
                    up_proj: load_gguf_matrix(
                        gguf,
                        &format!("{lp}.ffn_up_shexp.weight"),
                        &backend,
                    )?,
                    down_proj: load_gguf_matrix(
                        gguf,
                        &format!("{lp}.ffn_down_shexp.weight"),
                        &backend,
                    )?,
                })
            } else {
                None
            };
            let shared_expert_gate = if gguf.contains(&format!("{lp}.ffn_gate_inp_shexp.weight")) {
                Some(load_gguf_matrix(
                    gguf,
                    &format!("{lp}.ffn_gate_inp_shexp.weight"),
                    &backend,
                )?)
            } else {
                None
            };
            FeedForward::Moe(MoeMlpLayer {
                router,
                gate_up,
                down_exps,
                shared_expert,
                shared_expert_gate,
            })
        } else {
            FeedForward::Dense(DenseMlpLayer {
                gate_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_gate.weight"), &backend)?,
                up_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_up.weight"), &backend)?,
                down_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_down.weight"), &backend)?,
            })
        };

        layers.push(DecoderLayer {
            input_layernorm,
            post_attention_layernorm,
            attn_hc: None,
            mlp_hc: None,
            ple: None,
            mixer,
            ffn,
        });
    }
    if offloaded_moe_layers > 0 {
        eprintln!(
            "Offloaded {offloaded_moe_layers}/{total_moe_layers} MoE expert layers to CPU RAM (zero-copy mmap)"
        );
    }

    let final_norm = Some(GpuVec::new(
        load_gguf_f32(gguf, "output_norm.weight")?,
        &backend,
    )?);
    let lm_head = if gguf.contains("output.weight") {
        load_gguf_matrix(gguf, "output.weight", &backend)?
    } else {
        embed_tokens.to_shared_weight_matrix(&backend)?
    };
    let inv_freq = GpuVec::new(build_inv_freq(&cfg), &backend)?;

    Ok(QwenModel {
        config: cfg,
        backend,
        embed_tokens,
        layers,
        final_norm,
        final_hc_mixer: None,
        lm_head,
        inv_freq,
        vision: None,
        mtp: None,
    })
}

fn load_st_mtp(
    st: &SafeTensors,
    cfg: &QwenConfig,
    backend: &Backend,
) -> Result<QwenMtpDrafter> {
    let zc = cfg.zero_centered_rmsnorm;
    let pre_fc_norm_embedding = load_st_norm(st, "mtp.pre_fc_norm_embedding.weight", zc)?;
    let pre_fc_norm_hidden = load_st_norm(st, "mtp.pre_fc_norm_hidden.weight", zc)?;
    let fc = load_st_matrix(st, "mtp.fc.weight", backend)?;
    let norm = load_st_norm(st, "mtp.norm.weight", zc)?;
    let mut mtp_layers = Vec::new();
    let mut l = 0usize;
    while st.contains(&format!("mtp.layers.{l}.input_layernorm.weight")) {
        let lp = format!("mtp.layers.{l}");
        let input_layernorm = Some(GpuVec::new(
            load_st_norm(st, &format!("{lp}.input_layernorm.weight"), zc)?,
            backend,
        )?);
        let post_attention_layernorm = Some(GpuVec::new(
            load_st_norm(st, &format!("{lp}.post_attention_layernorm.weight"), zc)?,
            backend,
        )?);
        let ap = format!("{lp}.self_attn");
        let q_proj = load_st_matrix(st, &format!("{ap}.q_proj.weight"), backend)?;
        let k_proj = load_st_matrix(st, &format!("{ap}.k_proj.weight"), backend)?;
        let v_proj = load_st_matrix(st, &format!("{ap}.v_proj.weight"), backend)?;
        let o_proj = load_st_matrix(st, &format!("{ap}.o_proj.weight"), backend)?;
        let q_norm = if st.contains(&format!("{ap}.q_norm.weight")) {
            Some(GpuVec::new(
                load_st_norm(st, &format!("{ap}.q_norm.weight"), zc)?,
                backend,
            )?)
        } else {
            None
        };
        let k_norm = if st.contains(&format!("{ap}.k_norm.weight")) {
            Some(GpuVec::new(
                load_st_norm(st, &format!("{ap}.k_norm.weight"), zc)?,
                backend,
            )?)
        } else {
            None
        };
        let mixer = TokenMixer::FullAttn(FullAttnLayer {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm,
            k_norm,
            indexer: None,
        });
        let mp = format!("{lp}.mlp");
        let ffn = if st.contains(&format!("{mp}.gate.weight")) {
            FeedForward::Moe(load_st_moe(st, &mp, cfg, backend, backend)?)
        } else {
            FeedForward::Dense(load_st_dense_mlp(st, &mp, backend)?)
        };
        mtp_layers.push(DecoderLayer {
            input_layernorm,
            post_attention_layernorm,
            attn_hc: None,
            mlp_hc: None,
            ple: None,
            mixer,
            ffn,
        });
        l += 1;
    }
    Ok(QwenMtpDrafter {
        pre_fc_norm_embedding,
        pre_fc_norm_hidden,
        fc,
        layers: mtp_layers,
        norm,
    })
}

fn load_gguf_mtp(
    gguf: &GgufFile,
    cfg: &QwenConfig,
    backend: &Backend,
) -> Result<QwenMtpDrafter> {
    let pre_fc_norm_embedding = load_gguf_f32(gguf, "mtp.pre_fc_norm_embedding.weight")?;
    let pre_fc_norm_hidden = load_gguf_f32(gguf, "mtp.pre_fc_norm_hidden.weight")?;
    let fc = load_gguf_matrix(gguf, "mtp.fc.weight", backend)?;
    let norm = load_gguf_f32(gguf, "mtp.norm.weight")?;
    let mut mtp_layers = Vec::new();
    let mut l = 0usize;
    while gguf.contains(&format!("mtp.blk.{l}.attn_norm.weight")) {
        let lp = format!("mtp.blk.{l}");
        let input_layernorm = Some(GpuVec::new(
            load_gguf_f32(gguf, &format!("{lp}.attn_norm.weight"))?,
            backend,
        )?);
        let post_norm_name = if gguf.contains(&format!("{lp}.ffn_norm.weight")) {
            format!("{lp}.ffn_norm.weight")
        } else {
            format!("{lp}.post_attention_norm.weight")
        };
        let post_attention_layernorm = Some(GpuVec::new(
            load_gguf_f32(gguf, &post_norm_name)?,
            backend,
        )?);
        let q_proj = load_gguf_matrix(gguf, &format!("{lp}.attn_q.weight"), backend)?;
        let k_proj = load_gguf_matrix(gguf, &format!("{lp}.attn_k.weight"), backend)?;
        let v_proj = load_gguf_matrix(gguf, &format!("{lp}.attn_v.weight"), backend)?;
        let o_proj = load_gguf_matrix(gguf, &format!("{lp}.attn_output.weight"), backend)?;
        let q_norm = if gguf.contains(&format!("{lp}.attn_q_norm.weight")) {
            Some(GpuVec::new(
                load_gguf_f32(gguf, &format!("{lp}.attn_q_norm.weight"))?,
                backend,
            )?)
        } else {
            None
        };
        let k_norm = if gguf.contains(&format!("{lp}.attn_k_norm.weight")) {
            Some(GpuVec::new(
                load_gguf_f32(gguf, &format!("{lp}.attn_k_norm.weight"))?,
                backend,
            )?)
        } else {
            None
        };
        let mixer = TokenMixer::FullAttn(FullAttnLayer {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm,
            k_norm,
            indexer: None,
        });
        let ffn = if gguf.contains(&format!("{lp}.ffn_gate_inp.weight")) {
            let router = load_gguf_matrix(gguf, &format!("{lp}.ffn_gate_inp.weight"), backend)?;
            let gate_up = if gguf.contains(&format!("{lp}.ffn_gate_up_exps.weight")) {
                ExpertGateUp::Packed(load_gguf_3d_slices(
                    gguf,
                    &format!("{lp}.ffn_gate_up_exps.weight"),
                    backend,
                )?)
            } else {
                ExpertGateUp::Separate {
                    gate: load_gguf_3d_slices(gguf, &format!("{lp}.ffn_gate_exps.weight"), backend)?,
                    up: load_gguf_3d_slices(gguf, &format!("{lp}.ffn_up_exps.weight"), backend)?,
                }
            };
            let down_exps =
                load_gguf_3d_slices(gguf, &format!("{lp}.ffn_down_exps.weight"), backend)?;
            let _ = cfg;
            FeedForward::Moe(MoeMlpLayer {
                router,
                gate_up,
                down_exps,
                shared_expert: None,
                shared_expert_gate: None,
            })
        } else {
            FeedForward::Dense(DenseMlpLayer {
                gate_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_gate.weight"), backend)?,
                up_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_up.weight"), backend)?,
                down_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_down.weight"), backend)?,
            })
        };
        mtp_layers.push(DecoderLayer {
            input_layernorm,
            post_attention_layernorm,
            attn_hc: None,
            mlp_hc: None,
            ple: None,
            mixer,
            ffn,
        });
        l += 1;
    }
    Ok(QwenMtpDrafter {
        pre_fc_norm_embedding,
        pre_fc_norm_hidden,
        fc,
        layers: mtp_layers,
        norm,
    })
}

impl QwenModel {
    /// Load a sidecar multimodal vision projector (`--mmproj`) from either a `llama.cpp`
    /// `mmproj-*.gguf` file, a single `.safetensors` file, or a SafeTensors directory.
    pub fn load_mmproj(&mut self, path: &Path) -> Result<()> {
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            let gguf = GgufFile::open(path)?;
            let vis = QwenVisionModel::load_gguf(&gguf, &self.backend)?;
            self.config.vision_config = Some(vis.config.clone());
            self.vision = Some(vis);
            Ok(())
        } else if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("safetensors")
        {
            let st = SafeTensors::load_files(&[path.to_path_buf()])?;
            let vcfg = self.config.vision_config.clone().ok_or_else(|| {
                Error::Config(
                    "vision_config missing from main config.json when loading single .safetensors mmproj"
                        .into(),
                )
            })?;
            self.vision = Some(QwenVisionModel::load_safetensors(&st, vcfg, &self.backend)?);
            Ok(())
        } else if path.is_dir() {
            let st = SafeTensors::load_dir(path)?;
            let vcfg = if path.join("config.json").exists() {
                QwenConfig::from_dir(path)?
                    .vision_config
                    .or_else(|| self.config.vision_config.clone())
            } else {
                self.config.vision_config.clone()
            }
            .ok_or_else(|| Error::Config("missing vision_config for --mmproj directory".into()))?;
            self.config.vision_config = Some(vcfg.clone());
            self.vision = Some(QwenVisionModel::load_safetensors(&st, vcfg, &self.backend)?);
            Ok(())
        } else {
            Err(Error::Model(format!(
                "--mmproj '{}' must be a .gguf file, .safetensors file, or directory",
                path.display()
            )))
        }
    }

    /// Load a sidecar MTP drafter (`--mtp-model`) from a `.gguf` file, `.safetensors` file,
    /// or SafeTensors directory.
    pub fn load_mtp(&mut self, path: &Path) -> Result<()> {
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            let gguf = GgufFile::open(path)?;
            self.mtp = Some(load_gguf_mtp(&gguf, &self.config, &self.backend)?);
            Ok(())
        } else if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("safetensors")
        {
            let st = SafeTensors::load_files(&[path.to_path_buf()])?;
            self.mtp = Some(load_st_mtp(&st, &self.config, &self.backend)?);
            Ok(())
        } else if path.is_dir() {
            let st = SafeTensors::load_dir(path)?;
            self.mtp = Some(load_st_mtp(&st, &self.config, &self.backend)?);
            Ok(())
        } else {
            Err(Error::Model(format!(
                "--mtp-model '{}' must be a .gguf file, .safetensors file, or directory",
                path.display()
            )))
        }
    }
}
