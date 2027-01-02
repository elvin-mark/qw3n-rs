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
    HyperConnectionLayer, LinearAttnLayer, MoeMlpLayer, PleLayer, QsaIndexerLayer, QsaIndexerProj,
    QwenModel, TokenMixer,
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
    let hc_norm = GpuVec::new(
        load_st_norm(st, &format!("{prefix}.hc_norm.weight"), true)?,
        backend,
    )?;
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
        embedding_scale: 1.0,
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
                let conv1d_weight = GpuVec::new(
                    load_st_f32(st, &format!("{ap}.conv1d.weight"))?,
                    &backend,
                )?;
                let dt_bias = GpuVec::new(load_st_f32(st, &format!("{ap}.dt_bias"))?, &backend)?;
                let a_log = GpuVec::new(load_st_f32(st, &format!("{ap}.A_log"))?, &backend)?;
                // Note: RMSNormGated uses 1-centered weight (NOT +1 shifted)
                let norm_weight =
                    GpuVec::new(load_st_f32(st, &format!("{ap}.norm.weight"))?, &backend)?;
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
                        proj: QsaIndexerProj::Packed(load_st_matrix(
                            st,
                            &format!("{ip}.index_qk_proj.weight"),
                            &backend,
                        )?),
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
// GGUF Loader (Quantized Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5, Qwen4)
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

/// Split a merged 2D GGML tensor `[in_f, rows_a + rows_b]` along its row dimension into two
/// zero-copy `WeightMatrix` slices `[rows_a, in_f]` and `[rows_b, in_f]`.
fn load_gguf_matrix_split_rows(
    gguf: &GgufFile,
    name: &str,
    rows_a: usize,
    rows_b: usize,
    backend: &Backend,
) -> Result<(WeightMatrix, WeightMatrix)> {
    let (info, shared) = gguf.tensor_shared(name)?;
    let in_f = *info
        .dims
        .first()
        .ok_or_else(|| Error::Gguf(format!("empty dims for GGUF matrix '{name}'")))?;
    let out_f = info.dims.get(1).copied().unwrap_or(1);
    if out_f != rows_a + rows_b {
        return Err(Error::Gguf(format!(
            "merged GGUF matrix '{name}' has {out_f} rows, expected {rows_a} + {rows_b} = {}",
            rows_a + rows_b
        )));
    }
    if info.ggml_type == GgmlType::F32 {
        let data = load_gguf_f32(gguf, name)?;
        let split = rows_a * in_f;
        let a = WeightMatrix::new(rows_a, in_f, data[..split].to_vec(), backend)?;
        let b = WeightMatrix::new(rows_b, in_f, data[split..].to_vec(), backend)?;
        Ok((a, b))
    } else {
        let row_bytes = info.ggml_type.row_bytes(in_f);
        let bytes_a = rows_a * row_bytes;
        let bytes_total = (rows_a + rows_b) * row_bytes;
        let shared_a = shared.slice(0..bytes_a);
        let shared_b = shared.slice(bytes_a..bytes_total);
        let a = WeightMatrix::from_shared_quantized(rows_a, in_f, info.ggml_type, shared_a, backend)?;
        let b = WeightMatrix::from_shared_quantized(rows_b, in_f, info.ggml_type, shared_b, backend)?;
        Ok((a, b))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_gguf_hc(
    gguf: &GgufFile,
    norm_name: &str,
    up_name: &str,
    down_inject_name: Option<&str>,
    down_name: &str,
    inject_name: Option<&str>,
    hc_lowrank: usize,
    hc_count: usize,
    backend: &Backend,
) -> Result<HyperConnectionLayer> {
    // llama.cpp GGUF converter already folds `(1 + w)` into HC RMSNorm weights.
    let hc_norm = GpuVec::new(load_gguf_f32(gguf, norm_name)?, backend)?;
    let input_mix_weight_up = load_gguf_matrix(gguf, up_name, backend)?;
    let (input_mix_weight_down, block_inject_weight) =
        if let Some(di_name) = down_inject_name.filter(|n| gguf.contains(n)) {
            let (down, inject) =
                load_gguf_matrix_split_rows(gguf, di_name, hc_lowrank, hc_count, backend)?;
            (down, Some(inject))
        } else {
            let down = load_gguf_matrix(gguf, down_name, backend)?;
            let inject = if let Some(inj_name) = inject_name {
                Some(load_gguf_matrix(gguf, inj_name, backend)?)
            } else {
                None
            };
            (down, inject)
        };
    Ok(HyperConnectionLayer {
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
        block_inject_weight,
    })
}

fn load_gguf_ple(
    gguf: &GgufFile,
    lp: &str,
    cfg: &QwenConfig,
    ple_layer_index: usize,
    backend: &Backend,
) -> Result<PleLayer> {
    let arch_prefix = gguf
        .get_meta("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4exp");
    let ngram_heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;

    let layer_multipliers: Vec<i64> = gguf
        .get_meta(&format!("{arch_prefix}.ple.layer_multipliers"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| e.as_u64().map(|x| x as i64))
                .collect::<Vec<_>>()
        })
        .filter(|v| v.len() >= cfg.ngram_size)
        .unwrap_or_else(|| {
            build_ple_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed)
        });

    let meta_vocab_sizes: Option<Vec<i64>> = gguf
        .get_meta(&format!("{arch_prefix}.ple.head_vocab_sizes"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| e.as_u64().map(|x| x as i64))
                .collect::<Vec<_>>()
        })
        .filter(|v| v.len() >= ngram_heads);
    let meta_head_offsets: Option<Vec<i64>> = gguf
        .get_meta(&format!("{arch_prefix}.ple.head_offsets"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| e.as_u64().map(|x| x as i64))
                .collect::<Vec<_>>()
        })
        .filter(|v| v.len() >= ngram_heads);

    let (head_vocab_sizes, head_offsets) = match (meta_vocab_sizes, meta_head_offsets) {
        (Some(vs), Some(offs)) => (vs, offs),
        _ => {
            let mut vs = Vec::with_capacity(ngram_heads);
            let mut offs = Vec::with_capacity(ngram_heads);
            let mut total_vocab = 0usize;
            for h in 0..ngram_heads {
                let global_h = ple_layer_index * ngram_heads + h;
                let sz = find_nth_prime_after(cfg.ngram_vocab_size_base - 1, global_h + 1);
                vs.push(sz as i64);
                offs.push(total_vocab as i64);
                total_vocab += sz;
            }
            (vs, offs)
        }
    };

    // Keep the massive PLE n-gram table zero-copy CPU mmap (even for F32/BF16/F16/Q8_0/IQ4_NL).
    let (ple_info, ple_shared) = gguf.tensor_shared("per_layer_token_embd.weight")?;
    let ple_head_dim = *ple_info
        .dims
        .first()
        .ok_or_else(|| Error::Gguf("empty dims for 'per_layer_token_embd.weight'".into()))?;
    let ple_rows = ple_info.dims.get(1).copied().unwrap_or(1);
    let ngram_embedding =
        EmbeddingTable::from_quantized(ple_shared, ple_info.ggml_type, ple_rows, ple_head_dim);
    let embedding_scale = if gguf.contains("per_layer_token_embd.scale") {
        load_gguf_f32(gguf, "per_layer_token_embd.scale")?
            .first()
            .copied()
            .unwrap_or(1.0)
    } else {
        1.0
    };

    let key_proj = load_gguf_matrix(gguf, &format!("{lp}.ple_key.weight"), backend)?;
    let value_proj = load_gguf_matrix(gguf, &format!("{lp}.ple_value.weight"), backend)?;
    let norm_key = load_gguf_f32(gguf, &format!("{lp}.ple_norm_key.weight"))?;
    let norm_query = load_gguf_f32(gguf, &format!("{lp}.ple_norm_query.weight"))?;
    let norm_conv = load_gguf_f32(gguf, &format!("{lp}.ple_norm_conv.weight"))?;
    let conv1d_weight = load_gguf_f32(gguf, &format!("{lp}.ple_conv1d.weight"))?;

    Ok(PleLayer {
        ngram_embedding,
        embedding_scale,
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
        let lt = cfg.layer_types[l];

        let (input_layernorm, post_attention_layernorm, attn_hc, mlp_hc) =
            if cfg.has_hyper_connections() || gguf.contains(&format!("{lp}.hc_attn_norm.weight")) {
                let attn_hc = load_gguf_hc(
                    gguf,
                    &format!("{lp}.hc_attn_norm.weight"),
                    &format!("{lp}.hc_attn_up.weight"),
                    Some(&format!("{lp}.hc_attn_down_inject.weight")),
                    &format!("{lp}.hc_attn_down.weight"),
                    Some(&format!("{lp}.hc_attn_inject.weight")),
                    cfg.hc_lowrank,
                    cfg.hc_count,
                    &backend,
                )?;
                let mlp_hc = load_gguf_hc(
                    gguf,
                    &format!("{lp}.hc_ffn_norm.weight"),
                    &format!("{lp}.hc_ffn_up.weight"),
                    Some(&format!("{lp}.hc_ffn_down_inject.weight")),
                    &format!("{lp}.hc_ffn_down.weight"),
                    Some(&format!("{lp}.hc_ffn_inject.weight")),
                    cfg.hc_lowrank,
                    cfg.hc_count,
                    &backend,
                )?;
                (None, None, Some(attn_hc), Some(mlp_hc))
            } else {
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
                (input_layernorm, post_attention_layernorm, None, None)
            };

        let ple = if let Some(ple_idx) = cfg.ple_layer_index(l) {
            Some(load_gguf_ple(gguf, &lp, &cfg, ple_idx, &backend)?)
        } else {
            None
        };

        let mixer = match lt {
            LayerType::LinearAttention => {
                let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
                let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                let conv_dim = 2 * key_dim + value_dim;
                let qkv_gate_name = format!("{lp}.attn_qkv_gate.weight");
                let (in_proj_qkv, in_proj_z) = if gguf.contains(&qkv_gate_name) {
                    load_gguf_matrix_split_rows(gguf, &qkv_gate_name, conv_dim, value_dim, &backend)?
                } else {
                    (
                        load_gguf_matrix(gguf, &format!("{lp}.attn_qkv.weight"), &backend)?,
                        load_gguf_matrix(gguf, &format!("{lp}.attn_gate.weight"), &backend)?,
                    )
                };
                let ba_name = format!("{lp}.ssm_beta_alpha.weight");
                let (in_proj_b, in_proj_a) = if gguf.contains(&ba_name) {
                    load_gguf_matrix_split_rows(
                        gguf,
                        &ba_name,
                        cfg.linear_num_value_heads,
                        cfg.linear_num_value_heads,
                        &backend,
                    )?
                } else {
                    (
                        load_gguf_matrix(gguf, &format!("{lp}.ssm_beta.weight"), &backend)?,
                        load_gguf_matrix(gguf, &format!("{lp}.ssm_alpha.weight"), &backend)?,
                    )
                };
                let conv1d_weight = GpuVec::new(
                    load_gguf_f32(gguf, &format!("{lp}.ssm_conv1d.weight"))?,
                    &backend,
                )?;
                let dt_bias =
                    GpuVec::new(load_gguf_f32(gguf, &format!("{lp}.ssm_dt.bias"))?, &backend)?;
                // llama.cpp convert_hf_to_gguf.py stores `ssm_a = -exp(A_log)`; recover `A_log`.
                let a_log_vec: Vec<f32> = load_gguf_f32(gguf, &format!("{lp}.ssm_a"))?
                    .into_iter()
                    .map(|v| (-v).max(1e-30).ln())
                    .collect();
                let a_log = GpuVec::new(a_log_vec, &backend)?;
                let norm_weight = GpuVec::new(
                    load_gguf_f32(gguf, &format!("{lp}.ssm_norm.weight"))?,
                    &backend,
                )?;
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

                let indexer = if lt == LayerType::IndexedAttention && cfg.has_qsa() {
                    let q_proj_name = format!("{lp}.indexer.q_proj.weight");
                    let k_proj_name = format!("{lp}.indexer.k_proj.weight");
                    let packed_name = format!("{lp}.indexer.proj.weight");
                    let proj = if gguf.contains(&q_proj_name) && gguf.contains(&k_proj_name) {
                        QsaIndexerProj::Separate {
                            q_proj: load_gguf_matrix(gguf, &q_proj_name, &backend)?,
                            k_proj: load_gguf_matrix(gguf, &k_proj_name, &backend)?,
                        }
                    } else {
                        QsaIndexerProj::Packed(load_gguf_matrix(gguf, &packed_name, &backend)?)
                    };
                    Some(QsaIndexerLayer {
                        proj,
                        q_layernorm: load_gguf_f32(gguf, &format!("{lp}.indexer.q_norm.weight"))?,
                        k_layernorm: load_gguf_f32(gguf, &format!("{lp}.indexer.k_norm.weight"))?,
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
            attn_hc,
            mlp_hc,
            ple,
            mixer,
            ffn,
        });
    }
    if offloaded_moe_layers > 0 {
        eprintln!(
            "Offloaded {offloaded_moe_layers}/{total_moe_layers} MoE expert layers to CPU RAM (zero-copy mmap)"
        );
    }

    let (final_norm, final_hc_mixer) =
        if cfg.has_hyper_connections() || gguf.contains("output_hc_norm.weight") {
            let mixer = load_gguf_hc(
                gguf,
                "output_hc_norm.weight",
                "output_hc_up.weight",
                None,
                "output_hc_down.weight",
                None,
                cfg.hc_lowrank,
                cfg.hc_count,
                &backend,
            )?;
            (None, Some(mixer))
        } else {
            (
                Some(GpuVec::new(
                    load_gguf_f32(gguf, "output_norm.weight")?,
                    &backend,
                )?),
                None,
            )
        };
    let lm_head = if gguf.contains("output.weight") {
        load_gguf_matrix(gguf, "output.weight", &backend)?
    } else {
        embed_tokens.to_shared_weight_matrix(&backend)?
    };
    let inv_freq = GpuVec::new(build_inv_freq(&cfg), &backend)?;
    let mtp = if gguf.contains(&format!("blk.{}.nextn.eh_proj.weight", cfg.num_hidden_layers)) {
        Some(load_gguf_qwen4_mtp(
            gguf,
            &cfg,
            &backend,
            &cpu_offload_backend,
            opts,
        )?)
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
        vision: None,
        mtp,
    })
}

fn load_gguf_qwen4_mtp(
    gguf: &GgufFile,
    cfg: &QwenConfig,
    backend: &Backend,
    cpu_offload_backend: &Backend,
    opts: LoadOptions,
) -> Result<QwenMtpDrafter> {
    let il = cfg.num_hidden_layers;
    let lp = format!("blk.{il}");
    let pre_fc_norm_embedding = load_gguf_f32(gguf, &format!("{lp}.nextn.enorm.weight"))?;
    let pre_fc_norm_hidden = load_gguf_f32(gguf, &format!("{lp}.nextn.hnorm.weight"))?;
    let fc = load_gguf_matrix(gguf, &format!("{lp}.nextn.eh_proj.weight"), backend)?;
    let hc_head = load_gguf_hc(
        gguf,
        &format!("{lp}.nextn.hc_head_norm.weight"),
        &format!("{lp}.nextn.hc_head_up.weight"),
        None,
        &format!("{lp}.nextn.hc_head_down.weight"),
        None,
        cfg.hc_lowrank,
        cfg.hc_count,
        backend,
    )?;

    let attn_hc = load_gguf_hc(
        gguf,
        &format!("{lp}.hc_attn_norm.weight"),
        &format!("{lp}.hc_attn_up.weight"),
        Some(&format!("{lp}.hc_attn_down_inject.weight")),
        &format!("{lp}.hc_attn_down.weight"),
        Some(&format!("{lp}.hc_attn_inject.weight")),
        cfg.hc_lowrank,
        cfg.hc_count,
        backend,
    )?;
    let mlp_hc = load_gguf_hc(
        gguf,
        &format!("{lp}.hc_ffn_norm.weight"),
        &format!("{lp}.hc_ffn_up.weight"),
        Some(&format!("{lp}.hc_ffn_down_inject.weight")),
        &format!("{lp}.hc_ffn_down.weight"),
        Some(&format!("{lp}.hc_ffn_inject.weight")),
        cfg.hc_lowrank,
        cfg.hc_count,
        backend,
    )?;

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
    let indexer = if cfg.has_qsa() && gguf.contains(&format!("{lp}.indexer.q_proj.weight")) {
        Some(QsaIndexerLayer {
            proj: QsaIndexerProj::Separate {
                q_proj: load_gguf_matrix(gguf, &format!("{lp}.indexer.q_proj.weight"), backend)?,
                k_proj: load_gguf_matrix(gguf, &format!("{lp}.indexer.k_proj.weight"), backend)?,
            },
            q_layernorm: load_gguf_f32(gguf, &format!("{lp}.indexer.q_norm.weight"))?,
            k_layernorm: load_gguf_f32(gguf, &format!("{lp}.indexer.k_norm.weight"))?,
        })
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
        indexer,
    });

    let ffn = if gguf.contains(&format!("{lp}.ffn_gate_inp.weight")) {
        let router = load_gguf_matrix(gguf, &format!("{lp}.ffn_gate_inp.weight"), backend)?;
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
                || opts.n_cpu_moe.is_some_and(|n| n > 0)
                || (opts.auto_vram_offload
                    && backend.free_vram_bytes().is_some_and(|free| {
                        free < moe_bytes.saturating_add(AUTO_OFFLOAD_VRAM_RESERVE_BYTES)
                    })));
        let exp_be = if offload {
            cpu_offload_backend
        } else {
            backend
        };
        let gate_up = if gguf.contains(&gu_name) {
            ExpertGateUp::Packed(load_gguf_3d_slices(gguf, &gu_name, exp_be)?)
        } else {
            ExpertGateUp::Separate {
                gate: load_gguf_3d_slices(gguf, &g_name, exp_be)?,
                up: load_gguf_3d_slices(gguf, &u_name, exp_be)?,
            }
        };
        let down_exps = load_gguf_3d_slices(gguf, &dn_name, exp_be)?;
        let shared_expert = if gguf.contains(&format!("{lp}.ffn_gate_shexp.weight")) {
            Some(DenseMlpLayer {
                gate_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_gate_shexp.weight"), backend)?,
                up_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_up_shexp.weight"), backend)?,
                down_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_down_shexp.weight"), backend)?,
            })
        } else {
            None
        };
        let shared_expert_gate = if gguf.contains(&format!("{lp}.ffn_gate_inp_shexp.weight")) {
            Some(load_gguf_matrix(
                gguf,
                &format!("{lp}.ffn_gate_inp_shexp.weight"),
                backend,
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
            gate_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_gate.weight"), backend)?,
            up_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_up.weight"), backend)?,
            down_proj: load_gguf_matrix(gguf, &format!("{lp}.ffn_down.weight"), backend)?,
        })
    };

    Ok(QwenMtpDrafter {
        pre_fc_norm_embedding,
        pre_fc_norm_hidden,
        fc,
        layers: vec![DecoderLayer {
            input_layernorm: None,
            post_attention_layernorm: None,
            attn_hc: Some(attn_hc),
            mlp_hc: Some(mlp_hc),
            ple: None,
            mixer,
            ffn,
        }],
        norm: Vec::new(),
        hc_head: Some(hc_head),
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
        hc_head: None,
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
        hc_head: None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::DevicePreference;
    use crate::model::cache::KvCacheType;
    use crate::model::config::QwenArch;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_gguf_str(buf, v);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_u32_arr(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_kv_u64_arr(buf: &mut Vec<u8>, k: &str, vals: &[u64]) {
        push_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&10u32.to_le_bytes()); // UINT64
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    #[test]
    fn qwen4exp_gguf_loads_and_runs_forward_pass() {
        // Minimal 2-layer qwen4exp GGUF matching upstream llama.cpp schema:
        // - Layer 0: Gated DeltaNet (merged attn_qkv_gate + ssm_beta_alpha) + PLE (CPU mmap) + merged HC
        // - Layer 1: QSA IndexedAttention (separate indexer.q_proj + k_proj) + split HC
        // - Final HC mixer (no output_norm) + MoE with shared expert
        let vocab = 16usize;
        let hidden = 8usize;
        let hc = 2usize;
        let hc_dim = hc * hidden;
        let hc_lr = 4usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 4usize;
        let idx_heads = 2usize;
        let idx_hd = 4usize;
        let idx_budget = 4usize;
        let idx_ratio = 2usize;
        let ssm_k_heads = 1usize;
        let ssm_v_heads = 2usize;
        let ssm_state = 4usize;
        let ssm_conv_k = 3usize;
        let key_dim = ssm_k_heads * ssm_state;
        let val_dim = ssm_v_heads * ssm_state;
        let conv_dim = 2 * key_dim + val_dim;
        let n_experts = 2usize;
        let top_k = 1usize;
        let moe_inter = 4usize;
        let shexp_inter = 4usize;
        let ngram_size = 3usize;
        let heads_per_ngram = 2usize;
        let ple_n_heads = (ngram_size - 1) * heads_per_ngram; // 4
        let ple_head_dim = 2usize; // ple_embed_dim = 4 * 2 = 8 == hidden
        let ple_conv_k = 2usize;
        let ple_head_vocab_sizes: [u64; 4] = [7, 11, 13, 17];
        let ple_head_offsets: [u64; 4] = [0, 7, 18, 31];
        let ple_rows = 48usize;

        let mut kv_buf = Vec::new();
        let mut kv_count = 0u64;
        macro_rules! add_kv {
            ($f:ident, $k:expr, $v:expr) => {{
                $f(&mut kv_buf, $k, $v);
                kv_count += 1;
            }};
        }

        add_kv!(push_kv_str, "general.architecture", "qwen4exp");
        add_kv!(push_kv_u32, "qwen4exp.vocab_size", vocab as u32);
        add_kv!(push_kv_u32, "qwen4exp.embedding_length", hidden as u32);
        add_kv!(push_kv_u32, "qwen4exp.block_count", 3);
        add_kv!(push_kv_u32, "qwen4exp.nextn_predict_layers", 1);
        add_kv!(push_kv_u32, "qwen4exp.attention.head_count", n_heads as u32);
        add_kv!(push_kv_u32, "qwen4exp.attention.head_count_kv", n_kv_heads as u32);
        add_kv!(push_kv_u32, "qwen4exp.attention.key_length", head_dim as u32);
        add_kv!(push_kv_u32, "qwen4exp.feed_forward_length", 16);
        add_kv!(push_kv_u32, "qwen4exp.context_length", 64);
        add_kv!(push_kv_f32, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        add_kv!(push_kv_f32, "qwen4exp.rope.freq_base", 10_000.0);
        add_kv!(push_kv_u32, "qwen4exp.rope.dimension_count", head_dim as u32);
        add_kv!(push_kv_u32_arr, "qwen4exp.rope.dimension_sections", &[1, 1, 0, 0]);
        add_kv!(push_kv_u32, "qwen4exp.ssm.conv_kernel", ssm_conv_k as u32);
        add_kv!(push_kv_u32, "qwen4exp.ssm.state_size", ssm_state as u32);
        add_kv!(push_kv_u32, "qwen4exp.ssm.group_count", ssm_k_heads as u32);
        add_kv!(push_kv_u32, "qwen4exp.ssm.time_step_rank", ssm_v_heads as u32);
        add_kv!(push_kv_u32, "qwen4exp.ssm.inner_size", val_dim as u32);
        add_kv!(push_kv_u32, "qwen4exp.expert_count", n_experts as u32);
        add_kv!(push_kv_u32, "qwen4exp.expert_used_count", top_k as u32);
        add_kv!(push_kv_u32, "qwen4exp.expert_feed_forward_length", moe_inter as u32);
        add_kv!(push_kv_u32, "qwen4exp.expert_shared_feed_forward_length", shexp_inter as u32);
        add_kv!(push_kv_u32, "qwen4exp.hyper_connection.count", hc as u32);
        add_kv!(push_kv_u32, "qwen4exp.hyper_connection.low_rank", hc_lr as u32);
        add_kv!(push_kv_u32, "qwen4exp.attention.indexer.head_count", idx_heads as u32);
        add_kv!(push_kv_u32, "qwen4exp.attention.indexer.key_length", idx_hd as u32);
        add_kv!(push_kv_u32, "qwen4exp.attention.indexer.top_k", idx_budget as u32);
        add_kv!(push_kv_u32_arr, "qwen4exp.attention.compress_ratios", &[0, idx_ratio as u32]);
        add_kv!(push_kv_u32_arr, "qwen4exp.ple.layers", &[0]);
        add_kv!(push_kv_u32, "qwen4exp.ple.ngram_size", ngram_size as u32);
        add_kv!(push_kv_u32, "qwen4exp.ple.heads_per_ngram", heads_per_ngram as u32);
        add_kv!(push_kv_u32, "qwen4exp.ple.conv_kernel", ple_conv_k as u32);
        add_kv!(push_kv_u32, "qwen4exp.ple.eos_token_id", 1);
        add_kv!(push_kv_u32, "qwen4exp.embedding_length_per_layer_input", ple_head_dim as u32);
        add_kv!(push_kv_u64_arr, "qwen4exp.ple.layer_multipliers", &[3, 5, 7]);
        add_kv!(push_kv_u64_arr, "qwen4exp.ple.head_offsets", &ple_head_offsets);
        add_kv!(push_kv_u64_arr, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocab_sizes);

        // Collect tensors: (name, dims, f32 data)
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut add_t = |name: &str, dims: &[usize], val: f32| {
            let n: usize = dims.iter().product();
            tensors.push((name.to_string(), dims.to_vec(), vec![val; n]));
        };

        // Global embeddings & final HC mixer
        add_t("token_embd.weight", &[hidden, vocab], 0.05);
        add_t("per_layer_token_embd.weight", &[ple_head_dim, ple_rows], 0.02);
        add_t("output_hc_norm.weight", &[hidden, hc], 1.0);
        add_t("output_hc_down.weight", &[hc_dim, hc_lr], 0.02);
        add_t("output_hc_up.weight", &[hc_lr, hc_dim], 0.02);

        // Layer 0: LinearAttention (merged) + PLE + merged HC
        add_t("blk.0.hc_attn_norm.weight", &[hidden, hc], 1.0);
        add_t("blk.0.hc_attn_up.weight", &[hc_lr, hc_dim], 0.02);
        add_t("blk.0.hc_attn_down_inject.weight", &[hc_dim, hc_lr + hc], 0.02);
        add_t("blk.0.hc_ffn_norm.weight", &[hidden, hc], 1.0);
        add_t("blk.0.hc_ffn_up.weight", &[hc_lr, hc_dim], 0.02);
        add_t("blk.0.hc_ffn_down_inject.weight", &[hc_dim, hc_lr + hc], 0.02);
        add_t("blk.0.attn_qkv_gate.weight", &[hidden, conv_dim + val_dim], 0.02);
        add_t("blk.0.ssm_beta_alpha.weight", &[hidden, ssm_v_heads * 2], 0.02);
        add_t("blk.0.ssm_conv1d.weight", &[ssm_conv_k, conv_dim], 0.02);
        add_t("blk.0.ssm_dt.bias", &[ssm_v_heads], 0.0);
        add_t("blk.0.ssm_a", &[ssm_v_heads], -1.0);
        add_t("blk.0.ssm_norm.weight", &[ssm_state], 1.0);
        add_t("blk.0.ssm_out.weight", &[val_dim, hidden], 0.02);
        add_t("blk.0.ple_key.weight", &[hidden, hc_dim], 0.02);
        add_t("blk.0.ple_value.weight", &[hidden, hidden], 0.02);
        add_t("blk.0.ple_norm_key.weight", &[hidden, hc], 1.0);
        add_t("blk.0.ple_norm_query.weight", &[hidden, hc], 1.0);
        add_t("blk.0.ple_norm_conv.weight", &[hidden, hc], 1.0);
        add_t("blk.0.ple_conv1d.weight", &[ple_conv_k, 1, hc_dim], 0.02);

        // Layer 1: QSA IndexedAttention (separate indexer q/k) + split HC
        add_t("blk.1.hc_attn_norm.weight", &[hidden, hc], 1.0);
        add_t("blk.1.hc_attn_up.weight", &[hc_lr, hc_dim], 0.02);
        add_t("blk.1.hc_attn_down.weight", &[hc_dim, hc_lr], 0.02);
        add_t("blk.1.hc_attn_inject.weight", &[hc_dim, hc], 0.02);
        add_t("blk.1.hc_ffn_norm.weight", &[hidden, hc], 1.0);
        add_t("blk.1.hc_ffn_up.weight", &[hc_lr, hc_dim], 0.02);
        add_t("blk.1.hc_ffn_down.weight", &[hc_dim, hc_lr], 0.02);
        add_t("blk.1.hc_ffn_inject.weight", &[hc_dim, hc], 0.02);
        add_t("blk.1.attn_q.weight", &[hidden, n_heads * head_dim * 2], 0.02);
        add_t("blk.1.attn_k.weight", &[hidden, n_kv_heads * head_dim], 0.02);
        add_t("blk.1.attn_v.weight", &[hidden, n_kv_heads * head_dim], 0.02);
        add_t("blk.1.attn_output.weight", &[n_heads * head_dim, hidden], 0.02);
        add_t("blk.1.attn_q_norm.weight", &[head_dim], 1.0);
        add_t("blk.1.attn_k_norm.weight", &[head_dim], 1.0);
        add_t("blk.1.indexer.q_proj.weight", &[hidden, idx_heads * idx_hd], 0.02);
        add_t("blk.1.indexer.k_proj.weight", &[hidden, idx_hd], 0.02);
        add_t("blk.1.indexer.q_norm.weight", &[idx_hd], 1.0);
        add_t("blk.1.indexer.k_norm.weight", &[idx_hd], 1.0);

        // Layer 2: Embedded Qwen4 MTP block (`blk.2.nextn.*`)
        add_t("blk.2.nextn.enorm.weight", &[hidden], 1.0);
        add_t("blk.2.nextn.hnorm.weight", &[hc_dim], 1.0);
        add_t("blk.2.nextn.eh_proj.weight", &[hidden * 2, hidden], 0.02);
        add_t("blk.2.nextn.hc_head_norm.weight", &[hidden, hc], 1.0);
        add_t("blk.2.nextn.hc_head_down.weight", &[hc_dim, hc_lr], 0.02);
        add_t("blk.2.nextn.hc_head_up.weight", &[hc_lr, hc_dim], 0.02);
        add_t("blk.2.hc_attn_norm.weight", &[hidden, hc], 1.0);
        add_t("blk.2.hc_attn_up.weight", &[hc_lr, hc_dim], 0.02);
        add_t("blk.2.hc_attn_down_inject.weight", &[hc_dim, hc_lr + hc], 0.02);
        add_t("blk.2.hc_ffn_norm.weight", &[hidden, hc], 1.0);
        add_t("blk.2.hc_ffn_up.weight", &[hc_lr, hc_dim], 0.02);
        add_t("blk.2.hc_ffn_down_inject.weight", &[hc_dim, hc_lr + hc], 0.02);
        add_t("blk.2.attn_q.weight", &[hidden, n_heads * head_dim * 2], 0.02);
        add_t("blk.2.attn_k.weight", &[hidden, n_kv_heads * head_dim], 0.02);
        add_t("blk.2.attn_v.weight", &[hidden, n_kv_heads * head_dim], 0.02);
        add_t("blk.2.attn_output.weight", &[n_heads * head_dim, hidden], 0.02);
        add_t("blk.2.attn_q_norm.weight", &[head_dim], 1.0);
        add_t("blk.2.attn_k_norm.weight", &[head_dim], 1.0);

        // MoE + shared expert for trunk layers (0, 1) and MTP layer (2)
        for l in 0..3 {
            add_t(&format!("blk.{l}.ffn_gate_inp.weight"), &[hidden, n_experts], 0.02);
            add_t(&format!("blk.{l}.ffn_gate_up_exps.weight"), &[hidden, moe_inter * 2, n_experts], 0.02);
            add_t(&format!("blk.{l}.ffn_down_exps.weight"), &[moe_inter, hidden, n_experts], 0.02);
            add_t(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[hidden], 0.02);
            add_t(&format!("blk.{l}.ffn_gate_shexp.weight"), &[hidden, shexp_inter], 0.02);
            add_t(&format!("blk.{l}.ffn_up_shexp.weight"), &[hidden, shexp_inter], 0.02);
            add_t(&format!("blk.{l}.ffn_down_shexp.weight"), &[shexp_inter, hidden], 0.02);
        }

        // Serialize GGUF v3
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf.extend_from_slice(&kv_buf);

        let mut data_section = Vec::new();
        for (name, dims, vals) in &tensors {
            while data_section.len() % 32 != 0 {
                data_section.push(0);
            }
            let offset = data_section.len() as u64;
            push_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            for &v in vals {
                data_section.extend_from_slice(&v.to_le_bytes());
            }
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&data_section);

        let tmp = std::env::temp_dir().join(format!(
            "qw3n_qwen4exp_test_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&tmp, &buf).unwrap();

        let backend = Backend::new(DevicePreference::Cpu).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let cfg = QwenConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.arch, QwenArch::Qwen4Exp);
        assert!(cfg.output_gate_is_sigmoid);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.hc_count, hc);
        assert_eq!(cfg.hc_lowrank, hc_lr);
        assert_eq!(cfg.ple_layer_ids, vec![1]);
        assert_eq!(cfg.ple_embed_dim, ple_n_heads * ple_head_dim);
        assert_eq!(cfg.indexer_n_heads, idx_heads);
        assert_eq!(cfg.indexer_head_dim, idx_hd);
        assert_eq!(cfg.indexer_budget, idx_budget);
        assert_eq!(cfg.indexer_compress_ratio, idx_ratio);
        assert_eq!(
            cfg.layer_types,
            vec![LayerType::LinearAttention, LayerType::IndexedAttention]
        );

        let model = load_from_gguf(&gguf, cfg, backend, LoadOptions::default()).unwrap();
        assert!(model.final_norm.is_none());
        assert!(model.final_hc_mixer.is_some());
        assert!(model.layers[0].attn_hc.is_some());
        assert!(model.layers[0].mlp_hc.is_some());
        assert!(model.layers[1].attn_hc.is_some());
        assert!(model.layers[1].mlp_hc.is_some());

        // Verify PLE table is zero-copy CPU mmap
        let ple0 = model.layers[0].ple.as_ref().expect("layer 0 should have PLE");
        match &ple0.ngram_embedding {
            EmbeddingTable::Quantized { data, vocab, dim, .. } => {
                assert!(data.is_mapped(), "PLE n-gram table must be zero-copy mmap");
                assert_eq!(*vocab, ple_rows);
                assert_eq!(*dim, ple_head_dim);
            }
            EmbeddingTable::F32 { .. } => panic!("PLE n-gram table should stay mmap-backed"),
        }

        // Verify QSA indexer on layer 1
        match &model.layers[1].mixer {
            TokenMixer::FullAttn(attn) => assert!(attn.indexer.is_some()),
            _ => panic!("layer 1 should be FullAttn with QSA indexer"),
        }

        // Run a prefill + decode forward pass to verify shapes and math end-to-end
        let mut cache = model.new_cache(KvCacheType::F32, 32);
        let logits_prefill = model.forward(&[2, 3, 4], &mut cache, false).unwrap();
        assert_eq!(logits_prefill.len(), vocab);
        assert!(logits_prefill.iter().all(|v| v.is_finite()));

        let logits_decode = model.forward(&[5], &mut cache, false).unwrap();
        assert_eq!(logits_decode.len(), vocab);
        assert!(logits_decode.iter().all(|v| v.is_finite()));

        // Verify embedded Qwen4 MTP drafter (`blk.2.nextn.*`) loaded and drafts cleanly
        assert!(model.mtp.is_some(), "embedded blk.2.nextn MTP drafter should auto-load");
        let mut mtp_cache = crate::model::mtp::MtpCache::new(&model, KvCacheType::F32);
        let (v_logits, v_pre_hc) = model.forward_with_hidden(&[6], &mut cache).unwrap();
        assert_eq!(v_logits.len(), vocab);
        assert_eq!(v_pre_hc.len(), hc_dim);
        let drafted = model
            .mtp_draft_k(6, &v_pre_hc, &mut mtp_cache, cache.seq_len, 2)
            .unwrap();
        assert_eq!(drafted.len(), 2);

        let _ = std::fs::remove_file(&tmp);
    }
}
