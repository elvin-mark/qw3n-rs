//! Single-stream GPU-resident NVIDIA CUDA forward pass for Qwen3 and Qwen3-MoE.

use crate::backend::cuda::{
    CudaSession, SCRATCH_ARGMAX_OUT, SCRATCH_ARGMAX_TMP, SCRATCH_ATTN_OUT, SCRATCH_ATTN_SPLIT,
    SCRATCH_FF_OUT, SCRATCH_H, SCRATCH_K, SCRATCH_LOGITS, SCRATCH_MLP_ACT, SCRATCH_MLP_UP,
    SCRATCH_MOE_H1, SCRATCH_MOE_META, SCRATCH_MOE_SCORES, SCRATCH_MOE_X2, SCRATCH_NORMED,
    SCRATCH_PLE_ALL, SCRATCH_PLE_TOK, SCRATCH_Q, SCRATCH_STEP_POS, SCRATCH_TMP, SCRATCH_V,
    SCRATCH_VIS_BIDS, SCRATCH_XQ8,
};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::model::cache::{CudaDecodeGraph, KvCacheType, QwenCache};
use crate::model::config::QwenArch;
use crate::model::{
    ExpertGateUp, FeedForward, HyperConnectionLayer, QwenModel, TokenMixer,
};

impl QwenModel {
    pub(crate) fn forward_cuda(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        if self.config.attention_bias {
            return self.forward_cuda_fallback(input_ids, cache, all_logits);
        }
        let Backend::Cuda(cu) = &self.backend else {
            return Err(Error::Backend("expected CUDA backend".into()));
        };
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;
        let mut sess = cu.begin_session()?;

        if seq_len == 1
            && cu.supports_graphs()
            && std::env::var_os("QW3N_NO_CUDA_GRAPH").is_none()
        {
            let logits_ptr =
                self.run_cuda_decode_graph(&mut sess, &embeds, past_len, cache, lm_desc, false)?;
            let logits = sess.dtoh_f32(logits_ptr, vocab)?;
            cache.seq_len += 1;
            cache.gpu_kv_len += 1;
            return Ok(logits);
        }

        self.launch_cuda_core(&mut sess, &embeds, seq_len, past_len, None, cache)?;

        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * h_dim * 4)?;
        let (src_ptr, logits_m) = if all_logits {
            (h_ptr, seq_len)
        } else {
            (h_ptr + ((seq_len - 1) * h_dim * 4) as u64, 1)
        };
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, logits_m * vocab * 4)?;
        sess.linear(src_ptr, lm_desc, logits_ptr, logits_m)?;
        let logits = sess.dtoh_f32(logits_ptr, logits_m * vocab)?;
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok(logits)
    }

    pub(crate) fn forward_cuda_greedy(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<u32> {
        if self.config.attention_bias {
            let logits = self.forward_cuda_fallback(input_ids, cache, false)?;
            return Ok(argmax_host(&logits));
        }
        let Backend::Cuda(cu) = &self.backend else {
            return Err(Error::Backend("expected CUDA backend".into()));
        };
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;
        let mut sess = cu.begin_session()?;

        if cu.supports_graphs() && std::env::var_os("QW3N_NO_CUDA_GRAPH").is_none() {
            let argmax_out_ptr =
                self.run_cuda_decode_graph(&mut sess, &embeds, past_len, cache, lm_desc, true)?;
            let tok = sess.dtoh_u32_scalar(argmax_out_ptr)?;
            cache.seq_len += 1;
            cache.gpu_kv_len += 1;
            return Ok(tok);
        }

        self.launch_cuda_core(&mut sess, &embeds, 1, past_len, None, cache)?;

        let h_ptr = sess.ensure_slot(SCRATCH_H, h_dim * 4)?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
        sess.linear(h_ptr, lm_desc, logits_ptr, 1)?;
        let tok = sess.argmax_u32(logits_ptr, vocab)?;
        cache.seq_len += 1;
        cache.gpu_kv_len += 1;
        Ok(tok)
    }

    /// Capture (once per buffer layout) and replay a CUDA Graph for single-token decode.
    /// Returns `SCRATCH_ARGMAX_OUT` when `greedy == true`, or `SCRATCH_LOGITS` otherwise.
    fn run_cuda_decode_graph(
        &self,
        sess: &mut CudaSession<'_>,
        embeds: &[f32],
        past_len: usize,
        cache: &mut QwenCache,
        lm_desc: crate::backend::cuda::CudaWeightDesc<'_>,
        greedy: bool,
    ) -> Result<u64> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkvh = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let vocab = cfg.vocab_size;
        let total_kv = past_len + 1;
        let kv_is_q8 = cache.kv_type == KvCacheType::Q8_0 && hd % 32 == 0;
        let kv_is_f16 = cache.kv_type == KvCacheType::F16;
        let kv_tok_bytes = if kv_is_q8 {
            nkvh * (hd / 32) * 34
        } else if kv_is_f16 {
            nkvh * hd * 2
        } else {
            nkvh * hd * 4
        };
        let min_bytes = 512 * kv_tok_bytes;
        let old_bytes = past_len * kv_tok_bytes;
        let need_bytes = total_kv * kv_tok_bytes;

        // Pre-allocate all KV and scratch buffers before capture so no `cuMemAlloc` occurs inside.
        let mut kv_ptrs = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            let (kp, _) =
                sess.ensure_kv_buf(&mut cache.layers[l].cu_k, old_bytes, need_bytes, min_bytes)?;
            let (vp, _) =
                sess.ensure_kv_buf(&mut cache.layers[l].cu_v, old_bytes, need_bytes, min_bytes)?;
            kv_ptrs.push((kp, vp));
        }

        let h_ptr = sess.ensure_slot(SCRATCH_H, h_dim * 4)?;
        let _ = sess.ensure_slot(SCRATCH_NORMED, h_dim * 4)?;
        let _ = sess.ensure_slot(SCRATCH_Q, nh * hd * 4)?;
        let _ = sess.ensure_slot(SCRATCH_K, nkvh * hd * 4)?;
        let _ = sess.ensure_slot(SCRATCH_V, nkvh * hd * 4)?;
        let _ = sess.ensure_slot(SCRATCH_ATTN_OUT, nh * hd * 4)?;
        let _ = sess.ensure_slot(SCRATCH_FF_OUT, h_dim * 4)?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
        let step_pos_ptr = sess.ensure_slot(SCRATCH_STEP_POS, 16)?;
        let _ = sess.ensure_slot(SCRATCH_ATTN_SPLIT, nh * 32 * (2 + hd) * 4)?;
        let max_k = h_dim
            .max(cfg.intermediate_size)
            .max(cfg.moe_intermediate_size)
            .max(nh * hd);
        let _ = sess.ensure_slot(SCRATCH_XQ8, (max_k / 32) * 40)?;
        if cfg.intermediate_size > 0 {
            let _ = sess.ensure_slot(SCRATCH_MLP_ACT, cfg.intermediate_size * 4)?;
        }
        if cfg.num_experts > 0 {
            let _ = sess.ensure_slot(SCRATCH_MOE_SCORES, cfg.num_experts * 4)?;
            let _ = sess.ensure_slot(SCRATCH_MOE_META, cfg.num_experts_per_tok * 4)?;
            let _ = sess.ensure_slot(SCRATCH_MOE_X2, cfg.num_experts_per_tok * 4)?;
            let _ = sess.ensure_slot(
                SCRATCH_MOE_H1,
                cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4,
            )?;
        }
        let n_argmax_blocks = vocab.div_ceil(1024).clamp(1, 128);
        let argmax_tmp_ptr = if greedy {
            sess.ensure_slot(SCRATCH_ARGMAX_TMP, n_argmax_blocks * 8)?
        } else {
            0
        };
        let argmax_out_ptr = if greedy {
            sess.ensure_slot(SCRATCH_ARGMAX_OUT, 16)?
        } else {
            0
        };

        // Upload dynamic inputs outside the graph.
        sess.htod_f32_pinned(h_ptr, embeds, 0)?;
        sess.htod_u32_scalar(step_pos_ptr, past_len as u32)?;

        let scratch_gen = sess.scratch_generation();
        let reuse = cache.cu_decode_graph.as_ref().is_some_and(|g| {
            g.greedy == greedy && g.scratch_gen == scratch_gen && g.kv_ptrs == kv_ptrs
        });
        if !reuse {
            sess.begin_capture()?;
            let cap_res = (|| -> Result<()> {
                self.launch_cuda_core(sess, embeds, 1, past_len, Some(step_pos_ptr), cache)?;
                sess.linear(h_ptr, lm_desc, logits_ptr, 1)?;
                if greedy {
                    sess.argmax_launch_only(logits_ptr, vocab, argmax_tmp_ptr, argmax_out_ptr)?;
                }
                Ok(())
            })();
            if let Err(e) = cap_res {
                let _ = sess.end_capture_and_instantiate();
                return Err(e);
            }
            let exec = sess.end_capture_and_instantiate()?;
            cache.cu_decode_graph = Some(CudaDecodeGraph {
                exec,
                scratch_gen,
                kv_ptrs,
                greedy,
            });
        }
        let g = cache.cu_decode_graph.as_ref().unwrap();
        sess.launch_graph(&g.exec)?;
        Ok(if greedy { argmax_out_ptr } else { logits_ptr })
    }

    fn forward_cuda_fallback(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden_public(input_ids, cache)?;
        let seq_len = input_ids.len();
        let h_dim = self.config.hidden_size;
        if all_logits {
            Ok(self.backend.linear(&hidden, &self.lm_head, None, seq_len))
        } else {
            let last = &hidden[(seq_len - 1) * h_dim..seq_len * h_dim];
            Ok(self.backend.linear(last, &self.lm_head, None, 1))
        }
    }

    fn launch_cuda_core(
        &self,
        sess: &mut CudaSession<'_>,
        embeds: &[f32],
        seq_len: usize,
        past_len: usize,
        d_pos_ptr: Option<u64>,
        cache: &mut QwenCache,
    ) -> Result<()> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkvh = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
        let total_kv = past_len + seq_len;
        let kv_is_q8 = cache.kv_type == KvCacheType::Q8_0 && hd % 32 == 0;
        let kv_is_f16 = cache.kv_type == KvCacheType::F16;
        let kv_mode = if kv_is_q8 {
            2u32
        } else if kv_is_f16 {
            1u32
        } else {
            0u32
        };
        let kv_tok_bytes = if kv_is_q8 {
            nkvh * (hd / 32) * 34
        } else if kv_is_f16 {
            nkvh * hd * 2
        } else {
            nkvh * hd * 4
        };
        let min_bytes = 512 * kv_tok_bytes;
        let old_bytes = past_len * kv_tok_bytes;
        let need_bytes = total_kv * kv_tok_bytes;

        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * h_dim * 4)?;
        let normed_ptr = sess.ensure_slot(SCRATCH_NORMED, seq_len * h_dim * 4)?;
        let q_ptr = sess.ensure_slot(SCRATCH_Q, seq_len * nh * hd * 4)?;
        let k_ptr = sess.ensure_slot(SCRATCH_K, seq_len * nkvh * hd * 4)?;
        let v_ptr = sess.ensure_slot(SCRATCH_V, seq_len * nkvh * hd * 4)?;
        let attn_out_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, seq_len * nh * hd * 4)?;
        let ff_out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, seq_len * h_dim * 4)?;

        if d_pos_ptr.is_none() {
            sess.htod_f32(h_ptr, embeds)?;
        }
        let inv_freq_ptr = self.inv_freq.cuda.as_ref().unwrap().ptr();

        for (l, layer) in self.layers.iter().enumerate() {
            let TokenMixer::FullAttn(attn) = &layer.mixer else {
                return Err(Error::Backend(
                    "CudaSession only handles FullAttn layers".into(),
                ));
            };
            let (kv_k_ptr, _) =
                sess.ensure_kv_buf(&mut cache.layers[l].cu_k, old_bytes, need_bytes, min_bytes)?;
            let (kv_v_ptr, _) =
                sess.ensure_kv_buf(&mut cache.layers[l].cu_v, old_bytes, need_bytes, min_bytes)?;

            let in_norm = layer.input_layernorm.as_ref().unwrap().cuda.as_ref().unwrap().ptr();
            sess.rmsnorm(h_ptr, Some(in_norm), normed_ptr, seq_len, h_dim, eps)?;

            sess.linear(normed_ptr, attn.q_proj.cuda_desc().unwrap(), q_ptr, seq_len)?;
            sess.linear(normed_ptr, attn.k_proj.cuda_desc().unwrap(), k_ptr, seq_len)?;
            sess.linear(normed_ptr, attn.v_proj.cuda_desc().unwrap(), v_ptr, seq_len)?;

            let qn_ptr = attn.q_norm.as_ref().and_then(|g| g.cuda.as_ref()).map(|b| b.ptr());
            let kn_ptr = attn.k_norm.as_ref().and_then(|g| g.cuda.as_ref()).map(|b| b.ptr());

            sess.rmsnorm_rope_kv(
                q_ptr,
                qn_ptr,
                qn_ptr.is_some(),
                Some(inv_freq_ptr),
                q_ptr,
                seq_len,
                past_len,
                d_pos_ptr,
                nh,
                hd,
                eps,
                false,
                0,
                0,
            )?;
            sess.rmsnorm_rope_kv(
                k_ptr,
                kn_ptr,
                kn_ptr.is_some(),
                Some(inv_freq_ptr),
                kv_k_ptr,
                seq_len,
                past_len,
                d_pos_ptr,
                nkvh,
                hd,
                eps,
                true,
                kv_mode,
                0,
            )?;
            sess.rmsnorm_rope_kv(
                v_ptr,
                None,
                false,
                None,
                kv_v_ptr,
                seq_len,
                past_len,
                d_pos_ptr,
                nkvh,
                hd,
                eps,
                true,
                kv_mode,
                0,
            )?;

            sess.scale_inplace(q_ptr, 1.0 / (hd as f32).sqrt(), seq_len * nh * hd)?;
            sess.gqa_attention_pos(
                q_ptr,
                kv_k_ptr,
                kv_v_ptr,
                None,
                attn_out_ptr,
                seq_len,
                past_len,
                total_kv,
                d_pos_ptr,
                nh,
                nkvh,
                hd,
                cfg.sliding_window,
                kv_mode,
                0,
            )?;
            sess.linear(attn_out_ptr, attn.o_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
            sess.residual_add(h_ptr, h_ptr, ff_out_ptr, seq_len * h_dim)?;

            let post_norm = layer
                .post_attention_layernorm
                .as_ref()
                .unwrap()
                .cuda
                .as_ref()
                .unwrap()
                .ptr();
            sess.rmsnorm(h_ptr, Some(post_norm), normed_ptr, seq_len, h_dim, eps)?;

            match &layer.ffn {
                FeedForward::Dense(mlp) => {
                    let act_ptr =
                        sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * cfg.intermediate_size * 4)?;
                    sess.mlp_gate_up_geglu(
                        normed_ptr,
                        mlp.gate_proj.cuda_desc().unwrap(),
                        mlp.up_proj.cuda_desc().unwrap(),
                        act_ptr,
                        seq_len,
                        true,
                    )?;
                    sess.linear(act_ptr, mlp.down_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
                }
                FeedForward::Moe(moe) => {
                    let (dn_buf, dn_qt, dn_rb, dn_stride) =
                        WeightMatrix::cuda_packed_moe_slices(&moe.down_exps)
                            .ok_or_else(|| Error::Backend("MoE down missing packed CUDA buf".into()))?;

                    let ne = cfg.num_experts;
                    let top_k = cfg.num_experts_per_tok;
                    let moe_inter = cfg.moe_intermediate_size;
                    let scores_ptr = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * ne * 4)?;
                    let ids_ptr = sess.ensure_slot(SCRATCH_MOE_META, seq_len * top_k * 4)?;
                    let wts_ptr = sess.ensure_slot(SCRATCH_MOE_X2, seq_len * top_k * 4)?;
                    let h1_ptr =
                        sess.ensure_slot(SCRATCH_MOE_H1, seq_len * top_k * moe_inter * 4)?;

                    sess.linear(normed_ptr, moe.router.cuda_desc().unwrap(), scores_ptr, seq_len)?;
                    sess.moe_topk_softmax(
                        scores_ptr,
                        None,
                        ids_ptr,
                        wts_ptr,
                        seq_len,
                        ne,
                        top_k,
                    )?;
                    match &moe.gate_up {
                        ExpertGateUp::Packed(gu) => {
                            let (gu_buf, gu_qt, gu_rb, gu_stride) =
                                WeightMatrix::cuda_packed_moe_slices(gu)
                                    .ok_or_else(|| Error::Backend("MoE gate_up missing packed CUDA buf".into()))?;
                            sess.moe_experts_batched(
                                normed_ptr, gu_buf, gu_qt, gu_rb, gu_stride, dn_buf, dn_qt, dn_rb,
                                dn_stride, ids_ptr, wts_ptr, h1_ptr, ff_out_ptr, seq_len, top_k,
                                h_dim, moe_inter, true,
                            )?;
                        }
                        ExpertGateUp::Separate { gate, up } => {
                            let (g_buf, g_qt, g_rb, g_stride) =
                                WeightMatrix::cuda_packed_moe_slices(gate)
                                    .ok_or_else(|| Error::Backend("MoE gate missing packed CUDA buf".into()))?;
                            let (u_buf, u_qt, u_rb, u_stride) =
                                WeightMatrix::cuda_packed_moe_slices(up)
                                    .ok_or_else(|| Error::Backend("MoE up missing packed CUDA buf".into()))?;
                            sess.moe_experts_separate_batched(
                                normed_ptr, g_buf, g_qt, g_rb, g_stride, u_buf, u_qt, u_rb,
                                u_stride, dn_buf, dn_qt, dn_rb, dn_stride, ids_ptr, wts_ptr,
                                h1_ptr, ff_out_ptr, seq_len, top_k, h_dim, moe_inter, true,
                            )?;
                        }
                    }
                }
            }
            sess.residual_add(h_ptr, h_ptr, ff_out_ptr, seq_len * h_dim)?;
        }

        if let Some(fnorm) = &self.final_norm {
            sess.rmsnorm(
                h_ptr,
                fnorm.cuda.as_ref().map(|b| b.ptr()),
                h_ptr,
                seq_len,
                h_dim,
                eps,
            )?;
        }
        Ok(())
    }

    /// Returns `true` if this Qwen4 (`Qwen4Exp`) model can run in the single-stream GPU-resident
    /// CUDA forward path (HC, DeltaNet, Full/QSA Attention, and GPU MoE all on GPU).
    pub(crate) fn can_use_qwen4_cuda_session(&self, cache: &QwenCache) -> bool {
        if std::env::var_os("QW3N_NO_QWEN4_CUDA").is_some() {
            return false;
        }
        let cfg = &self.config;
        matches!(self.backend, Backend::Cuda(_))
            && cfg.arch == QwenArch::Qwen4Exp
            && cfg.has_hyper_connections()
            && !cfg.attention_bias
            && cache.rope_delta == 0
            && cache.gpu_kv_len == cache.seq_len
            && cfg.linear_key_head_dim <= 256
            && cfg.linear_value_head_dim <= 256
            && cfg.linear_value_head_dim.is_multiple_of(32)
            && cfg.linear_conv_kernel_dim <= 8
            && self.lm_head.cuda_desc().is_some()
            && self.final_hc_mixer.is_some()
    }

    fn run_hc_cuda(
        &self,
        sess: &mut CudaSession<'_>,
        hc: &HyperConnectionLayer,
        h_ptr: u64,
        normed_ptr: u64,
        tmp_ptr: u64,
        mix_w_ptr: u64,
        mixed_ptr: u64,
        inj_ptr: u64,
        seq_len: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let hc_count = cfg.hc_count;
        let h_dim = cfg.hidden_size;
        let hc_lr = cfg.hc_lowrank;
        let norm_ptr = hc
            .hc_norm
            .cuda
            .as_ref()
            .ok_or_else(|| Error::Backend("HC norm missing CUDA buffer".into()))?
            .ptr();
        let down_desc = hc
            .input_mix_weight_down
            .cuda_desc()
            .ok_or_else(|| Error::Backend("HC down missing CUDA buffer".into()))?;
        let up_desc = hc
            .input_mix_weight_up
            .cuda_desc()
            .ok_or_else(|| Error::Backend("HC up missing CUDA buffer".into()))?;

        sess.grouped_rmsnorm(h_ptr, norm_ptr, normed_ptr, seq_len, hc_count, h_dim, cfg.rms_norm_eps)?;
        sess.linear(normed_ptr, down_desc, tmp_ptr, seq_len)?;
        sess.silu_scale_inplace(tmp_ptr, 1.0 / hc_count as f32, seq_len * hc_lr)?;
        sess.linear(tmp_ptr, up_desc, mix_w_ptr, seq_len)?;
        sess.hc_mix_mean(normed_ptr, mix_w_ptr, mixed_ptr, seq_len, hc_count, h_dim)?;
        if let Some(w_inj) = &hc.block_inject_weight {
            let inj_desc = w_inj
                .cuda_desc()
                .ok_or_else(|| Error::Backend("HC inject missing CUDA buffer".into()))?;
            sess.linear(normed_ptr, inj_desc, inj_ptr, seq_len)?;
        }
        Ok(())
    }

    /// Single-stream GPU-resident Qwen4 core forward pass.
    /// Writes final mixed hidden states `[seq_len, hidden_size]` into `SCRATCH_PLE_ALL`
    /// and preserves the pre-final-mixer 4-stream residual `[seq_len, hc * hidden_size]` in `SCRATCH_H`.
    pub(crate) fn launch_cuda_qwen4_core<'a>(
        &self,
        cu: &'a crate::backend::cuda::CudaBackend,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<CudaSession<'a>> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let total_kv = past_len + seq_len;
        let h_dim = cfg.hidden_size;
        let hc_count = cfg.hc_count;
        let hc_hidden = hc_count * h_dim;
        let hc_lr = cfg.hc_lowrank;
        let nh = cfg.num_attention_heads;
        let nkvh = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
        let half_rot = self.inv_freq.host.len();
        let inv_freq_ptr = self.inv_freq.cuda.as_ref().unwrap().ptr();
        let kv_mode: u32 = match cache.kv_type {
            KvCacheType::F32 => 0,
            KvCacheType::F16 => 1,
            KvCacheType::Q8_0 => 2,
        };
        let kv_row_bytes = match kv_mode {
            0 => nkvh * hd * 4,
            1 => nkvh * hd * 2,
            2 => nkvh * (hd / 32) * 34,
            _ => unreachable!(),
        };

        let mut sess = cu.begin_session()?;
        let mut h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * hc_hidden * 4)?;
        let mut normed_ptr = sess.ensure_slot(SCRATCH_NORMED, seq_len * hc_hidden * 4)?;
        let mut tmp_ptr = sess.ensure_slot(SCRATCH_TMP, seq_len * hc_lr.max(h_dim) * 4)?;
        let mut mix_w_ptr = sess.ensure_slot(SCRATCH_VIS_BIDS, seq_len * hc_hidden * 4)?;
        let mut mixed_ptr = sess.ensure_slot(SCRATCH_PLE_ALL, seq_len * h_dim * 4)?;
        let mut inj_ptr = sess.ensure_slot(SCRATCH_PLE_TOK, seq_len * hc_count * 4)?;
        let mut ff_out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, seq_len * h_dim * 4)?;
        let debug_parity = std::env::var_os("QW3N_QWEN4_PARITY").is_some() && past_len == 0;

        // 1. Token embeddings -> expand across hc_count residual streams on GPU
        let embeds = self.embed_tokens.lookup(input_ids);
        sess.htod_f32(mixed_ptr, &embeds)?;
        sess.hc_expand(mixed_ptr, h_ptr, seq_len, hc_count, h_dim)?;

        let cpu_backend = Backend::Cpu {
            num_threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        };

        for (l, layer) in self.layers.iter().enumerate() {
            // Optional Qwen4 PLE (typically only 1 layer out of 40):
            // release `sess` before calling `run_ple_pub` so `ple.key_proj`/`value_proj` can
            // safely lock `cu` without deadlocking, then re-acquire and restore `h_ptr`.
            if let Some(ple) = &layer.ple {
                let mut h_host = sess.dtoh_f32(h_ptr, seq_len * hc_hidden)?;
                drop(sess);
                self.run_ple_pub(ple, &mut h_host, input_ids, &mut cache.layers[l], seq_len);
                sess = cu.begin_session()?;
                h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * hc_hidden * 4)?;
                normed_ptr = sess.ensure_slot(SCRATCH_NORMED, seq_len * hc_hidden * 4)?;
                tmp_ptr = sess.ensure_slot(SCRATCH_TMP, seq_len * hc_lr.max(h_dim) * 4)?;
                mix_w_ptr = sess.ensure_slot(SCRATCH_VIS_BIDS, seq_len * hc_hidden * 4)?;
                mixed_ptr = sess.ensure_slot(SCRATCH_PLE_ALL, seq_len * h_dim * 4)?;
                inj_ptr = sess.ensure_slot(SCRATCH_PLE_TOK, seq_len * hc_count * 4)?;
                ff_out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, seq_len * h_dim * 4)?;
                sess.htod_f32(h_ptr, &h_host)?;
            }

            // Attention / DeltaNet Hyper-Connection pre-mix
            let attn_hc = layer
                .attn_hc
                .as_ref()
                .ok_or_else(|| Error::Backend("Qwen4 layer missing attn_hc".into()))?;
            self.run_hc_cuda(
                &mut sess, attn_hc, h_ptr, normed_ptr, tmp_ptr, mix_w_ptr, mixed_ptr, inj_ptr,
                seq_len,
            )?;

            match &layer.mixer {
                TokenMixer::LinearAttn(lin) => {
                    let num_k_heads = cfg.linear_num_key_heads;
                    let num_v_heads = cfg.linear_num_value_heads;
                    let head_k_dim = cfg.linear_key_head_dim;
                    let head_v_dim = cfg.linear_value_head_dim;
                    let key_dim = num_k_heads * head_k_dim;
                    let value_dim = num_v_heads * head_v_dim;
                    let conv_dim = 2 * key_dim + value_dim;
                    let k_sz = cfg.linear_conv_kernel_dim;

                    let qkv_in_ptr = sess.ensure_slot(SCRATCH_Q, seq_len * conv_dim * 4)?;
                    let mixed_qkv_ptr = sess.ensure_slot(SCRATCH_K, seq_len * conv_dim * 4)?;
                    let z_ptr = sess.ensure_slot(SCRATCH_V, seq_len * value_dim * 4)?;
                    let b_ptr = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * num_v_heads * 4)?;
                    let a_ptr = sess.ensure_slot(SCRATCH_MOE_META, seq_len * num_v_heads * 4)?;
                    let core_out_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, seq_len * value_dim * 4)?;

                    sess.linear(mixed_ptr, lin.in_proj_qkv.cuda_desc().unwrap(), qkv_in_ptr, seq_len)?;
                    sess.linear(mixed_ptr, lin.in_proj_z.cuda_desc().unwrap(), z_ptr, seq_len)?;
                    sess.linear(mixed_ptr, lin.in_proj_b.cuda_desc().unwrap(), b_ptr, seq_len)?;
                    sess.linear(mixed_ptr, lin.in_proj_a.cuda_desc().unwrap(), a_ptr, seq_len)?;

                    let lcache = &mut cache.layers[l];
                    if lcache.cu_conv_state.is_none() {
                        lcache.cu_conv_state =
                            Some(cu.create_buffer_f32(&vec![0.0f32; conv_dim * k_sz])?);
                    }
                    if lcache.cu_rec_state.is_none() {
                        lcache.cu_rec_state = Some(
                            cu.create_buffer_f32(&vec![0.0f32; num_v_heads * head_k_dim * head_v_dim])?,
                        );
                    }
                    let conv_state_ptr = lcache.cu_conv_state.as_ref().unwrap().ptr();
                    let rec_state_ptr = lcache.cu_rec_state.as_ref().unwrap().ptr();

                    sess.deltanet_conv1d_silu(
                        qkv_in_ptr,
                        lin.conv1d_weight.cuda.as_ref().unwrap().ptr(),
                        conv_state_ptr,
                        mixed_qkv_ptr,
                        seq_len,
                        conv_dim,
                        k_sz,
                        lcache.cu_has_linear_state,
                    )?;
                    lcache.cu_has_linear_state = true;

                    sess.deltanet_recurrence_norm(
                        mixed_qkv_ptr,
                        z_ptr,
                        b_ptr,
                        a_ptr,
                        lin.dt_bias.cuda.as_ref().unwrap().ptr(),
                        lin.a_log.cuda.as_ref().unwrap().ptr(),
                        lin.norm_weight.cuda.as_ref().unwrap().ptr(),
                        rec_state_ptr,
                        core_out_ptr,
                        seq_len,
                        num_k_heads,
                        num_v_heads,
                        head_k_dim,
                        head_v_dim,
                        eps,
                        cfg.linear_v_heads_tiled,
                        cfg.output_gate_is_sigmoid,
                    )?;
                    sess.linear(core_out_ptr, lin.out_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
                }
                TokenMixer::FullAttn(attn) => {
                    let old_bytes = past_len * kv_row_bytes;
                    let need_bytes = total_kv * kv_row_bytes;
                    let min_bytes = 256 * kv_row_bytes;
                    let (kv_k_ptr, _) = sess.ensure_kv_buf(
                        &mut cache.layers[l].cu_k,
                        old_bytes,
                        need_bytes,
                        min_bytes,
                    )?;
                    let (kv_v_ptr, _) = sess.ensure_kv_buf(
                        &mut cache.layers[l].cu_v,
                        old_bytes,
                        need_bytes,
                        min_bytes,
                    )?;

                    let q_ptr = sess.ensure_slot(SCRATCH_Q, seq_len * nh * hd * 4)?;
                    let k_ptr = sess.ensure_slot(SCRATCH_K, seq_len * nkvh * hd * 4)?;
                    let v_ptr = sess.ensure_slot(SCRATCH_V, seq_len * nkvh * hd * 4)?;
                    let attn_out_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, seq_len * nh * hd * 4)?;

                    let attn_gate_ptr = if cfg.has_attn_output_gate {
                        let q_raw_ptr = sess.ensure_slot(SCRATCH_MLP_UP, seq_len * nh * 2 * hd * 4)?;
                        let gate_ptr = sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * nh * hd * 4)?;
                        sess.linear(mixed_ptr, attn.q_proj.cuda_desc().unwrap(), q_raw_ptr, seq_len)?;
                        sess.split_q_gate(q_raw_ptr, q_ptr, gate_ptr, seq_len, nh, hd)?;
                        Some(gate_ptr)
                    } else {
                        sess.linear(mixed_ptr, attn.q_proj.cuda_desc().unwrap(), q_ptr, seq_len)?;
                        None
                    };
                    sess.linear(mixed_ptr, attn.k_proj.cuda_desc().unwrap(), k_ptr, seq_len)?;
                    sess.linear(mixed_ptr, attn.v_proj.cuda_desc().unwrap(), v_ptr, seq_len)?;

                    if let Some(qn) = &attn.q_norm {
                        sess.rmsnorm(q_ptr, qn.cuda.as_ref().map(|b| b.ptr()), q_ptr, seq_len * nh, hd, eps)?;
                    }
                    if let Some(kn) = &attn.k_norm {
                        sess.rmsnorm(k_ptr, kn.cuda.as_ref().map(|b| b.ptr()), k_ptr, seq_len * nkvh, hd, eps)?;
                    }

                    if half_rot > 0 {
                        sess.partial_rope_inplace(q_ptr, inv_freq_ptr, seq_len, past_len, nh, hd, half_rot)?;
                        sess.partial_rope_inplace(k_ptr, inv_freq_ptr, seq_len, past_len, nkvh, hd, half_rot)?;
                    }

                    // Write normalized+rotated K and raw V into GPU KV cache (F32 / F16 / Q8_0)
                    sess.rmsnorm_rope_kv(
                        k_ptr, None, false, None, kv_k_ptr, seq_len, past_len, None, nkvh, hd,
                        eps, true, kv_mode, 0,
                    )?;
                    sess.rmsnorm_rope_kv(
                        v_ptr, None, false, None, kv_v_ptr, seq_len, past_len, None, nkvh, hd,
                        eps, true, kv_mode, 0,
                    )?;

                    sess.scale_inplace(q_ptr, 1.0 / (hd as f32).sqrt(), seq_len * nh * hd)?;
                    sess.gqa_attention(
                        q_ptr, kv_k_ptr, kv_v_ptr, None, attn_out_ptr, seq_len, past_len,
                        total_kv, nh, nkvh, hd, cfg.sliding_window, kv_mode, 0,
                    )?;
                    if let Some(gate_ptr) = attn_gate_ptr {
                        sess.mul_sigmoid_inplace(attn_out_ptr, gate_ptr, seq_len * nh * hd)?;
                    }
                    sess.linear(attn_out_ptr, attn.o_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
                }
            }

            // Inject token-mixer output back into 4-stream HC residual
            sess.hc_inject_residual(h_ptr, ff_out_ptr, inj_ptr, seq_len, hc_count, h_dim)?;

            // MLP / MoE Hyper-Connection pre-mix
            let mlp_hc = layer
                .mlp_hc
                .as_ref()
                .ok_or_else(|| Error::Backend("Qwen4 layer missing mlp_hc".into()))?;
            self.run_hc_cuda(
                &mut sess, mlp_hc, h_ptr, normed_ptr, tmp_ptr, mix_w_ptr, mixed_ptr, inj_ptr,
                seq_len,
            )?;

            match &layer.ffn {
                FeedForward::Dense(mlp) => {
                    let act_ptr =
                        sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * cfg.intermediate_size * 4)?;
                    sess.mlp_gate_up_geglu(
                        mixed_ptr,
                        mlp.gate_proj.cuda_desc().unwrap(),
                        mlp.up_proj.cuda_desc().unwrap(),
                        act_ptr,
                        seq_len,
                        true,
                    )?;
                    sess.linear(act_ptr, mlp.down_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
                }
                FeedForward::Moe(moe) => {
                    let gpu_dn = WeightMatrix::cuda_packed_moe_slices(&moe.down_exps);
                    let gpu_routed_done = if let Some((dn_buf, dn_qt, dn_rb, dn_stride)) = gpu_dn {
                        let ne = cfg.num_experts;
                        let top_k = cfg.num_experts_per_tok;
                        let moe_inter = cfg.moe_intermediate_size;
                        let scores_ptr = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * ne * 4)?;
                        let ids_ptr = sess.ensure_slot(SCRATCH_MOE_META, seq_len * top_k * 4)?;
                        let wts_ptr = sess.ensure_slot(SCRATCH_MOE_X2, seq_len * top_k * 4)?;
                        let h1_ptr =
                            sess.ensure_slot(SCRATCH_MOE_H1, seq_len * top_k * moe_inter * 4)?;

                        match &moe.gate_up {
                            ExpertGateUp::Packed(gu) => {
                                if let Some((gu_buf, gu_qt, gu_rb, gu_stride)) =
                                    WeightMatrix::cuda_packed_moe_slices(gu)
                                {
                                    sess.linear(
                                        mixed_ptr,
                                        moe.router.cuda_desc().unwrap(),
                                        scores_ptr,
                                        seq_len,
                                    )?;
                                    sess.moe_topk_softmax(
                                        scores_ptr,
                                        None,
                                        ids_ptr,
                                        wts_ptr,
                                        seq_len,
                                        ne,
                                        top_k,
                                    )?;
                                    sess.moe_experts_batched(
                                        mixed_ptr, gu_buf, gu_qt, gu_rb, gu_stride, dn_buf, dn_qt,
                                        dn_rb, dn_stride, ids_ptr, wts_ptr, h1_ptr, ff_out_ptr,
                                        seq_len, top_k, h_dim, moe_inter, true,
                                    )?;
                                    true
                                } else {
                                    false
                                }
                            }
                            ExpertGateUp::Separate { gate, up } => {
                                if let (
                                    Some((g_buf, g_qt, g_rb, g_stride)),
                                    Some((u_buf, u_qt, u_rb, u_stride)),
                                ) = (
                                    WeightMatrix::cuda_packed_moe_slices(gate),
                                    WeightMatrix::cuda_packed_moe_slices(up),
                                ) {
                                    sess.linear(
                                        mixed_ptr,
                                        moe.router.cuda_desc().unwrap(),
                                        scores_ptr,
                                        seq_len,
                                    )?;
                                    sess.moe_topk_softmax(
                                        scores_ptr,
                                        None,
                                        ids_ptr,
                                        wts_ptr,
                                        seq_len,
                                        ne,
                                        top_k,
                                    )?;
                                    sess.moe_experts_separate_batched(
                                        mixed_ptr, g_buf, g_qt, g_rb, g_stride, u_buf, u_qt, u_rb,
                                        u_stride, dn_buf, dn_qt, dn_rb, dn_stride, ids_ptr,
                                        wts_ptr, h1_ptr, ff_out_ptr, seq_len, top_k, h_dim,
                                        moe_inter, true,
                                    )?;
                                    true
                                } else {
                                    false
                                }
                            }
                        }
                    } else {
                        false
                    };

                    if !gpu_routed_done {
                        // CPU-offloaded MoE layer (zero-copy mmap): run router + top-k on GPU,
                        // evaluate only the 8 routed experts on CPU (never re-locking `cu`),
                        // then run the shared expert on GPU below.
                        let ne = cfg.num_experts;
                        let top_k = cfg.num_experts_per_tok;
                        let scores_ptr = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * ne * 4)?;
                        let ids_ptr = sess.ensure_slot(SCRATCH_MOE_META, seq_len * top_k * 4)?;
                        let wts_ptr = sess.ensure_slot(SCRATCH_MOE_X2, seq_len * top_k * 4)?;
                        sess.linear(
                            mixed_ptr,
                            moe.router.cuda_desc().unwrap(),
                            scores_ptr,
                            seq_len,
                        )?;
                        sess.moe_topk_softmax(
                            scores_ptr,
                            None,
                            ids_ptr,
                            wts_ptr,
                            seq_len,
                            ne,
                            top_k,
                        )?;
                        let mixed_host = sess.dtoh_f32(mixed_ptr, seq_len * h_dim)?;
                        let ids_f32 = sess.dtoh_f32(ids_ptr, seq_len * top_k)?;
                        let wts_host = sess.dtoh_f32(wts_ptr, seq_len * top_k)?;
                        let mut acc = vec![0.0f32; seq_len * h_dim];
                        for t in 0..seq_len {
                            let xt = &mixed_host[t * h_dim..(t + 1) * h_dim];
                            let ids_u32: Vec<u32> = ids_f32[t * top_k..(t + 1) * top_k]
                                .iter()
                                .map(|&v| v.to_bits())
                                .collect();
                            let wts = &wts_host[t * top_k..(t + 1) * top_k];
                            let y = match &moe.gate_up {
                                ExpertGateUp::Packed(gu) => cpu_backend.moe_top_k(
                                    xt,
                                    gu,
                                    &moe.down_exps,
                                    &ids_u32,
                                    wts,
                                    cfg.moe_intermediate_size,
                                    true,
                                ),
                                ExpertGateUp::Separate { gate, up } => cpu_backend
                                    .moe_top_k_separate(
                                        xt,
                                        gate,
                                        up,
                                        &moe.down_exps,
                                        &ids_u32,
                                        wts,
                                        cfg.moe_intermediate_size,
                                        true,
                                    ),
                            };
                            acc[t * h_dim..(t + 1) * h_dim].copy_from_slice(&y);
                        }
                        sess.htod_f32(ff_out_ptr, &acc)?;
                    }

                    if let Some(shared) = &moe.shared_expert {
                        let sh_act_ptr = sess.ensure_slot(
                            SCRATCH_MLP_ACT,
                            seq_len * cfg.shared_expert_intermediate_size * 4,
                        )?;
                        let sh_out_ptr = sess.ensure_slot(SCRATCH_MLP_UP, seq_len * h_dim * 4)?;
                        sess.mlp_gate_up_geglu(
                            mixed_ptr,
                            shared.gate_proj.cuda_desc().unwrap(),
                            shared.up_proj.cuda_desc().unwrap(),
                            sh_act_ptr,
                            seq_len,
                            true,
                        )?;
                        sess.linear(
                            sh_act_ptr,
                            shared.down_proj.cuda_desc().unwrap(),
                            sh_out_ptr,
                            seq_len,
                        )?;
                        if let Some(sh_gate) = &moe.shared_expert_gate {
                            let sh_g_ptr = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * 4)?;
                            sess.linear(
                                mixed_ptr,
                                sh_gate.cuda_desc().unwrap(),
                                sh_g_ptr,
                                seq_len,
                            )?;
                            sess.mul_sigmoid_add(
                                ff_out_ptr, sh_out_ptr, sh_g_ptr, seq_len, h_dim,
                            )?;
                        } else {
                            sess.residual_add(
                                ff_out_ptr,
                                ff_out_ptr,
                                sh_out_ptr,
                                seq_len * h_dim,
                            )?;
                        }
                    }
                }
            }

            // Inject FFN output back into 4-stream HC residual
            sess.hc_inject_residual(h_ptr, ff_out_ptr, inj_ptr, seq_len, hc_count, h_dim)?;
            if debug_parity && (l <= 4 || l == 37 || l == 38 || l == 39) {
                let h_dbg = sess.dtoh_f32(h_ptr, seq_len * hc_hidden)?;
                let mut amax = 0.0f32;
                let mut sum2 = 0.0f64;
                let mut nans = 0usize;
                for &v in &h_dbg {
                    if !v.is_finite() {
                        nans += 1;
                    } else {
                        amax = amax.max(v.abs());
                        sum2 += (v as f64) * (v as f64);
                    }
                }
                let rms = (sum2 / h_dbg.len().max(1) as f64).sqrt();
                eprintln!(
                    "[qwen4-cuda L{l:02}] h rms={rms:.5} max={amax:.5} nans={nans} first3=[{:.5}, {:.5}, {:.5}]",
                    h_dbg[0], h_dbg[1], h_dbg[2]
                );
            }
        }

        // Final HC mixer collapses 4-stream residual -> [seq_len, h_dim] in `mixed_ptr` (`SCRATCH_PLE_ALL`)
        let final_hc = self.final_hc_mixer.as_ref().unwrap();
        self.run_hc_cuda(
            &mut sess, final_hc, h_ptr, normed_ptr, tmp_ptr, mix_w_ptr, mixed_ptr, inj_ptr,
            seq_len,
        )?;
        Ok(sess)
    }

    pub(crate) fn forward_qwen4_cuda(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        let Backend::Cuda(cu) = &self.backend else {
            return Err(Error::Backend("expected CUDA backend".into()));
        };
        let seq_len = input_ids.len();
        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;

        let mut sess = self.launch_cuda_qwen4_core(cu, input_ids, cache)?;
        let mixed_ptr = sess.ensure_slot(SCRATCH_PLE_ALL, seq_len * h_dim * 4)?;
        let (src_ptr, logits_m) = if all_logits {
            (mixed_ptr, seq_len)
        } else {
            (mixed_ptr + ((seq_len - 1) * h_dim * 4) as u64, 1)
        };
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, logits_m * vocab * 4)?;
        sess.linear(src_ptr, lm_desc, logits_ptr, logits_m)?;
        let logits = sess.dtoh_f32(logits_ptr, logits_m * vocab)?;
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok(logits)
    }

    pub(crate) fn forward_qwen4_cuda_greedy(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<u32> {
        let Backend::Cuda(cu) = &self.backend else {
            return Err(Error::Backend("expected CUDA backend".into()));
        };
        let seq_len = input_ids.len();
        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;

        let mut sess = self.launch_cuda_qwen4_core(cu, input_ids, cache)?;
        let mixed_ptr = sess.ensure_slot(SCRATCH_PLE_ALL, seq_len * h_dim * 4)?;
        let last_ptr = mixed_ptr + ((seq_len - 1) * h_dim * 4) as u64;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
        sess.linear(last_ptr, lm_desc, logits_ptr, 1)?;
        let tok = sess.argmax_u32(logits_ptr, vocab)?;
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok(tok)
    }

    /// GPU-resident Qwen4 forward pass returning `(all_logits, pre_final_hc_residual)` for MTP.
    pub(crate) fn forward_qwen4_cuda_with_hidden(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let Backend::Cuda(cu) = &self.backend else {
            return Err(Error::Backend("expected CUDA backend".into()));
        };
        let seq_len = input_ids.len();
        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let hc_hidden = self.config.hc_count * h_dim;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;

        let mut sess = self.launch_cuda_qwen4_core(cu, input_ids, cache)?;
        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * hc_hidden * 4)?;
        let mixed_ptr = sess.ensure_slot(SCRATCH_PLE_ALL, seq_len * h_dim * 4)?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, seq_len * vocab * 4)?;
        sess.linear(mixed_ptr, lm_desc, logits_ptr, seq_len)?;
        let logits = sess.dtoh_f32(logits_ptr, seq_len * vocab)?;
        let pre_hc = sess.dtoh_f32(h_ptr, seq_len * hc_hidden)?;
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok((logits, pre_hc))
    }

    /// Returns `true` if this Qwen3.5 / Qwen3.6 (`Qwen3_5` / `Qwen3_5Moe`) model can run in the
    /// single-stream GPU-resident CUDA forward path (DeltaNet + Gated FullAttn + Dense/MoE on GPU).
    pub(crate) fn can_use_qwen35_cuda_session(&self, cache: &QwenCache) -> bool {
        if std::env::var_os("QW3N_NO_QWEN35_CUDA").is_some() {
            return false;
        }
        let cfg = &self.config;
        matches!(self.backend, Backend::Cuda(_))
            && matches!(cfg.arch, QwenArch::Qwen3_5 | QwenArch::Qwen3_5Moe)
            && !cfg.has_hyper_connections()
            && !cfg.attention_bias
            && cache.rope_delta == 0
            && cache.gpu_kv_len == cache.seq_len
            && cfg.linear_key_head_dim <= 256
            && cfg.linear_value_head_dim <= 256
            && cfg.linear_value_head_dim.is_multiple_of(32)
            && cfg.linear_conv_kernel_dim <= 8
            && self.lm_head.cuda_desc().is_some()
            && self.layers.iter().all(|l| {
                l.input_layernorm.as_ref().and_then(|g| g.cuda.as_ref()).is_some()
                    && l.post_attention_layernorm
                        .as_ref()
                        .and_then(|g| g.cuda.as_ref())
                        .is_some()
            })
    }

    /// Single-stream GPU-resident Qwen3.5 / Qwen3.6 core forward pass.
    /// Leaves final normalized hidden states `[seq_len, hidden_size]` in `SCRATCH_H`.
    fn launch_cuda_qwen35_core<'a>(
        &self,
        cu: &'a crate::backend::cuda::CudaBackend,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<CudaSession<'a>> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let total_kv = past_len + seq_len;
        let h_dim = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkvh = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
        let half_rot = self.inv_freq.host.len();
        let rot_dim = half_rot * 2;
        let inv_freq_ptr = self
            .inv_freq
            .cuda
            .as_ref()
            .ok_or_else(|| Error::Backend("inv_freq missing CUDA buffer".into()))?
            .ptr();

        let kv_is_q8 = cache.kv_type == KvCacheType::Q8_0 && hd % 32 == 0;
        let kv_is_f16 = cache.kv_type == KvCacheType::F16;
        let kv_mode = if kv_is_q8 {
            2u32
        } else if kv_is_f16 {
            1u32
        } else {
            0u32
        };
        let kv_tok_bytes = if kv_is_q8 {
            nkvh * (hd / 32) * 34
        } else if kv_is_f16 {
            nkvh * hd * 2
        } else {
            nkvh * hd * 4
        };
        let min_kv_bytes = 512 * kv_tok_bytes;
        let old_kv_bytes = past_len * kv_tok_bytes;
        let need_kv_bytes = total_kv * kv_tok_bytes;

        let num_k_heads = cfg.linear_num_key_heads;
        let num_v_heads = cfg.linear_num_value_heads;
        let head_k_dim = cfg.linear_key_head_dim;
        let head_v_dim = cfg.linear_value_head_dim;
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let k_sz = cfg.linear_conv_kernel_dim;

        let embeds = self.embed_tokens.lookup(input_ids);
        let mut sess = cu.begin_session()?;
        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * h_dim * 4)?;
        let normed_ptr = sess.ensure_slot(SCRATCH_NORMED, seq_len * h_dim * 4)?;
        let ff_out_ptr = sess.ensure_slot(SCRATCH_FF_OUT, seq_len * h_dim * 4)?;
        let q_bytes = seq_len * (nh * hd * 2).max(conv_dim) * 4;
        let q_ptr = sess.ensure_slot(SCRATCH_Q, q_bytes)?;
        let k_bytes = seq_len * (nkvh * hd).max(value_dim).max(conv_dim) * 4;
        let k_ptr = sess.ensure_slot(SCRATCH_K, k_bytes)?;
        let v_bytes = seq_len * (nkvh * hd).max(value_dim) * 4;
        let v_ptr = sess.ensure_slot(SCRATCH_V, v_bytes)?;
        let attn_out_ptr = sess.ensure_slot(SCRATCH_ATTN_OUT, seq_len * (nh * hd).max(value_dim) * 4)?;
        let gate_ptr = sess.ensure_slot(SCRATCH_TMP, seq_len * (nh * hd).max(num_v_heads * 2) * 4)?;

        sess.htod_f32(h_ptr, &embeds)?;

        for (l, layer) in self.layers.iter().enumerate() {
            let in_norm = layer.input_layernorm.as_ref().unwrap().cuda.as_ref().unwrap().ptr();
            sess.rmsnorm(h_ptr, Some(in_norm), normed_ptr, seq_len, h_dim, eps)?;

            match &layer.mixer {
                TokenMixer::LinearAttn(lin) => {
                    let b_ptr = gate_ptr;
                    let a_ptr = gate_ptr + (seq_len * num_v_heads * 4) as u64;
                    sess.linear(normed_ptr, lin.in_proj_qkv.cuda_desc().unwrap(), q_ptr, seq_len)?;
                    sess.linear(normed_ptr, lin.in_proj_z.cuda_desc().unwrap(), v_ptr, seq_len)?;
                    sess.linear(normed_ptr, lin.in_proj_b.cuda_desc().unwrap(), b_ptr, seq_len)?;
                    sess.linear(normed_ptr, lin.in_proj_a.cuda_desc().unwrap(), a_ptr, seq_len)?;

                    let lc = &mut cache.layers[l];
                    if lc.cu_conv_state.is_none() {
                        lc.cu_conv_state =
                            Some(cu.create_buffer_f32(&vec![0.0f32; conv_dim * k_sz])?);
                    }
                    if lc.cu_rec_state.is_none() {
                        lc.cu_rec_state = Some(
                            cu.create_buffer_f32(&vec![0.0f32; num_v_heads * head_k_dim * head_v_dim])?,
                        );
                    }
                    let conv_state_ptr = lc.cu_conv_state.as_ref().unwrap().ptr();
                    let rec_state_ptr = lc.cu_rec_state.as_ref().unwrap().ptr();

                    let conv_w_ptr = lin.conv1d_weight.cuda.as_ref().unwrap().ptr();
                    sess.deltanet_conv1d_silu(
                        q_ptr,
                        conv_w_ptr,
                        conv_state_ptr,
                        k_ptr,
                        seq_len,
                        conv_dim,
                        k_sz,
                        lc.cu_has_linear_state,
                    )?;
                    lc.cu_has_linear_state = true;

                    sess.deltanet_recurrence_norm(
                        k_ptr,
                        v_ptr,
                        b_ptr,
                        a_ptr,
                        lin.dt_bias.cuda.as_ref().unwrap().ptr(),
                        lin.a_log.cuda.as_ref().unwrap().ptr(),
                        lin.norm_weight.cuda.as_ref().unwrap().ptr(),
                        rec_state_ptr,
                        attn_out_ptr,
                        seq_len,
                        num_k_heads,
                        num_v_heads,
                        head_k_dim,
                        head_v_dim,
                        eps,
                        cfg.linear_v_heads_tiled,
                        cfg.output_gate_is_sigmoid,
                    )?;

                    sess.linear(attn_out_ptr, lin.out_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
                }
                TokenMixer::FullAttn(attn) => {
                    let (kv_k_ptr, _) = sess.ensure_kv_buf(
                        &mut cache.layers[l].cu_k,
                        old_kv_bytes,
                        need_kv_bytes,
                        min_kv_bytes,
                    )?;
                    let (kv_v_ptr, _) = sess.ensure_kv_buf(
                        &mut cache.layers[l].cu_v,
                        old_kv_bytes,
                        need_kv_bytes,
                        min_kv_bytes,
                    )?;

                    if cfg.has_attn_output_gate {
                        let q_raw_ptr = sess.ensure_slot(SCRATCH_VIS_BIDS, seq_len * nh * hd * 2 * 4)?;
                        sess.linear(normed_ptr, attn.q_proj.cuda_desc().unwrap(), q_raw_ptr, seq_len)?;
                        sess.split_q_gate(q_raw_ptr, q_ptr, gate_ptr, seq_len, nh, hd)?;
                    } else {
                        sess.linear(normed_ptr, attn.q_proj.cuda_desc().unwrap(), q_ptr, seq_len)?;
                    }
                    sess.linear(normed_ptr, attn.k_proj.cuda_desc().unwrap(), k_ptr, seq_len)?;
                    sess.linear(normed_ptr, attn.v_proj.cuda_desc().unwrap(), v_ptr, seq_len)?;

                    if let Some(qn) = attn.q_norm.as_ref().and_then(|g| g.cuda.as_ref()) {
                        sess.rmsnorm(q_ptr, Some(qn.ptr()), q_ptr, seq_len * nh, hd, eps)?;
                    }
                    if let Some(kn) = attn.k_norm.as_ref().and_then(|g| g.cuda.as_ref()) {
                        sess.rmsnorm(k_ptr, Some(kn.ptr()), k_ptr, seq_len * nkvh, hd, eps)?;
                    }
                    if rot_dim < hd {
                        sess.partial_rope_inplace(q_ptr, inv_freq_ptr, seq_len, past_len, nh, hd, rot_dim)?;
                        sess.partial_rope_inplace(k_ptr, inv_freq_ptr, seq_len, past_len, nkvh, hd, rot_dim)?;
                        sess.rmsnorm_rope_kv(
                            k_ptr, None, false, None, kv_k_ptr, seq_len, past_len, None, nkvh, hd,
                            eps, true, kv_mode, 0,
                        )?;
                    } else {
                        sess.rmsnorm_rope_kv(
                            q_ptr, None, false, Some(inv_freq_ptr), q_ptr, seq_len, past_len, None,
                            nh, hd, eps, false, 0, 0,
                        )?;
                        sess.rmsnorm_rope_kv(
                            k_ptr, None, false, Some(inv_freq_ptr), kv_k_ptr, seq_len, past_len,
                            None, nkvh, hd, eps, true, kv_mode, 0,
                        )?;
                    }
                    sess.rmsnorm_rope_kv(
                        v_ptr, None, false, None, kv_v_ptr, seq_len, past_len, None, nkvh, hd, eps,
                        true, kv_mode, 0,
                    )?;

                    sess.scale_inplace(q_ptr, 1.0 / (hd as f32).sqrt(), seq_len * nh * hd)?;
                    sess.gqa_attention(
                        q_ptr,
                        kv_k_ptr,
                        kv_v_ptr,
                        None,
                        attn_out_ptr,
                        seq_len,
                        past_len,
                        total_kv,
                        nh,
                        nkvh,
                        hd,
                        cfg.sliding_window,
                        kv_mode,
                        0,
                    )?;
                    if cfg.has_attn_output_gate {
                        sess.mul_sigmoid_inplace(attn_out_ptr, gate_ptr, seq_len * nh * hd)?;
                    }
                    sess.linear(attn_out_ptr, attn.o_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
                }
            }
            sess.residual_add(h_ptr, h_ptr, ff_out_ptr, seq_len * h_dim)?;

            let post_norm = layer
                .post_attention_layernorm
                .as_ref()
                .unwrap()
                .cuda
                .as_ref()
                .unwrap()
                .ptr();
            sess.rmsnorm(h_ptr, Some(post_norm), normed_ptr, seq_len, h_dim, eps)?;

            match &layer.ffn {
                FeedForward::Dense(mlp) => {
                    let act_ptr =
                        sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * cfg.intermediate_size * 4)?;
                    sess.mlp_gate_up_geglu(
                        normed_ptr,
                        mlp.gate_proj.cuda_desc().unwrap(),
                        mlp.up_proj.cuda_desc().unwrap(),
                        act_ptr,
                        seq_len,
                        true,
                    )?;
                    sess.linear(act_ptr, mlp.down_proj.cuda_desc().unwrap(), ff_out_ptr, seq_len)?;
                }
                FeedForward::Moe(moe) => {
                    let ne = cfg.num_experts;
                    let top_k = cfg.num_experts_per_tok;
                    let moe_inter = cfg.moe_intermediate_size;
                    let scores_ptr = sess.ensure_slot(SCRATCH_MOE_SCORES, seq_len * ne * 4)?;
                    let ids_ptr = sess.ensure_slot(SCRATCH_MOE_META, seq_len * top_k * 4)?;
                    let wts_ptr = sess.ensure_slot(SCRATCH_MOE_X2, seq_len * top_k * 4)?;
                    let h1_ptr =
                        sess.ensure_slot(SCRATCH_MOE_H1, seq_len * top_k * moe_inter * 4)?;

                    let mut handled_gpu = false;
                    if let Some(router_desc) = moe.router.cuda_desc() {
                        sess.linear(normed_ptr, router_desc, scores_ptr, seq_len)?;
                        sess.moe_topk_softmax(scores_ptr, None, ids_ptr, wts_ptr, seq_len, ne, top_k)?;
                        match &moe.gate_up {
                            ExpertGateUp::Packed(gu) => {
                                if let (
                                    Some((gu_buf, gu_qt, gu_rb, gu_stride)),
                                    Some((dn_buf, dn_qt, dn_rb, dn_stride)),
                                ) = (
                                    WeightMatrix::cuda_packed_moe_slices(gu),
                                    WeightMatrix::cuda_packed_moe_slices(&moe.down_exps),
                                ) {
                                    sess.moe_experts_batched(
                                        normed_ptr, gu_buf, gu_qt, gu_rb, gu_stride, dn_buf, dn_qt,
                                        dn_rb, dn_stride, ids_ptr, wts_ptr, h1_ptr, ff_out_ptr,
                                        seq_len, top_k, h_dim, moe_inter, true,
                                    )?;
                                    handled_gpu = true;
                                }
                            }
                            ExpertGateUp::Separate { gate, up } => {
                                if let (
                                    Some((g_buf, g_qt, g_rb, g_stride)),
                                    Some((u_buf, u_qt, u_rb, u_stride)),
                                    Some((dn_buf, dn_qt, dn_rb, dn_stride)),
                                ) = (
                                    WeightMatrix::cuda_packed_moe_slices(gate),
                                    WeightMatrix::cuda_packed_moe_slices(up),
                                    WeightMatrix::cuda_packed_moe_slices(&moe.down_exps),
                                ) {
                                    sess.moe_experts_separate_batched(
                                        normed_ptr, g_buf, g_qt, g_rb, g_stride, u_buf, u_qt, u_rb,
                                        u_stride, dn_buf, dn_qt, dn_rb, dn_stride, ids_ptr,
                                        wts_ptr, h1_ptr, ff_out_ptr, seq_len, top_k, h_dim,
                                        moe_inter, true,
                                    )?;
                                    handled_gpu = true;
                                }
                            }
                        }
                    }

                    if !handled_gpu {
                        let normed_host = sess.dtoh_f32(normed_ptr, seq_len * h_dim)?;
                        let ids_f32 = sess.dtoh_f32(ids_ptr, seq_len * top_k)?;
                        let wts_host = sess.dtoh_f32(wts_ptr, seq_len * top_k)?;
                        let mut acc = vec![0.0f32; seq_len * h_dim];
                        let cpu_backend = Backend::Cpu {
                            num_threads: crate::backend::cpu::default_cpu_threads(),
                        };
                        for t in 0..seq_len {
                            let x_tok = &normed_host[t * h_dim..(t + 1) * h_dim];
                            let out_tok = &mut acc[t * h_dim..(t + 1) * h_dim];
                            for ki in 0..top_k {
                                let eid = ids_f32[t * top_k + ki].to_bits() as usize;
                                let w_e = wts_host[t * top_k + ki];
                                let eo = match &moe.gate_up {
                                    ExpertGateUp::Packed(gu) => {
                                        let gu_out = cpu_backend.linear(x_tok, &gu[eid], None, 1);
                                        let (g, u) = gu_out.split_at(moe_inter);
                                        let mut a = vec![0.0f32; moe_inter];
                                        for i in 0..moe_inter {
                                            let gv = g[i];
                                            a[i] = (gv / (1.0 + (-gv).exp())) * u[i];
                                        }
                                        cpu_backend.linear(&a, &moe.down_exps[eid], None, 1)
                                    }
                                    ExpertGateUp::Separate { gate, up } => cpu_backend.mlp_geglu(
                                        x_tok,
                                        &gate[eid],
                                        &up[eid],
                                        &moe.down_exps[eid],
                                        1,
                                        true,
                                    ),
                                };
                                for d in 0..h_dim {
                                    out_tok[d] += w_e * eo[d];
                                }
                            }
                        }
                        sess.htod_f32(ff_out_ptr, &acc)?;
                    }
                    if let Some(sh) = &moe.shared_expert {
                        let sh_inter = sh.gate_proj.out_features;
                        let sh_act_ptr = sess.ensure_slot(SCRATCH_MLP_ACT, seq_len * sh_inter * 4)?;
                        let sh_out_ptr = sess.ensure_slot(SCRATCH_MLP_UP, seq_len * h_dim * 4)?;
                        sess.mlp_gate_up_geglu(
                            normed_ptr,
                            sh.gate_proj.cuda_desc().unwrap(),
                            sh.up_proj.cuda_desc().unwrap(),
                            sh_act_ptr,
                            seq_len,
                            true,
                        )?;
                        sess.linear(sh_act_ptr, sh.down_proj.cuda_desc().unwrap(), sh_out_ptr, seq_len)?;
                        if let Some(sh_gate) = &moe.shared_expert_gate {
                            let sg_ptr = sess.ensure_slot(SCRATCH_PLE_TOK, seq_len * 4)?;
                            sess.linear(normed_ptr, sh_gate.cuda_desc().unwrap(), sg_ptr, seq_len)?;
                            sess.mul_sigmoid_add(ff_out_ptr, sh_out_ptr, sg_ptr, seq_len, h_dim)?;
                        } else {
                            sess.residual_add(ff_out_ptr, ff_out_ptr, sh_out_ptr, seq_len * h_dim)?;
                        }
                    }
                }
            }
            sess.residual_add(h_ptr, h_ptr, ff_out_ptr, seq_len * h_dim)?;
        }

        if let Some(fnorm) = &self.final_norm {
            sess.rmsnorm(
                h_ptr,
                fnorm.cuda.as_ref().map(|b| b.ptr()),
                h_ptr,
                seq_len,
                h_dim,
                eps,
            )?;
        }
        Ok(sess)
    }

    pub(crate) fn forward_qwen35_cuda(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        let Backend::Cuda(cu) = &self.backend else {
            return Err(Error::Backend("expected CUDA backend".into()));
        };
        let seq_len = input_ids.len();
        let h_dim = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;

        let mut sess = self.launch_cuda_qwen35_core(cu, input_ids, cache)?;
        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * h_dim * 4)?;
        let (src_ptr, logits_m) = if all_logits {
            (h_ptr, seq_len)
        } else {
            (h_ptr + ((seq_len - 1) * h_dim * 4) as u64, 1)
        };
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, logits_m * vocab * 4)?;
        sess.linear(src_ptr, lm_desc, logits_ptr, logits_m)?;
        let logits = sess.dtoh_f32(logits_ptr, logits_m * vocab)?;
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok(logits)
    }

    pub(crate) fn forward_qwen35_cuda_greedy(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<u32> {
        let Backend::Cuda(cu) = &self.backend else {
            return Err(Error::Backend("expected CUDA backend".into()));
        };
        let seq_len = input_ids.len();
        let h_dim = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;

        let mut sess = self.launch_cuda_qwen35_core(cu, input_ids, cache)?;
        let h_ptr = sess.ensure_slot(SCRATCH_H, seq_len * h_dim * 4)?;
        let src_ptr = h_ptr + ((seq_len - 1) * h_dim * 4) as u64;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
        sess.linear(src_ptr, lm_desc, logits_ptr, 1)?;
        let tok = sess.argmax_u32(logits_ptr, vocab)?;
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok(tok)
    }

    /// Snapshot both CPU and CUDA recurrent DeltaNet state for lossless MTP rollback.
    pub(crate) fn snapshot_cache_for_rollback(
        &self,
        cache: &QwenCache,
    ) -> Result<crate::model::cache::CacheRollbackSnapshot> {
        let mut snap = cache.snapshot_for_rollback();
        if let Backend::Cuda(cu) = &self.backend {
            let sess = cu.begin_session()?;
            for (l, lcache) in cache.layers.iter().enumerate() {
                if lcache.cu_has_linear_state {
                    if let Some(cb) = &lcache.cu_conv_state {
                        snap.layers[l].conv_state =
                            sess.dtoh_f32(cb.ptr(), lcache.conv_dim * lcache.conv_kernel_size)?;
                    }
                    if let Some(rb) = &lcache.cu_rec_state {
                        snap.layers[l].recurrent_state = sess.dtoh_f32(
                            rb.ptr(),
                            lcache.num_v_heads * lcache.head_k_dim * lcache.head_v_dim,
                        )?;
                    }
                    snap.layers[l].has_linear_state = true;
                }
            }
        }
        Ok(snap)
    }

    /// Restore both CPU and CUDA recurrent DeltaNet state after MTP rollback.
    pub(crate) fn restore_cache_snapshot(
        &self,
        cache: &mut QwenCache,
        snap: crate::model::cache::CacheRollbackSnapshot,
    ) -> Result<()> {
        cache.restore_snapshot(snap);
        if let Backend::Cuda(cu) = &self.backend {
            let mut sess = cu.begin_session()?;
            for lcache in &mut cache.layers {
                if let Some(cb) = &lcache.cu_conv_state {
                    sess.htod_f32(cb.ptr(), &lcache.conv_state)?;
                }
                if let Some(rb) = &lcache.cu_rec_state {
                    sess.htod_f32(rb.ptr(), &lcache.recurrent_state)?;
                }
                lcache.cu_has_linear_state = lcache.has_linear_state;
            }
        }
        Ok(())
    }
}

fn argmax_host(logits: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    best_i
}
