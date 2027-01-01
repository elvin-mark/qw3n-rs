//! Single-stream GPU-resident NVIDIA CUDA forward pass for Qwen3 and Qwen3-MoE.

use crate::backend::cuda::{
    CudaSession, SCRATCH_ATTN_OUT, SCRATCH_FF_OUT, SCRATCH_H, SCRATCH_K, SCRATCH_LOGITS,
    SCRATCH_MLP_ACT, SCRATCH_MOE_H1, SCRATCH_MOE_META, SCRATCH_MOE_SCORES, SCRATCH_MOE_X2,
    SCRATCH_NORMED, SCRATCH_Q, SCRATCH_V,
};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::model::cache::{KvCacheType, QwenCache};
use crate::model::{ExpertGateUp, FeedForward, QwenModel, TokenMixer};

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
        let mut sess = cu.begin_session()?;
        self.launch_cuda_core(&mut sess, &embeds, seq_len, past_len, cache)?;

        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;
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
        let mut sess = cu.begin_session()?;
        self.launch_cuda_core(&mut sess, &embeds, 1, past_len, cache)?;

        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .cuda_desc()
            .ok_or_else(|| Error::Backend("lm_head missing CUDA buffer".into()))?;
        let h_ptr = sess.ensure_slot(SCRATCH_H, h_dim * 4)?;
        let logits_ptr = sess.ensure_slot(SCRATCH_LOGITS, vocab * 4)?;
        sess.linear(h_ptr, lm_desc, logits_ptr, 1)?;
        let tok = sess.argmax_u32(logits_ptr, vocab)?;
        cache.seq_len += 1;
        cache.gpu_kv_len += 1;
        Ok(tok)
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

        sess.htod_f32(h_ptr, embeds)?;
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
                None,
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
                None,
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
                None,
                nkvh,
                hd,
                eps,
                true,
                kv_mode,
                0,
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
                    let ExpertGateUp::Packed(gu) = &moe.gate_up else {
                        return Err(Error::Backend("CudaSession MoE requires packed experts".into()));
                    };
                    let (gu_buf, gu_qt, gu_rb, gu_stride) =
                        WeightMatrix::cuda_packed_moe_slices(gu)
                            .ok_or_else(|| Error::Backend("MoE gate_up missing packed CUDA buf".into()))?;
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
                    let ones = vec![1.0f32; ne];
                    let ones_buf = match &self.backend {
                        Backend::Cuda(cu) => cu.create_buffer_f32(&ones)?,
                        _ => unreachable!(),
                    };
                    sess.moe_topk_softmax(
                        scores_ptr,
                        ones_buf.ptr(),
                        ids_ptr,
                        wts_ptr,
                        seq_len,
                        ne,
                        top_k,
                    )?;
                    sess.moe_experts_batched(
                        normed_ptr,
                        gu_buf,
                        gu_qt,
                        gu_rb,
                        gu_stride,
                        dn_buf,
                        dn_qt,
                        dn_rb,
                        dn_stride,
                        ids_ptr,
                        wts_ptr,
                        h1_ptr,
                        ff_out_ptr,
                        seq_len,
                        top_k,
                        h_dim,
                        moe_inter,
                        true,
                    )?;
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
