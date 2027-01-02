//! Single-command-buffer GPU-resident Apple Metal forward pass for Qwen3 and Qwen3-MoE.

use crate::backend::metal::{
    MetalSession, METAL_SCRATCH_ARGMAX_OUT, METAL_SCRATCH_ARGMAX_TMP, METAL_SCRATCH_ATTN_OUT,
    METAL_SCRATCH_ATTN_SPLIT, METAL_SCRATCH_FF_OUT, METAL_SCRATCH_H, METAL_SCRATCH_K,
    METAL_SCRATCH_LOGITS, METAL_SCRATCH_MLP_ACT, METAL_SCRATCH_MOE_H1, METAL_SCRATCH_MOE_META,
    METAL_SCRATCH_MOE_SCORES, METAL_SCRATCH_MOE_X2, METAL_SCRATCH_NORMED, METAL_SCRATCH_Q,
    METAL_SCRATCH_V,
};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::model::cache::{KvCacheType, QwenCache};
use crate::model::{ExpertGateUp, FeedForward, QwenModel, TokenMixer};

impl QwenModel {
    pub(crate) fn forward_metal(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        if self.config.attention_bias {
            return self.forward_metal_fallback(input_ids, cache, all_logits);
        }
        let Backend::Metal(mt) = &self.backend else {
            return Err(Error::Backend("expected Metal backend".into()));
        };
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let mut sess = mt.begin_session()?;
        self.encode_metal_core(&mut sess, &embeds, seq_len, past_len, cache)?;

        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .metal_desc()
            .ok_or_else(|| Error::Backend("lm_head missing Metal buffer".into()))?;
        let h_buf = sess.ensure_slot(METAL_SCRATCH_H, seq_len * h_dim * 4)?;
        let (h_off, logits_m) = if all_logits {
            (0usize, seq_len)
        } else {
            ((seq_len - 1) * h_dim * 4, 1)
        };
        let logits_buf = sess.ensure_slot(METAL_SCRATCH_LOGITS, logits_m * vocab * 4)?;
        sess.linear(h_buf, h_off, lm_desc, logits_buf, logits_m)?;
        let logits = sess.read_f32(logits_buf, 0, logits_m * vocab);
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok(logits)
    }

    pub(crate) fn forward_metal_greedy(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<u32> {
        if self.config.attention_bias {
            let logits = self.forward_metal_fallback(input_ids, cache, false)?;
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            return Ok(best_i);
        }
        let Backend::Metal(mt) = &self.backend else {
            return Err(Error::Backend("expected Metal backend".into()));
        };
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let mut sess = mt.begin_session()?;
        self.encode_metal_core(&mut sess, &embeds, 1, past_len, cache)?;

        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .metal_desc()
            .ok_or_else(|| Error::Backend("lm_head missing Metal buffer".into()))?;
        let h_buf = sess.ensure_slot(METAL_SCRATCH_H, h_dim * 4)?;
        let logits_buf = sess.ensure_slot(METAL_SCRATCH_LOGITS, vocab * 4)?;
        let argmax_tmp = sess.ensure_slot(METAL_SCRATCH_ARGMAX_TMP, 512 * 8)?;
        let argmax_out = sess.ensure_slot(METAL_SCRATCH_ARGMAX_OUT, 16)?;
        sess.linear(h_buf, 0, lm_desc, logits_buf, 1)?;
        sess.argmax_launch(logits_buf, 0, vocab, argmax_tmp, argmax_out, 0);
        let tok = sess.read_u32_scalar(argmax_out);
        cache.seq_len += 1;
        cache.gpu_kv_len += 1;
        Ok(tok)
    }

    fn forward_metal_fallback(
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

    fn encode_metal_core(
        &self,
        sess: &mut MetalSession<'_>,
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

        let h_buf = sess.ensure_slot(METAL_SCRATCH_H, seq_len * h_dim * 4)?;
        let normed_buf = sess.ensure_slot(METAL_SCRATCH_NORMED, seq_len * h_dim * 4)?;
        let q_buf = sess.ensure_slot(METAL_SCRATCH_Q, seq_len * nh * hd * 4)?;
        let k_buf = sess.ensure_slot(METAL_SCRATCH_K, seq_len * nkvh * hd * 4)?;
        let v_buf = sess.ensure_slot(METAL_SCRATCH_V, seq_len * nkvh * hd * 4)?;
        let attn_out_buf = sess.ensure_slot(METAL_SCRATCH_ATTN_OUT, seq_len * nh * hd * 4)?;
        let ff_out_buf = sess.ensure_slot(METAL_SCRATCH_FF_OUT, seq_len * h_dim * 4)?;
        let split_buf = sess.ensure_slot(METAL_SCRATCH_ATTN_SPLIT, nh * 32 * (hd + 2) * 4)?;

        sess.write_f32(h_buf, embeds);
        let inv_freq = self.inv_freq.metal.as_ref().unwrap();
        let rotary_dim = cfg.rotary_dim();

        for (l, layer) in self.layers.iter().enumerate() {
            let TokenMixer::FullAttn(attn) = &layer.mixer else {
                return Err(Error::Backend(
                    "MetalSession only handles FullAttn layers".into(),
                ));
            };
            sess.ensure_kv_buf(&mut cache.layers[l].mt_k, old_bytes, need_bytes, min_bytes)?;
            sess.ensure_kv_buf(&mut cache.layers[l].mt_v, old_bytes, need_bytes, min_bytes)?;
            let kv_k = cache.layers[l].mt_k.as_ref().unwrap();
            let kv_v = cache.layers[l].mt_v.as_ref().unwrap();

            let in_norm = layer.input_layernorm.as_ref().unwrap().metal.as_ref().unwrap();
            sess.rmsnorm(h_buf, Some(in_norm), normed_buf, seq_len, h_dim, eps);

            sess.linear(normed_buf, 0, attn.q_proj.metal_desc().unwrap(), q_buf, seq_len)?;
            sess.linear(normed_buf, 0, attn.k_proj.metal_desc().unwrap(), k_buf, seq_len)?;
            sess.linear(normed_buf, 0, attn.v_proj.metal_desc().unwrap(), v_buf, seq_len)?;

            let qn = attn.q_norm.as_ref().and_then(|g| g.metal.as_ref());
            let kn = attn.k_norm.as_ref().and_then(|g| g.metal.as_ref());

            sess.rmsnorm_rope_kv(
                q_buf,
                qn,
                qn.is_some(),
                Some(inv_freq),
                rotary_dim,
                q_buf.raw,
                seq_len,
                past_len,
                nh,
                hd,
                eps,
                false,
                0,
                0,
            )?;
            sess.rmsnorm_rope_kv(
                k_buf,
                kn,
                kn.is_some(),
                Some(inv_freq),
                rotary_dim,
                kv_k.raw(),
                seq_len,
                past_len,
                nkvh,
                hd,
                eps,
                true,
                kv_mode,
                0,
            )?;
            sess.rmsnorm_rope_kv(
                v_buf,
                None,
                false,
                None,
                0,
                kv_v.raw(),
                seq_len,
                past_len,
                nkvh,
                hd,
                eps,
                true,
                kv_mode,
                0,
            )?;

            sess.scale_inplace(q_buf, 1.0 / (hd as f32).sqrt(), seq_len * nh * hd);
            sess.gqa_attention(
                q_buf,
                kv_k,
                kv_v,
                None,
                attn_out_buf,
                split_buf,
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
            sess.linear(attn_out_buf, 0, attn.o_proj.metal_desc().unwrap(), ff_out_buf, seq_len)?;
            sess.ple_combine(h_buf, ff_out_buf, h_buf, seq_len * h_dim, 1.0);

            let post_norm = layer
                .post_attention_layernorm
                .as_ref()
                .unwrap()
                .metal
                .as_ref()
                .unwrap();
            sess.rmsnorm(h_buf, Some(post_norm), normed_buf, seq_len, h_dim, eps);

            match &layer.ffn {
                FeedForward::Dense(mlp) => {
                    let act_buf =
                        sess.ensure_slot(METAL_SCRATCH_MLP_ACT, seq_len * cfg.intermediate_size * 4)?;
                    sess.mlp_gate_up_geglu(
                        normed_buf,
                        mlp.gate_proj.metal_desc().unwrap(),
                        mlp.up_proj.metal_desc().unwrap(),
                        act_buf,
                        seq_len,
                        true,
                    )?;
                    sess.linear(act_buf, 0, mlp.down_proj.metal_desc().unwrap(), ff_out_buf, seq_len)?;
                }
                FeedForward::Moe(moe) => {
                    let (dn_buf, dn_off, dn_qt, dn_rb, dn_stride) =
                        WeightMatrix::metal_packed_moe_slices(&moe.down_exps)
                            .ok_or_else(|| Error::Backend("MoE down missing packed Metal buf".into()))?;

                    let ne = cfg.num_experts;
                    let top_k = cfg.num_experts_per_tok;
                    let moe_inter = cfg.moe_intermediate_size;
                    let scores_buf = sess.ensure_slot(METAL_SCRATCH_MOE_SCORES, seq_len * ne * 4)?;
                    let ids_buf = sess.ensure_slot(METAL_SCRATCH_MOE_META, seq_len * top_k * 4)?;
                    let wts_buf = sess.ensure_slot(METAL_SCRATCH_MOE_X2, seq_len * top_k * 4)?;
                    let h1_buf =
                        sess.ensure_slot(METAL_SCRATCH_MOE_H1, seq_len * top_k * moe_inter * 4)?;

                    sess.linear(normed_buf, 0, moe.router.metal_desc().unwrap(), scores_buf, seq_len)?;
                    let ones = vec![1.0f32; ne];
                    let ones_buf = match &self.backend {
                        Backend::Metal(mt) => mt.create_buffer_f32(&ones)?,
                        _ => unreachable!(),
                    };
                    sess.moe_topk_softmax(
                        scores_buf,
                        &ones_buf,
                        ids_buf,
                        wts_buf,
                        0,
                        seq_len,
                        ne,
                        top_k,
                    );
                    match &moe.gate_up {
                        ExpertGateUp::Packed(gu) => {
                            let (gu_buf, gu_off, gu_qt, gu_rb, gu_stride) =
                                WeightMatrix::metal_packed_moe_slices(gu)
                                    .ok_or_else(|| Error::Backend("MoE gate_up missing packed Metal buf".into()))?;
                            sess.moe_experts_batched(
                                normed_buf, gu_buf, gu_off, gu_qt, gu_rb, gu_stride, dn_buf,
                                dn_off, dn_qt, dn_rb, dn_stride, ids_buf, wts_buf, 0, h1_buf,
                                ff_out_buf, seq_len, top_k, h_dim, moe_inter, true,
                            )?;
                        }
                        ExpertGateUp::Separate { gate, up } => {
                            let (g_buf, g_off, g_qt, g_rb, g_stride) =
                                WeightMatrix::metal_packed_moe_slices(gate)
                                    .ok_or_else(|| Error::Backend("MoE gate missing packed Metal buf".into()))?;
                            let (u_buf, u_off, u_qt, u_rb, u_stride) =
                                WeightMatrix::metal_packed_moe_slices(up)
                                    .ok_or_else(|| Error::Backend("MoE up missing packed Metal buf".into()))?;
                            sess.moe_experts_separate_batched(
                                normed_buf, g_buf, g_off, g_qt, g_rb, g_stride, u_buf, u_off,
                                u_qt, u_rb, u_stride, dn_buf, dn_off, dn_qt, dn_rb, dn_stride,
                                ids_buf, wts_buf, 0, h1_buf, ff_out_buf, seq_len, top_k, h_dim,
                                moe_inter, true,
                            )?;
                        }
                    }
                }
            }
            sess.ple_combine(h_buf, ff_out_buf, h_buf, seq_len * h_dim, 1.0);
        }

        if let Some(fnorm) = &self.final_norm {
            sess.rmsnorm(h_buf, fnorm.metal.as_ref(), h_buf, seq_len, h_dim, eps);
        }
        Ok(())
    }
}
