//! Single-command-buffer GPU-resident Vulkan forward pass for Qwen2.5, Qwen3, and Qwen3-MoE.

use crate::backend::vulkan::{
    VulkanSession, VK_SCRATCH_ARGMAX_OUT, VK_SCRATCH_ARGMAX_TMP, VK_SCRATCH_ATTN_OUT,
    VK_SCRATCH_ATTN_SPLIT, VK_SCRATCH_FF_OUT, VK_SCRATCH_H, VK_SCRATCH_K, VK_SCRATCH_LOGITS,
    VK_SCRATCH_MLP_ACT, VK_SCRATCH_MLP_UP, VK_SCRATCH_MOE_H1, VK_SCRATCH_MOE_META,
    VK_SCRATCH_MOE_SCORES, VK_SCRATCH_NORMED, VK_SCRATCH_Q, VK_SCRATCH_V,
};
use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::model::cache::{KvCacheType, QwenCache};
use crate::model::{ExpertGateUp, FeedForward, QwenModel, TokenMixer};

impl QwenModel {
    pub(crate) fn forward_vulkan(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        let Backend::Vulkan(vk) = &self.backend else {
            return Err(Error::Backend("expected Vulkan backend".into()));
        };
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let mut sess = vk.begin_session()?;
        self.record_vulkan_core(&mut sess, &embeds, seq_len, past_len, cache)?;

        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("lm_head missing Vulkan buffer".into()))?;
        let h_buf = sess.ensure_slot(VK_SCRATCH_H, seq_len * h_dim * 4)?;
        let (x_off, logits_m) = if all_logits {
            (0usize, seq_len)
        } else {
            ((seq_len - 1) * h_dim, 1)
        };
        let out_buf = sess.ensure_slot(VK_SCRATCH_LOGITS, logits_m * vocab * 4)?;
        sess.linear(h_buf, x_off, lm_desc, out_buf, logits_m)?;
        let logits = sess.read_f32(out_buf, 0, logits_m * vocab)?;
        cache.seq_len += seq_len;
        cache.gpu_kv_len += seq_len;
        Ok(logits)
    }

    pub(crate) fn forward_vulkan_greedy(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<u32> {
        let Backend::Vulkan(vk) = &self.backend else {
            return Err(Error::Backend("expected Vulkan backend".into()));
        };
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let mut sess = vk.begin_session()?;
        self.record_vulkan_core(&mut sess, &embeds, 1, past_len, cache)?;

        let vocab = self.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let lm_desc = self
            .lm_head
            .vulkan_desc()
            .ok_or_else(|| Error::Backend("lm_head missing Vulkan buffer".into()))?;
        let h_buf = sess.ensure_slot(VK_SCRATCH_H, h_dim * 4)?;
        let logits_buf = sess.ensure_slot(VK_SCRATCH_LOGITS, vocab * 4)?;
        let argmax_tmp = sess.ensure_slot(VK_SCRATCH_ARGMAX_TMP, 512 * 8)?;
        let argmax_out = sess.ensure_slot(VK_SCRATCH_ARGMAX_OUT, 16)?;

        sess.linear(h_buf, 0, lm_desc, logits_buf, 1)?;
        sess.argmax_launch(logits_buf, 0, vocab, argmax_tmp, argmax_out, 0)?;
        let tok = sess.read_u32_scalar(argmax_out)?;
        cache.seq_len += 1;
        cache.gpu_kv_len += 1;
        Ok(tok)
    }

    fn record_vulkan_core(
        &self,
        sess: &mut VulkanSession<'_>,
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
        let kv_dst_mode = if kv_is_q8 { 2u32 } else { 1u32 };
        let inv_freq = self.inv_freq.vulkan.as_ref().unwrap();
        let rotary_dim = cfg.rotary_dim();

        let kv_tok_u32s = if kv_is_q8 {
            nkvh * (hd / 32) * 9 * 2
        } else {
            nkvh * hd
        };
        let min_u32s = 512 * kv_tok_u32s;
        let old_u32s = past_len * kv_tok_u32s;
        let need_u32s = total_kv * kv_tok_u32s;

        let h_buf = sess.ensure_slot(VK_SCRATCH_H, seq_len * h_dim * 4)?;
        let normed_buf = sess.ensure_slot(VK_SCRATCH_NORMED, seq_len * h_dim * 4)?;
        let q_buf = sess.ensure_slot(VK_SCRATCH_Q, seq_len * nh * hd * 4)?;
        let k_buf = sess.ensure_slot(VK_SCRATCH_K, seq_len * nkvh * hd * 4)?;
        let v_buf = sess.ensure_slot(VK_SCRATCH_V, seq_len * nkvh * hd * 4)?;
        let attn_out_buf = sess.ensure_slot(VK_SCRATCH_ATTN_OUT, seq_len * nh * hd * 4)?;
        let ff_out_buf = sess.ensure_slot(VK_SCRATCH_FF_OUT, seq_len * h_dim * 4)?;
        let split_buf = sess.ensure_slot(VK_SCRATCH_ATTN_SPLIT, nh * 32 * (hd + 2) * 4)?;

        sess.write_f32(h_buf, embeds);

        for (l, layer) in self.layers.iter().enumerate() {
            let TokenMixer::FullAttn(attn) = &layer.mixer else {
                return Err(Error::Backend(
                    "VulkanSession only handles FullAttn layers".into(),
                ));
            };
            sess.ensure_kv_buf(&mut cache.layers[l].vk_kv, old_u32s, need_u32s, min_u32s)?;
            let kv_buf = cache.layers[l].vk_kv.as_ref().unwrap();

            // 1. Input RMSNorm
            let in_norm = layer.input_layernorm.as_ref().unwrap().vulkan.as_ref().unwrap();
            sess.rmsnorm(h_buf, Some(in_norm), normed_buf, seq_len, h_dim, eps)?;

            // 2. Q, K, V projections + optional Qwen2.5 biases
            sess.linear(normed_buf, 0, attn.q_proj.vulkan_desc().unwrap(), q_buf, seq_len)?;
            if let Some(qb) = &attn.q_bias {
                sess.add_bias(q_buf, qb.vulkan.as_ref().unwrap(), seq_len, nh * hd)?;
            }
            sess.linear(normed_buf, 0, attn.k_proj.vulkan_desc().unwrap(), k_buf, seq_len)?;
            if let Some(kb) = &attn.k_bias {
                sess.add_bias(k_buf, kb.vulkan.as_ref().unwrap(), seq_len, nkvh * hd)?;
            }
            sess.linear(normed_buf, 0, attn.v_proj.vulkan_desc().unwrap(), v_buf, seq_len)?;
            if let Some(vb) = &attn.v_bias {
                sess.add_bias(v_buf, vb.vulkan.as_ref().unwrap(), seq_len, nkvh * hd)?;
            }

            // 3. Fused QK-norm (optional) + RoPE + direct KV cache write
            let q_norm_vk = attn.q_norm.as_ref().and_then(|g| g.vulkan.as_ref());
            let k_norm_vk = attn.k_norm.as_ref().and_then(|g| g.vulkan.as_ref());
            sess.rmsnorm_rope_kv(
                q_buf,
                q_norm_vk,
                q_norm_vk.is_some(),
                Some(inv_freq),
                rotary_dim,
                q_buf.raw,
                seq_len,
                past_len,
                nh,
                hd,
                eps,
                0,
                false,
                0,
            )?;
            sess.rmsnorm_rope_kv(
                k_buf,
                k_norm_vk,
                k_norm_vk.is_some(),
                Some(inv_freq),
                rotary_dim,
                kv_buf.buffer,
                seq_len,
                past_len,
                nkvh,
                hd,
                eps,
                kv_dst_mode,
                false,
                0,
            )?;
            sess.rmsnorm_rope_kv(
                v_buf,
                None,
                false,
                None,
                0,
                kv_buf.buffer,
                seq_len,
                past_len,
                nkvh,
                hd,
                eps,
                kv_dst_mode,
                true,
                0,
            )?;

            // 4. FlashDecoding Split-KV GQA Attention (scale Q by 1/sqrt(head_dim)) + O proj + residual
            sess.scale_inplace(q_buf, 1.0 / (hd as f32).sqrt(), seq_len * nh * hd)?;
            sess.gqa_attention(
                q_buf,
                kv_buf,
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
                kv_is_q8,
                0,
            )?;
            sess.linear(attn_out_buf, 0, attn.o_proj.vulkan_desc().unwrap(), ff_out_buf, seq_len)?;
            sess.add_inplace(h_buf, ff_out_buf, seq_len * h_dim)?;

            // 5. Post-attention RMSNorm + Dense SwiGLU MLP or Packed MoE + residual add
            let post_norm = layer
                .post_attention_layernorm
                .as_ref()
                .unwrap()
                .vulkan
                .as_ref()
                .unwrap();
            sess.rmsnorm(h_buf, Some(post_norm), normed_buf, seq_len, h_dim, eps)?;

            match &layer.ffn {
                FeedForward::Dense(mlp) => {
                    let inter = cfg.intermediate_size;
                    let gate_buf = sess.ensure_slot(VK_SCRATCH_MLP_ACT, seq_len * inter * 4)?;
                    let up_buf = sess.ensure_slot(VK_SCRATCH_MLP_UP, seq_len * inter * 4)?;
                    sess.linear(normed_buf, 0, mlp.gate_proj.vulkan_desc().unwrap(), gate_buf, seq_len)?;
                    sess.linear(normed_buf, 0, mlp.up_proj.vulkan_desc().unwrap(), up_buf, seq_len)?;
                    sess.geglu(gate_buf, up_buf, gate_buf, seq_len * inter, true)?;
                    sess.linear(gate_buf, 0, mlp.down_proj.vulkan_desc().unwrap(), ff_out_buf, seq_len)?;
                }
                FeedForward::Moe(moe) => {
                    let (dn_buf, dn_off, dn_qt, dn_rb, dn_stride) =
                        WeightMatrix::vulkan_packed_moe_slices(&moe.down_exps)
                            .ok_or_else(|| Error::Backend("MoE down missing packed Vulkan buf".into()))?;

                    let ne = cfg.num_experts;
                    let top_k = cfg.num_experts_per_tok;
                    let moe_inter = cfg.moe_intermediate_size;
                    let scores_buf = sess.ensure_slot(VK_SCRATCH_MOE_SCORES, seq_len * ne * 4)?;
                    let wts_byte_off = (seq_len * top_k * 4).div_ceil(16) * 16;
                    let meta_bytes = wts_byte_off + seq_len * top_k * 4;
                    let meta_buf = sess.ensure_slot(VK_SCRATCH_MOE_META, meta_bytes)?;
                    let act_buf = sess.ensure_slot(VK_SCRATCH_MOE_H1, seq_len * top_k * moe_inter * 4)?;

                    sess.linear(normed_buf, 0, moe.router.vulkan_desc().unwrap(), scores_buf, seq_len)?;
                    sess.moe_topk_softmax(
                        scores_buf,
                        None,
                        meta_buf,
                        wts_byte_off,
                        seq_len,
                        ne,
                        top_k,
                        cfg.norm_topk_prob,
                    )?;
                    match &moe.gate_up {
                        ExpertGateUp::Packed(gu) => {
                            let (gu_buf, gu_off, gu_qt, gu_rb, gu_stride) =
                                WeightMatrix::vulkan_packed_moe_slices(gu)
                                    .ok_or_else(|| Error::Backend("MoE gate_up missing packed Vulkan buf".into()))?;
                            sess.moe_experts_batched(
                                normed_buf, gu_buf, gu_off, gu_qt, gu_rb, gu_stride, dn_buf,
                                dn_off, dn_qt, dn_rb, dn_stride, meta_buf, wts_byte_off, act_buf,
                                ff_out_buf, seq_len, top_k, h_dim, moe_inter, true,
                            )?;
                        }
                        ExpertGateUp::Separate { gate, up } => {
                            let (g_buf, g_off, g_qt, g_rb, g_stride) =
                                WeightMatrix::vulkan_packed_moe_slices(gate)
                                    .ok_or_else(|| Error::Backend("MoE gate missing packed Vulkan buf".into()))?;
                            let (u_buf, u_off, u_qt, u_rb, u_stride) =
                                WeightMatrix::vulkan_packed_moe_slices(up)
                                    .ok_or_else(|| Error::Backend("MoE up missing packed Vulkan buf".into()))?;
                            sess.moe_experts_separate_batched(
                                normed_buf, g_buf, g_off, g_qt, g_rb, g_stride, u_buf, u_off,
                                u_qt, u_rb, u_stride, dn_buf, dn_off, dn_qt, dn_rb, dn_stride,
                                meta_buf, wts_byte_off, act_buf, ff_out_buf, seq_len, top_k,
                                h_dim, moe_inter, true,
                            )?;
                        }
                    }
                }
            }
            sess.add_inplace(h_buf, ff_out_buf, seq_len * h_dim)?;
        }

        if let Some(fnorm) = &self.final_norm {
            sess.rmsnorm(h_buf, fnorm.vulkan.as_ref(), h_buf, seq_len, h_dim, eps)?;
        }

        Ok(())
    }
}
