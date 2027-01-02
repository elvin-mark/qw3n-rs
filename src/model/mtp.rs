//! Multi-Token Prediction (MTP) speculative drafter for Qwen3 / Qwen3.5 / Qwen4.
//!
//! Qwen MTP checkpoints store draft head weights under `mtp.*`:
//!   - `mtp.pre_fc_norm_embedding.weight`
//!   - `mtp.pre_fc_norm_hidden.weight`
//!   - `mtp.fc.weight` (`[hidden_size, 2 * hidden_size]`)
//!   - `mtp.layers.{0..N-1}.*` (standard decoder layer(s))
//!   - `mtp.norm.weight`
//!
//! Given `(token_id, prev_hidden)`, the drafter computes:
//!   `h0 = fc(concat(rmsnorm(embed(token_id)), rmsnorm(prev_hidden)))`
//!   `h  = mtp_layers(h0, mtp_kv_cache)`
//!   `h_out = rmsnorm(h, mtp.norm)`
//!   `next_tok = argmax(lm_head(h_out))`
//!
//! Verification runs a single batched target forward pass on `[cur_tok, d_1, ..., d_K]`,
//! accepting the longest matching prefix + 1 target bonus token (100% lossless!).

use crate::backend::WeightMatrix;
use crate::error::Result;
use crate::model::cache::{KvCacheType, LayerCache};
use crate::model::config::LayerType;
use crate::model::forward::inject_hc_residual;
use crate::model::{DecoderLayer, GpuVec, HyperConnectionLayer, QwenModel, TokenMixer};

pub struct QwenMtpDrafter {
    pub pre_fc_norm_embedding: Vec<f32>, // pre-shifted (+1 if zero-centered)
    pub pre_fc_norm_hidden: Vec<f32>,    // pre-shifted (+1 if zero-centered)
    pub fc: WeightMatrix,                // [hidden, 2 * hidden]
    pub layers: Vec<DecoderLayer>,
    pub norm: Vec<f32>,                  // pre-shifted (+1 if zero-centered); empty for Qwen4 HC MTP
    pub hc_head: Option<HyperConnectionLayer>, // Qwen4 `blk.{n}.nextn.hc_head_*`
}

pub struct MtpCache {
    pub layers: Vec<LayerCache>,
    pub seq_len: usize,
    pub eos_id: i64,
}

impl MtpCache {
    pub fn new(model: &QwenModel, kv_type: KvCacheType) -> Self {
        let cfg = &model.config;
        let num_mtp = model.mtp.as_ref().map(|m| m.layers.len()).unwrap_or(0);
        let mut fake_cfg = cfg.clone();
        fake_cfg.num_hidden_layers = num_mtp;
        fake_cfg.layer_types = vec![LayerType::FullAttention; num_mtp];
        fake_cfg.ple_layer_ids.clear();
        let layers = (0..num_mtp)
            .map(|i| LayerCache::new(&fake_cfg, i, kv_type))
            .collect();
        let eos_id = cfg.eos_token_ids.first().copied().unwrap_or(0) as i64;
        Self {
            layers,
            seq_len: 0,
            eos_id,
        }
    }

    pub fn truncate_to(&mut self, new_len: usize) {
        if new_len >= self.seq_len {
            return;
        }
        self.seq_len = new_len;
        for l in &mut self.layers {
            if l.kv_len > new_len {
                l.kv_len = new_len;
                let hd = l.head_dim;
                let nkvh = l.num_kv_heads;
                match &mut l.cpu_kv {
                    crate::model::cache::CpuKvData::F32 { k, v } => {
                        k.truncate(new_len * nkvh * hd);
                        v.truncate(new_len * nkvh * hd);
                    }
                    crate::model::cache::CpuKvData::F16 { k, v } => {
                        k.truncate(new_len * nkvh * hd);
                        v.truncate(new_len * nkvh * hd);
                    }
                    crate::model::cache::CpuKvData::Q8_0 { k, v } => {
                        let tok_bytes = nkvh * (hd / 32) * 34;
                        k.truncate(new_len * tok_bytes);
                        v.truncate(new_len * tok_bytes);
                    }
                }
            }
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        for l in &mut self.layers {
            l.reset(self.eos_id);
        }
    }
}

impl QwenModel {
    /// Run a single MTP draft step from `(token_id, prev_hidden)` at `pos`, returning
    /// `(draft_token_id, draft_hidden_out)`.
    pub fn mtp_step(
        &self,
        token_id: u32,
        prev_hidden: &[f32],
        mtp_cache: &mut MtpCache,
        pos: usize,
    ) -> Result<(u32, Vec<f32>)> {
        let Some(mtp) = &self.mtp else {
            return Err(crate::error::Error::Model(
                "model does not contain MTP weights".into(),
            ));
        };
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;

        let emb = self.embed_tokens.lookup(&[token_id]);
        let emb_norm = self
            .backend
            .rmsnorm(&emb, Some(&mtp.pre_fc_norm_embedding), 1, h_dim, eps);

        let pos_3d = [[pos, pos, pos]];
        if let Some(hc_head) = &mtp.hc_head {
            // Qwen4 `blk.{n}.nextn` MTP block operating on the `hc_count * h_dim` residual stream
            let hc_count = cfg.hc_count;
            let hc_hidden = hc_count * h_dim;
            let hid_norm = self.backend.rmsnorm(
                prev_hidden,
                Some(&mtp.pre_fc_norm_hidden),
                1,
                hc_hidden,
                eps,
            );
            let mut eh_in = Vec::with_capacity(hc_count * 2 * h_dim);
            for s in 0..hc_count {
                eh_in.extend_from_slice(&emb_norm);
                eh_in.extend_from_slice(&hid_norm[s * h_dim..(s + 1) * h_dim]);
            }
            let mut res_hc = self.backend.linear(&eh_in, &mtp.fc, None, hc_count);

            for (l, layer) in mtp.layers.iter().enumerate() {
                let lcache = &mut mtp_cache.layers[l];
                let attn_hc = layer.attn_hc.as_ref().unwrap();
                let (mixed, inj) = self.run_hc_pub(attn_hc, &res_hc, 1);
                let sub_out = match &layer.mixer {
                    TokenMixer::FullAttn(attn) => self.run_full_attention_with_pos(
                        attn,
                        &mixed,
                        lcache,
                        1,
                        mtp_cache.seq_len,
                        &pos_3d,
                        &[],
                    ),
                    TokenMixer::LinearAttn(lin) => {
                        self.run_gated_deltanet_pub(lin, &mixed, lcache, 1)
                    }
                };
                inject_hc_residual(&mut res_hc, &sub_out, &inj, 1, hc_count, h_dim);

                let mlp_hc = layer.mlp_hc.as_ref().unwrap();
                let (mixed2, inj2) = self.run_hc_pub(mlp_hc, &res_hc, 1);
                let ffn_out = self.run_ffn_pub(&layer.ffn, &mixed2, 1);
                inject_hc_residual(&mut res_hc, &ffn_out, &inj2, 1, hc_count, h_dim);
            }
            mtp_cache.seq_len += 1;

            let (head_mix, _) = self.run_hc_pub(hc_head, &res_hc, 1);
            let next_tok = self.backend.argmax_linear(&head_mix, &self.lm_head);
            return Ok((next_tok, res_hc));
        }

        let hid_norm = self
            .backend
            .rmsnorm(prev_hidden, Some(&mtp.pre_fc_norm_hidden), 1, h_dim, eps);

        let mut concat = Vec::with_capacity(2 * h_dim);
        concat.extend_from_slice(&emb_norm);
        concat.extend_from_slice(&hid_norm);

        let mut h = self.backend.linear(&concat, &mtp.fc, None, 1);

        for (l, layer) in mtp.layers.iter().enumerate() {
            let lcache = &mut mtp_cache.layers[l];
            let norm_w = &layer.input_layernorm.as_ref().unwrap().host;
            let normed = self.backend.rmsnorm(&h, Some(norm_w), 1, h_dim, eps);
            let sub_out = match &layer.mixer {
                TokenMixer::FullAttn(attn) => {
                    self.run_full_attention_with_pos(attn, &normed, lcache, 1, mtp_cache.seq_len, &pos_3d, &[])
                }
                TokenMixer::LinearAttn(lin) => self.run_gated_deltanet_pub(lin, &normed, lcache, 1),
            };
            for (d, &s) in h.iter_mut().zip(sub_out.iter()) {
                *d += s;
            }

            let post_w = &layer.post_attention_layernorm.as_ref().unwrap().host;
            let normed2 = self.backend.rmsnorm(&h, Some(post_w), 1, h_dim, eps);
            let ffn_out = self.run_ffn_pub(&layer.ffn, &normed2, 1);
            for (d, &s) in h.iter_mut().zip(ffn_out.iter()) {
                *d += s;
            }
        }
        mtp_cache.seq_len += 1;

        let h_out = self.backend.rmsnorm(&h, Some(&mtp.norm), 1, h_dim, eps);
        let next_tok = self.backend.argmax_linear(&h_out, &self.lm_head);
        Ok((next_tok, h_out))
    }

    /// Draft `k` speculative tokens starting from `(first_tok, first_hidden)` at `base_pos`.
    pub fn mtp_draft_k(
        &self,
        first_tok: u32,
        first_hidden: &[f32],
        mtp_cache: &mut MtpCache,
        base_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>> {
        let mut drafted = Vec::with_capacity(k);
        let mut cur_tok = first_tok;
        let mut cur_hid = first_hidden.to_vec();
        for step in 0..k {
            let (next_tok, next_hid) =
                self.mtp_step(cur_tok, &cur_hid, mtp_cache, base_pos + step)?;
            drafted.push(next_tok);
            cur_tok = next_tok;
            cur_hid = next_hid;
        }
        Ok(drafted)
    }
}

pub fn make_gpu_vec_stub(v: Vec<f32>) -> GpuVec {
    GpuVec {
        host: v,
        cuda: None,
        metal: None,
        vulkan: None,
    }
}
