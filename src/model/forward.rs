use crate::backend::cpu;
use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::model::cache::{CpuKvData, LayerCache, QwenCache};
use crate::model::{
    DenseMlpLayer, ExpertGateUp, FeedForward, FullAttnLayer, HyperConnectionLayer,
    LinearAttnLayer, MoeMlpLayer, PleLayer, QsaIndexerLayer, QsaIndexerProj, QwenModel, TokenMixer,
};

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    if x < -80.0 {
        0.0
    } else {
        x / (1.0 + (-x).exp())
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Apply grouped RMSNorm over `[seq_len, total_dim]` with `group_size` and pre-shifted weights `w`.
fn grouped_rmsnorm(x: &[f32], w: &[f32], seq_len: usize, total_dim: usize, group_size: usize, eps: f32) -> Vec<f32> {
    let groups = total_dim / group_size;
    let mut out = vec![0.0f32; seq_len * total_dim];
    for t in 0..seq_len {
        let row_x = &x[t * total_dim..(t + 1) * total_dim];
        let row_o = &mut out[t * total_dim..(t + 1) * total_dim];
        for g in 0..groups {
            let off = g * group_size;
            let mut ss = 0.0f32;
            for d in 0..group_size {
                let v = row_x[off + d];
                ss += v * v;
            }
            let inv = 1.0 / (ss / group_size as f32 + eps).sqrt();
            for d in 0..group_size {
                row_o[off + d] = row_x[off + d] * inv * w[off + d];
            }
        }
    }
    out
}

/// Apply partial or full 3D mRoPE in-place on `[seq_len, num_heads, head_dim]`.
/// When all 3 coordinates of `positions_3d[t]` are equal, this reduces identically to 1D RoPE.
/// Otherwise it applies Qwen3.5/Qwen4 interleaved frequency recomposition (`mrope_section`).
pub(crate) fn apply_mrope_3d(
    x: &mut [f32],
    inv_freq: &[f32],
    mrope_section: [usize; 3],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    positions_3d: &[[usize; 3]],
) {
    let half_rot = inv_freq.len();
    if half_rot == 0 {
        return;
    }
    let h_len = mrope_section[1] * 3;
    let w_len = mrope_section[2] * 3;
    for t in 0..seq_len {
        let [pt, ph, pw] = positions_3d[t];
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..half_rot {
                let pos = if i % 3 == 1 && i < h_len {
                    ph
                } else if i % 3 == 2 && i < w_len {
                    pw
                } else {
                    pt
                };
                let angle = (pos as f32) * inv_freq[i];
                let (s, c) = angle.sin_cos();
                let x0 = x[base + i];
                let x1 = x[base + half_rot + i];
                x[base + i] = x0 * c - x1 * s;
                x[base + half_rot + i] = x0 * s + x1 * c;
            }
        }
    }
}

/// Compute 3D `[T, H, W]` mRoPE position IDs and `rope_delta` matching HuggingFace `get_rope_index`.
pub fn compute_mrope_positions(
    input_ids: &[u32],
    image_grid_thw: &[[usize; 3]],
    image_token_id: u32,
    spatial_merge_size: usize,
) -> (Vec<[usize; 3]>, isize) {
    let n = input_ids.len();
    let mut pos_3d = Vec::with_capacity(n);
    let mut cur_pos = 0usize;
    let mut img_idx = 0usize;
    let mut max_pos = 0usize;

    let mut i = 0usize;
    while i < n {
        if input_ids[i] == image_token_id {
            let start = i;
            while i < n && input_ids[i] == image_token_id {
                i += 1;
            }
            let &[gt, gh, gw] = &image_grid_thw[img_idx];
            img_idx += 1;
            let llm_t = gt;
            let llm_h = gh / spatial_merge_size;
            let llm_w = gw / spatial_merge_size;
            debug_assert_eq!(i - start, llm_t * llm_h * llm_w);
            for t in 0..llm_t {
                for r in 0..llm_h {
                    for c in 0..llm_w {
                        let p = [cur_pos + t, cur_pos + r, cur_pos + c];
                        max_pos = max_pos.max(p[0]).max(p[1]).max(p[2]);
                        pos_3d.push(p);
                    }
                }
            }
            cur_pos += gh.max(gw) / spatial_merge_size;
        } else {
            let p = [cur_pos, cur_pos, cur_pos];
            max_pos = max_pos.max(cur_pos);
            pos_3d.push(p);
            cur_pos += 1;
            i += 1;
        }
    }
    let delta = (max_pos as isize) + 1 - (n as isize);
    (pos_3d, delta)
}

/// L2-normalize a slice with `eps = 1e-6` matching FLA / HuggingFace `l2norm`.
#[inline]
fn l2norm_inplace(v: &mut [f32], eps: f32) {
    let mut ss = 0.0f32;
    for &x in v.iter() {
        ss += x * x;
    }
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

impl QwenModel {
    fn can_use_gpu_resident_session(&self) -> bool {
        if !self.config.supports_gpu_resident_session() || !self.lm_head.has_gpu_buf() {
            return false;
        }
        self.layers.iter().all(|layer| {
            let attn_ok = match &layer.mixer {
                TokenMixer::FullAttn(a) => {
                    a.q_proj.has_gpu_buf()
                        && a.k_proj.has_gpu_buf()
                        && a.v_proj.has_gpu_buf()
                        && a.o_proj.has_gpu_buf()
                }
                TokenMixer::LinearAttn(_) => false,
            };
            let ffn_ok = match &layer.ffn {
                FeedForward::Dense(m) => {
                    m.gate_proj.has_gpu_buf()
                        && m.up_proj.has_gpu_buf()
                        && m.down_proj.has_gpu_buf()
                }
                FeedForward::Moe(m) => {
                    m.router.has_gpu_buf()
                        && m.down_exps.first().is_some_and(|w| w.has_gpu_buf())
                        && match &m.gate_up {
                            ExpertGateUp::Packed(v) => {
                                v.first().is_some_and(|w| w.has_gpu_buf())
                            }
                            ExpertGateUp::Separate { gate, up } => {
                                gate.first().is_some_and(|w| w.has_gpu_buf())
                                    && up.first().is_some_and(|w| w.has_gpu_buf())
                            }
                        }
                }
            };
            attn_ok && ffn_ok
        })
    }

    /// Run forward pass for `input_ids` and return logits for the last token (`[vocab]`)
    /// or all tokens (`[seq_len * vocab]`) when `all_logits == true`.
    pub fn forward(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        if input_ids.is_empty() {
            return Err(Error::InvalidArg("input_ids must not be empty".into()));
        }
        if cache.seq_len + input_ids.len() > cache.max_ctx_len {
            return Err(Error::Model(format!(
                "context length {} exceeds max_ctx_len {}",
                cache.seq_len + input_ids.len(),
                cache.max_ctx_len
            )));
        }

        if self.can_use_gpu_resident_session() && cache.gpu_kv_len == cache.seq_len {
            match &self.backend {
                Backend::Vulkan(_) => {
                    return self.forward_vulkan(input_ids, cache, all_logits);
                }
                Backend::Cuda(_) => {
                    return self.forward_cuda(input_ids, cache, all_logits);
                }
                Backend::Metal(_) => {
                    return self.forward_metal(input_ids, cache, all_logits);
                }
                Backend::Cpu { .. } => {}
            }
        }
        if self.can_use_qwen4_cuda_session(cache) {
            return self.forward_qwen4_cuda(input_ids, cache, all_logits);
        }
        if self.can_use_qwen35_cuda_session(cache) {
            return self.forward_qwen35_cuda(input_ids, cache, all_logits);
        }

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

    /// Greedy single-token decode fast path: returns the argmax next token ID directly
    /// (4-byte GPU transfer on CUDA/Metal/Vulkan, L1-tiled `argmax_linear` on CPU).
    pub fn forward_greedy(&self, input_ids: &[u32], cache: &mut QwenCache) -> Result<u32> {
        if input_ids.is_empty() {
            return Err(Error::InvalidArg("input_ids must not be empty".into()));
        }
        if cache.seq_len + input_ids.len() > cache.max_ctx_len {
            return Err(Error::Model(format!(
                "context length {} exceeds max_ctx_len {}",
                cache.seq_len + input_ids.len(),
                cache.max_ctx_len
            )));
        }

        if self.can_use_gpu_resident_session() && cache.gpu_kv_len == cache.seq_len {
            if input_ids.len() == 1 {
                match &self.backend {
                    Backend::Vulkan(_) => return self.forward_vulkan_greedy(input_ids, cache),
                    Backend::Cuda(_) => return self.forward_cuda_greedy(input_ids, cache),
                    Backend::Metal(_) => return self.forward_metal_greedy(input_ids, cache),
                    Backend::Cpu { .. } => {}
                }
            } else if !matches!(self.backend, Backend::Cpu { .. }) {
                let logits = self.forward(input_ids, cache, false)?;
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
        }
        if self.can_use_qwen4_cuda_session(cache) {
            return self.forward_qwen4_cuda_greedy(input_ids, cache);
        }
        if self.can_use_qwen35_cuda_session(cache) {
            return self.forward_qwen35_cuda_greedy(input_ids, cache);
        }

        let hidden = self.forward_hidden_public(input_ids, cache)?;
        let seq_len = input_ids.len();
        let h_dim = self.config.hidden_size;
        let last = &hidden[(seq_len - 1) * h_dim..seq_len * h_dim];
        Ok(self.backend.argmax_linear(last, &self.lm_head))
    }

    /// Run multimodal forward pass with pre-encoded or raw image patches, scattering visual
    /// embeddings into `image_token_id` positions and applying 3D mRoPE `[T, H, W]`.
    pub fn forward_multimodal(
        &self,
        input_ids: &[u32],
        pixel_values: Option<&[f32]>,
        image_grid_thw: &[[usize; 3]],
        cache: &mut QwenCache,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        if input_ids.is_empty() {
            return Err(Error::InvalidArg("input_ids must not be empty".into()));
        }
        let h_dim = self.config.hidden_size;
        let seq_len = input_ids.len();
        let mut embeds = self.embed_tokens.lookup(input_ids);

        let mut deepstack_embeds: Vec<Vec<f32>> = Vec::new();
        let mut visual_positions: Vec<usize> = Vec::new();
        let pos_3d = if let (Some(pixels), Some(vis)) = (pixel_values, &self.vision) {
            if !image_grid_thw.is_empty() {
                let (img_embeds, ds_embeds) =
                    vis.encode_with_deepstack(pixels, image_grid_thw, &self.backend)?;
                let mut img_tok = 0usize;
                for (t, &id) in input_ids.iter().enumerate() {
                    if id == self.config.image_token_id {
                        let dst = &mut embeds[t * h_dim..(t + 1) * h_dim];
                        let src = &img_embeds[img_tok * h_dim..(img_tok + 1) * h_dim];
                        dst.copy_from_slice(src);
                        visual_positions.push(t);
                        img_tok += 1;
                    }
                }
                deepstack_embeds = ds_embeds;
                let (p3, delta) = compute_mrope_positions(
                    input_ids,
                    image_grid_thw,
                    self.config.image_token_id,
                    vis.config.spatial_merge_size,
                );
                cache.rope_delta = delta;
                p3
            } else {
                let past = cache.seq_len;
                (0..seq_len)
                    .map(|t| {
                        let p = ((past + t) as isize + cache.rope_delta).max(0) as usize;
                        [p, p, p]
                    })
                    .collect()
            }
        } else {
            let past = cache.seq_len;
            (0..seq_len)
                .map(|t| {
                    let p = ((past + t) as isize + cache.rope_delta).max(0) as usize;
                    [p, p, p]
                })
                .collect()
        };

        let ds_arg = if deepstack_embeds.is_empty() {
            None
        } else {
            Some((visual_positions.as_slice(), deepstack_embeds.as_slice()))
        };
        let (hidden, _) =
            self.forward_hidden_with_embeds_pre_hc(input_ids, embeds, &pos_3d, cache, ds_arg)?;
        if all_logits {
            Ok(self.backend.linear(&hidden, &self.lm_head, None, seq_len))
        } else {
            let last = &hidden[(seq_len - 1) * h_dim..seq_len * h_dim];
            Ok(self.backend.linear(last, &self.lm_head, None, 1))
        }
    }

    /// Run forward pass returning `(all_logits, all_hidden)` for lossless MTP verification.
    /// For Qwen4 (`has_hyper_connections`), `all_hidden` is the pre-final-mixer 4-stream residual
    /// `[seq_len, hc_count * hidden_size]` required by `blk.{n}.nextn`.
    pub fn forward_with_hidden(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if self.can_use_qwen4_cuda_session(cache) {
            return self.forward_qwen4_cuda_with_hidden(input_ids, cache);
        }
        let seq_len = input_ids.len();
        if self.config.has_hyper_connections() {
            let (final_hidden, pre_final_hc) =
                self.forward_hidden_public_with_pre_hc(input_ids, cache)?;
            let logits = self
                .backend
                .linear(&final_hidden, &self.lm_head, None, seq_len);
            Ok((logits, pre_final_hc))
        } else {
            let hidden = self.forward_hidden_public(input_ids, cache)?;
            let logits = self.backend.linear(&hidden, &self.lm_head, None, seq_len);
            Ok((logits, hidden))
        }
    }

    fn forward_hidden_public_with_pre_hc(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let pos_3d: Vec<[usize; 3]> = (0..seq_len)
            .map(|t| {
                let p = ((past_len + t) as isize + cache.rope_delta).max(0) as usize;
                [p, p, p]
            })
            .collect();
        self.forward_hidden_with_embeds_pre_hc(input_ids, embeds, &pos_3d, cache, None)
    }

    /// Core hidden-state forward pass supporting ALL Qwen architectures (Qwen2.5 → Qwen4-35B-A3B).
    pub(crate) fn forward_hidden_public(
        &self,
        input_ids: &[u32],
        cache: &mut QwenCache,
    ) -> Result<Vec<f32>> {
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let embeds = self.embed_tokens.lookup(input_ids);
        let pos_3d: Vec<[usize; 3]> = (0..seq_len)
            .map(|t| {
                let p = ((past_len + t) as isize + cache.rope_delta).max(0) as usize;
                [p, p, p]
            })
            .collect();
        self.forward_hidden_with_embeds(input_ids, embeds, &pos_3d, cache)
    }

    fn forward_hidden_with_embeds(
        &self,
        input_ids: &[u32],
        embeds: Vec<f32>,
        pos_3d: &[[usize; 3]],
        cache: &mut QwenCache,
    ) -> Result<Vec<f32>> {
        let (final_h, _) =
            self.forward_hidden_with_embeds_pre_hc(input_ids, embeds, pos_3d, cache, None)?;
        Ok(final_h)
    }

    fn forward_hidden_with_embeds_pre_hc(
        &self,
        input_ids: &[u32],
        embeds: Vec<f32>,
        pos_3d: &[[usize; 3]],
        cache: &mut QwenCache,
        deepstack: Option<(&[usize], &[Vec<f32>])>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &self.config;
        let seq_len = input_ids.len();
        let past_len = cache.seq_len;
        let h_dim = cfg.hidden_size;
        let hc_count = cfg.hc_count;

        cache.history_pos_3d.extend_from_slice(pos_3d);
        let full_pos_3d = cache.history_pos_3d.clone();

        // For Qwen4 Hyper-Connections, expand [T, H] -> [T, hc_count * H] by repeating each token's embedding.
        let mut hidden = if hc_count > 1 {
            let mut exp = vec![0.0f32; seq_len * hc_count * h_dim];
            for t in 0..seq_len {
                let src = &embeds[t * h_dim..(t + 1) * h_dim];
                for s in 0..hc_count {
                    let dst = &mut exp[(t * hc_count + s) * h_dim..(t * hc_count + s + 1) * h_dim];
                    dst.copy_from_slice(src);
                }
            }
            exp
        } else {
            embeds
        };

        for (l, layer) in self.layers.iter().enumerate() {
            let lcache = &mut cache.layers[l];

            // 1. Optional Qwen4 Per-Layer N-Gram Embedding (PLE)
            if let Some(ple) = &layer.ple {
                let ple_out = self.run_ple(ple, &hidden, input_ids, lcache, seq_len);
                for (dst, &src) in hidden.iter_mut().zip(ple_out.iter()) {
                    *dst += src;
                }
            }

            // 2. Attention / Linear-Attention sub-layer
            if let Some(attn_hc) = &layer.attn_hc {
                let (mixed, inj_weights) = self.run_hc(attn_hc, &hidden, seq_len);
                let sub_out = match &layer.mixer {
                    TokenMixer::LinearAttn(lin) => {
                        self.run_gated_deltanet_pub(lin, &mixed, lcache, seq_len)
                    }
                    TokenMixer::FullAttn(attn) => self.run_full_attention_with_pos(
                        attn,
                        &mixed,
                        lcache,
                        seq_len,
                        past_len,
                        pos_3d,
                        &full_pos_3d,
                    ),
                };
                inject_hc_residual(&mut hidden, &sub_out, &inj_weights, seq_len, hc_count, h_dim);
            } else {
                let norm_w = &layer.input_layernorm.as_ref().unwrap().host;
                let normed = self
                    .backend
                    .rmsnorm(&hidden, Some(norm_w), seq_len, h_dim, cfg.rms_norm_eps);
                let sub_out = match &layer.mixer {
                    TokenMixer::LinearAttn(lin) => {
                        self.run_gated_deltanet_pub(lin, &normed, lcache, seq_len)
                    }
                    TokenMixer::FullAttn(attn) => self.run_full_attention_with_pos(
                        attn,
                        &normed,
                        lcache,
                        seq_len,
                        past_len,
                        pos_3d,
                        &full_pos_3d,
                    ),
                };
                for (dst, &src) in hidden.iter_mut().zip(sub_out.iter()) {
                    *dst += src;
                }
            }

            // 3. FFN / MoE sub-layer
            if let Some(mlp_hc) = &layer.mlp_hc {
                let (mixed, inj_weights) = self.run_hc(mlp_hc, &hidden, seq_len);
                let sub_out = self.run_ffn_pub(&layer.ffn, &mixed, seq_len);
                inject_hc_residual(&mut hidden, &sub_out, &inj_weights, seq_len, hc_count, h_dim);
            } else {
                let norm_w = &layer.post_attention_layernorm.as_ref().unwrap().host;
                let normed = self
                    .backend
                    .rmsnorm(&hidden, Some(norm_w), seq_len, h_dim, cfg.rms_norm_eps);
                let sub_out = self.run_ffn_pub(&layer.ffn, &normed, seq_len);
                for (dst, &src) in hidden.iter_mut().zip(sub_out.iter()) {
                    *dst += src;
                }
            }

            // Optional Qwen3-VL DeepStack injection into decoder layers 0..K at visual token positions
            if let Some((vis_positions, ds_layers)) = deepstack {
                if let Some(ds_feats) = ds_layers.get(l) {
                    for (vis_idx, &t) in vis_positions.iter().enumerate() {
                        let src = &ds_feats[vis_idx * h_dim..(vis_idx + 1) * h_dim];
                        for s in 0..hc_count {
                            let off = (t * hc_count + s) * h_dim;
                            let dst = &mut hidden[off..off + h_dim];
                            for d in 0..h_dim {
                                dst[d] += src[d];
                            }
                        }
                    }
                }
            }
            if past_len == 0
                && (l <= 4 || l == 37 || l == 38 || l == 39)
                && std::env::var_os("QW3N_QWEN4_PARITY").is_some()
            {
                let mut amax = 0.0f32;
                let mut sum2 = 0.0f64;
                for &v in &hidden {
                    amax = amax.max(v.abs());
                    sum2 += (v as f64) * (v as f64);
                }
                let rms = (sum2 / hidden.len().max(1) as f64).sqrt();
                eprintln!(
                    "[qwen4-ref  L{l:02}] h rms={rms:.5} max={amax:.5} first3=[{:.5}, {:.5}, {:.5}]",
                    hidden[0], hidden[1], hidden[2]
                );
            }
        }

        cache.seq_len += seq_len;

        // 4. Final norm or Qwen4 final hyper_connection_mixer
        if let Some(final_hc) = &self.final_hc_mixer {
            let (mixed, _) = self.run_hc(final_hc, &hidden, seq_len);
            Ok((mixed, hidden))
        } else if let Some(fnorm) = &self.final_norm {
            let normed = self
                .backend
                .rmsnorm(&hidden, Some(&fnorm.host), seq_len, h_dim, cfg.rms_norm_eps);
            Ok((normed, hidden))
        } else {
            Ok((hidden.clone(), hidden))
        }
    }

    pub(crate) fn run_hc_pub(
        &self,
        hc: &HyperConnectionLayer,
        hyper_input: &[f32],
        seq_len: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        self.run_hc(hc, hyper_input, seq_len)
    }

    pub(crate) fn run_ple_pub(
        &self,
        ple: &PleLayer,
        hidden_states: &mut [f32],
        input_ids: &[u32],
        lcache: &mut LayerCache,
        seq_len: usize,
    ) {
        let ple_out = self.run_ple(ple, hidden_states, input_ids, lcache, seq_len);
        for (dst, &src) in hidden_states.iter_mut().zip(ple_out.iter()) {
            *dst += src;
        }
    }

    /// Qwen4 Hyper-Connection stream mixer (`Qwen4ExpTextGatedResidual`).
    fn run_hc(
        &self,
        hc: &HyperConnectionLayer,
        hyper_input: &[f32],
        seq_len: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.config;
        let hc_count = cfg.hc_count;
        let h_dim = cfg.hidden_size;
        let hc_hidden = hc_count * h_dim;

        // 1. Grouped zero-centered RMSNorm (group_size = hidden_size)
        let normed = grouped_rmsnorm(
            hyper_input,
            &hc.hc_norm.host,
            seq_len,
            hc_hidden,
            h_dim,
            cfg.rms_norm_eps,
        );

        // 2. Low-rank mix gate: sigmoid(W_up(silu(W_down(normed) / hc_count)))
        let mut low = self
            .backend
            .linear(&normed, &hc.input_mix_weight_down, None, seq_len);
        let inv_hc = 1.0 / hc_count as f32;
        for v in &mut low {
            *v = silu(*v * inv_hc);
        }
        let mut mix_w = self
            .backend
            .linear(&low, &hc.input_mix_weight_up, None, seq_len);
        for v in &mut mix_w {
            *v = sigmoid(*v);
        }

        // 3. Mean across streams: mixed_input[t, d] = mean_s(mix_w[t, s, d] * normed[t, s, d])
        let mut mixed = vec![0.0f32; seq_len * h_dim];
        for t in 0..seq_len {
            let m_row = &mut mixed[t * h_dim..(t + 1) * h_dim];
            for s in 0..hc_count {
                let off = (t * hc_count + s) * h_dim;
                for d in 0..h_dim {
                    m_row[d] += mix_w[off + d] * normed[off + d];
                }
            }
            for d in 0..h_dim {
                m_row[d] *= inv_hc;
            }
        }

        // 4. Optional injection weights: 2 * sigmoid(W_inject(normed) / hc_count)
        let inj = if let Some(w_inj) = &hc.block_inject_weight {
            let mut raw = self.backend.linear(&normed, w_inj, None, seq_len);
            for v in &mut raw {
                *v = 2.0 * sigmoid(*v * inv_hc);
            }
            raw
        } else {
            Vec::new()
        };

        (mixed, inj)
    }

    /// Qwen4 Per-Layer N-Gram Embedding (`Qwen4ExpTextPLELayer`).
    fn run_ple(
        &self,
        ple: &PleLayer,
        hidden_states: &[f32],
        input_ids: &[u32],
        lcache: &mut LayerCache,
        seq_len: usize,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let hc_count = cfg.hc_count;
        let h_dim = cfg.hidden_size;
        let hc_hidden = hc_count * h_dim;
        let ngram_size = cfg.ngram_size;
        let ctx_len = ngram_size - 1;
        let heads_per_ngram = cfg.heads_per_ngram;
        let eos_id = cfg.eos_token_ids.first().copied().unwrap_or(0) as i64;

        // Build token history: [previous_context (ctx_len), input_ids (seq_len)]
        let mut history: Vec<i64> = Vec::with_capacity(ctx_len + seq_len);
        if lcache.has_ple_state {
            history.extend_from_slice(&lcache.ple_ngram_context);
        } else {
            history.resize(ctx_len, eos_id);
        }
        for &id in input_ids {
            history.push(id as i64);
        }
        // Update cached ngram context with the last `ctx_len` tokens of history
        if ctx_len > 0 {
            let start = history.len() - ctx_len;
            lcache.ple_ngram_context.copy_from_slice(&history[start..]);
        }

        // Compute EOS-aware right-shifted token IDs for shifts 0..ngram_size
        let total_len = history.len();
        let mut prev_eos = vec![-1isize; total_len];
        let mut last_eos = -1isize;
        for i in 0..total_len {
            prev_eos[i] = last_eos;
            if history[i] == eos_id {
                last_eos = i as isize;
            }
        }

        let mut shifted = vec![vec![eos_id; total_len]; ngram_size];
        shifted[0].copy_from_slice(&history);
        for shift in 1..ngram_size {
            for i in 0..total_len {
                let seg_start = prev_eos[i] + 1;
                let pos_in_seg = i as isize - seg_start;
                if pos_in_seg >= shift as isize && i >= shift {
                    shifted[shift][i] = history[i - shift];
                } else {
                    shifted[shift][i] = eos_id;
                }
            }
        }

        // Hash n-grams and look up embeddings for the last `seq_len` positions
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        let head_dim_per_ngram = cfg.ple_embed_dim / ngram_heads;
        let mut ngram_ids_u32 = Vec::with_capacity(seq_len * ngram_heads);
        for t in 0..seq_len {
            let pos = ctx_len + t;
            for ngram in 2..=ngram_size {
                let start_idx = (ngram - 2) * heads_per_ngram;
                let mut mixed_id = shifted[0][pos].wrapping_mul(ple.layer_multipliers[0]);
                for p in 1..ngram {
                    mixed_id ^= shifted[p][pos].wrapping_mul(ple.layer_multipliers[p]);
                }
                for h in 0..heads_per_ngram {
                    let h_idx = start_idx + h;
                    let vsz = ple.head_vocab_sizes[h_idx];
                    let rem = mixed_id.rem_euclid(vsz);
                    ngram_ids_u32.push((rem + ple.head_offsets[h_idx]) as u32);
                }
            }
        }

        // Lookup [seq_len * ngram_heads, head_dim_per_ngram] -> [seq_len, ple_embed_dim]
        let mut embeddings = ple.ngram_embedding.lookup(&ngram_ids_u32);
        if ple.embedding_scale != 1.0 {
            for v in &mut embeddings {
                *v *= ple.embedding_scale;
            }
        }
        debug_assert_eq!(embeddings.len(), seq_len * ngram_heads * head_dim_per_ngram);

        // key_proj + norm_key, value_proj, norm_query
        let key_raw = self.backend.linear(&embeddings, &ple.key_proj, None, seq_len);
        let key_normed = grouped_rmsnorm(
            &key_raw,
            &ple.norm_key,
            seq_len,
            hc_hidden,
            h_dim,
            cfg.rms_norm_eps,
        );
        let value = self
            .backend
            .linear(&embeddings, &ple.value_proj, None, seq_len);
        let query_normed = grouped_rmsnorm(
            hidden_states,
            &ple.norm_query,
            seq_len,
            hc_hidden,
            h_dim,
            cfg.rms_norm_eps,
        );

        // Gated value: gate[t, s] = sum_d(k * q) / sqrt(h_dim); signed-sqrt; sigmoid(gate) * value
        let inv_sqrt_h = 1.0 / (h_dim as f32).sqrt();
        let mut gated_value = vec![0.0f32; seq_len * hc_hidden];
        for t in 0..seq_len {
            let v_row = &value[t * h_dim..(t + 1) * h_dim];
            for s in 0..hc_count {
                let off = (t * hc_count + s) * h_dim;
                let mut dot = 0.0f32;
                for d in 0..h_dim {
                    dot += key_normed[off + d] * query_normed[off + d];
                }
                let g = dot * inv_sqrt_h;
                let g_signed_sqrt = g.abs().max(1e-6).sqrt() * g.signum();
                let sg = sigmoid(g_signed_sqrt);
                for d in 0..h_dim {
                    gated_value[off + d] = sg * v_row[d];
                }
            }
        }

        let gated_normed = grouped_rmsnorm(
            &gated_value,
            &ple.norm_conv,
            seq_len,
            hc_hidden,
            h_dim,
            cfg.rms_norm_eps,
        );

        // Dilated causal depthwise Conv1d + SiLU (dilation = ngram_size, kernel_size = ple_conv_kernel_size)
        let k_sz = cfg.ple_conv_kernel_size;
        let dilation = ngram_size;
        let state_len = lcache.ple_conv_len; // (k_sz - 1) * dilation
        let has_ple_state = lcache.has_ple_state;
        let num_threads = self.backend.cpu_threads();
        let state_ptr = crate::backend::cpu::SyncMutPtr(lcache.ple_conv_state.as_mut_ptr());
        let gv_ptr = crate::backend::cpu::SyncMutPtr(gated_value.as_mut_ptr());
        let conv_w = &ple.conv1d_weight;

        let num_chunks = if num_threads <= 1 || hc_hidden < 64 {
            1
        } else {
            (num_threads * 4).min(hc_hidden.div_ceil(32)).max(num_threads).min(hc_hidden)
        };
        let chunk_sz = hc_hidden.div_ceil(num_chunks);
        crate::backend::cpu::parallel_for(num_chunks, num_threads.min(num_chunks), |chunk_idx| {
            let c_start = chunk_idx * chunk_sz;
            if c_start >= hc_hidden {
                return;
            }
            let c_end = (c_start + chunk_sz).min(hc_hidden);
            let total_buf = state_len + seq_len;
            let mut stack_buf = [0.0f32; 64];
            let mut heap_buf = if total_buf > 64 {
                vec![0.0f32; total_buf]
            } else {
                Vec::new()
            };
            let sp = state_ptr;
            let gvp = gv_ptr;
            for c in c_start..c_end {
                let seq_buf: &mut [f32] = if total_buf <= 64 {
                    &mut stack_buf[..total_buf]
                } else {
                    &mut heap_buf[..total_buf]
                };
                // SAFETY: Each chunk owns disjoint channels `c in c_start..c_end`.
                unsafe {
                    let st_slice = std::slice::from_raw_parts_mut(sp.0.add(c * state_len), state_len);
                    let w_slice = &conv_w[c * k_sz..(c + 1) * k_sz];
                    if has_ple_state {
                        seq_buf[..state_len].copy_from_slice(st_slice);
                    } else {
                        seq_buf[..state_len].fill(0.0);
                    }
                    for t in 0..seq_len {
                        seq_buf[state_len + t] = gated_normed[t * hc_hidden + c];
                    }
                    if state_len > 0 {
                        st_slice.copy_from_slice(&seq_buf[seq_len..seq_len + state_len]);
                    }
                    for t in 0..seq_len {
                        let mut acc = 0.0f32;
                        for k in 0..k_sz {
                            acc += seq_buf[t + k * dilation] * w_slice[k];
                        }
                        *gvp.0.add(t * hc_hidden + c) += silu(acc);
                    }
                }
            }
        });
        lcache.has_ple_state = true;
        gated_value
    }

    /// Gated DeltaNet linear attention (`Qwen3_5MoeGatedDeltaNet` / `Qwen4ExpTextGatedDeltaNet`).
    pub(crate) fn run_gated_deltanet_pub(
        &self,
        lin: &LinearAttnLayer,
        x: &[f32],
        lcache: &mut LayerCache,
        seq_len: usize,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let num_k_heads = cfg.linear_num_key_heads;
        let num_v_heads = cfg.linear_num_value_heads;
        let head_k_dim = cfg.linear_key_head_dim;
        let head_v_dim = cfg.linear_value_head_dim;
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let k_sz = cfg.linear_conv_kernel_dim;

        // 1. Projections (run on active backend: CPU SIMD / CUDA / Metal / Vulkan)
        let mixed_qkv_in = self.backend.linear(x, &lin.in_proj_qkv, None, seq_len);
        let z = self.backend.linear(x, &lin.in_proj_z, None, seq_len);
        let b_raw = self.backend.linear(x, &lin.in_proj_b, None, seq_len);
        let a_raw = self.backend.linear(x, &lin.in_proj_a, None, seq_len);

        // 2. Causal depthwise Conv1d + SiLU with state update (parallelized over channels)
        let mut mixed_qkv = vec![0.0f32; seq_len * conv_dim];
        let state_len = k_sz;
        let has_lin_state = lcache.has_linear_state;
        let num_threads = self.backend.cpu_threads();
        let conv_state_ptr = crate::backend::cpu::SyncMutPtr(lcache.conv_state.as_mut_ptr());
        let mixed_qkv_ptr = crate::backend::cpu::SyncMutPtr(mixed_qkv.as_mut_ptr());
        let conv_w = &lin.conv1d_weight.host;

        let conv_chunks = if num_threads <= 1 || conv_dim < 64 {
            1
        } else {
            (num_threads * 4).min(conv_dim.div_ceil(32)).max(num_threads).min(conv_dim)
        };
        let conv_chunk_sz = conv_dim.div_ceil(conv_chunks);
        crate::backend::cpu::parallel_for(conv_chunks, num_threads.min(conv_chunks), |chunk_idx| {
            let c_start = chunk_idx * conv_chunk_sz;
            if c_start >= conv_dim {
                return;
            }
            let c_end = (c_start + conv_chunk_sz).min(conv_dim);
            let total_buf = state_len + seq_len;
            let mut stack_buf = [0.0f32; 64];
            let mut heap_buf = if total_buf > 64 {
                vec![0.0f32; total_buf]
            } else {
                Vec::new()
            };
            let csp = conv_state_ptr;
            let mqp = mixed_qkv_ptr;
            for c in c_start..c_end {
                let buf: &mut [f32] = if total_buf <= 64 {
                    &mut stack_buf[..total_buf]
                } else {
                    &mut heap_buf[..total_buf]
                };
                // SAFETY: Each chunk owns disjoint channels `c in c_start..c_end`.
                unsafe {
                    let st_slice = std::slice::from_raw_parts_mut(csp.0.add(c * state_len), state_len);
                    let w_slice = &conv_w[c * k_sz..(c + 1) * k_sz];
                    if has_lin_state {
                        buf[..state_len].copy_from_slice(st_slice);
                    } else {
                        buf[..state_len].fill(0.0);
                    }
                    for t in 0..seq_len {
                        buf[state_len + t] = mixed_qkv_in[t * conv_dim + c];
                    }
                    st_slice.copy_from_slice(&buf[seq_len..seq_len + state_len]);
                    for t in 0..seq_len {
                        let mut acc = 0.0f32;
                        let base = t + 1;
                        for k in 0..k_sz {
                            acc += buf[base + k] * w_slice[k];
                        }
                        *mqp.0.add(t * conv_dim + c) = silu(acc);
                    }
                }
            }
        });
        lcache.has_linear_state = true;

        // 3 + 4. Recurrent Gated Delta Rule + RMSNormGated (parallelized across `num_v_heads`)
        let v_per_k = num_v_heads / num_k_heads;
        let q_scale = 1.0 / (head_k_dim as f32).sqrt();
        let mut core_out = vec![0.0f32; seq_len * value_dim];
        let rec_state_ptr = crate::backend::cpu::SyncMutPtr(lcache.recurrent_state.as_mut_ptr());
        let core_out_ptr = crate::backend::cpu::SyncMutPtr(core_out.as_mut_ptr());
        let v_heads_tiled = cfg.linear_v_heads_tiled;
        let rms_eps = cfg.rms_norm_eps;
        let out_gate_sigmoid = cfg.output_gate_is_sigmoid;
        let a_log = &lin.a_log.host;
        let dt_bias = &lin.dt_bias.host;
        let norm_w = &lin.norm_weight.host;

        crate::backend::cpu::parallel_for(num_v_heads, num_threads.min(num_v_heads), |vh| {
            let kh = if v_heads_tiled {
                vh % num_k_heads
            } else {
                vh / v_per_k
            };
            let mut q_buf = vec![0.0f32; head_k_dim];
            let mut k_buf = vec![0.0f32; head_k_dim];
            let mut kv_mem = vec![0.0f32; head_v_dim];
            let s_off = vh * head_k_dim * head_v_dim;
            let rsp = rec_state_ptr;
            let cop = core_out_ptr;
            let a_exp = -a_log[vh].exp();
            let dt_b = dt_bias[vh];

            // SAFETY: Each `vh` owns its disjoint `[head_k_dim * head_v_dim]` state slice and
            // its disjoint `(t * num_v_heads + vh) * head_v_dim` output slice for every `t`.
            unsafe {
                let state = std::slice::from_raw_parts_mut(rsp.0.add(s_off), head_k_dim * head_v_dim);
                for t in 0..seq_len {
                    let row = &mixed_qkv[t * conv_dim..(t + 1) * conv_dim];
                    let q_all = &row[0..key_dim];
                    let k_all = &row[key_dim..2 * key_dim];
                    let v_all = &row[2 * key_dim..conv_dim];

                    q_buf.copy_from_slice(&q_all[kh * head_k_dim..(kh + 1) * head_k_dim]);
                    k_buf.copy_from_slice(&k_all[kh * head_k_dim..(kh + 1) * head_k_dim]);
                    l2norm_inplace(&mut q_buf, 1e-6);
                    l2norm_inplace(&mut k_buf, 1e-6);
                    for x in &mut q_buf {
                        *x *= q_scale;
                    }

                    let v_t = &v_all[vh * head_v_dim..(vh + 1) * head_v_dim];
                    let beta_t = sigmoid(b_raw[t * num_v_heads + vh]);
                    let g_t = a_exp * softplus(a_raw[t * num_v_heads + vh] + dt_b);
                    let decay_t = g_t.exp();

                    // 3a. Decay state & read kv_mem = sum_k(state[k, :] * k_t[k])
                    kv_mem.fill(0.0);
                    for ki in 0..head_k_dim {
                        let kk = k_buf[ki];
                        let s_row = &mut state[ki * head_v_dim..(ki + 1) * head_v_dim];
                        for vi in 0..head_v_dim {
                            let sv = s_row[vi] * decay_t;
                            s_row[vi] = sv;
                            kv_mem[vi] += sv * kk;
                        }
                    }

                    // 3b. Delta update + output
                    let off = (t * num_v_heads + vh) * head_v_dim;
                    let out_slice = std::slice::from_raw_parts_mut(cop.0.add(off), head_v_dim);
                    out_slice.fill(0.0);
                    for ki in 0..head_k_dim {
                        let kk = k_buf[ki];
                        let qq = q_buf[ki];
                        let s_row = &mut state[ki * head_v_dim..(ki + 1) * head_v_dim];
                        for vi in 0..head_v_dim {
                            let delta = (v_t[vi] - kv_mem[vi]) * beta_t;
                            let sv = s_row[vi] + kk * delta;
                            s_row[vi] = sv;
                            out_slice[vi] += sv * qq;
                        }
                    }

                    // 4. RMSNormGated (1-centered norm_weight, gated by silu(z) or sigmoid(z))
                    let z_row = &z[off..off + head_v_dim];
                    let mut ss = 0.0f32;
                    for &v in out_slice.iter() {
                        ss += v * v;
                    }
                    let inv = 1.0 / (ss / head_v_dim as f32 + rms_eps).sqrt();
                    for d in 0..head_v_dim {
                        let g = if out_gate_sigmoid {
                            sigmoid(z_row[d])
                        } else {
                            silu(z_row[d])
                        };
                        out_slice[d] = out_slice[d] * inv * norm_w[d] * g;
                    }
                }
            }
        });

        // 5. Output projection
        self.backend.linear(&core_out, &lin.out_proj, None, seq_len)
    }

    /// Standard, Gated (Qwen3.5), or QSA-Indexed (Qwen4) Grouped-Query Attention with 3D mRoPE.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_full_attention_with_pos(
        &self,
        attn: &FullAttnLayer,
        x: &[f32],
        lcache: &mut LayerCache,
        seq_len: usize,
        past_len: usize,
        pos_3d: &[[usize; 3]],
        full_pos_3d: &[[usize; 3]],
    ) -> Vec<f32> {
        let cfg = &self.config;
        let nh = cfg.num_attention_heads;
        let nkvh = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
        let inv_freq = &self.inv_freq.host;

        // 0. Optional Qwen4 QSA Indexer -> sparse allowed-key mask `[seq_len, total_kv]`
        let qsa_mask = attn.indexer.as_ref().map(|idx| {
            self.run_qsa_indexer(idx, x, lcache, seq_len, past_len, pos_3d, full_pos_3d)
        });

        // 1. Q, K, V projections (with optional Qwen2.5 biases, and optional Qwen3.5/Qwen4 Q+gate split)
        let q_raw = self.backend.linear(
            x,
            &attn.q_proj,
            attn.q_bias.as_ref().map(|b| b.host.as_slice()),
            seq_len,
        );
        let mut k = self.backend.linear(
            x,
            &attn.k_proj,
            attn.k_bias.as_ref().map(|b| b.host.as_slice()),
            seq_len,
        );
        let v = self.backend.linear(
            x,
            &attn.v_proj,
            attn.v_bias.as_ref().map(|b| b.host.as_slice()),
            seq_len,
        );

        let (mut q, attn_gate) = if cfg.has_attn_output_gate {
            // q_proj outputs [seq_len, nh, 2 * hd] -> split each head into (q, gate)
            let mut q_only = vec![0.0f32; seq_len * nh * hd];
            let mut gate = vec![0.0f32; seq_len * nh * hd];
            for t in 0..seq_len {
                for h in 0..nh {
                    let src_off = (t * nh + h) * (2 * hd);
                    let dst_off = (t * nh + h) * hd;
                    q_only[dst_off..dst_off + hd].copy_from_slice(&q_raw[src_off..src_off + hd]);
                    gate[dst_off..dst_off + hd]
                        .copy_from_slice(&q_raw[src_off + hd..src_off + 2 * hd]);
                }
            }
            (q_only, Some(gate))
        } else {
            (q_raw, None)
        };

        // 2. Optional QK-Norm (Qwen3 / Qwen3.5 / Qwen4)
        if let Some(qn) = &attn.q_norm {
            q = self
                .backend
                .rmsnorm(&q, Some(&qn.host), seq_len * nh, hd, eps);
        }
        if let Some(kn) = &attn.k_norm {
            k = self
                .backend
                .rmsnorm(&k, Some(&kn.host), seq_len * nkvh, hd, eps);
        }

        // 3. RoPE / 3D mRoPE (full or partial)
        apply_mrope_3d(&mut q, inv_freq, cfg.mrope_section, seq_len, nh, hd, pos_3d);
        apply_mrope_3d(&mut k, inv_freq, cfg.mrope_section, seq_len, nkvh, hd, pos_3d);

        // 4. Append to KV cache
        lcache.append_cpu_kv(&k, &v, seq_len);
        let total_kv = lcache.kv_len;

        // 5. GQA Attention (with optional QSA sparse mask or optimized SIMD/Split-KV CPU kernel)
        let mut attn_out = if let Some(mask) = qsa_mask {
            run_sparse_gqa_attention(&q, lcache, &mask, seq_len, past_len, total_kv, nh, nkvh, hd)
        } else {
            let q_scale = 1.0 / (hd as f32).sqrt();
            for v in &mut q {
                *v *= q_scale;
            }
            let kv_ref = match &lcache.cpu_kv {
                CpuKvData::F32 { k: kc, v: vc } => cpu::CpuKvRef::F32(kc, vc),
                CpuKvData::F16 { k: kc, v: vc } => cpu::CpuKvRef::F16(kc, vc),
                CpuKvData::Q8_0 { k: kc, v: vc } => cpu::CpuKvRef::Q8_0(kc, vc),
            };
                let threads = match &self.backend {
                    Backend::Cpu { num_threads } => *num_threads,
                    _ => cpu::default_cpu_threads(),
                };
                cpu::causal_gqa_attention_kv(
                    &q,
                    kv_ref,
                    seq_len,
                    past_len,
                    total_kv,
                    nh,
                    nkvh,
                    hd,
                    cfg.sliding_window,
                    None,
                    0,
                    threads,
                )
        };

        // 6. Optional Qwen3.5 / Qwen4 attention output gate: attn_out *= sigmoid(gate)
        if let Some(gate) = attn_gate {
            for (o, &g) in attn_out.iter_mut().zip(gate.iter()) {
                *o *= sigmoid(g);
            }
        }

        // 7. Output projection
        self.backend.linear(&attn_out, &attn.o_proj, None, seq_len)
    }

    /// Qwen4 QSA block-pooled token indexer (`Qwen4ExpTextQSAIndexer`).
    /// Returns a boolean mask `[seq_len * total_kv]` indicating which KV positions are selected.
    #[allow(clippy::too_many_arguments)]
    fn run_qsa_indexer(
        &self,
        idx: &QsaIndexerLayer,
        x: &[f32],
        lcache: &mut LayerCache,
        seq_len: usize,
        past_len: usize,
        pos_3d: &[[usize; 3]],
        full_pos_3d: &[[usize; 3]],
    ) -> Vec<bool> {
        let cfg = &self.config;
        let n_heads = cfg.indexer_n_heads;
        let hd = cfg.indexer_head_dim;
        let ratio = cfg.indexer_compress_ratio;
        let block_topk = cfg.indexer_budget / ratio;
        let eps = cfg.rms_norm_eps;
        let inv_freq = &self.inv_freq.host;

        // 1. Project index Q and raw K
        let (mut q, new_raw_k) = match &idx.proj {
            QsaIndexerProj::Packed(index_qk_proj) => {
                let qk = self.backend.linear(x, index_qk_proj, None, seq_len);
                let q_stride = n_heads * hd;
                let total_stride = (n_heads + 1) * hd;

                let mut q = vec![0.0f32; seq_len * q_stride];
                let mut new_raw_k = vec![0.0f32; seq_len * hd];
                for t in 0..seq_len {
                    let row = &qk[t * total_stride..(t + 1) * total_stride];
                    q[t * q_stride..(t + 1) * q_stride].copy_from_slice(&row[..q_stride]);
                    new_raw_k[t * hd..(t + 1) * hd].copy_from_slice(&row[q_stride..total_stride]);
                }
                (q, new_raw_k)
            }
            QsaIndexerProj::Separate { q_proj, k_proj } => {
                let q = self.backend.linear(x, q_proj, None, seq_len);
                let new_raw_k = self.backend.linear(x, k_proj, None, seq_len);
                (q, new_raw_k)
            }
        };

        // 2. Q norm + partial 3D mRoPE
        q = self
            .backend
            .rmsnorm(&q, Some(&idx.q_layernorm), seq_len * n_heads, hd, eps);
        apply_mrope_3d(&mut q, inv_freq, cfg.mrope_section, seq_len, n_heads, hd, pos_3d);

        // 3. Append raw keys to indexer cache
        lcache.indexer_raw_keys.extend_from_slice(&new_raw_k);
        let total_kv = past_len + seq_len;

        // 4. For each query t, pool complete blocks of `ratio` visible keys, score, and pick top-k blocks + tail
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let mut mask = vec![false; seq_len * total_kv];

        for t in 0..seq_len {
            let visible_len = past_len + t + 1;
            let num_blocks = visible_len / ratio;
            let m_row = &mut mask[t * total_kv..(t + 1) * total_kv];

            if num_blocks > 0 {
                let mut pooled = vec![0.0f32; num_blocks * hd];
                let mut block_starts_3d = Vec::with_capacity(num_blocks);
                for b in 0..num_blocks {
                    let start = b * ratio;
                    block_starts_3d.push(
                        full_pos_3d
                            .get(start)
                            .copied()
                            .unwrap_or([start, start, start]),
                    );
                    let p_dst = &mut pooled[b * hd..(b + 1) * hd];
                    for r in 0..ratio {
                        let rk = &lcache.indexer_raw_keys[(start + r) * hd..(start + r + 1) * hd];
                        for d in 0..hd {
                            p_dst[d] += rk[d];
                        }
                    }
                    let inv_r = 1.0 / ratio as f32;
                    for d in 0..hd {
                        p_dst[d] *= inv_r;
                    }
                }
                let mut block_k =
                    self.backend
                        .rmsnorm(&pooled, Some(&idx.k_layernorm), num_blocks, hd, eps);
                apply_mrope_3d(
                    &mut block_k,
                    inv_freq,
                    cfg.mrope_section,
                    num_blocks,
                    1,
                    hd,
                    &block_starts_3d,
                );

                // Score each block: sum_h(relu(q[t, h] . block_k[b])) / sqrt(hd)
                let mut scores: Vec<(usize, f32)> = (0..num_blocks)
                    .map(|b| {
                        let bk = &block_k[b * hd..(b + 1) * hd];
                        let mut s = 0.0f32;
                        for h in 0..n_heads {
                            let qh = &q[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qh[d] * bk[d];
                            }
                            if dot > 0.0 {
                                s += dot;
                            }
                        }
                        (b, s * inv_sqrt_hd)
                    })
                    .collect();

                let keep = block_topk.min(num_blocks);
                scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for &(b, _) in &scores[..keep] {
                    let start = b * ratio;
                    for r in 0..ratio {
                        m_row[start + r] = true;
                    }
                }
            }

            // Always include tail tokens beyond the last complete block
            for pos in (num_blocks * ratio)..visible_len {
                m_row[pos] = true;
            }
        }

        mask
    }

    pub(crate) fn run_ffn_pub(&self, ffn: &FeedForward, x: &[f32], seq_len: usize) -> Vec<f32> {
        match ffn {
            FeedForward::Dense(mlp) => self.run_dense_mlp(mlp, x, seq_len),
            FeedForward::Moe(moe) => self.run_moe(moe, x, seq_len),
        }
    }

    fn run_dense_mlp(&self, mlp: &DenseMlpLayer, x: &[f32], seq_len: usize) -> Vec<f32> {
        self.backend
            .mlp_geglu(x, &mlp.gate_proj, &mlp.up_proj, &mlp.down_proj, seq_len, true)
    }

    fn run_moe(&self, moe: &MoeMlpLayer, x: &[f32], seq_len: usize) -> Vec<f32> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let ne = cfg.num_experts;
        let top_k = cfg.num_experts_per_tok;

        // 1. Router logits -> softmax -> top-K (with optional norm_topk_prob)
        let logits = self.backend.linear(x, &moe.router, None, seq_len);
        let mut expert_ids = vec![0usize; seq_len * top_k];
        let mut expert_wts = vec![0.0f32; seq_len * top_k];

        for t in 0..seq_len {
            let row = &logits[t * ne..(t + 1) * ne];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, (v - max_v).exp()))
                .collect();
            let sum_e: f32 = probs.iter().map(|p| p.1).sum();
            let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            for p in &mut probs {
                p.1 *= inv_sum;
            }
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top_sum: f32 = probs[..top_k].iter().map(|p| p.1).sum();
            let renorm = if cfg.norm_topk_prob && top_sum > 0.0 {
                1.0 / top_sum
            } else {
                1.0
            };
            for k in 0..top_k {
                expert_ids[t * top_k + k] = probs[k].0;
                expert_wts[t * top_k + k] = probs[k].1 * renorm;
            }
        }

        // 2. Routed experts
        let mut out = match &moe.gate_up {
            ExpertGateUp::Packed(gu) => {
                let mut acc = vec![0.0f32; seq_len * h_dim];
                for t in 0..seq_len {
                    let xt = &x[t * h_dim..(t + 1) * h_dim];
                    let ids_u32: Vec<u32> = expert_ids[t * top_k..(t + 1) * top_k]
                        .iter()
                        .map(|&e| e as u32)
                        .collect();
                    let wts = &expert_wts[t * top_k..(t + 1) * top_k];
                    let y = self.backend.moe_top_k(
                        xt,
                        gu,
                        &moe.down_exps,
                        &ids_u32,
                        wts,
                        cfg.moe_intermediate_size,
                        true,
                    );
                    acc[t * h_dim..(t + 1) * h_dim].copy_from_slice(&y);
                }
                acc
            }
            ExpertGateUp::Separate { gate, up } => {
                let mut acc = vec![0.0f32; seq_len * h_dim];
                for t in 0..seq_len {
                    let xt = &x[t * h_dim..(t + 1) * h_dim];
                    let ids_u32: Vec<u32> = expert_ids[t * top_k..(t + 1) * top_k]
                        .iter()
                        .map(|&e| e as u32)
                        .collect();
                    let wts = &expert_wts[t * top_k..(t + 1) * top_k];
                    let y = self.backend.moe_top_k_separate(
                        xt,
                        gate,
                        up,
                        &moe.down_exps,
                        &ids_u32,
                        wts,
                        cfg.moe_intermediate_size,
                        true,
                    );
                    acc[t * h_dim..(t + 1) * h_dim].copy_from_slice(&y);
                }
                acc
            }
        };

        // 3. Optional gated shared expert (Qwen3.5-MoE / Qwen4-MoE)
        if let Some(shared) = &moe.shared_expert {
            let mut sh_out = self.run_dense_mlp(shared, x, seq_len);
            if let Some(sh_gate) = &moe.shared_expert_gate {
                let gates = self.backend.linear(x, sh_gate, None, seq_len);
                for t in 0..seq_len {
                    let g = sigmoid(gates[t]);
                    for d in 0..h_dim {
                        sh_out[t * h_dim + d] *= g;
                    }
                }
            }
            for (dst, &src) in out.iter_mut().zip(sh_out.iter()) {
                *dst += src;
            }
        }

        out
    }
}

pub(crate) fn inject_hc_residual(
    hyper_state: &mut [f32],
    sub_out: &[f32],
    inj_weights: &[f32],
    seq_len: usize,
    hc_count: usize,
    h_dim: usize,
) {
    for t in 0..seq_len {
        let src = &sub_out[t * h_dim..(t + 1) * h_dim];
        for s in 0..hc_count {
            let w = inj_weights[t * hc_count + s];
            let dst = &mut hyper_state[(t * hc_count + s) * h_dim..(t * hc_count + s + 1) * h_dim];
            for d in 0..h_dim {
                dst[d] += src[d] * w;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_gqa_attention(
    q: &[f32],
    lcache: &LayerCache,
    mask: &[bool],
    seq_len: usize,
    past_len: usize,
    total_kv: usize,
    nh: usize,
    nkvh: usize,
    hd: usize,
) -> Vec<f32> {
    let groups = nh / nkvh;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * nh * hd];
    let mut k_tmp = vec![0.0f32; hd];
    let mut v_tmp = vec![0.0f32; hd];
    let mut scores = vec![0.0f32; total_kv];
    let mut active_pos = Vec::with_capacity(total_kv);

    for t in 0..seq_len {
        let visible_end = (past_len + t + 1).min(total_kv);
        let m_row = &mask[t * total_kv..(t + 1) * total_kv];
        active_pos.clear();
        for pos in 0..visible_end {
            if m_row[pos] {
                active_pos.push(pos);
            }
        }
        if active_pos.is_empty() {
            continue;
        }
        for h in 0..nh {
            let kvh = h / groups;
            let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for (idx, &pos) in active_pos.iter().enumerate() {
                lcache.read_cpu_kv_f32(pos, kvh, &mut k_tmp, &mut v_tmp);
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qh[d] * k_tmp[d];
                }
                let s = dot * scale;
                scores[idx] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores[..active_pos.len()] {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            let o_dst = &mut out[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            for (idx, &pos) in active_pos.iter().enumerate() {
                let w = scores[idx] * inv_sum;
                lcache.read_cpu_kv_f32(pos, kvh, &mut k_tmp, &mut v_tmp);
                for d in 0..hd {
                    o_dst[d] += w * v_tmp[d];
                }
            }
        }
    }
    out
}
