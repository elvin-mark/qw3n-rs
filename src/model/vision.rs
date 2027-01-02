//! Vision Transformer (ViT) encoder for Qwen2-VL, Qwen2.5-VL, Qwen3-VL (DeepStack),
//! Qwen3.5-VL, Qwen3.6-VL, Qwen3.8-VL, and Qwen4-VL multimodal models.

use crate::backend::{Backend, WeightMatrix};
use crate::error::{Error, Result};
use crate::formats::gguf::{GgmlType, GgufFile};
use crate::formats::safetensors::SafeTensors;
use crate::model::config::VisionConfig;

#[inline]
fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn gelu_pytorch_tanh(x: f32) -> f32 {
    const K: f32 = 0.797_884_56; // sqrt(2 / pi)
    let inner = (K * (x + 0.044715 * x * x * x)).clamp(-15.0, 15.0);
    0.5 * x * (1.0 + inner.tanh())
}

/// Exact erf-based GELU (`nn.GELU()` in PyTorch `PatchMerger`).
#[inline]
fn gelu_exact(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7)
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72
                + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf_z = sign * (1.0 - poly * (-a * a).exp());
    0.5 * x * (1.0 + erf_z)
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mean: f32 = row.iter().sum::<f32>() / (dim as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for d in 0..dim {
            dst[d] = (row[d] - mean) * inv * w[d] + b[d];
        }
    }
    out
}

fn rms_norm(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let ss: f32 = row.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / (dim as f32) + eps).sqrt();
        for d in 0..dim {
            dst[d] = row[d] * inv * w[d];
        }
    }
    out
}

fn vision_norm(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
    is_rms: bool,
) -> Vec<f32> {
    if is_rms {
        rms_norm(x, w, rows, dim, eps)
    } else {
        layer_norm(x, w, b, rows, dim, eps)
    }
}

pub enum VisionMlp {
    Standard {
        fc1: WeightMatrix,
        fc1_bias: Vec<f32>,
        fc2: WeightMatrix,
        fc2_bias: Vec<f32>,
    },
    SwiGlu {
        gate: WeightMatrix,
        gate_bias: Option<Vec<f32>>,
        up: WeightMatrix,
        up_bias: Option<Vec<f32>>,
        down: WeightMatrix,
        down_bias: Option<Vec<f32>>,
    },
}

pub struct VisionBlock {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub qkv: WeightMatrix,
    pub qkv_bias: Vec<f32>,
    pub proj: WeightMatrix,
    pub proj_bias: Vec<f32>,
    pub mlp: VisionMlp,
}

pub struct VisionPatchMerger {
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub fc1: WeightMatrix,
    pub fc1_bias: Vec<f32>,
    pub fc2: WeightMatrix,
    pub fc2_bias: Vec<f32>,
    /// `true` for Qwen3-VL DeepStack mergers (norm applied after grouping `merge^2` patches).
    pub postshuffle_norm: bool,
}

pub struct QwenVisionModel {
    pub config: VisionConfig,
    pub patch_embed_w: WeightMatrix, // [hidden, C * T_p * P * P]
    pub patch_embed_b: Vec<f32>,
    pub pos_embed: Option<Vec<f32>>, // Some([num_position_embeddings * hidden]) for Qwen3/3.5/4-VL
    pub inv_freq: Vec<f32>,          // [head_dim / 4]
    pub blocks: Vec<VisionBlock>,
    pub merger: VisionPatchMerger,
    /// Optional Qwen3-VL DeepStack mergers: `(vit_layer_idx, merger)` in injection order (`decoder layer 0, 1, ...`).
    pub deepstack_mergers: Vec<(usize, VisionPatchMerger)>,
}

impl QwenVisionModel {
    pub fn load_safetensors(
        st: &SafeTensors,
        mut cfg: VisionConfig,
        backend: &Backend,
    ) -> Result<Self> {
        let p = if st.contains("model.visual.patch_embed.proj.weight") {
            "model.visual"
        } else {
            "visual"
        };

        let load_mat = |name: &str| -> Result<WeightMatrix> {
            let (shape, data) = st.load_f32(name)?;
            let out_f = shape[0];
            let in_f: usize = shape[1..].iter().product();
            WeightMatrix::new(out_f, in_f, data, backend)
        };
        let load_vec = |name: &str| -> Result<Vec<f32>> { Ok(st.load_f32(name)?.1) };
        let load_opt_vec = |name: &str, len: usize| -> Result<Vec<f32>> {
            if st.contains(name) {
                Ok(st.load_f32(name)?.1)
            } else {
                Ok(vec![0.0f32; len])
            }
        };

        let patch_embed_w = load_mat(&format!("{p}.patch_embed.proj.weight"))?;
        let patch_embed_b = load_opt_vec(&format!("{p}.patch_embed.proj.bias"), cfg.hidden_size)?;
        let pos_embed = if st.contains(&format!("{p}.pos_embed.weight")) {
            let pe = load_vec(&format!("{p}.pos_embed.weight"))?;
            cfg.num_position_embeddings = pe.len() / cfg.hidden_size;
            Some(pe)
        } else {
            cfg.num_position_embeddings = 0;
            None
        };

        // Auto-detect RMSNorm if norm1.bias is absent
        if !st.contains(&format!("{p}.blocks.0.norm1.bias")) {
            cfg.norm_is_rms = true;
        }

        let head_dim = cfg.hidden_size / cfg.num_heads;
        let spatial_dim = head_dim / 2;
        let inv_freq: Vec<f32> = (0..spatial_dim / 2)
            .map(|i| {
                let exp = (2 * i) as f64 / (spatial_dim as f64);
                (1.0 / cfg.rope_theta.powf(exp)) as f32
            })
            .collect();

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let bp = format!("{p}.blocks.{i}");
            let mlp = if st.contains(&format!("{bp}.mlp.gate_proj.weight")) {
                VisionMlp::SwiGlu {
                    gate: load_mat(&format!("{bp}.mlp.gate_proj.weight"))?,
                    gate_bias: if st.contains(&format!("{bp}.mlp.gate_proj.bias")) {
                        Some(load_vec(&format!("{bp}.mlp.gate_proj.bias"))?)
                    } else {
                        None
                    },
                    up: load_mat(&format!("{bp}.mlp.up_proj.weight"))?,
                    up_bias: if st.contains(&format!("{bp}.mlp.up_proj.bias")) {
                        Some(load_vec(&format!("{bp}.mlp.up_proj.bias"))?)
                    } else {
                        None
                    },
                    down: load_mat(&format!("{bp}.mlp.down_proj.weight"))?,
                    down_bias: if st.contains(&format!("{bp}.mlp.down_proj.bias")) {
                        Some(load_vec(&format!("{bp}.mlp.down_proj.bias"))?)
                    } else {
                        None
                    },
                }
            } else {
                let (fc1_n, fc2_n) = if st.contains(&format!("{bp}.mlp.linear_fc1.weight")) {
                    (format!("{bp}.mlp.linear_fc1"), format!("{bp}.mlp.linear_fc2"))
                } else {
                    (format!("{bp}.mlp.fc1"), format!("{bp}.mlp.fc2"))
                };
                let fc1 = load_mat(&format!("{fc1_n}.weight"))?;
                let fc1_bias = load_opt_vec(&format!("{fc1_n}.bias"), fc1.out_features)?;
                let fc2 = load_mat(&format!("{fc2_n}.weight"))?;
                let fc2_bias = load_opt_vec(&format!("{fc2_n}.bias"), fc2.out_features)?;
                VisionMlp::Standard {
                    fc1,
                    fc1_bias,
                    fc2,
                    fc2_bias,
                }
            };
            blocks.push(VisionBlock {
                norm1_w: load_vec(&format!("{bp}.norm1.weight"))?,
                norm1_b: load_opt_vec(&format!("{bp}.norm1.bias"), cfg.hidden_size)?,
                norm2_w: load_vec(&format!("{bp}.norm2.weight"))?,
                norm2_b: load_opt_vec(&format!("{bp}.norm2.bias"), cfg.hidden_size)?,
                qkv: load_mat(&format!("{bp}.attn.qkv.weight"))?,
                qkv_bias: load_opt_vec(&format!("{bp}.attn.qkv.bias"), 3 * cfg.hidden_size)?,
                proj: load_mat(&format!("{bp}.attn.proj.weight"))?,
                proj_bias: load_opt_vec(&format!("{bp}.attn.proj.bias"), cfg.hidden_size)?,
                mlp,
            });
        }

        let mp = format!("{p}.merger");
        let (m_norm_w, m_norm_b) = if st.contains(&format!("{mp}.norm.weight")) {
            let nw = load_vec(&format!("{mp}.norm.weight"))?;
            let nb = load_opt_vec(&format!("{mp}.norm.bias"), nw.len())?;
            (nw, nb)
        } else {
            let nw = load_vec(&format!("{mp}.ln_q.weight"))?;
            let nb = load_opt_vec(&format!("{mp}.ln_q.bias"), nw.len())?;
            (nw, nb)
        };
        let (m_fc1_n, m_fc2_n) = if st.contains(&format!("{mp}.linear_fc1.weight")) {
            (format!("{mp}.linear_fc1"), format!("{mp}.linear_fc2"))
        } else {
            (format!("{mp}.mlp.0"), format!("{mp}.mlp.2"))
        };
        let m_fc1 = load_mat(&format!("{m_fc1_n}.weight"))?;
        let m_fc1_bias = load_opt_vec(&format!("{m_fc1_n}.bias"), m_fc1.out_features)?;
        let m_fc2 = load_mat(&format!("{m_fc2_n}.weight"))?;
        let m_fc2_bias = load_opt_vec(&format!("{m_fc2_n}.bias"), m_fc2.out_features)?;
        let merger = VisionPatchMerger {
            norm_w: m_norm_w,
            norm_b: m_norm_b,
            fc1: m_fc1,
            fc1_bias: m_fc1_bias,
            fc2: m_fc2,
            fc2_bias: m_fc2_bias,
            postshuffle_norm: false,
        };

        // Optional Qwen3-VL DeepStack mergers
        let mut deepstack_mergers = Vec::new();
        for (k, &vit_idx) in cfg.deepstack_visual_indexes.iter().enumerate() {
            let dp = format!("{p}.deepstack_merger_list.{k}");
            if st.contains(&format!("{dp}.norm.weight")) {
                let nw = load_vec(&format!("{dp}.norm.weight"))?;
                let nb = load_opt_vec(&format!("{dp}.norm.bias"), nw.len())?;
                let fc1 = load_mat(&format!("{dp}.linear_fc1.weight"))?;
                let fc1_bias = load_opt_vec(&format!("{dp}.linear_fc1.bias"), fc1.out_features)?;
                let fc2 = load_mat(&format!("{dp}.linear_fc2.weight"))?;
                let fc2_bias = load_opt_vec(&format!("{dp}.linear_fc2.bias"), fc2.out_features)?;
                deepstack_mergers.push((
                    vit_idx,
                    VisionPatchMerger {
                        norm_w: nw,
                        norm_b: nb,
                        fc1,
                        fc1_bias,
                        fc2,
                        fc2_bias,
                        postshuffle_norm: true,
                    },
                ));
            }
        }

        Ok(Self {
            config: cfg,
            patch_embed_w,
            patch_embed_b,
            pos_embed,
            inv_freq,
            blocks,
            merger,
            deepstack_mergers,
        })
    }

    /// Load a Qwen Vision encoder (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5-VL, Qwen4-VL)
    /// from a `llama.cpp` `mmproj-*.gguf` file.
    pub fn load_gguf(gguf: &GgufFile, backend: &Backend) -> Result<Self> {
        let meta_usize = |k: &str, def: usize| -> usize {
            gguf.get_meta(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let proj_type = gguf
            .get_meta("clip.projector_type")
            .or_else(|| gguf.get_meta("clip.vision.projector_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let depth = meta_usize("clip.vision.block_count", 27);
        let hidden_size = meta_usize("clip.vision.embedding_length", 1152);
        let intermediate_size = meta_usize("clip.vision.feed_forward_length", 4304);
        let num_heads = meta_usize("clip.vision.attention.head_count", 16);
        let patch_size = meta_usize("clip.vision.patch_size", 16);
        let spatial_merge_size = meta_usize("clip.vision.spatial_merge_size", 2);
        let out_hidden_size = meta_usize("clip.vision.projection_dim", 2048);
        let has_t1 = gguf.contains("v.patch_embd.weight.1");
        let temporal_patch_size = if has_t1 { 2 } else { 1 };
        let in_channels = 3usize;
        let rope_theta = gguf
            .get_meta("clip.vision.rope.freq_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0);

        let n_wa_pattern = meta_usize("clip.vision.n_wa_pattern", 0);
        let fullatt_block_indexes: Vec<usize> = if n_wa_pattern > 0 {
            (0..depth)
                .filter(|&i| (i + 1).is_multiple_of(n_wa_pattern))
                .collect()
        } else {
            Vec::new()
        };
        let window_size = if n_wa_pattern > 0 {
            meta_usize("clip.vision.window_size", 112)
        } else {
            meta_usize("clip.vision.window_size", 0)
        };
        let has_pos_embed = gguf.contains("v.position_embd.weight");
        let norm_is_rms = proj_type.contains("2.5")
            || proj_type.contains("25")
            || n_wa_pattern > 0
            || !gguf.contains("v.blk.0.ln1.bias");
        let use_quick_gelu = !norm_is_rms
            && !has_pos_embed
            && (proj_type.contains("qwen2vl") || !gguf.contains("v.patch_embd.bias"));

        let load_f32_vec = |name: &str| -> Result<Vec<f32>> { Ok(gguf.load_f32(name)?.1) };
        let load_opt_f32_vec = |name: &str, len: usize| -> Result<Vec<f32>> {
            if gguf.contains(name) {
                Ok(gguf.load_f32(name)?.1)
            } else {
                Ok(vec![0.0f32; len])
            }
        };
        let load_mat = |name: &str| -> Result<WeightMatrix> {
            let (info, shared) = gguf.tensor_shared(name)?;
            let in_f = info.dims[0];
            let out_f = info.dims[1];
            if info.ggml_type == GgmlType::F32 {
                WeightMatrix::new(out_f, in_f, gguf.load_f32(name)?.1, backend)
            } else {
                WeightMatrix::from_shared_quantized(out_f, in_f, info.ggml_type, shared, backend)
            }
        };

        // Patch embedding: v.patch_embd.weight (+ optional temporal slice v.patch_embd.weight.1)
        let (pe0_dims, pe0_data) = gguf.load_f32("v.patch_embd.weight")?;
        let patch_embed_w = if has_t1 {
            let (_, pe1_data) = gguf.load_f32("v.patch_embd.weight.1")?;
            // Each slice is [hidden_size, C, P, P]; interleave into [hidden_size, C, 2, P, P]
            let spatial_per_ch = patch_size * patch_size;
            let slice_in = in_channels * spatial_per_ch;
            let mut merged = Vec::with_capacity(hidden_size * slice_in * 2);
            for o in 0..hidden_size {
                for c in 0..in_channels {
                    let off = o * slice_in + c * spatial_per_ch;
                    merged.extend_from_slice(&pe0_data[off..off + spatial_per_ch]);
                    merged.extend_from_slice(&pe1_data[off..off + spatial_per_ch]);
                }
            }
            WeightMatrix::new(hidden_size, slice_in * 2, merged, backend)?
        } else {
            let total: usize = pe0_dims.iter().product();
            WeightMatrix::new(hidden_size, total / hidden_size, pe0_data, backend)?
        };
        let patch_embed_b = load_opt_f32_vec("v.patch_embd.bias", hidden_size)?;

        let (pos_embed, num_position_embeddings) = if has_pos_embed {
            let (pos_dims, pe) = gguf.load_f32("v.position_embd.weight")?;
            let npos = if pos_dims.len() >= 2 {
                pos_dims[1]
            } else {
                pe.len() / hidden_size
            };
            (Some(pe), npos)
        } else {
            (None, 0)
        };

        let head_dim = hidden_size / num_heads;
        let spatial_dim = head_dim / 2;
        let inv_freq: Vec<f32> = (0..spatial_dim / 2)
            .map(|i| {
                let exp = (2 * i) as f64 / (spatial_dim as f64);
                (1.0 / rope_theta.powf(exp)) as f32
            })
            .collect();

        let mut blocks = Vec::with_capacity(depth);
        let mut deepstack_mergers = Vec::new();
        let mut deepstack_visual_indexes = Vec::new();
        for i in 0..depth {
            let bp = format!("v.blk.{i}");
            let (qkv, qkv_bias) = if gguf.contains(&format!("{bp}.attn_qkv.weight")) {
                (
                    load_mat(&format!("{bp}.attn_qkv.weight"))?,
                    load_opt_f32_vec(&format!("{bp}.attn_qkv.bias"), 3 * hidden_size)?,
                )
            } else {
                // Concatenate separate attn_q, attn_k, attn_v into fused QKV
                let mut w_all = Vec::with_capacity(3 * hidden_size * hidden_size);
                w_all.extend_from_slice(&load_f32_vec(&format!("{bp}.attn_q.weight"))?);
                w_all.extend_from_slice(&load_f32_vec(&format!("{bp}.attn_k.weight"))?);
                w_all.extend_from_slice(&load_f32_vec(&format!("{bp}.attn_v.weight"))?);
                let mut b_all = Vec::with_capacity(3 * hidden_size);
                b_all.extend_from_slice(&load_opt_f32_vec(&format!("{bp}.attn_q.bias"), hidden_size)?);
                b_all.extend_from_slice(&load_opt_f32_vec(&format!("{bp}.attn_k.bias"), hidden_size)?);
                b_all.extend_from_slice(&load_opt_f32_vec(&format!("{bp}.attn_v.bias"), hidden_size)?);
                (
                    WeightMatrix::new(3 * hidden_size, hidden_size, w_all, backend)?,
                    b_all,
                )
            };
            let mlp = if gguf.contains(&format!("{bp}.ffn_gate.weight")) {
                VisionMlp::SwiGlu {
                    gate: load_mat(&format!("{bp}.ffn_gate.weight"))?,
                    gate_bias: if gguf.contains(&format!("{bp}.ffn_gate.bias")) {
                        Some(load_f32_vec(&format!("{bp}.ffn_gate.bias"))?)
                    } else {
                        None
                    },
                    up: load_mat(&format!("{bp}.ffn_up.weight"))?,
                    up_bias: if gguf.contains(&format!("{bp}.ffn_up.bias")) {
                        Some(load_f32_vec(&format!("{bp}.ffn_up.bias"))?)
                    } else {
                        None
                    },
                    down: load_mat(&format!("{bp}.ffn_down.weight"))?,
                    down_bias: if gguf.contains(&format!("{bp}.ffn_down.bias")) {
                        Some(load_f32_vec(&format!("{bp}.ffn_down.bias"))?)
                    } else {
                        None
                    },
                }
            } else {
                let fc1 = load_mat(&format!("{bp}.ffn_up.weight"))?;
                let fc1_bias = load_opt_f32_vec(&format!("{bp}.ffn_up.bias"), fc1.out_features)?;
                let fc2 = load_mat(&format!("{bp}.ffn_down.weight"))?;
                let fc2_bias = load_opt_f32_vec(&format!("{bp}.ffn_down.bias"), fc2.out_features)?;
                VisionMlp::Standard {
                    fc1,
                    fc1_bias,
                    fc2,
                    fc2_bias,
                }
            };
            blocks.push(VisionBlock {
                norm1_w: load_f32_vec(&format!("{bp}.ln1.weight"))?,
                norm1_b: load_opt_f32_vec(&format!("{bp}.ln1.bias"), hidden_size)?,
                norm2_w: load_f32_vec(&format!("{bp}.ln2.weight"))?,
                norm2_b: load_opt_f32_vec(&format!("{bp}.ln2.bias"), hidden_size)?,
                qkv,
                qkv_bias,
                proj: load_mat(&format!("{bp}.attn_out.weight"))?,
                proj_bias: load_opt_f32_vec(&format!("{bp}.attn_out.bias"), hidden_size)?,
                mlp,
            });

            // Optional Qwen3-VL DeepStack merger attached to this ViT layer
            let ds_norm_name = format!("v.deepstack.{i}.norm.weight");
            if gguf.contains(&ds_norm_name) {
                let nw = load_f32_vec(&ds_norm_name)?;
                let nb = load_opt_f32_vec(&format!("v.deepstack.{i}.norm.bias"), nw.len())?;
                let fc1 = load_mat(&format!("v.deepstack.{i}.fc1.weight"))?;
                let fc1_bias =
                    load_opt_f32_vec(&format!("v.deepstack.{i}.fc1.bias"), fc1.out_features)?;
                let fc2 = load_mat(&format!("v.deepstack.{i}.fc2.weight"))?;
                let fc2_bias =
                    load_opt_f32_vec(&format!("v.deepstack.{i}.fc2.bias"), fc2.out_features)?;
                deepstack_visual_indexes.push(i);
                deepstack_mergers.push((
                    i,
                    VisionPatchMerger {
                        norm_w: nw,
                        norm_b: nb,
                        fc1,
                        fc1_bias,
                        fc2,
                        fc2_bias,
                        postshuffle_norm: true,
                    },
                ));
            }
        }

        let norm_w_name = if gguf.contains("v.post_ln.weight") {
            "v.post_ln.weight"
        } else {
            "mm.norm.weight"
        };
        let norm_b_name = if gguf.contains("v.post_ln.bias") {
            "v.post_ln.bias"
        } else {
            "mm.norm.bias"
        };
        let norm_w = load_f32_vec(norm_w_name)?;
        let norm_b = load_opt_f32_vec(norm_b_name, norm_w.len())?;
        let fc1 = load_mat("mm.0.weight")?;
        let fc1_bias = load_opt_f32_vec("mm.0.bias", fc1.out_features)?;
        let fc2 = load_mat("mm.2.weight")?;
        let fc2_bias = load_opt_f32_vec("mm.2.bias", fc2.out_features)?;
        let merger = VisionPatchMerger {
            norm_w,
            norm_b,
            fc1,
            fc1_bias,
            fc2,
            fc2_bias,
            postshuffle_norm: false,
        };

        let cfg = VisionConfig {
            depth,
            hidden_size,
            intermediate_size,
            num_heads,
            in_channels,
            patch_size,
            spatial_merge_size,
            temporal_patch_size,
            out_hidden_size,
            num_position_embeddings,
            rope_theta,
            norm_is_rms,
            use_quick_gelu,
            window_size,
            fullatt_block_indexes,
            deepstack_visual_indexes,
        };
        Ok(Self {
            config: cfg,
            patch_embed_w,
            patch_embed_b,
            pos_embed,
            inv_freq,
            blocks,
            merger,
            deepstack_mergers,
        })
    }

    fn run_merger(
        &self,
        merger: &VisionPatchMerger,
        hidden: &[f32],
        total_patches: usize,
        backend: &Backend,
    ) -> Vec<f32> {
        let h_dim = self.config.hidden_size;
        let merge = self.config.spatial_merge_size;
        let merge_sq = merge * merge;
        let merged_tokens = total_patches / merge_sq;
        let m_normed = if merger.postshuffle_norm {
            vision_norm(
                hidden,
                &merger.norm_w,
                &merger.norm_b,
                merged_tokens,
                h_dim * merge_sq,
                1e-6,
                self.config.norm_is_rms,
            )
        } else {
            vision_norm(
                hidden,
                &merger.norm_w,
                &merger.norm_b,
                total_patches,
                h_dim,
                1e-6,
                self.config.norm_is_rms,
            )
        };
        let mut fc1 = backend.linear(
            &m_normed,
            &merger.fc1,
            Some(&merger.fc1_bias),
            merged_tokens,
        );
        for val in &mut fc1 {
            *val = gelu_exact(*val);
        }
        backend.linear(&fc1, &merger.fc2, Some(&merger.fc2_bias), merged_tokens)
    }

    /// Encode packed patch pixels `[total_patches, C * T_p * P * P]` with `grid_thw: &[[usize; 3]]`
    /// into merged LLM-space visual embeddings `[sum(t*h*w / merge^2), out_hidden_size]`.
    pub fn encode(
        &self,
        pixel_values: &[f32],
        grid_thw: &[[usize; 3]],
        backend: &Backend,
    ) -> Result<Vec<f32>> {
        self.encode_with_deepstack(pixel_values, grid_thw, backend)
            .map(|(e, _)| e)
    }

    /// Encode packed patch pixels into `(main_embeds, deepstack_embeds_per_tap)`.
    /// `deepstack_embeds_per_tap` is non-empty for Qwen3-VL models (injected into decoder layers `0..K`).
    pub fn encode_with_deepstack(
        &self,
        pixel_values: &[f32],
        grid_thw: &[[usize; 3]],
        backend: &Backend,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let nh = cfg.num_heads;
        let hd = h_dim / nh;
        let merge = cfg.spatial_merge_size;
        let patch_in_dim =
            cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;

        let total_patches: usize = grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum();
        if pixel_values.len() != total_patches * patch_in_dim {
            return Err(Error::Model(format!(
                "vision pixel_values len {} != expected {} ({total_patches} patches x {patch_in_dim})",
                pixel_values.len(),
                total_patches * patch_in_dim
            )));
        }

        // 1. Patch embedding (Conv3d with stride == kernel is a linear projection per patch)
        let mut hidden = backend.linear(
            pixel_values,
            &self.patch_embed_w,
            Some(&self.patch_embed_b),
            total_patches,
        );

        // 2. Collect 2D patch coordinates, optional bilinear learned pos_embed, and optional window IDs
        let side = (cfg.num_position_embeddings as f64).sqrt() as usize;
        let win_patches = if cfg.window_size > 0 && cfg.patch_size > 0 {
            (cfg.window_size / cfg.patch_size).max(1)
        } else {
            0
        };
        let mut pos_ids_hw: Vec<(usize, usize)> = Vec::with_capacity(total_patches);
        let mut window_ids: Vec<(usize, usize)> = Vec::with_capacity(total_patches);
        let mut cu_seqlens: Vec<usize> = vec![0];
        let mut patch_cursor = 0usize;

        for &[t, h, w] in grid_thw {
            let blocks_h = h / merge;
            let blocks_w = w / merge;
            for _frame in 0..t {
                for bh in 0..blocks_h {
                    for bw in 0..blocks_w {
                        for ih in 0..merge {
                            for iw in 0..merge {
                                let row = bh * merge + ih;
                                let col = bw * merge + iw;
                                pos_ids_hw.push((row, col));
                                if win_patches > 0 {
                                    window_ids.push((row / win_patches, col / win_patches));
                                }

                                // Bilinear interpolation (align_corners=true) into [side, side]
                                if let Some(pos_embed) = &self.pos_embed {
                                    let (r0, r1, wr0, wr1) = bilinear_taps(row, h, side);
                                    let (c0, c1, wc0, wc1) = bilinear_taps(col, w, side);
                                    let dst = &mut hidden
                                        [patch_cursor * h_dim..(patch_cursor + 1) * h_dim];
                                    let taps = [
                                        (r0 * side + c0, wr0 * wc0),
                                        (r0 * side + c1, wr0 * wc1),
                                        (r1 * side + c0, wr1 * wc0),
                                        (r1 * side + c1, wr1 * wc1),
                                    ];
                                    for (idx, wt) in taps {
                                        let pe = &pos_embed[idx * h_dim..(idx + 1) * h_dim];
                                        for d in 0..h_dim {
                                            dst[d] += pe[d] * wt;
                                        }
                                    }
                                }
                                patch_cursor += 1;
                            }
                        }
                    }
                }
                cu_seqlens.push(patch_cursor);
            }
        }

        // 3. Axial 2D RoPE cos/sin tables: [total_patches, hd]
        let q_dim = self.inv_freq.len(); // hd / 4
        let half_hd = hd / 2;
        let mut cos_tab = vec![0.0f32; total_patches * hd];
        let mut sin_tab = vec![0.0f32; total_patches * hd];
        for (p, &(row, col)) in pos_ids_hw.iter().enumerate() {
            let base = p * hd;
            for i in 0..q_dim {
                let (sh, ch) = ((row as f32) * self.inv_freq[i]).sin_cos();
                let (sw, cw) = ((col as f32) * self.inv_freq[i]).sin_cos();
                cos_tab[base + i] = ch;
                cos_tab[base + q_dim + i] = cw;
                cos_tab[base + half_hd + i] = ch;
                cos_tab[base + half_hd + q_dim + i] = cw;
                sin_tab[base + i] = sh;
                sin_tab[base + q_dim + i] = sw;
                sin_tab[base + half_hd + i] = sh;
                sin_tab[base + half_hd + q_dim + i] = sw;
            }
        }

        // 4. ViT Blocks
        let scale = 1.0 / (hd as f32).sqrt();
        let mut deepstack_outputs = Vec::with_capacity(self.deepstack_mergers.len());
        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            let normed = vision_norm(
                &hidden,
                &blk.norm1_w,
                &blk.norm1_b,
                total_patches,
                h_dim,
                1e-6,
                cfg.norm_is_rms,
            );
            let qkv = backend.linear(&normed, &blk.qkv, Some(&blk.qkv_bias), total_patches);

            // Split qkv [N, 3, nh, hd] -> Q, K, V [N, nh, hd] and apply 2D RoPE
            let mut q = vec![0.0f32; total_patches * nh * hd];
            let mut k = vec![0.0f32; total_patches * nh * hd];
            let mut v = vec![0.0f32; total_patches * nh * hd];
            for p in 0..total_patches {
                let src = &qkv[p * 3 * h_dim..(p + 1) * 3 * h_dim];
                let cos_p = &cos_tab[p * hd..(p + 1) * hd];
                let sin_p = &sin_tab[p * hd..(p + 1) * hd];
                for h in 0..nh {
                    let q_s = &src[h * hd..(h + 1) * hd];
                    let k_s = &src[h_dim + h * hd..h_dim + (h + 1) * hd];
                    let v_s = &src[2 * h_dim + h * hd..2 * h_dim + (h + 1) * hd];
                    let off = (p * nh + h) * hd;
                    for i in 0..half_hd {
                        q[off + i] = q_s[i] * cos_p[i] - q_s[i + half_hd] * sin_p[i];
                        q[off + i + half_hd] =
                            q_s[i + half_hd] * cos_p[i + half_hd] + q_s[i] * sin_p[i + half_hd];
                        k[off + i] = k_s[i] * cos_p[i] - k_s[i + half_hd] * sin_p[i];
                        k[off + i + half_hd] =
                            k_s[i + half_hd] * cos_p[i + half_hd] + k_s[i] * sin_p[i + half_hd];
                    }
                    v[off..off + hd].copy_from_slice(v_s);
                }
            }

            // Packed bidirectional attention per cu_seqlens segment (full or Qwen2.5-VL windowed)
            let use_window = win_patches > 0 && !cfg.fullatt_block_indexes.contains(&layer_idx);
            let mut attn_out = vec![0.0f32; total_patches * h_dim];
            for seg in cu_seqlens.windows(2) {
                let (s0, s1) = (seg[0], seg[1]);
                let len = s1 - s0;
                let mut scores = vec![0.0f32; len];
                for h in 0..nh {
                    for qi in 0..len {
                        let q_win = if use_window { window_ids[s0 + qi] } else { (0, 0) };
                        let q_vec = &q[((s0 + qi) * nh + h) * hd..((s0 + qi) * nh + h + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..len {
                            if use_window && window_ids[s0 + ki] != q_win {
                                scores[ki] = f32::NEG_INFINITY;
                                continue;
                            }
                            let k_vec = &k[((s0 + ki) * nh + h) * hd..((s0 + ki) * nh + h + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += q_vec[d] * k_vec[d];
                            }
                            let s = dot * scale;
                            scores[ki] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in &mut scores {
                            if s.is_finite() {
                                *s = (*s - max_s).exp();
                                sum_e += *s;
                            } else {
                                *s = 0.0;
                            }
                        }
                        let inv_s = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                        let o_vec =
                            &mut attn_out[((s0 + qi) * nh + h) * hd..((s0 + qi) * nh + h + 1) * hd];
                        for ki in 0..len {
                            let w = scores[ki] * inv_s;
                            if w == 0.0 {
                                continue;
                            }
                            let v_vec = &v[((s0 + ki) * nh + h) * hd..((s0 + ki) * nh + h + 1) * hd];
                            for d in 0..hd {
                                o_vec[d] += w * v_vec[d];
                            }
                        }
                    }
                }
            }

            let proj_out = backend.linear(&attn_out, &blk.proj, Some(&blk.proj_bias), total_patches);
            for (dst, &src) in hidden.iter_mut().zip(proj_out.iter()) {
                *dst += src;
            }

            // Vision MLP: Standard (GELU / QuickGELU) or SwiGLU (Qwen2.5-VL)
            let normed2 = vision_norm(
                &hidden,
                &blk.norm2_w,
                &blk.norm2_b,
                total_patches,
                h_dim,
                1e-6,
                cfg.norm_is_rms,
            );
            let mlp_out = match &blk.mlp {
                VisionMlp::Standard {
                    fc1,
                    fc1_bias,
                    fc2,
                    fc2_bias,
                } => {
                    let mut h1 = backend.linear(&normed2, fc1, Some(fc1_bias), total_patches);
                    if cfg.use_quick_gelu {
                        for val in &mut h1 {
                            *val = quick_gelu(*val);
                        }
                    } else {
                        for val in &mut h1 {
                            *val = gelu_pytorch_tanh(*val);
                        }
                    }
                    backend.linear(&h1, fc2, Some(fc2_bias), total_patches)
                }
                VisionMlp::SwiGlu {
                    gate,
                    gate_bias,
                    up,
                    up_bias,
                    down,
                    down_bias,
                } => {
                    let mut g = backend.linear(&normed2, gate, gate_bias.as_deref(), total_patches);
                    let u = backend.linear(&normed2, up, up_bias.as_deref(), total_patches);
                    for (gv, &uv) in g.iter_mut().zip(u.iter()) {
                        *gv = silu(*gv) * uv;
                    }
                    backend.linear(&g, down, down_bias.as_deref(), total_patches)
                }
            };
            for (dst, &src) in hidden.iter_mut().zip(mlp_out.iter()) {
                *dst += src;
            }

            // Qwen3-VL DeepStack tap
            for (tap_idx, ds_merger) in &self.deepstack_mergers {
                if *tap_idx == layer_idx {
                    deepstack_outputs.push(self.run_merger(ds_merger, &hidden, total_patches, backend));
                }
            }
        }

        // 5. Final PatchMerger
        let main_embeds = self.run_merger(&self.merger, &hidden, total_patches, backend);
        Ok((main_embeds, deepstack_outputs))
    }
}

/// Bilinear interpolation taps (`align_corners=true`) mapping coordinate `pos` in `[0, target_len)`
/// onto a source grid of length `src_len`.
fn bilinear_taps(pos: usize, target_len: usize, src_len: usize) -> (usize, usize, f32, f32) {
    if target_len <= 1 || src_len <= 1 {
        return (0, 0, 1.0, 0.0);
    }
    let coord = (pos as f64) * ((src_len - 1) as f64) / ((target_len - 1) as f64);
    let i0 = (coord.floor() as usize).min(src_len - 1);
    let i1 = (i0 + 1).min(src_len - 1);
    let frac = (coord - (i0 as f64)) as f32;
    (i0, i1, 1.0 - frac, frac)
}

/// Preprocess an RGB image into Qwen3.5/Qwen4 packed patch pixels `[t * h * w, C * T_p * P * P]`
/// and its `[t, h, w]` grid descriptor.
pub fn preprocess_image_for_qwen(
    rgb_u8: &[u8],
    src_w: usize,
    src_h: usize,
    cfg: &VisionConfig,
    max_side: usize,
) -> (Vec<f32>, [usize; 3]) {
    let unit = cfg.patch_size * cfg.spatial_merge_size;
    let scale = if src_w.max(src_h) > max_side {
        (max_side as f64) / (src_w.max(src_h) as f64)
    } else {
        1.0
    };
    let dst_w = (((src_w as f64 * scale).round() as usize).max(unit) / unit).max(1) * unit;
    let dst_h = (((src_h as f64 * scale).round() as usize).max(unit) / unit).max(1) * unit;

    // Resize RGB to [dst_h, dst_w, 3]
    let src_img = crate::media::image::RgbImage {
        width: src_w,
        height: src_h,
        data: rgb_u8.to_vec(),
    };
    let resized = crate::media::image::resize_bicubic(&src_img, dst_h, dst_w).data;
    let grid_t = 1usize;
    let grid_h = dst_h / cfg.patch_size;
    let grid_w = dst_w / cfg.patch_size;
    let merge = cfg.spatial_merge_size;
    let p = cfg.patch_size;
    let tp = cfg.temporal_patch_size;
    let c = cfg.in_channels;

    let patch_dim = c * tp * p * p;
    let mut patches = vec![0.0f32; grid_t * grid_h * grid_w * patch_dim];
    let mut cursor = 0usize;

    for bh in 0..(grid_h / merge) {
        for bw in 0..(grid_w / merge) {
            for ih in 0..merge {
                for iw in 0..merge {
                    let pr = bh * merge + ih;
                    let pc = bw * merge + iw;
                    let dst = &mut patches[cursor * patch_dim..(cursor + 1) * patch_dim];
                    let mut idx = 0usize;
                    for ch in 0..c {
                        for _t in 0..tp {
                            for dy in 0..p {
                                let y = pr * p + dy;
                                for dx in 0..p {
                                    let x = pc * p + dx;
                                    let val = resized[(y * dst_w + x) * 3 + ch] as f32 / 255.0;
                                    dst[idx] = (val - 0.5) / 0.5;
                                    idx += 1;
                                }
                            }
                        }
                    }
                    cursor += 1;
                }
            }
        }
    }

    (patches, [grid_t, grid_h, grid_w])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::DevicePreference;

    fn make_mat(out_f: usize, in_f: usize, val: f32, backend: &Backend) -> WeightMatrix {
        WeightMatrix::new(out_f, in_f, vec![val; out_f * in_f], backend).unwrap()
    }

    #[test]
    fn vision_encodes_qwen2vl_qwen25vl_and_qwen3vl_deepstack() {
        let backend = Backend::new(DevicePreference::Cpu).unwrap();
        let h_dim = 8usize;
        let inter = 12usize;
        let out_dim = 6usize;
        let merge = 2usize;
        let merge_sq = merge * merge;

        // 1. Qwen2-VL (patch=14, LayerNorm, QuickGELU, no pos_embed)
        {
            let patch_size = 14usize;
            let patch_in = 3 * 2 * patch_size * patch_size;
            let cfg = VisionConfig {
                depth: 1,
                hidden_size: h_dim,
                intermediate_size: inter,
                num_heads: 2,
                in_channels: 3,
                patch_size,
                spatial_merge_size: merge,
                temporal_patch_size: 2,
                out_hidden_size: out_dim,
                num_position_embeddings: 0,
                rope_theta: 10000.0,
                norm_is_rms: false,
                use_quick_gelu: true,
                window_size: 0,
                fullatt_block_indexes: vec![],
                deepstack_visual_indexes: vec![],
            };
            let vis = QwenVisionModel {
                config: cfg,
                patch_embed_w: make_mat(h_dim, patch_in, 0.01, &backend),
                patch_embed_b: vec![0.0; h_dim],
                pos_embed: None,
                inv_freq: vec![1.0],
                blocks: vec![VisionBlock {
                    norm1_w: vec![1.0; h_dim],
                    norm1_b: vec![0.0; h_dim],
                    norm2_w: vec![1.0; h_dim],
                    norm2_b: vec![0.0; h_dim],
                    qkv: make_mat(3 * h_dim, h_dim, 0.02, &backend),
                    qkv_bias: vec![0.0; 3 * h_dim],
                    proj: make_mat(h_dim, h_dim, 0.02, &backend),
                    proj_bias: vec![0.0; h_dim],
                    mlp: VisionMlp::Standard {
                        fc1: make_mat(inter, h_dim, 0.02, &backend),
                        fc1_bias: vec![0.0; inter],
                        fc2: make_mat(h_dim, inter, 0.02, &backend),
                        fc2_bias: vec![0.0; h_dim],
                    },
                }],
                merger: VisionPatchMerger {
                    norm_w: vec![1.0; h_dim],
                    norm_b: vec![0.0; h_dim],
                    fc1: make_mat(h_dim * merge_sq, h_dim * merge_sq, 0.02, &backend),
                    fc1_bias: vec![0.0; h_dim * merge_sq],
                    fc2: make_mat(out_dim, h_dim * merge_sq, 0.02, &backend),
                    fc2_bias: vec![0.0; out_dim],
                    postshuffle_norm: false,
                },
                deepstack_mergers: vec![],
            };
            let pixels = vec![0.1f32; 4 * patch_in];
            let (emb, ds) = vis.encode_with_deepstack(&pixels, &[[1, 2, 2]], &backend).unwrap();
            assert_eq!(emb.len(), out_dim);
            assert!(emb.iter().all(|v| v.is_finite()));
            assert!(ds.is_empty());
        }

        // 2. Qwen2.5-VL (patch=14, RMSNorm, SwiGLU, windowed attention, no pos_embed)
        {
            let patch_size = 14usize;
            let patch_in = 3 * 2 * patch_size * patch_size;
            let cfg = VisionConfig {
                depth: 2,
                hidden_size: h_dim,
                intermediate_size: inter,
                num_heads: 2,
                in_channels: 3,
                patch_size,
                spatial_merge_size: merge,
                temporal_patch_size: 2,
                out_hidden_size: out_dim,
                num_position_embeddings: 0,
                rope_theta: 10000.0,
                norm_is_rms: true,
                use_quick_gelu: false,
                window_size: 28, // 2x2 patches per window -> 4 windows on a 4x4 grid
                fullatt_block_indexes: vec![1],
                deepstack_visual_indexes: vec![],
            };
            let make_blk = || VisionBlock {
                norm1_w: vec![1.0; h_dim],
                norm1_b: vec![0.0; h_dim],
                norm2_w: vec![1.0; h_dim],
                norm2_b: vec![0.0; h_dim],
                qkv: make_mat(3 * h_dim, h_dim, 0.02, &backend),
                qkv_bias: vec![0.0; 3 * h_dim],
                proj: make_mat(h_dim, h_dim, 0.02, &backend),
                proj_bias: vec![0.0; h_dim],
                mlp: VisionMlp::SwiGlu {
                    gate: make_mat(inter, h_dim, 0.02, &backend),
                    gate_bias: None,
                    up: make_mat(inter, h_dim, 0.02, &backend),
                    up_bias: None,
                    down: make_mat(h_dim, inter, 0.02, &backend),
                    down_bias: None,
                },
            };
            let vis = QwenVisionModel {
                config: cfg,
                patch_embed_w: make_mat(h_dim, patch_in, 0.01, &backend),
                patch_embed_b: vec![0.0; h_dim],
                pos_embed: None,
                inv_freq: vec![1.0],
                blocks: vec![make_blk(), make_blk()],
                merger: VisionPatchMerger {
                    norm_w: vec![1.0; h_dim],
                    norm_b: vec![0.0; h_dim],
                    fc1: make_mat(h_dim * merge_sq, h_dim * merge_sq, 0.02, &backend),
                    fc1_bias: vec![0.0; h_dim * merge_sq],
                    fc2: make_mat(out_dim, h_dim * merge_sq, 0.02, &backend),
                    fc2_bias: vec![0.0; out_dim],
                    postshuffle_norm: false,
                },
                deepstack_mergers: vec![],
            };
            let pixels = vec![0.1f32; 16 * patch_in];
            let (emb, ds) = vis.encode_with_deepstack(&pixels, &[[1, 4, 4]], &backend).unwrap();
            assert_eq!(emb.len(), 4 * out_dim);
            assert!(emb.iter().all(|v| v.is_finite()));
            assert!(ds.is_empty());
        }

        // 3. Qwen3-VL (patch=16, LayerNorm, GELU, pos_embed, DeepStack postshuffle merger)
        {
            let patch_size = 16usize;
            let patch_in = 3 * 2 * patch_size * patch_size;
            let cfg = VisionConfig {
                depth: 2,
                hidden_size: h_dim,
                intermediate_size: inter,
                num_heads: 2,
                in_channels: 3,
                patch_size,
                spatial_merge_size: merge,
                temporal_patch_size: 2,
                out_hidden_size: out_dim,
                num_position_embeddings: 4,
                rope_theta: 10000.0,
                norm_is_rms: false,
                use_quick_gelu: false,
                window_size: 0,
                fullatt_block_indexes: vec![],
                deepstack_visual_indexes: vec![0],
            };
            let make_blk = || VisionBlock {
                norm1_w: vec![1.0; h_dim],
                norm1_b: vec![0.0; h_dim],
                norm2_w: vec![1.0; h_dim],
                norm2_b: vec![0.0; h_dim],
                qkv: make_mat(3 * h_dim, h_dim, 0.02, &backend),
                qkv_bias: vec![0.0; 3 * h_dim],
                proj: make_mat(h_dim, h_dim, 0.02, &backend),
                proj_bias: vec![0.0; h_dim],
                mlp: VisionMlp::Standard {
                    fc1: make_mat(inter, h_dim, 0.02, &backend),
                    fc1_bias: vec![0.0; inter],
                    fc2: make_mat(h_dim, inter, 0.02, &backend),
                    fc2_bias: vec![0.0; h_dim],
                },
            };
            let vis = QwenVisionModel {
                config: cfg,
                patch_embed_w: make_mat(h_dim, patch_in, 0.01, &backend),
                patch_embed_b: vec![0.0; h_dim],
                pos_embed: Some(vec![0.01; 4 * h_dim]),
                inv_freq: vec![1.0],
                blocks: vec![make_blk(), make_blk()],
                merger: VisionPatchMerger {
                    norm_w: vec![1.0; h_dim],
                    norm_b: vec![0.0; h_dim],
                    fc1: make_mat(h_dim * merge_sq, h_dim * merge_sq, 0.02, &backend),
                    fc1_bias: vec![0.0; h_dim * merge_sq],
                    fc2: make_mat(out_dim, h_dim * merge_sq, 0.02, &backend),
                    fc2_bias: vec![0.0; out_dim],
                    postshuffle_norm: false,
                },
                deepstack_mergers: vec![(
                    0,
                    VisionPatchMerger {
                        norm_w: vec![1.0; h_dim * merge_sq],
                        norm_b: vec![0.0; h_dim * merge_sq],
                        fc1: make_mat(h_dim * merge_sq, h_dim * merge_sq, 0.02, &backend),
                        fc1_bias: vec![0.0; h_dim * merge_sq],
                        fc2: make_mat(out_dim, h_dim * merge_sq, 0.02, &backend),
                        fc2_bias: vec![0.0; out_dim],
                        postshuffle_norm: true,
                    },
                )],
            };
            let pixels = vec![0.1f32; 4 * patch_in];
            let (emb, ds) = vis.encode_with_deepstack(&pixels, &[[1, 2, 2]], &backend).unwrap();
            assert_eq!(emb.len(), out_dim);
            assert_eq!(ds.len(), 1);
            assert_eq!(ds[0].len(), out_dim);
            assert!(ds[0].iter().all(|v| v.is_finite()));
        }
    }
}
