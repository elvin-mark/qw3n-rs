use crate::backend::cuda::{CudaBuffer, CudaGraphExec};
use crate::backend::metal::MetalBuffer;
use crate::backend::vulkan::GpuBuffer;
use crate::formats::safetensors::{f16_to_f32, f32_to_f16};
use crate::model::config::{LayerType, QwenConfig};

/// KV cache precision for full/indexed attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheType {
    F32,
    F16,
    Q8_0,
}

impl KvCacheType {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(Self::F32),
            "f16" | "fp16" => Some(Self::F16),
            "q8_0" | "q8" => Some(Self::Q8_0),
            _ => None,
        }
    }
}

/// CPU KV storage backing for one attention layer.
pub enum CpuKvData {
    F32 { k: Vec<f32>, v: Vec<f32> },
    F16 { k: Vec<u16>, v: Vec<u16> },
    Q8_0 { k: Vec<u8>, v: Vec<u8> },
}

/// Per-layer inference state (KV cache, Gated DeltaNet recurrent+conv state, QSA indexer cache,
/// and Qwen4 PLE conv+ngram state).
pub struct LayerCache {
    pub layer_type: LayerType,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kv_type: KvCacheType,
    pub cpu_kv: CpuKvData,
    pub vk_kv: Option<GpuBuffer>,
    pub cu_k: Option<CudaBuffer>,
    pub cu_v: Option<CudaBuffer>,
    pub mt_k: Option<MetalBuffer>,
    pub mt_v: Option<MetalBuffer>,
    pub kv_len: usize,

    // Gated DeltaNet state (linear_attention layers)
    pub conv_dim: usize,
    pub conv_kernel_size: usize,
    pub conv_state: Vec<f32>, // [conv_dim, conv_kernel_size]
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub recurrent_state: Vec<f32>, // [num_v_heads, head_k_dim, head_v_dim]
    pub has_linear_state: bool,
    pub cu_conv_state: Option<CudaBuffer>,
    pub cu_rec_state: Option<CudaBuffer>,
    pub cu_has_linear_state: bool,

    // Qwen4 QSA Indexer cached raw keys: [seen_tokens, indexer_head_dim]
    pub indexer_raw_keys: Vec<f32>,

    // Qwen4 PLE state
    pub ple_conv_state: Vec<f32>, // [hc_hidden, short_conv_state_len]
    pub ple_conv_len: usize,
    pub ple_ngram_context: Vec<i64>, // [ngram_size - 1]
    pub has_ple_state: bool,
}

impl LayerCache {
    pub fn new(cfg: &QwenConfig, layer_idx: usize, kv_type: KvCacheType) -> Self {
        let layer_type = cfg.layer_types[layer_idx];
        let eff_kv_type = if kv_type == KvCacheType::Q8_0 && cfg.head_dim % 32 != 0 {
            KvCacheType::F16
        } else {
            kv_type
        };
        let cpu_kv = match eff_kv_type {
            KvCacheType::F32 => CpuKvData::F32 {
                k: Vec::new(),
                v: Vec::new(),
            },
            KvCacheType::F16 => CpuKvData::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            KvCacheType::Q8_0 => CpuKvData::Q8_0 {
                k: Vec::new(),
                v: Vec::new(),
            },
        };

        let is_linear = layer_type == LayerType::LinearAttention;
        let conv_dim = if is_linear {
            cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        } else {
            0
        };
        let conv_kernel_size = cfg.linear_conv_kernel_dim;
        let conv_state = if is_linear {
            vec![0.0f32; conv_dim * conv_kernel_size]
        } else {
            Vec::new()
        };
        let recurrent_state = if is_linear {
            vec![
                0.0f32;
                cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim
            ]
        } else {
            Vec::new()
        };

        let has_ple = cfg.ple_layer_index(layer_idx).is_some();
        let ple_conv_len = (cfg.ple_conv_kernel_size.saturating_sub(1)) * cfg.ngram_size;
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let ple_conv_state = if has_ple {
            vec![0.0f32; hc_hidden * ple_conv_len]
        } else {
            Vec::new()
        };
        let eos_id = cfg.eos_token_ids.first().copied().unwrap_or(0) as i64;
        let ple_ngram_context = if has_ple {
            vec![eos_id; cfg.ngram_size.saturating_sub(1)]
        } else {
            Vec::new()
        };

        Self {
            layer_type,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            kv_type: eff_kv_type,
            cpu_kv,
            vk_kv: None,
            cu_k: None,
            cu_v: None,
            mt_k: None,
            mt_v: None,
            kv_len: 0,
            conv_dim,
            conv_kernel_size,
            conv_state,
            num_v_heads: cfg.linear_num_value_heads,
            head_k_dim: cfg.linear_key_head_dim,
            head_v_dim: cfg.linear_value_head_dim,
            recurrent_state,
            has_linear_state: false,
            cu_conv_state: None,
            cu_rec_state: None,
            cu_has_linear_state: false,
            indexer_raw_keys: Vec::new(),
            ple_conv_state,
            ple_conv_len,
            ple_ngram_context,
            has_ple_state: false,
        }
    }

    /// Append `[seq_len, num_kv_heads, head_dim]` K and V tensors to CPU KV cache.
    pub fn append_cpu_kv(&mut self, k: &[f32], v: &[f32], seq_len: usize) {
        let stride = self.num_kv_heads * self.head_dim;
        debug_assert_eq!(k.len(), seq_len * stride);
        debug_assert_eq!(v.len(), seq_len * stride);
        match &mut self.cpu_kv {
            CpuKvData::F32 { k: kc, v: vc } => {
                kc.extend_from_slice(k);
                vc.extend_from_slice(v);
            }
            CpuKvData::F16 { k: kc, v: vc } => {
                kc.reserve(k.len());
                vc.reserve(v.len());
                for &x in k {
                    kc.push(f32_to_f16(x));
                }
                for &x in v {
                    vc.push(f32_to_f16(x));
                }
            }
            CpuKvData::Q8_0 { k: kc, v: vc } => {
                quantize_f32_to_q8_0_append(k, kc);
                quantize_f32_to_q8_0_append(v, vc);
            }
        }
        self.kv_len += seq_len;
    }

    pub fn read_cpu_kv_f32(&self, pos: usize, kvh: usize, out_k: &mut [f32], out_v: &mut [f32]) {
        let hd = self.head_dim;
        let idx = (pos * self.num_kv_heads + kvh) * hd;
        match &self.cpu_kv {
            CpuKvData::F32 { k, v } => {
                out_k.copy_from_slice(&k[idx..idx + hd]);
                out_v.copy_from_slice(&v[idx..idx + hd]);
            }
            CpuKvData::F16 { k, v } => {
                for d in 0..hd {
                    out_k[d] = f16_to_f32(k[idx + d]);
                    out_v[d] = f16_to_f32(v[idx + d]);
                }
            }
            CpuKvData::Q8_0 { k, v } => {
                let nb = hd / 32;
                let boff = (pos * self.num_kv_heads + kvh) * nb * 34;
                dequantize_q8_0_slice(&k[boff..boff + nb * 34], out_k);
                dequantize_q8_0_slice(&v[boff..boff + nb * 34], out_v);
            }
        }
    }

    pub fn reset(&mut self, eos_id: i64) {
        self.kv_len = 0;
        match &mut self.cpu_kv {
            CpuKvData::F32 { k, v } => {
                k.clear();
                v.clear();
            }
            CpuKvData::F16 { k, v } => {
                k.clear();
                v.clear();
            }
            CpuKvData::Q8_0 { k, v } => {
                k.clear();
                v.clear();
            }
        }
        self.conv_state.fill(0.0);
        self.recurrent_state.fill(0.0);
        self.has_linear_state = false;
        self.cu_conv_state = None;
        self.cu_rec_state = None;
        self.cu_has_linear_state = false;
        self.indexer_raw_keys.clear();
        self.ple_conv_state.fill(0.0);
        self.ple_ngram_context.fill(eos_id);
        self.has_ple_state = false;
    }
}

fn quantize_f32_to_q8_0_append(src: &[f32], dst: &mut Vec<u8>) {
    debug_assert_eq!(src.len() % 32, 0);
    let nb = src.len() / 32;
    dst.reserve(nb * 34);
    for b in 0..nb {
        let block = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in block {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        dst.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in block {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            dst.push(q as u8);
        }
    }
}

fn dequantize_q8_0_slice(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let off = b * 34;
        let d = f16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        for i in 0..32 {
            dst[b * 32 + i] = (src[off + 2 + i] as i8) as f32 * d;
        }
    }
}

/// Complete model inference state across all layers.
pub struct QwenCache {
    pub layers: Vec<LayerCache>,
    pub seq_len: usize,
    pub max_ctx_len: usize,
    pub kv_type: KvCacheType,
    pub eos_id: i64,
    /// GPU KV cache length tracked for GPU-resident sessions (CUDA/Metal/Vulkan).
    pub gpu_kv_len: usize,
    pub gpu_kv_cap: usize,
    /// Multimodal 3D mRoPE delta (`max_pos + 1 - seq_len`) applied to subsequent decode tokens.
    pub rope_delta: isize,
    /// Full 3D `[T, H, W]` position history (used by Qwen4 QSA Indexer on multimodal prompts).
    pub history_pos_3d: Vec<[usize; 3]>,
    /// Cached CUDA Graph executable for single-token decode (invalidated on KV/scratch realloc or reset).
    pub cu_decode_graph: Option<CudaDecodeGraph>,
}

/// Captured CUDA Graph for single-token decode along with buffer-address validation keys.
pub struct CudaDecodeGraph {
    pub exec: CudaGraphExec,
    pub scratch_gen: u64,
    pub kv_ptrs: Vec<(u64, u64)>,
    pub greedy: bool,
}

/// Lightweight snapshot of recurrent/conv/indexer state for lossless MTP rollback.
pub struct LayerStateSnapshot {
    pub conv_state: Vec<f32>,
    pub recurrent_state: Vec<f32>,
    pub has_linear_state: bool,
    pub indexer_raw_keys_len: usize,
    pub ple_conv_state: Vec<f32>,
    pub ple_ngram_context: Vec<i64>,
    pub has_ple_state: bool,
}

pub struct CacheRollbackSnapshot {
    pub seq_len: usize,
    pub rope_delta: isize,
    pub history_pos_3d_len: usize,
    pub layers: Vec<LayerStateSnapshot>,
}

impl QwenCache {
    pub fn new(cfg: &QwenConfig, kv_type: KvCacheType, max_ctx_len: usize) -> Self {
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| LayerCache::new(cfg, i, kv_type))
            .collect();
        let eos_id = cfg.eos_token_ids.first().copied().unwrap_or(0) as i64;
        Self {
            layers,
            seq_len: 0,
            max_ctx_len: max_ctx_len.min(cfg.max_position_embeddings),
            kv_type,
            eos_id,
            gpu_kv_len: 0,
            gpu_kv_cap: 0,
            rope_delta: 0,
            history_pos_3d: Vec::new(),
            cu_decode_graph: None,
        }
    }

    pub fn snapshot_for_rollback(&self) -> CacheRollbackSnapshot {
        let layers = self
            .layers
            .iter()
            .map(|l| LayerStateSnapshot {
                conv_state: l.conv_state.clone(),
                recurrent_state: l.recurrent_state.clone(),
                has_linear_state: l.has_linear_state,
                indexer_raw_keys_len: l.indexer_raw_keys.len(),
                ple_conv_state: l.ple_conv_state.clone(),
                ple_ngram_context: l.ple_ngram_context.clone(),
                has_ple_state: l.has_ple_state,
            })
            .collect();
        CacheRollbackSnapshot {
            seq_len: self.seq_len,
            rope_delta: self.rope_delta,
            history_pos_3d_len: self.history_pos_3d.len(),
            layers,
        }
    }

    /// Truncate KV caches back to `new_seq_len` (for lossless MTP verification rollback).
    pub fn truncate_kv(&mut self, new_seq_len: usize) {
        if new_seq_len >= self.seq_len {
            return;
        }
        self.seq_len = new_seq_len;
        self.gpu_kv_len = new_seq_len;
        self.history_pos_3d.truncate(new_seq_len);
        for l in &mut self.layers {
            if l.kv_len > new_seq_len {
                l.kv_len = new_seq_len;
                let hd = l.head_dim;
                let nkvh = l.num_kv_heads;
                match &mut l.cpu_kv {
                    CpuKvData::F32 { k, v } => {
                        k.truncate(new_seq_len * nkvh * hd);
                        v.truncate(new_seq_len * nkvh * hd);
                    }
                    CpuKvData::F16 { k, v } => {
                        k.truncate(new_seq_len * nkvh * hd);
                        v.truncate(new_seq_len * nkvh * hd);
                    }
                    CpuKvData::Q8_0 { k, v } => {
                        let tok_bytes = nkvh * (hd / 32) * 34;
                        k.truncate(new_seq_len * tok_bytes);
                        v.truncate(new_seq_len * tok_bytes);
                    }
                }
            }
            let idx_hd = if l.indexer_raw_keys.is_empty() || self.seq_len == 0 {
                0
            } else {
                l.indexer_raw_keys.len() / (new_seq_len.max(1))
            };
            if idx_hd > 0 && l.indexer_raw_keys.len() > new_seq_len * idx_hd {
                l.indexer_raw_keys.truncate(new_seq_len * idx_hd);
            }
        }
    }

    pub fn restore_snapshot(&mut self, snap: CacheRollbackSnapshot) {
        self.truncate_kv(snap.seq_len);
        self.rope_delta = snap.rope_delta;
        self.history_pos_3d.truncate(snap.history_pos_3d_len);
        for (l, ls) in self.layers.iter_mut().zip(snap.layers.into_iter()) {
            l.conv_state = ls.conv_state;
            l.recurrent_state = ls.recurrent_state;
            l.has_linear_state = ls.has_linear_state;
            l.indexer_raw_keys.truncate(ls.indexer_raw_keys_len);
            l.ple_conv_state = ls.ple_conv_state;
            l.ple_ngram_context = ls.ple_ngram_context;
            l.has_ple_state = ls.has_ple_state;
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.gpu_kv_len = 0;
        self.rope_delta = 0;
        self.history_pos_3d.clear();
        self.cu_decode_graph = None;
        for layer in &mut self.layers {
            layer.reset(self.eos_id);
        }
    }
}
