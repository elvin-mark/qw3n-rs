use std::sync::Arc;

use crate::formats::gguf::{dequantize_row, GgmlType};
use crate::backend::{Backend, WeightMatrix};
use crate::error::Result;
use crate::formats::SharedBytes;

/// Memory-efficient token embedding table stored either as F32 or native GGML quantized
/// bytes (`SharedBytes` over `mmap`), dequantizing only requested token rows on the fly.
pub enum EmbeddingTable {
    F32 {
        data: Arc<[f32]>,
        vocab: usize,
        dim: usize,
    },
    Quantized {
        data: SharedBytes,
        ggml_type: GgmlType,
        vocab: usize,
        dim: usize,
        row_bytes: usize,
    },
}

impl EmbeddingTable {
    pub fn from_f32(data: Vec<f32>, vocab: usize, dim: usize) -> Self {
        Self::F32 {
            data: Arc::from(data),
            vocab,
            dim,
        }
    }

    pub fn from_quantized(data: SharedBytes, ggml_type: GgmlType, vocab: usize, dim: usize) -> Self {
        let row_bytes = ggml_type.row_bytes(dim);
        Self::Quantized {
            data,
            ggml_type,
            vocab,
            dim,
            row_bytes,
        }
    }

    pub fn vocab(&self) -> usize {
        match self {
            EmbeddingTable::F32 { vocab, .. } | EmbeddingTable::Quantized { vocab, .. } => *vocab,
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            EmbeddingTable::F32 { dim, .. } | EmbeddingTable::Quantized { dim, .. } => *dim,
        }
    }

    /// Look up rows for `ids`, returning `[ids.len(), dim]` in F32.
    pub fn lookup(&self, ids: &[u32]) -> Vec<f32> {
        let dim = self.dim();
        let mut out = vec![0.0f32; ids.len() * dim];
        match self {
            EmbeddingTable::F32 { data, vocab, .. } => {
                for (i, &id) in ids.iter().enumerate() {
                    let idx = (id as usize).min(vocab.saturating_sub(1));
                    out[i * dim..(i + 1) * dim]
                        .copy_from_slice(&data[idx * dim..(idx + 1) * dim]);
                }
            }
            EmbeddingTable::Quantized {
                data,
                ggml_type,
                vocab,
                row_bytes,
                ..
            } => {
                let raw = data.as_slice();
                for (i, &id) in ids.iter().enumerate() {
                    let idx = (id as usize).min(vocab.saturating_sub(1));
                    let row = &raw[idx * row_bytes..(idx + 1) * row_bytes];
                    dequantize_row(row, *ggml_type, &mut out[i * dim..(i + 1) * dim]);
                }
            }
        }
        out
    }

    /// Create a `WeightMatrix` sharing the underlying buffer for tied `lm_head`.
    pub fn to_shared_weight_matrix(&self, backend: &Backend) -> Result<WeightMatrix> {
        match self {
            EmbeddingTable::F32 { data, vocab, dim } => {
                WeightMatrix::from_shared_f32(*vocab, *dim, Arc::clone(data), backend)
            }
            EmbeddingTable::Quantized {
                data,
                ggml_type,
                vocab,
                dim,
                ..
            } => WeightMatrix::from_shared_quantized(*vocab, *dim, *ggml_type, data.clone(), backend),
        }
    }
}
