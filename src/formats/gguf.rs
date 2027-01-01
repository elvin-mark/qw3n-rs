//! Zero-dependency GGUF v2/v3 parser with POSIX `mmap` and GGML dequantization
//! supporting `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, and `Q6_K`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::formats::mmap::{MmapFile, SharedBytes};
use crate::formats::safetensors::f16_to_f32;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor quantization / storage types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ4NL = 20,
    IQ3S = 21,
    IQ4XS = 23,
    BF16 = 30,
}

/// Non-linear 4-bit lookup table shared by `IQ4_NL` and `IQ4_XS` (exact GGML `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact GGML 512-entry 4×u8 codebook for `IQ3_S` (`iq3s_grid`).
#[rustfmt::skip]
pub const IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            20 => Ok(Self::IQ4NL),
            21 => Ok(Self::IQ3S),
            23 => Ok(Self::IQ4XS),
            30 => Ok(Self::BF16),
            other => Err(Error::Gguf(format!(
                "unsupported GGML tensor type id: {other}"
            ))),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4NL => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::IQ3S | Self::IQ4XS => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18, // f16 scale (2) + 16 bytes (32 nibbles)
            Self::Q4_1 => 20, // f16 scale (2) + f16 min (2) + 16 bytes
            Self::Q5_0 => 22, // f16 scale (2) + qh (4) + 16 bytes
            Self::Q5_1 => 24, // f16 scale (2) + f16 min (2) + qh (4) + 16 bytes
            Self::Q8_0 => 34, // f16 scale (2) + 32 i8 quants
            Self::Q2K => 84,  // scales (16) + qs (64) + f16 d (2) + f16 dmin (2)
            Self::Q3K => 110, // hmask (32) + qs (64) + scales (12) + f16 d (2)
            Self::Q4K => 144, // f16 d (2) + f16 dmin (2) + scales (12) + qs (128)
            Self::Q5K => 176, // f16 d (2) + f16 dmin (2) + scales (12) + qh (32) + qs (128)
            Self::Q6K => 210, // ql (128) + qh (64) + scales (16) + f16 d (2)
            Self::IQ4NL => 18, // f16 d (2) + qs (16)
            Self::IQ3S => 110, // f16 d (2) + qs (64) + qh (8) + signs (32) + scales (4)
            Self::IQ4XS => 136, // f16 d (2) + scales_h (2) + scales_l (4) + qs (128)
        }
    }

    pub fn checked_row_bytes(self, cols: usize) -> Result<usize> {
        let bs = self.block_size();
        if !cols.is_multiple_of(bs) {
            return Err(Error::Gguf(format!(
                "GGUF row width {cols} is not divisible by block size {bs} for {self:?}"
            )));
        }
        (cols / bs)
            .checked_mul(self.type_size())
            .ok_or_else(|| Error::Gguf("GGUF row_bytes overflow".into()))
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let bs = self.block_size();
        assert!(
            cols.is_multiple_of(bs),
            "row width {cols} is not divisible by block size {bs} for {self:?}"
        );
        (cols / bs) * self.type_size()
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            Self::U32(v) => Some(v as f64),
            Self::I32(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::U8(v) => Some(v != 0),
            Self::I8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            Self::I32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimensions in GGML order: `dims[0]` is the innermost (contiguous) dimension.
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
    /// Zero-based shard index inside `GgufFile::shards` (0 for single-file GGUF).
    pub shard_idx: usize,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn checked_byte_size(&self) -> Result<usize> {
        let cols = *self.dims.first().unwrap_or(&1);
        let rows = self
            .dims
            .iter()
            .skip(1)
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {} shape overflow", self.name)))?;
        let rb = self.ggml_type.checked_row_bytes(cols)?;
        rows.checked_mul(rb)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {} byte_size overflow", self.name)))
    }

    pub fn byte_size(&self) -> usize {
        let cols = *self.dims.first().unwrap_or(&1);
        let rows: usize = self.dims.iter().skip(1).product();
        rows * self.ggml_type.row_bytes(cols)
    }
}

/// Parse a llama.cpp split GGUF filename (`<prefix>-00001-of-00002.gguf`).
/// Returns `(prefix, shard_idx_1based, total_shards)` when `total_shards >= 2`.
pub fn parse_split_gguf_name(name: &str) -> Option<(&str, usize, usize)> {
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))?;
    // Suffix format: "-NNNNN-of-MMMMM" (15 bytes)
    if stem.len() <= 15 {
        return None;
    }
    let tail = &stem[stem.len() - 15..];
    let bytes = tail.as_bytes();
    if bytes[0] != b'-' || &tail[6..10] != "-of-" {
        return None;
    }
    let idx_str = &tail[1..6];
    let tot_str = &tail[10..15];
    if !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !tot_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    let total: usize = tot_str.parse().ok()?;
    if idx == 0 || total < 2 || idx > total {
        return None;
    }
    Some((&stem[..stem.len() - 15], idx, total))
}

struct GgufShard {
    mmap: Arc<MmapFile>,
    data_offset: usize,
}

/// Memory-mapped GGUF v2/v3 file (transparently supports multi-shard split GGUF files).
pub struct GgufFile {
    shards: Vec<GgufShard>,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

impl GgufFile {
    fn parse_single_shard(
        path: &Path,
        shard_idx: usize,
    ) -> Result<(GgufShard, u32, HashMap<String, GgufValue>, Vec<GgufTensorInfo>)> {
        let mmap = Arc::new(MmapFile::open(path)?);
        let bytes = mmap.as_slice();
        if bytes.len() < 24 {
            return Err(Error::Gguf("GGUF file too small".into()));
        }
        let mut r = BinReader::new(bytes);

        let magic = r.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(Error::Gguf("invalid GGUF magic header".into()));
        }
        let version = r.read_u32()?;
        if version != 2 && version != 3 {
            return Err(Error::Gguf(format!("unsupported GGUF version: {version}")));
        }
        let tensor_count = usize::try_from(r.read_u64()?)
            .map_err(|_| Error::Gguf("GGUF tensor_count overflow".into()))?;
        let kv_count = usize::try_from(r.read_u64()?)
            .map_err(|_| Error::Gguf("GGUF kv_count overflow".into()))?;

        let mut metadata = HashMap::with_capacity(kv_count.min(65_536));
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let val_type = r.read_u32()?;
            let val = r.read_value(val_type, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::Gguf(format!(
                "invalid GGUF general.alignment: {alignment}"
            )));
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(65_536));
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            if n_dims > 16 {
                return Err(Error::Gguf(format!(
                    "GGUF tensor {name} has too many dimensions: {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(r.read_u64()?)
                    .map_err(|_| Error::Gguf("GGUF tensor dim overflow".into()))?;
                dims.push(d);
            }
            let ggml_type = GgmlType::from_u32(r.read_u32()?)?;
            let offset = usize::try_from(r.read_u64()?)
                .map_err(|_| Error::Gguf("GGUF tensor offset overflow".into()))?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                shard_idx,
            });
        }

        let data_offset = r
            .pos
            .checked_add(alignment - 1)
            .map(|v| (v / alignment) * alignment)
            .ok_or_else(|| Error::Gguf("GGUF data_offset overflow".into()))?;
        if data_offset > bytes.len() {
            return Err(Error::Gguf("GGUF data_offset out of bounds".into()));
        }

        Ok((GgufShard { mmap, data_offset }, version, metadata, tensors))
    }

    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths: Vec<std::path::PathBuf> = if let Some(fname) =
            path.file_name().and_then(|n| n.to_str())
        {
            if let Some((prefix, _idx, total)) = parse_split_gguf_name(fname) {
                let parent = path.parent().unwrap_or_else(|| Path::new("."));
                let mut paths = Vec::with_capacity(total);
                for s in 1..=total {
                    let sp = parent.join(format!("{prefix}-{s:05}-of-{total:05}.gguf"));
                    if !sp.is_file() {
                        return Err(Error::Gguf(format!(
                            "missing split GGUF shard {s}/{total}: {}",
                            sp.display()
                        )));
                    }
                    paths.push(sp);
                }
                paths
            } else {
                vec![path.to_path_buf()]
            }
        } else {
            vec![path.to_path_buf()]
        };

        let (shard0, version, mut metadata, tensors0) = Self::parse_single_shard(&shard_paths[0], 0)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        shards.push(shard0);
        let mut tensors = HashMap::with_capacity(tensors0.len());
        for t in tensors0 {
            tensors.insert(t.name.clone(), t);
        }

        for (s_idx, sp) in shard_paths.iter().enumerate().skip(1) {
            let (shard_s, _ver_s, meta_s, tensors_s) = Self::parse_single_shard(sp, s_idx)?;
            shards.push(shard_s);
            for (k, v) in meta_s {
                metadata.entry(k).or_insert(v);
            }
            for t in tensors_s {
                tensors.insert(t.name.clone(), t);
            }
        }

        Ok(Self {
            shards,
            version,
            metadata,
            tensors,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get_meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    fn tensor_range(&self, name: &str) -> Result<(&GgufTensorInfo, usize, usize)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Gguf(format!("missing GGUF tensor: {name}")))?;
        let shard = &self.shards[info.shard_idx];
        let start = shard
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} offset overflow")))?;
        let size = info.checked_byte_size()?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} end offset overflow")))?;
        let bytes = shard.mmap.as_slice();
        if end > bytes.len() {
            return Err(Error::Gguf(format!(
                "GGUF tensor {name} exceeds file bounds"
            )));
        }
        Ok((info, start, end))
    }

    pub fn tensor_raw(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8])> {
        let (info, start, end) = self.tensor_range(name)?;
        Ok((info, &self.shards[info.shard_idx].mmap.as_slice()[start..end]))
    }

    /// Return a zero-copy `SharedBytes` view backed directly by this file's `mmap` region.
    pub fn tensor_shared(&self, name: &str) -> Result<(&GgufTensorInfo, SharedBytes)> {
        let (info, start, end) = self.tensor_range(name)?;
        Ok((
            info,
            SharedBytes::from_mmap_range(Arc::clone(&self.shards[info.shard_idx].mmap), start, end),
        ))
    }

    /// Dequantize a tensor to contiguous `Vec<f32>` along with its GGML dimensions.
    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (info, raw) = self.tensor_raw(name)?;
        let cols = *info.dims.first().unwrap_or(&1);
        let rows = info
            .dims
            .iter()
            .skip(1)
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} rows overflow")))?;
        let numel = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Gguf(format!("GGUF tensor {name} numel overflow")))?;
        let mut out = vec![0.0f32; numel];
        dequantize_matrix(raw, info.ggml_type, rows, cols, &mut out);
        Ok((info.dims.clone(), out))
    }

    pub fn load_scalar_f32(&self, name: &str) -> Result<f32> {
        let (_, data) = self.load_f32(name)?;
        data.first()
            .copied()
            .ok_or_else(|| Error::Gguf(format!("empty scalar GGUF tensor {name}")))
    }
}

// ============================================================================
// Binary Reader
// ============================================================================

struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.bytes.len().saturating_sub(self.pos) {
            return Err(Error::Gguf("unexpected EOF in GGUF header".into()));
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| Error::Gguf("GGUF string length overflow".into()))?;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn read_value(&mut self, val_type: u32, depth: usize) -> Result<GgufValue> {
        const MAX_GGUF_ARRAY_DEPTH: usize = 16;
        match val_type {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                if depth >= MAX_GGUF_ARRAY_DEPTH {
                    return Err(Error::Gguf("GGUF metadata array nesting too deep".into()));
                }
                let elem_type = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?)
                    .map_err(|_| Error::Gguf("GGUF array length overflow".into()))?;
                let mut arr = Vec::with_capacity(len.min(65_536));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            other => Err(Error::Gguf(format!(
                "unsupported GGUF metadata type {other}"
            ))),
        }
    }
}

// ============================================================================
// GGML Row Dequantizers (exact match to llama.cpp ggml-quants.c)
// ============================================================================

pub fn dequantize_matrix(
    raw: &[u8],
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let row_bytes = ggml_type.row_bytes(cols);
    for r in 0..rows {
        let src = &raw[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut out[r * cols..(r + 1) * cols];
        dequantize_row(src, ggml_type, dst);
    }
}

pub fn dequantize_row(src: &[u8], ggml_type: GgmlType, dst: &mut [f32]) {
    match ggml_type {
        GgmlType::F32 => {
            for (o, &chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0.iter()) {
                *o = f32::from_le_bytes(chunk);
            }
        }
        GgmlType::F16 => {
            for (o, &chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                *o = f16_to_f32(u16::from_le_bytes(chunk));
            }
        }
        GgmlType::BF16 => {
            for (o, &chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                *o = f32::from_bits((u16::from_le_bytes(chunk) as u32) << 16);
            }
        }
        GgmlType::Q8_0 => dequantize_row_q8_0(src, dst),
        GgmlType::Q4_0 => dequantize_row_q4_0(src, dst),
        GgmlType::Q4_1 => dequantize_row_q4_1(src, dst),
        GgmlType::Q5_0 => dequantize_row_q5_0(src, dst),
        GgmlType::Q5_1 => dequantize_row_q5_1(src, dst),
        GgmlType::Q2K => dequantize_row_q2_k(src, dst),
        GgmlType::Q3K => dequantize_row_q3_k(src, dst),
        GgmlType::Q4K => dequantize_row_q4_k(src, dst),
        GgmlType::Q5K => dequantize_row_q5_k(src, dst),
        GgmlType::Q6K => dequantize_row_q6_k(src, dst),
        GgmlType::IQ4NL => dequantize_row_iq4_nl(src, dst),
        GgmlType::IQ3S => dequantize_row_iq3_s(src, dst),
        GgmlType::IQ4XS => dequantize_row_iq4_xs(src, dst),
    }
}

pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out[i] = (qs[i] as i8) as f32 * d;
        }
    }
}

pub fn dequantize_row_q4_0(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let v0 = (qs[i] & 0x0F) as i32 - 8;
            let v1 = (qs[i] >> 4) as i32 - 8;
            out[i] = v0 as f32 * d;
            out[i + 16] = v1 as f32 * d;
        }
    }
}

pub fn dequantize_row_q4_1(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 20..(b + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs = &blk[4..20];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let v0 = (qs[i] & 0x0F) as f32;
            let v1 = (qs[i] >> 4) as f32;
            out[i] = v0 * d + m;
            out[i + 16] = v1 * d + m;
        }
    }
}

pub fn dequantize_row_q5_0(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 22..(b + 1) * 22];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let xh0 = ((qh >> i) & 1) << 4;
            let xh1 = ((qh >> (i + 16)) & 1) << 4;
            let v0 = ((qs[i] & 0x0F) as u32 | xh0) as i32 - 16;
            let v1 = ((qs[i] >> 4) as u32 | xh1) as i32 - 16;
            out[i] = v0 as f32 * d;
            out[i + 16] = v1 as f32 * d;
        }
    }
}

pub fn dequantize_row_q5_1(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 24..(b + 1) * 24];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let xh0 = ((qh >> i) & 1) << 4;
            let xh1 = ((qh >> (i + 16)) & 1) << 4;
            let v0 = ((qs[i] & 0x0F) as u32 | xh0) as f32;
            let v1 = ((qs[i] >> 4) as u32 | xh1) as f32;
            out[i] = v0 * d + m;
            out[i + 16] = v1 * d + m;
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_row_q4_k(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut q_off = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            for l in 0..32 {
                out[j + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - min1;
                out[j + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - min2;
            }
            q_off += 32;
            is += 2;
        }
    }
}

pub fn dequantize_row_q5_k(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 176..(b + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut q_off = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[j + l] = d1 * ((qs[q_off + l] & 0x0F) + h1) as f32 - min1;
                out[j + 32 + l] = d2 * ((qs[q_off + l] >> 4) + h2) as f32 - min2;
            }
            q_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

pub fn dequantize_row_q2_k(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let out = &mut dst[b * 256..(b + 1) * 256];
        let mut is = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for g in 0..4 {
                let shift = g * 2;
                let base = half * 128 + g * 32;
                let sc0 = scales[is];
                let dl0 = d * (sc0 & 0x0F) as f32;
                let ml0 = dmin * (sc0 >> 4) as f32;
                for l in 0..16 {
                    out[base + l] = dl0 * ((q[l] >> shift) & 3) as f32 - ml0;
                }
                let sc1 = scales[is + 1];
                let dl1 = d * (sc1 & 0x0F) as f32;
                let ml1 = dmin * (sc1 >> 4) as f32;
                for l in 0..16 {
                    out[base + 16 + l] = dl1 * ((q[l + 16] >> shift) & 3) as f32 - ml1;
                }
                is += 2;
            }
        }
    }
}

pub fn dequantize_row_iq3_s(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 110..(b + 1) * 110];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for ib32 in 0..8 {
            let sc_byte = scales[ib32 / 2];
            let sc4 = if ib32 & 1 == 0 {
                sc_byte & 0x0F
            } else {
                sc_byte >> 4
            };
            let db = d * (1 + 2 * sc4 as i32) as f32;
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx1 = (qs[ib32 * 8 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[ib32 * 8 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let s = signs[ib32 * 4 + l];
                let o = &mut out[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..4 {
                    o[j] = db * g1[j] as f32 * if (s & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    o[j + 4] =
                        db * g2[j] as f32 * if (s & (1 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                }
            }
        }
    }
}

pub fn dequantize_row_q3_k(src: &[u8], dst: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc_raw = &blk[96..108];
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

        let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
        let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
        let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
        let s0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
        let s1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let s2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        let s3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        let mut scales = [0i8; 16];
        for (idx, word) in [s0, s1, s2, s3].into_iter().enumerate() {
            let bytes = word.to_le_bytes();
            for j in 0..4 {
                scales[idx * 4 + j] = (bytes[j] as i32 - 32) as i8;
            }
        }

        let out = &mut dst[b * 256..(b + 1) * 256];
        let mut is = 0usize;
        let mut m = 1u8;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for g in 0..4 {
                let shift = g * 2;
                let dl0 = d_all * scales[is] as f32;
                let dl1 = d_all * scales[is + 1] as f32;
                let base = half * 128 + g * 32;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    out[base + l] = dl0 * qv as f32;
                }
                for l in 16..32 {
                    let qv = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    out[base + l] = dl1 * qv as f32;
                }
                is += 2;
                m = m.wrapping_shl(1);
            }
        }
    }
}

pub fn dequantize_row_iq4_nl(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            out[i] = d * KVALUES_IQ4NL[(qs[i] & 0x0F) as usize] as f32;
            out[i + 16] = d * KVALUES_IQ4NL[(qs[i] >> 4) as usize] as f32;
        }
    }
}

pub fn dequantize_row_iq4_xs(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 136..(b + 1) * 136];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let out = &mut dst[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let o = &mut out[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                o[j] = dl * KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32;
                o[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
}

pub fn dequantize_row_q6_k(src: &[u8], dst: &mut [f32]) {
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let out = &mut dst[b * 256..(b + 1) * 256];

        for n in (0..256).step_by(128) {
            let ql_s = &ql[n / 2..n / 2 + 64];
            let qh_s = &qh[n / 4..n / 4 + 32];
            let sc_s = &sc[n / 16..n / 16 + 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_s[l] & 0xF) | ((qh_s[l] & 3) << 4)) as i8 - 32;
                let q2 = ((ql_s[l + 32] & 0xF) | (((qh_s[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql_s[l] >> 4) | (((qh_s[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql_s[l + 32] >> 4) | (((qh_s[l] >> 6) & 3) << 4)) as i8 - 32;
                out[n + l] = d * (sc_s[is] as i8) as f32 * q1 as f32;
                out[n + l + 32] = d * (sc_s[is + 2] as i8) as f32 * q2 as f32;
                out[n + l + 64] = d * (sc_s[is + 4] as i8) as f32 * q3 as f32;
                out[n + l + 96] = d * (sc_s[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequantizers_match_reference_values() {
        // F16 (0x3C00 = 1.0, 0xC000 = -2.0)
        let f16_bytes = [0x00u8, 0x3C, 0x00, 0xC0];
        let mut out2 = [0.0f32; 2];
        dequantize_row(&f16_bytes, GgmlType::F16, &mut out2);
        assert_eq!(out2, [1.0, -2.0]);

        // BF16 (0x3F80 = 1.0, 0x4040 = 3.0)
        let bf16_bytes = [0x80u8, 0x3F, 0x40, 0x40];
        dequantize_row(&bf16_bytes, GgmlType::BF16, &mut out2);
        assert_eq!(out2, [1.0, 3.0]);

        // Q8_0: 2B f16 scale (1.0 = 0x3C00) + 32 i8 values
        let mut q8_blk = [0u8; 34];
        q8_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for i in 0..32 {
            q8_blk[2 + i] = ((i as i8) - 16) as u8;
        }
        let mut out32 = [0.0f32; 32];
        dequantize_row(&q8_blk, GgmlType::Q8_0, &mut out32);
        for (i, &v) in out32.iter().enumerate() {
            assert!((v - ((i as f32) - 16.0)).abs() < 1e-5);
        }

        // Q4_0: 2B f16 scale (0.5 = 0x3800) + 16B nibbles (all 0x97 => lo=7 -> -1, hi=9 -> +1)
        let mut q4_blk = [0x97u8; 18];
        q4_blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        dequantize_row(&q4_blk, GgmlType::Q4_0, &mut out32);
        for &v in &out32[..16] {
            assert!((v - (-0.5)).abs() < 1e-5);
        }
        for &v in &out32[16..] {
            assert!((v - 0.5).abs() < 1e-5);
        }

        // Q4_1: d=1.0, m=2.0, nibbles all 0x31 => lo=1 (val 3.0), hi=3 (val 5.0)
        let mut q4_1_blk = [0x31u8; 20];
        q4_1_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q4_1_blk[2..4].copy_from_slice(&0x4000u16.to_le_bytes());
        dequantize_row(&q4_1_blk, GgmlType::Q4_1, &mut out32);
        assert!((out32[0] - 3.0).abs() < 1e-5);
        assert!((out32[16] - 5.0).abs() < 1e-5);

        // Q5_0, Q5_1, Q4_K, Q5_K, Q6_K zero-block sanity (no panics, exact zeros)
        let z_q5_0 = [0u8; 22];
        dequantize_row(&z_q5_0, GgmlType::Q5_0, &mut out32);
        assert!(out32.iter().all(|&v| v == 0.0));

        let z_q5_1 = [0u8; 24];
        dequantize_row(&z_q5_1, GgmlType::Q5_1, &mut out32);
        assert!(out32.iter().all(|&v| v == 0.0));

        let mut out256 = [1.0f32; 256];
        dequantize_row(&[0u8; 144], GgmlType::Q4K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 176], GgmlType::Q5K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 210], GgmlType::Q6K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 110], GgmlType::Q3K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 84], GgmlType::Q2K, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 110], GgmlType::IQ3S, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));
        dequantize_row(&[0u8; 136], GgmlType::IQ4XS, &mut out256);
        assert!(out256.iter().all(|&v| v == 0.0));

        // IQ4_NL: d=1.0 (0x3C00), all bytes 0x80 => lo=0 (-127), hi=8 (+1)
        let mut iq4nl = [0x80u8; 18];
        iq4nl[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        dequantize_row(&iq4nl, GgmlType::IQ4NL, &mut out32);
        assert!((out32[0] - (-127.0)).abs() < 1e-5);
        assert!((out32[16] - 1.0).abs() < 1e-5);

        // IQ4_XS: d=1.0, scales_h=0x5555 (all hi=1 -> ls=16+17=33 -> dl=+1.0), scales_l=all 0x11, qs=0x80
        let mut iq4xs = [0x80u8; 136];
        iq4xs[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        iq4xs[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes()); // hi=2 => 32, lo=1 => 33 => dl = +1.0
        iq4xs[4..8].copy_from_slice(&[0x11u8; 4]);
        dequantize_row(&iq4xs, GgmlType::IQ4XS, &mut out256);
        assert!((out256[0] - (-127.0)).abs() < 1e-5);
        assert!((out256[16] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rejects_malformed_gguf_headers_and_zero_alignment() {
        let tmp = std::env::temp_dir().join(format!("gemma4_bad_gguf_{}.gguf", std::process::id()));

        // Bad magic
        std::fs::write(
            &tmp,
            b"NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        .unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // Valid v3 header with general.alignment = 0 -> must return Err, not div-by-zero panic
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        let key = b"general.alignment";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // U32
        buf.extend_from_slice(&0u32.to_le_bytes()); // alignment = 0
        std::fs::write(&tmp, &buf).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn rejects_truncated_overflow_and_bad_utf8_gguf() {
        let tmp =
            std::env::temp_dir().join(format!("gemma4_fuzz_gguf_{}.gguf", std::process::id()));

        // 1. Truncated header (< 24 bytes)
        std::fs::write(&tmp, b"GGUF\x03\x00\x00").unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 2. Unsupported version (v99)
        let mut v99 = Vec::new();
        v99.extend_from_slice(b"GGUF");
        v99.extend_from_slice(&99u32.to_le_bytes());
        v99.extend_from_slice(&0u64.to_le_bytes());
        v99.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&tmp, &v99).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 3. Huge kv_count with truncated body (must not OOM or panic)
        let mut huge_kv = Vec::new();
        huge_kv.extend_from_slice(b"GGUF");
        huge_kv.extend_from_slice(&3u32.to_le_bytes());
        huge_kv.extend_from_slice(&0u64.to_le_bytes());
        huge_kv.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&tmp, &huge_kv).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 4. Invalid UTF-8 metadata key
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(b"GGUF");
        bad_utf8.extend_from_slice(&3u32.to_le_bytes());
        bad_utf8.extend_from_slice(&0u64.to_le_bytes());
        bad_utf8.extend_from_slice(&1u64.to_le_bytes());
        bad_utf8.extend_from_slice(&2u64.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        bad_utf8.extend_from_slice(&4u32.to_le_bytes());
        bad_utf8.extend_from_slice(&1u32.to_le_bytes());
        std::fs::write(&tmp, &bad_utf8).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        // 5. Tensor with overflowing element count
        let info = GgufTensorInfo {
            name: "overflow".into(),
            dims: vec![usize::MAX, 2],
            ggml_type: GgmlType::F32,
            offset: 0,
            shard_idx: 0,
        };
        assert!(info.checked_byte_size().is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn gguf_tensor_shared_keeps_cpu_weights_and_embeddings_zero_copy_mapped() {
        use crate::backend::{Backend, DevicePreference, WeightMatrix, WeightStorage};
        use crate::model::embedding::EmbeddingTable;

        let tmp = std::env::temp_dir().join(format!(
            "gemma4_zero_copy_gguf_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        // Build a minimal valid GGUF v3 file containing one [32, 2] Q4_0 tensor (2 rows × 18 bytes).
        // Row 0: scale=0.5 (0x3800), nibbles=0x97 => first 16 = -0.5, last 16 = +0.5
        // Row 1: scale=1.0 (0x3C00), nibbles=0x99 => all 32 = +1.0
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        let name = b"w.weight";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&32u64.to_le_bytes()); // cols = 32
        buf.extend_from_slice(&2u64.to_le_bytes()); // rows = 2
        buf.extend_from_slice(&(GgmlType::Q4_0 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset = 0
        while buf.len() % DEFAULT_ALIGNMENT != 0 {
            buf.push(0);
        }
        let mut row0 = [0x97u8; 18];
        row0[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        let mut row1 = [0x99u8; 18];
        row1[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        buf.extend_from_slice(&row0);
        buf.extend_from_slice(&row1);
        std::fs::write(&tmp, &buf).unwrap();

        let cpu = Backend::new(DevicePreference::Cpu).unwrap();
        let (wm, emb) = {
            let gguf = GgufFile::open(&tmp).unwrap();
            let (info, shared) = gguf.tensor_shared("w.weight").unwrap();
            assert!(shared.is_mapped());
            let wm = WeightMatrix::from_shared_quantized(
                info.dims[1],
                info.dims[0],
                info.ggml_type,
                shared,
                &cpu,
            )
            .unwrap();
            let emb = EmbeddingTable::from_quantized(
                gguf.tensor_shared("w.weight").unwrap().1,
                info.ggml_type,
                info.dims[1],
                info.dims[0],
            );
            (wm, emb)
        }; // `gguf` dropped here; `wm` and `emb` must retain the mmap cleanly.

        match &wm.storage {
            WeightStorage::Quantized { data, .. } => assert!(data.is_mapped()),
            _ => panic!("expected Quantized storage"),
        }
        match &emb {
            EmbeddingTable::Quantized { data, .. } => assert!(data.is_mapped()),
            _ => panic!("expected Quantized embedding table"),
        }

        let x = vec![1.0f32; 32];
        let y = cpu.linear(&x, &wm, None, 1);
        assert!((y[0] - 0.0).abs() < 1e-4, "row 0 dot = {}", y[0]);
        assert!((y[1] - 32.0).abs() < 1e-3, "row 1 dot = {}", y[1]);

        let emb_row = emb.lookup(&[1]);
        assert!(emb_row.iter().all(|&v| (v - 1.0).abs() < 1e-5));

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn split_gguf_loads_tensors_across_shards() {
        assert_eq!(
            parse_split_gguf_name("qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"),
            Some(("qwen2.5-7b-instruct-q4_k_m", 1, 2))
        );
        assert_eq!(parse_split_gguf_name("model-Q4_K_M.gguf"), None);

        let dir = std::env::temp_dir().join(format!(
            "qw3n_split_gguf_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let make_shard = |tname: &str, vals: &[f32]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            buf.extend_from_slice(tname.as_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            while buf.len() % DEFAULT_ALIGNMENT != 0 {
                buf.push(0);
            }
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        };

        let p1 = dir.join("test-q4_k_m-00001-of-00002.gguf");
        let p2 = dir.join("test-q4_k_m-00002-of-00002.gguf");
        std::fs::write(&p1, make_shard("blk.0.attn_norm.weight", &[1.0, 2.0])).unwrap();
        std::fs::write(&p2, make_shard("blk.23.ffn_norm.weight", &[3.0, 4.0])).unwrap();

        let gguf = GgufFile::open(&p1).unwrap();
        assert_eq!(gguf.load_f32("blk.0.attn_norm.weight").unwrap().1, vec![1.0, 2.0]);
        assert_eq!(gguf.load_f32("blk.23.ffn_norm.weight").unwrap().1, vec![3.0, 4.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
