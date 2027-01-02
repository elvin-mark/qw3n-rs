//! ARM64 NEON SIMD F32 and quantized kernels.

use crate::formats::safetensors::f16_to_f32;

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        i += 8;
    }
    acc0 = vaddq_f32(acc0, acc1);
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut s = vaddvq_f32(acc0);
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn axpy_f32_neon(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = vdupq_n_f32(scale);
    let mut i = 0;
    while i + 4 <= n {
        let vd = vld1q_f32(dp.add(i));
        let vr = vfmaq_f32(vd, vs, vld1q_f32(sp.add(i)));
        vst1q_f32(dp.add(i), vr);
        i += 4;
    }
    while i < n {
        *dp.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_dot_i8x16_f32(
    q: std::arch::aarch64::int8x16_t,
    xp: *const f32,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let lo16 = vmovl_s8(vget_low_s8(q));
    let hi16 = vmovl_s8(vget_high_s8(q));
    let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
    let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
    let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
    let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
    let a0 = vmulq_f32(f0, vld1q_f32(xp));
    let a1 = vfmaq_f32(a0, f1, vld1q_f32(xp.add(4)));
    let a2 = vfmaq_f32(a1, f2, vld1q_f32(xp.add(8)));
    vfmaq_f32(a2, f3, vld1q_f32(xp.add(12)))
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matvec_q4_0_neon(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb = k / 32;
    let x_ptr = x.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let blk = w.add(b * 18);
            let h = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d = vdupq_n_f32(f16_to_f32(h));
            let qs = vld1q_u8(blk.add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask0f)), sub8);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), sub8);
            let xb = x_ptr.add(b * 32);
            let bsum = vaddq_f32(
                neon_dot_i8x16_f32(lo, xb),
                neon_dot_i8x16_f32(hi, xb.add(16)),
            );
            acc = vfmaq_f32(acc, bsum, d);
        }
        *out_ptr.add(col) = vaddvq_f32(acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matvec_q8_0_neon(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb = k / 32;
    let x_ptr = x.as_ptr();

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let blk = w.add(b * 34);
            let h = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d = vdupq_n_f32(f16_to_f32(h));
            let q0 = vld1q_s8(blk.add(2) as *const i8);
            let q1 = vld1q_s8(blk.add(18) as *const i8);
            let xb = x_ptr.add(b * 32);
            let bsum = vaddq_f32(
                neon_dot_i8x16_f32(q0, xb),
                neon_dot_i8x16_f32(q1, xb.add(16)),
            );
            acc = vfmaq_f32(acc, bsum, d);
        }
        *out_ptr.add(col) = vaddvq_f32(acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matvec_bf16_neon(
    x: &[f32],
    b_raw: &[u8],
    row_bytes: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let x_ptr = x.as_ptr();
    let k8 = k & !7;
    for col in col_start..col_end {
        let w_u8 = b_raw.as_ptr().add(col * row_bytes);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i < k8 {
            let u0 = vreinterpret_u16_u8(vld1_u8(w_u8.add(i * 2)));
            let u1 = vreinterpret_u16_u8(vld1_u8(w_u8.add((i + 4) * 2)));
            let f0 = vreinterpretq_f32_u32(vshll_n_u16(u0, 16));
            let f1 = vreinterpretq_f32_u32(vshll_n_u16(u1, 16));
            acc0 = vfmaq_f32(acc0, f0, vld1q_f32(x_ptr.add(i)));
            acc1 = vfmaq_f32(acc1, f1, vld1q_f32(x_ptr.add(i + 4)));
            i += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < k {
            let bits = u16::from_le_bytes([*w_u8.add(i * 2), *w_u8.add(i * 2 + 1)]);
            s += f32::from_bits((bits as u32) << 16) * *x_ptr.add(i);
            i += 1;
        }
        *out_ptr.add(col) = s;
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn dot_f32_q8_0_neon(a: &[f32], b: &[u8]) -> f32 {
    use std::arch::aarch64::*;
    let nb = a.len() / 32;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = vdupq_n_f32(0.0);
    for blk in 0..nb {
        let blk_ptr = bp.add(blk * 34);
        let d = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)])));
        let q0 = vld1q_s8(blk_ptr.add(2) as *const i8);
        let q1 = vld1q_s8(blk_ptr.add(18) as *const i8);
        let xp = ap.add(blk * 32);
        let bsum = vaddq_f32(
            neon_dot_i8x16_f32(q0, xp),
            neon_dot_i8x16_f32(q1, xp.add(16)),
        );
        acc = vfmaq_f32(acc, bsum, d);
    }
    vaddvq_f32(acc)
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn axpy_f32_q8_0_neon(dst: &mut [f32], src: &[u8], scale: f32) {
    use std::arch::aarch64::*;
    let nb = dst.len() / 32;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    for blk in 0..nb {
        let blk_ptr = sp.add(blk * 34);
        let d = f16_to_f32(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
        let vs = vdupq_n_f32(scale * d);
        for half in 0..2 {
            let q = vld1q_s8(blk_ptr.add(2 + half * 16) as *const i8);
            let lo16 = vmovl_s8(vget_low_s8(q));
            let hi16 = vmovl_s8(vget_high_s8(q));
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            let base = dp.add(blk * 32 + half * 16);
            vst1q_f32(base, vfmaq_f32(vld1q_f32(base), vs, f0));
            vst1q_f32(base.add(4), vfmaq_f32(vld1q_f32(base.add(4)), vs, f1));
            vst1q_f32(base.add(8), vfmaq_f32(vld1q_f32(base.add(8)), vs, f2));
            vst1q_f32(base.add(12), vfmaq_f32(vld1q_f32(base.add(12)), vs, f3));
        }
    }
}

/// Pre-quantized Q8_0 input activations for ARM64 `sdot` (`vdotq_s32`) quantized GEMV/GEMM.
#[cfg(target_arch = "aarch64")]
pub(super) struct NeonQuantizedInputQ8 {
    pub(super) qs: Vec<i8>,
    pub(super) scales: Vec<f32>,
    /// Sum of the 32 quantized `i8` values in each Q8_0 block (for K-quant min/offset terms).
    pub(super) sums: Vec<i32>,
    pub(super) nb: usize,
}

#[cfg(target_arch = "aarch64")]
pub(super) fn quantize_inputs_q8_0_neon(a: &[f32], m: usize, k: usize) -> NeonQuantizedInputQ8 {
    let nb = k / 32;
    let mut qs = vec![0i8; m * k];
    let mut scales = vec![0.0f32; m * nb];
    let mut sums = vec![0i32; m * nb];
    for r in 0..m {
        let row = &a[r * k..(r + 1) * k];
        for b in 0..nb {
            let blk = &row[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in blk {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            scales[r * nb + b] = d;
            let dst = &mut qs[r * k + b * 32..r * k + (b + 1) * 32];
            let mut s = 0i32;
            for i in 0..32 {
                let q = (blk[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                dst[i] = q;
                s += q as i32;
            }
            sums[r * nb + b] = s;
        }
    }
    NeonQuantizedInputQ8 { qs, scales, sums, nb }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn get_scale_min_k4_neon(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q4_0 × Q8_0 GEMV/GEMM (Apple Silicon M1–M4 / A18 Pro).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q4_0_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb = qi.nb;
    let k = nb * 32;
    let mask0f = vdupq_n_u8(0x0F);
    let sub8 = vdupq_n_s8(8);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 18);
                let dw = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let dx = *xs_row.add(b);
                let qs = vld1q_u8(blk.add(2));
                let wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask0f)), sub8);
                let whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), sub8);
                let xlo = vld1q_s8(xq_row.add(b * 32));
                let xhi = vld1q_s8(xq_row.add(b * 32 + 16));
                let acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, xlo), whi, xhi);
                sum += (vaddvq_s32(acc) as f32) * (dw * dx);
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q4_K × Q8_0 GEMV/GEMM.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q4_k_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb_q8 = qi.nb;
    let nb = nb_q8 / 8;
    let k = nb_q8 * 32;
    let mask0f = vdupq_n_u8(0x0F);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb_q8);
            let xsum_row = qi.sums.as_ptr().add(r * nb_q8);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 144);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
                let scales = std::slice::from_raw_parts(blk.add(4), 12);
                let qs = blk.add(16);
                for iter in 0..4usize {
                    let is = iter * 2;
                    let (sc1, m1) = get_scale_min_k4_neon(is, scales);
                    let (sc2, m2) = get_scale_min_k4_neon(is + 1, scales);
                    let qa = vld1q_u8(qs.add(iter * 32));
                    let qb = vld1q_u8(qs.add(iter * 32 + 16));
                    let lo_a = vreinterpretq_s8_u8(vandq_u8(qa, mask0f));
                    let lo_b = vreinterpretq_s8_u8(vandq_u8(qb, mask0f));
                    let hi_a = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                    let hi_b = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));

                    let xb1 = b * 8 + is;
                    let x1a = vld1q_s8(xq_row.add(xb1 * 32));
                    let x1b = vld1q_s8(xq_row.add(xb1 * 32 + 16));
                    let acc1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo_a, x1a), lo_b, x1b);
                    let dx1 = *xs_row.add(xb1);
                    sum += dx1 * (d * sc1 as f32 * vaddvq_s32(acc1) as f32 - dmin * m1 as f32 * (*xsum_row.add(xb1)) as f32);

                    let xb2 = xb1 + 1;
                    let x2a = vld1q_s8(xq_row.add(xb2 * 32));
                    let x2b = vld1q_s8(xq_row.add(xb2 * 32 + 16));
                    let acc2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi_a, x2a), hi_b, x2b);
                    let dx2 = *xs_row.add(xb2);
                    sum += dx2 * (d * sc2 as f32 * vaddvq_s32(acc2) as f32 - dmin * m2 as f32 * (*xsum_row.add(xb2)) as f32);
                }
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q5_K × Q8_0 GEMV/GEMM.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q5_k_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb_q8 = qi.nb;
    let nb = nb_q8 / 8;
    let k = nb_q8 * 32;
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb_q8);
            let xsum_row = qi.sums.as_ptr().add(r * nb_q8);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 176);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
                let scales = std::slice::from_raw_parts(blk.add(4), 12);
                let qh_a = vld1q_u8(blk.add(16));
                let qh_b = vld1q_u8(blk.add(32));
                let qs = blk.add(48);
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for iter in 0..4usize {
                    let is = iter * 2;
                    let (sc1, m1) = get_scale_min_k4_neon(is, scales);
                    let (sc2, m2) = get_scale_min_k4_neon(is + 1, scales);
                    let vu1 = vdupq_n_u8(u1);
                    let vu2 = vdupq_n_u8(u2);
                    let h1a = vandq_u8(vtstq_u8(qh_a, vu1), mask10);
                    let h1b = vandq_u8(vtstq_u8(qh_b, vu1), mask10);
                    let h2a = vandq_u8(vtstq_u8(qh_a, vu2), mask10);
                    let h2b = vandq_u8(vtstq_u8(qh_b, vu2), mask10);

                    let qa = vld1q_u8(qs.add(iter * 32));
                    let qb = vld1q_u8(qs.add(iter * 32 + 16));
                    let lo_a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qa, mask0f), h1a));
                    let lo_b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb, mask0f), h1b));
                    let hi_a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qa, 4), h2a));
                    let hi_b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb, 4), h2b));

                    let xb1 = b * 8 + is;
                    let x1a = vld1q_s8(xq_row.add(xb1 * 32));
                    let x1b = vld1q_s8(xq_row.add(xb1 * 32 + 16));
                    let acc1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo_a, x1a), lo_b, x1b);
                    let dx1 = *xs_row.add(xb1);
                    sum += dx1 * (d * sc1 as f32 * vaddvq_s32(acc1) as f32 - dmin * m1 as f32 * (*xsum_row.add(xb1)) as f32);

                    let xb2 = xb1 + 1;
                    let x2a = vld1q_s8(xq_row.add(xb2 * 32));
                    let x2b = vld1q_s8(xq_row.add(xb2 * 32 + 16));
                    let acc2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi_a, x2a), hi_b, x2b);
                    let dx2 = *xs_row.add(xb2);
                    sum += dx2 * (d * sc2 as f32 * vaddvq_s32(acc2) as f32 - dmin * m2 as f32 * (*xsum_row.add(xb2)) as f32);

                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q6_K × Q8_0 GEMV/GEMM.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q6_k_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb_q8 = qi.nb;
    let nb = nb_q8 / 8;
    let k = nb_q8 * 32;
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let sub32 = vdupq_n_s8(32);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb_q8);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 210);
                let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
                for half in 0..2usize {
                    let ql = blk.add(half * 64);
                    let qh = blk.add(128 + half * 32);
                    let sc = blk.add(192 + half * 8) as *const i8;
                    let xb_base = b * 8 + half * 4;
                    for sub in 0..2usize {
                        let off = sub * 16;
                        let ql0 = vld1q_u8(ql.add(off));
                        let ql32 = vld1q_u8(ql.add(32 + off));
                        let qhv = vld1q_u8(qh.add(off));

                        let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f), vshlq_n_u8(vandq_u8(qhv, mask03), 4))), sub32);
                        let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql32, mask0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4))), sub32);
                        let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4))), sub32);
                        let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql32, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), mask03), 4))), sub32);

                        let d0 = d * *xs_row.add(xb_base) * (*sc.add(sub) as f32);
                        let d1 = d * *xs_row.add(xb_base + 1) * (*sc.add(2 + sub) as f32);
                        let d2 = d * *xs_row.add(xb_base + 2) * (*sc.add(4 + sub) as f32);
                        let d3 = d * *xs_row.add(xb_base + 3) * (*sc.add(6 + sub) as f32);

                        let x0 = vld1q_s8(xq_row.add(xb_base * 32 + off));
                        let x1 = vld1q_s8(xq_row.add((xb_base + 1) * 32 + off));
                        let x2 = vld1q_s8(xq_row.add((xb_base + 2) * 32 + off));
                        let x3 = vld1q_s8(xq_row.add((xb_base + 3) * 32 + off));

                        sum += d0 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, x0)) as f32;
                        sum += d1 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, x1)) as f32;
                        sum += d2 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, x2)) as f32;
                        sum += d3 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, x3)) as f32;
                    }
                }
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q8_0 × Q8_0 GEMV/GEMM (Apple Silicon M1–M4 / A18 Pro).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q8_0_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb = qi.nb;
    let k = nb * 32;

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 34);
                let dw = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let dx = *xs_row.add(b);
                let w0 = vld1q_s8(blk.add(2) as *const i8);
                let w1 = vld1q_s8(blk.add(18) as *const i8);
                let x0 = vld1q_s8(xq_row.add(b * 32));
                let x1 = vld1q_s8(xq_row.add(b * 32 + 16));
                let acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
                sum += (vaddvq_s32(acc) as f32) * (dw * dx);
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q4_K × Q8_0 GEMV/GEMM.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q4_k_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb_q8 = qi.nb;
    let nb = nb_q8 / 8;
    let k = nb_q8 * 32;
    let mask0f = vdupq_n_u8(0x0F);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb_q8);
            let xsum_row = qi.sums.as_ptr().add(r * nb_q8);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 144);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
                let scales = std::slice::from_raw_parts(blk.add(4), 12);
                let qs = blk.add(16);
                for iter in 0..4usize {
                    let is = iter * 2;
                    let (sc1, m1) = get_scale_min_k4_neon(is, scales);
                    let (sc2, m2) = get_scale_min_k4_neon(is + 1, scales);
                    let qa = vld1q_u8(qs.add(iter * 32));
                    let qb = vld1q_u8(qs.add(iter * 32 + 16));
                    let lo_a = vreinterpretq_s8_u8(vandq_u8(qa, mask0f));
                    let lo_b = vreinterpretq_s8_u8(vandq_u8(qb, mask0f));
                    let hi_a = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                    let hi_b = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));

                    let xb1 = b * 8 + is;
                    let x1a = vld1q_s8(xq_row.add(xb1 * 32));
                    let x1b = vld1q_s8(xq_row.add(xb1 * 32 + 16));
                    let acc1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo_a, x1a), lo_b, x1b);
                    let dx1 = *xs_row.add(xb1);
                    sum += dx1 * (d * sc1 as f32 * vaddvq_s32(acc1) as f32 - dmin * m1 as f32 * (*xsum_row.add(xb1)) as f32);

                    let xb2 = xb1 + 1;
                    let x2a = vld1q_s8(xq_row.add(xb2 * 32));
                    let x2b = vld1q_s8(xq_row.add(xb2 * 32 + 16));
                    let acc2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi_a, x2a), hi_b, x2b);
                    let dx2 = *xs_row.add(xb2);
                    sum += dx2 * (d * sc2 as f32 * vaddvq_s32(acc2) as f32 - dmin * m2 as f32 * (*xsum_row.add(xb2)) as f32);
                }
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q5_K × Q8_0 GEMV/GEMM.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q5_k_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb_q8 = qi.nb;
    let nb = nb_q8 / 8;
    let k = nb_q8 * 32;
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb_q8);
            let xsum_row = qi.sums.as_ptr().add(r * nb_q8);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 176);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
                let scales = std::slice::from_raw_parts(blk.add(4), 12);
                let qh_a = vld1q_u8(blk.add(16));
                let qh_b = vld1q_u8(blk.add(32));
                let qs = blk.add(48);
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for iter in 0..4usize {
                    let is = iter * 2;
                    let (sc1, m1) = get_scale_min_k4_neon(is, scales);
                    let (sc2, m2) = get_scale_min_k4_neon(is + 1, scales);
                    let vu1 = vdupq_n_u8(u1);
                    let vu2 = vdupq_n_u8(u2);
                    let h1a = vandq_u8(vtstq_u8(qh_a, vu1), mask10);
                    let h1b = vandq_u8(vtstq_u8(qh_b, vu1), mask10);
                    let h2a = vandq_u8(vtstq_u8(qh_a, vu2), mask10);
                    let h2b = vandq_u8(vtstq_u8(qh_b, vu2), mask10);

                    let qa = vld1q_u8(qs.add(iter * 32));
                    let qb = vld1q_u8(qs.add(iter * 32 + 16));
                    let lo_a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qa, mask0f), h1a));
                    let lo_b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb, mask0f), h1b));
                    let hi_a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qa, 4), h2a));
                    let hi_b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb, 4), h2b));

                    let xb1 = b * 8 + is;
                    let x1a = vld1q_s8(xq_row.add(xb1 * 32));
                    let x1b = vld1q_s8(xq_row.add(xb1 * 32 + 16));
                    let acc1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo_a, x1a), lo_b, x1b);
                    let dx1 = *xs_row.add(xb1);
                    sum += dx1 * (d * sc1 as f32 * vaddvq_s32(acc1) as f32 - dmin * m1 as f32 * (*xsum_row.add(xb1)) as f32);

                    let xb2 = xb1 + 1;
                    let x2a = vld1q_s8(xq_row.add(xb2 * 32));
                    let x2b = vld1q_s8(xq_row.add(xb2 * 32 + 16));
                    let acc2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi_a, x2a), hi_b, x2b);
                    let dx2 = *xs_row.add(xb2);
                    sum += dx2 * (d * sc2 as f32 * vaddvq_s32(acc2) as f32 - dmin * m2 as f32 * (*xsum_row.add(xb2)) as f32);

                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}

/// ARM64 NEON `dotprod` (`vdotq_s32`) Q6_K × Q8_0 GEMV/GEMM.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q6_k_q8_0_neon_dotprod(
    qi: &NeonQuantizedInputQ8,
    b_raw: &[u8],
    row_bytes: usize,
    m: usize,
    n: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let nb_q8 = qi.nb;
    let nb = nb_q8 / 8;
    let k = nb_q8 * 32;
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let sub32 = vdupq_n_s8(32);

    for col in col_start..col_end {
        let w = b_raw.as_ptr().add(col * row_bytes);
        for r in 0..m {
            let xq_row = qi.qs.as_ptr().add(r * k);
            let xs_row = qi.scales.as_ptr().add(r * nb_q8);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = w.add(b * 210);
                let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
                for half in 0..2usize {
                    let ql = blk.add(half * 64);
                    let qh = blk.add(128 + half * 32);
                    let sc = blk.add(192 + half * 8) as *const i8;
                    let xb_base = b * 8 + half * 4;
                    for sub in 0..2usize {
                        let off = sub * 16;
                        let ql0 = vld1q_u8(ql.add(off));
                        let ql32 = vld1q_u8(ql.add(32 + off));
                        let qhv = vld1q_u8(qh.add(off));

                        let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f), vshlq_n_u8(vandq_u8(qhv, mask03), 4))), sub32);
                        let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql32, mask0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4))), sub32);
                        let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4))), sub32);
                        let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql32, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), mask03), 4))), sub32);

                        let d0 = d * *xs_row.add(xb_base) * (*sc.add(sub) as f32);
                        let d1 = d * *xs_row.add(xb_base + 1) * (*sc.add(2 + sub) as f32);
                        let d2 = d * *xs_row.add(xb_base + 2) * (*sc.add(4 + sub) as f32);
                        let d3 = d * *xs_row.add(xb_base + 3) * (*sc.add(6 + sub) as f32);

                        let x0 = vld1q_s8(xq_row.add(xb_base * 32 + off));
                        let x1 = vld1q_s8(xq_row.add((xb_base + 1) * 32 + off));
                        let x2 = vld1q_s8(xq_row.add((xb_base + 2) * 32 + off));
                        let x3 = vld1q_s8(xq_row.add((xb_base + 3) * 32 + off));

                        sum += d0 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, x0)) as f32;
                        sum += d1 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, x1)) as f32;
                        sum += d2 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, x2)) as f32;
                        sum += d3 * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, x3)) as f32;
                    }
                }
            }
            *out_ptr.add(r * n + col) = sum;
        }
    }
}
