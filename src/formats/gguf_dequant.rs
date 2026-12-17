//! Pure-Rust GGML/GGUF block dequantizers (zero C deps, zero unsafe).
//!
//! Block layouts and formulas match `llama.cpp` `ggml/src/ggml-quants.c` bit-for-bit:
//! - Unquantized: `f32`, `f16`, `bf16`, `f8_e4m3`, `f64`, `i8`, `i16`, `i32`, `i64`
//! - Legacy & MX 32-element blocks: `q4_0` (18 B), `q4_1` (20 B), `q5_0` (22 B), `q5_1` (24 B), `q8_0` (34 B), `iq4_nl` (18 B), `mxfp4` (17 B)
//! - K-quants & I-quants (256-element super-blocks): `q2_k` (84 B), `q3_k` (110 B), `q4_k` (144 B), `q5_k` (176 B), `q6_k` (210 B), `q8_k` (292 B), `iq4_xs` (136 B)

use crate::ir::NumericStats;
use crate::stats::{decode_values_from_raw_bytes, stats_from_raw_bytes, StatsAccumulator};

const QK_LEGACY: usize = 32;
const QK_K: usize = 256;

/// Non-linear 4-bit quantization centroids from `llama.cpp` (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Doubled OCP FP4 E2M1 grid values from `llama.cpp` (`kvalues_mxfp4`).
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Decode an OCP E8M0 shared exponent byte to `0.5 * 2^(x - 127)`, matching
/// `llama.cpp` `ggml_e8m0_to_fp32_half` bit-for-bit.
#[inline]
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000u32 << (x as u32)
    } else {
        ((x as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

#[inline]
fn f16_le(bytes: &[u8]) -> f32 {
    half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

/// Returns `(block_elements, bytes_per_block)` for supported quantized GGML dtypes.
/// Unquantized scalar dtypes return `None` (handled by `crate::stats`).
pub fn quant_block_geometry(dtype: &str) -> Option<(usize, usize)> {
    match dtype {
        "q4_0" => Some((QK_LEGACY, 18)),
        "q4_1" => Some((QK_LEGACY, 20)),
        "q5_0" => Some((QK_LEGACY, 22)),
        "q5_1" => Some((QK_LEGACY, 24)),
        "q8_0" => Some((QK_LEGACY, 34)),
        "iq4_nl" => Some((QK_LEGACY, 18)),
        "mxfp4" => Some((QK_LEGACY, 17)),
        "q2_k" => Some((QK_K, 84)),
        "q3_k" => Some((QK_K, 110)),
        "q4_k" => Some((QK_K, 144)),
        "q5_k" => Some((QK_K, 176)),
        "q6_k" => Some((QK_K, 210)),
        "q8_k" => Some((QK_K, 292)),
        "iq4_xs" => Some((QK_K, 136)),
        _ => None,
    }
}

fn is_unquantized_gguf_dtype(dtype: &str) -> bool {
    matches!(
        dtype,
        "f32" | "f16" | "bf16" | "f8_e4m3" | "f64" | "i8" | "i16" | "i32" | "i64"
    )
}

pub fn supports_dequant(dtype: &str) -> bool {
    is_unquantized_gguf_dtype(dtype) || quant_block_geometry(dtype).is_some()
}

// --- Legacy 32-element block decoders ---

pub fn dequant_block_q4_0(block: &[u8], out: &mut [f32; QK_LEGACY]) {
    let d = f16_le(&block[0..2]);
    let qs = &block[2..18];
    for j in 0..16 {
        let b = qs[j];
        let x0 = (b & 0x0F) as i32 - 8;
        let x1 = (b >> 4) as i32 - 8;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
}

pub fn dequant_block_q4_1(block: &[u8], out: &mut [f32; QK_LEGACY]) {
    let d = f16_le(&block[0..2]);
    let m = f16_le(&block[2..4]);
    let qs = &block[4..20];
    for j in 0..16 {
        let b = qs[j];
        let x0 = (b & 0x0F) as f32;
        let x1 = (b >> 4) as f32;
        out[j] = x0 * d + m;
        out[j + 16] = x1 * d + m;
    }
}

pub fn dequant_block_q5_0(block: &[u8], out: &mut [f32; QK_LEGACY]) {
    let d = f16_le(&block[0..2]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..22];
    for j in 0..16 {
        let b = qs[j];
        let xh0 = ((qh >> j) & 1) << 4;
        let xh1 = (qh >> (j + 12)) & 0x10;
        let x0 = (((b & 0x0F) as u32) | xh0) as i32 - 16;
        let x1 = (((b >> 4) as u32) | xh1) as i32 - 16;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
}

pub fn dequant_block_q5_1(block: &[u8], out: &mut [f32; QK_LEGACY]) {
    let d = f16_le(&block[0..2]);
    let m = f16_le(&block[2..4]);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let qs = &block[8..24];
    for j in 0..16 {
        let b = qs[j];
        let xh0 = ((qh >> j) & 1) << 4;
        let xh1 = (qh >> (j + 12)) & 0x10;
        let x0 = (((b & 0x0F) as u32) | xh0) as f32;
        let x1 = (((b >> 4) as u32) | xh1) as f32;
        out[j] = x0 * d + m;
        out[j + 16] = x1 * d + m;
    }
}

pub fn dequant_block_q8_0(block: &[u8], out: &mut [f32; QK_LEGACY]) {
    let d = f16_le(&block[0..2]);
    let qs = &block[2..34];
    for j in 0..32 {
        out[j] = (qs[j] as i8 as f32) * d;
    }
}

// --- K-quant 256-element super-block decoders ---

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

pub fn dequant_block_q2_k(block: &[u8], out: &mut [f32; QK_K]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_le(&block[80..82]);
    let dmin = f16_le(&block[82..84]);

    let mut y = 0usize;
    let mut is = 0usize;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let sc0 = scales[is];
            is += 1;
            let dl0 = d * (sc0 & 0x0F) as f32;
            let ml0 = dmin * (sc0 >> 4) as f32;
            for &qb in &q[..16] {
                out[y] = dl0 * (((qb >> shift) & 3) as f32) - ml0;
                y += 1;
            }

            let sc1 = scales[is];
            is += 1;
            let dl1 = d * (sc1 & 0x0F) as f32;
            let ml1 = dmin * (sc1 >> 4) as f32;
            for &qb in &q[16..32] {
                out[y] = dl1 * (((qb >> shift) & 3) as f32) - ml1;
                y += 1;
            }
        }
    }
}

pub fn dequant_block_q3_k(block: &[u8], out: &mut [f32; QK_K]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let raw_scales = &block[96..108];
    let d_all = f16_le(&block[108..110]);

    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let a0 = u32::from_le_bytes([raw_scales[0], raw_scales[1], raw_scales[2], raw_scales[3]]);
    let a1 = u32::from_le_bytes([raw_scales[4], raw_scales[5], raw_scales[6], raw_scales[7]]);
    let tmp = u32::from_le_bytes([raw_scales[8], raw_scales[9], raw_scales[10], raw_scales[11]]);

    let u0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    let u1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let u2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let u3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);

    let mut scales = [0u8; 16];
    scales[0..4].copy_from_slice(&u0.to_le_bytes());
    scales[4..8].copy_from_slice(&u1.to_le_bytes());
    scales[8..12].copy_from_slice(&u2.to_le_bytes());
    scales[12..16].copy_from_slice(&u3.to_le_bytes());

    let mut y = 0usize;
    let mut is = 0usize;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let mask = 1u8 << (chunk * 4 + j);

            let dl0 = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & mask) != 0 { 0 } else { 4 };
                out[y] = dl0 * (qv as f32);
                y += 1;
            }

            let dl1 = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv = ((q[l + 16] >> shift) & 3) as i32
                    - if (hmask[l + 16] & mask) != 0 { 0 } else { 4 };
                out[y] = dl1 * (qv as f32);
                y += 1;
            }
        }
    }
}

pub fn dequant_block_q4_k(block: &[u8], out: &mut [f32; QK_K]) {
    let d = f16_le(&block[0..2]);
    let dmin = f16_le(&block[2..4]);
    let scales = &block[4..16];
    let qs = &block[16..144];

    let mut y = 0usize;
    let mut is = 0usize;
    for chunk in 0..4 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1_raw) = get_scale_min_k4(is, scales);
        let d1 = d * (sc1 as f32);
        let m1 = dmin * (m1_raw as f32);
        let (sc2, m2_raw) = get_scale_min_k4(is + 1, scales);
        let d2 = d * (sc2 as f32);
        let m2 = dmin * (m2_raw as f32);
        is += 2;

        for &b in q {
            out[y] = d1 * ((b & 0x0F) as f32) - m1;
            y += 1;
        }
        for &b in q {
            out[y] = d2 * ((b >> 4) as f32) - m2;
            y += 1;
        }
    }
}

pub fn dequant_block_q5_k(block: &[u8], out: &mut [f32; QK_K]) {
    let d = f16_le(&block[0..2]);
    let dmin = f16_le(&block[2..4]);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut y = 0usize;
    let mut is = 0usize;
    for chunk in 0..4 {
        let ql = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1_raw) = get_scale_min_k4(is, scales);
        let d1 = d * (sc1 as f32);
        let m1 = dmin * (m1_raw as f32);
        let (sc2, m2_raw) = get_scale_min_k4(is + 1, scales);
        let d2 = d * (sc2 as f32);
        let m2 = dmin * (m2_raw as f32);
        is += 2;

        let u1 = 1u8 << (chunk * 2);
        let u2 = 2u8 << (chunk * 2);
        for l in 0..32 {
            let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
            out[y] = d1 * (((ql[l] & 0x0F) + hi) as f32) - m1;
            y += 1;
        }
        for l in 0..32 {
            let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[y] = d2 * (((ql[l] >> 4) + hi) as f32) - m2;
            y += 1;
        }
    }
}

pub fn dequant_block_q6_k(block: &[u8], out: &mut [f32; QK_K]) {
    let ql_all = &block[0..128];
    let qh_all = &block[128..192];
    let sc_all = &block[192..208];
    let d = f16_le(&block[208..210]);

    for half_idx in 0..2 {
        let ql = &ql_all[half_idx * 64..(half_idx + 1) * 64];
        let qh = &qh_all[half_idx * 32..(half_idx + 1) * 32];
        let sc = &sc_all[half_idx * 8..(half_idx + 1) * 8];
        let y_off = half_idx * 128;

        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32) - 32;
            let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
            let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
            let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;

            out[y_off + l] = d * (sc[is] as i8 as f32) * (q1 as f32);
            out[y_off + l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
            out[y_off + l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
            out[y_off + l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

pub fn dequant_block_q8_k(block: &[u8], out: &mut [f32; QK_K]) {
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    let qs = &block[4..260];
    for (o, &q) in out.iter_mut().zip(qs.iter()) {
        *o = d * (q as i8 as f32);
    }
}

pub fn dequant_block_iq4_nl(block: &[u8], out: &mut [f32; QK_LEGACY]) {
    let d = f16_le(&block[0..2]);
    let qs = &block[2..18];
    for j in 0..16 {
        let b = qs[j];
        out[j] = d * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
        out[j + 16] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
    }
}

pub fn dequant_block_mxfp4(block: &[u8], out: &mut [f32; QK_LEGACY]) {
    let d = e8m0_to_fp32_half(block[0]);
    let qs = &block[1..17];
    for j in 0..16 {
        let b = qs[j];
        out[j] = (KVALUES_MXFP4[(b & 0x0F) as usize] as f32) * d;
        out[j + 16] = (KVALUES_MXFP4[(b >> 4) as usize] as f32) * d;
    }
}

pub fn dequant_block_iq4_xs(block: &[u8], out: &mut [f32; QK_K]) {
    let d = f16_le(&block[0..2]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];

    for ib in 0..8 {
        let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
        let hi = ((scales_h >> (2 * ib)) & 3) as u8;
        let ls = (lo | (hi << 4)) as i32;
        let dl = d * ((ls - 32) as f32);
        let q = &qs[ib * 16..(ib + 1) * 16];
        let y_off = ib * 32;
        for j in 0..16 {
            let b = q[j];
            out[y_off + j] = dl * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
            out[y_off + j + 16] = dl * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
        }
    }
}

#[inline]
fn decode_one_block<'a>(
    dtype: &str,
    block: &[u8],
    buf32: &'a mut [f32; QK_LEGACY],
    buf256: &'a mut [f32; QK_K],
) -> Option<&'a [f32]> {
    match dtype {
        "q4_0" => {
            dequant_block_q4_0(block, buf32);
            Some(&buf32[..])
        }
        "q4_1" => {
            dequant_block_q4_1(block, buf32);
            Some(&buf32[..])
        }
        "q5_0" => {
            dequant_block_q5_0(block, buf32);
            Some(&buf32[..])
        }
        "q5_1" => {
            dequant_block_q5_1(block, buf32);
            Some(&buf32[..])
        }
        "q8_0" => {
            dequant_block_q8_0(block, buf32);
            Some(&buf32[..])
        }
        "iq4_nl" => {
            dequant_block_iq4_nl(block, buf32);
            Some(&buf32[..])
        }
        "mxfp4" => {
            dequant_block_mxfp4(block, buf32);
            Some(&buf32[..])
        }
        "q2_k" => {
            dequant_block_q2_k(block, buf256);
            Some(&buf256[..])
        }
        "q3_k" => {
            dequant_block_q3_k(block, buf256);
            Some(&buf256[..])
        }
        "q4_k" => {
            dequant_block_q4_k(block, buf256);
            Some(&buf256[..])
        }
        "q5_k" => {
            dequant_block_q5_k(block, buf256);
            Some(&buf256[..])
        }
        "q6_k" => {
            dequant_block_q6_k(block, buf256);
            Some(&buf256[..])
        }
        "q8_k" => {
            dequant_block_q8_k(block, buf256);
            Some(&buf256[..])
        }
        "iq4_xs" => {
            dequant_block_iq4_xs(block, buf256);
            Some(&buf256[..])
        }
        _ => None,
    }
}

/// Decode up to `limit` values (`0` = all `numel`) from a GGUF tensor payload.
pub fn decode_gguf_values(raw: &[u8], dtype: &str, numel: u64, limit: usize) -> Option<Vec<f64>> {
    if is_unquantized_gguf_dtype(dtype) {
        let cap = if limit == 0 {
            usize::try_from(numel).unwrap_or(usize::MAX)
        } else {
            limit.min(usize::try_from(numel).unwrap_or(usize::MAX))
        };
        return decode_values_from_raw_bytes(raw, dtype, false, cap);
    }

    let (blk_elems, blk_bytes) = quant_block_geometry(dtype)?;
    let total_elems = usize::try_from(numel).unwrap_or(usize::MAX);
    let want = if limit == 0 {
        total_elems
    } else {
        limit.min(total_elems)
    };
    if want == 0 {
        return Some(Vec::new());
    }

    let avail_blocks = raw.len() / blk_bytes;
    let max_decodable = avail_blocks.saturating_mul(blk_elems).min(want);
    if max_decodable == 0 {
        return None;
    }

    let mut out = Vec::with_capacity(max_decodable);
    let mut buf32 = [0.0f32; QK_LEGACY];
    let mut buf256 = [0.0f32; QK_K];

    let mut b_idx = 0usize;
    while out.len() < max_decodable && b_idx < avail_blocks {
        let block = &raw[b_idx * blk_bytes..(b_idx + 1) * blk_bytes];
        let vals = decode_one_block(dtype, block, &mut buf32, &mut buf256)?;
        let take = (max_decodable - out.len()).min(vals.len());
        for &v in &vals[..take] {
            out.push(v as f64);
        }
        b_idx += 1;
    }
    Some(out)
}

/// Compute numeric statistics on a GGUF tensor using strided whole-block sampling when `numel > max_elements`.
pub fn stats_gguf_tensor(
    raw: &[u8],
    dtype: &str,
    numel: u64,
    max_elements: usize,
) -> Option<NumericStats> {
    if is_unquantized_gguf_dtype(dtype) {
        return stats_from_raw_bytes(raw, dtype, false, max_elements);
    }

    let (blk_elems, blk_bytes) = quant_block_geometry(dtype)?;
    let avail_blocks = raw.len() / blk_bytes;
    if avail_blocks == 0 || numel == 0 {
        return None;
    }
    let total_blocks = (numel.div_ceil(blk_elems as u64) as usize).min(avail_blocks);
    if total_blocks == 0 {
        return None;
    }

    let block_stride = if max_elements > 0 && (total_blocks * blk_elems) > max_elements {
        let target_blocks = (max_elements / blk_elems).max(1);
        (total_blocks / target_blocks).max(1)
    } else {
        1
    };

    let mut acc = StatsAccumulator::new(block_stride > 1);
    let mut buf32 = [0.0f32; QK_LEGACY];
    let mut buf256 = [0.0f32; QK_K];

    let mut b_idx = 0usize;
    while b_idx < total_blocks {
        let block = &raw[b_idx * blk_bytes..(b_idx + 1) * blk_bytes];
        let vals = decode_one_block(dtype, block, &mut buf32, &mut buf256)?;
        let elem_start = (b_idx as u64).saturating_mul(blk_elems as u64);
        let remaining = numel.saturating_sub(elem_start) as usize;
        let take = remaining.min(vals.len());
        for &v in &vals[..take] {
            acc.push(v as f64);
        }
        b_idx += block_stride;
    }
    Some(acc.finish())
}
