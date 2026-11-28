use crate::ir::{Anomaly, NumericStats, Severity};

const SPARK_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
const MAX_RESERVOIR: usize = 65_536;

/// Streaming Welford + deterministic stride reservoir statistics.
pub struct StatsAccumulator {
    count: u64,
    valid: u64,
    nan_count: u64,
    inf_count: u64,
    zero_count: u64,
    min: f64,
    max: f64,
    mean: f64,
    m2: f64,
    reservoir: Vec<f64>,
    sampled: bool,
    rng_state: u64,
}

impl Default for StatsAccumulator {
    fn default() -> Self {
        Self::new(false)
    }
}

impl StatsAccumulator {
    pub fn new(sampled: bool) -> Self {
        Self {
            count: 0,
            valid: 0,
            nan_count: 0,
            inf_count: 0,
            zero_count: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            mean: 0.0,
            m2: 0.0,
            reservoir: Vec::with_capacity(1024),
            sampled,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        // SplitMix64 deterministic PRNG for reproducible reservoir sampling.
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn push(&mut self, v: f64) {
        self.count += 1;
        if v.is_nan() {
            self.nan_count += 1;
            return;
        }
        if v.is_infinite() {
            self.inf_count += 1;
            return;
        }
        self.valid += 1;
        if v == 0.0 {
            self.zero_count += 1;
        }
        if v < self.min {
            self.min = v;
        }
        if v > self.max {
            self.max = v;
        }
        let delta = v - self.mean;
        self.mean += delta / (self.valid as f64);
        let delta2 = v - self.mean;
        self.m2 += delta * delta2;

        if self.reservoir.len() < MAX_RESERVOIR {
            self.reservoir.push(v);
        } else {
            let slot = (self.next_u64() % self.valid) as usize;
            if slot < MAX_RESERVOIR {
                self.reservoir[slot] = v;
            }
        }
    }

    pub fn finish(mut self) -> NumericStats {
        if self.valid == 0 {
            return NumericStats {
                count: self.count,
                valid: 0,
                nan_count: self.nan_count,
                inf_count: self.inf_count,
                zero_count: 0,
                min: None,
                p5: None,
                median: None,
                p95: None,
                max: None,
                mean: None,
                std: None,
                sparkline: None,
                sampled: self.sampled,
            };
        }

        self.reservoir
            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p5 = percentile(&self.reservoir, 0.05);
        let median = percentile(&self.reservoir, 0.50);
        let p95 = percentile(&self.reservoir, 0.95);
        let variance = if self.valid > 1 {
            (self.m2 / (self.valid as f64)).max(0.0)
        } else {
            0.0
        };
        let sparkline = build_sparkline(&self.reservoir, 8);

        NumericStats {
            count: self.count,
            valid: self.valid,
            nan_count: self.nan_count,
            inf_count: self.inf_count,
            zero_count: self.zero_count,
            min: Some(self.min),
            p5: Some(p5),
            median: Some(median),
            p95: Some(p95),
            max: Some(self.max),
            mean: Some(self.mean),
            std: Some(variance.sqrt()),
            sparkline,
            sampled: self.sampled,
        }
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn build_sparkline(sorted: &[f64], bins: usize) -> Option<String> {
    if sorted.len() < 2 || bins == 0 {
        return None;
    }
    let lo = sorted[0];
    let hi = sorted[sorted.len() - 1];
    if (hi - lo).abs() <= f64::EPSILON {
        return Some("▄".repeat(bins));
    }
    let mut counts = vec![0u64; bins];
    let span = hi - lo;
    for &v in sorted {
        let norm = ((v - lo) / span).clamp(0.0, 1.0);
        let b = ((norm * (bins as f64)).floor() as usize).min(bins - 1);
        counts[b] += 1;
    }
    let peak = *counts.iter().max().unwrap_or(&1).max(&1) as f64;
    let s: String = counts
        .into_iter()
        .map(|c| {
            let level = ((c as f64 / peak) * 7.0).round() as usize;
            SPARK_BLOCKS[level.min(7)]
        })
        .collect();
    Some(s)
}

pub fn detect_numeric_anomalies(target: &str, stats: &NumericStats, out: &mut Vec<Anomaly>) {
    if stats.nan_count > 0 {
        out.push(Anomaly {
            severity: Severity::Warn,
            code: "has_nan".to_string(),
            target: target.to_string(),
            message: format!("{} NaN values", stats.nan_count),
        });
    }
    if stats.inf_count > 0 {
        out.push(Anomaly {
            severity: Severity::Warn,
            code: "has_inf".to_string(),
            target: target.to_string(),
            message: format!("{} Inf values", stats.inf_count),
        });
    }
    if stats.valid > 1 && stats.zero_count == stats.valid {
        out.push(Anomaly {
            severity: Severity::Warn,
            code: "all_zero".to_string(),
            target: target.to_string(),
            message: format!("all {} values are zero", stats.valid),
        });
    } else if let (Some(lo), Some(hi)) = (stats.min, stats.max) {
        if stats.valid > 1 && (hi - lo).abs() <= f64::EPSILON {
            out.push(Anomaly {
                severity: Severity::Warn,
                code: "constant".to_string(),
                target: target.to_string(),
                message: format!("constant value ({lo:.6})"),
            });
        }
    }
}

/// Decode a raw little/big-endian typed slice into f64 values using stride sampling if needed.
pub fn stats_from_raw_bytes(
    bytes: &[u8],
    dtype: &str,
    big_endian: bool,
    max_elements: usize,
) -> Option<NumericStats> {
    let elem_size = dtype_byte_size(dtype)?;
    if elem_size == 0 || bytes.len() < elem_size {
        return None;
    }
    let total = bytes.len() / elem_size;
    let stride = if max_elements > 0 && total > max_elements {
        (total / max_elements).max(1)
    } else {
        1
    };
    let mut acc = StatsAccumulator::new(stride > 1);
    let mut idx = 0usize;
    while idx < total {
        let off = idx * elem_size;
        if let Some(v) = decode_scalar(&bytes[off..off + elem_size], dtype, big_endian) {
            acc.push(v);
        }
        idx += stride;
    }
    Some(acc.finish())
}

pub fn decode_values_from_raw_bytes(
    bytes: &[u8],
    dtype: &str,
    big_endian: bool,
    limit: usize,
) -> Option<Vec<f64>> {
    let elem_size = dtype_byte_size(dtype)?;
    if elem_size == 0 {
        return None;
    }
    let total = bytes.len() / elem_size;
    let n = if limit > 0 { total.min(limit) } else { total };
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let off = idx * elem_size;
        out.push(decode_scalar(
            &bytes[off..off + elem_size],
            dtype,
            big_endian,
        )?);
    }
    Some(out)
}

pub fn dtype_byte_size(dtype: &str) -> Option<usize> {
    match dtype {
        "bool" | "i8" | "u8" | "f8_e4m3" | "f8_e5m2" => Some(1),
        "i16" | "u16" | "f16" | "bf16" => Some(2),
        "i32" | "u32" | "f32" => Some(4),
        "i64" | "u64" | "f64" => Some(8),
        _ => None,
    }
}

#[inline]
fn decode_f8_e4m3fn(byte: u8) -> f64 {
    let sign = if (byte & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f64::NAN;
    }
    if exp == 0 {
        sign * (mant as f64 / 8.0) * 2.0_f64.powi(-6)
    } else {
        sign * (1.0 + mant as f64 / 8.0) * 2.0_f64.powi(exp as i32 - 7)
    }
}

#[inline]
fn decode_f8_e5m2(byte: u8) -> f64 {
    let sign = if (byte & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (byte >> 2) & 0x1F;
    let mant = byte & 0x03;
    if exp == 0x1F {
        return if mant == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        };
    }
    if exp == 0 {
        sign * (mant as f64 / 4.0) * 2.0_f64.powi(-14)
    } else {
        sign * (1.0 + mant as f64 / 4.0) * 2.0_f64.powi(exp as i32 - 15)
    }
}

#[inline]
pub fn decode_scalar(b: &[u8], dtype: &str, big_endian: bool) -> Option<f64> {
    match dtype {
        "bool" => Some(if b[0] != 0 { 1.0 } else { 0.0 }),
        "i8" => Some((b[0] as i8) as f64),
        "u8" => Some(b[0] as f64),
        "f8_e4m3" => Some(decode_f8_e4m3fn(b[0])),
        "f8_e5m2" => Some(decode_f8_e5m2(b[0])),
        "i16" => {
            let arr = [b[0], b[1]];
            Some(if big_endian {
                i16::from_be_bytes(arr)
            } else {
                i16::from_le_bytes(arr)
            } as f64)
        }
        "u16" => {
            let arr = [b[0], b[1]];
            Some(if big_endian {
                u16::from_be_bytes(arr)
            } else {
                u16::from_le_bytes(arr)
            } as f64)
        }
        "f16" => {
            let arr = [b[0], b[1]];
            let bits = if big_endian {
                u16::from_be_bytes(arr)
            } else {
                u16::from_le_bytes(arr)
            };
            Some(half::f16::from_bits(bits).to_f64())
        }
        "bf16" => {
            let arr = [b[0], b[1]];
            let bits = if big_endian {
                u16::from_be_bytes(arr)
            } else {
                u16::from_le_bytes(arr)
            };
            Some(half::bf16::from_bits(bits).to_f64())
        }
        "i32" => {
            let arr = [b[0], b[1], b[2], b[3]];
            Some(if big_endian {
                i32::from_be_bytes(arr)
            } else {
                i32::from_le_bytes(arr)
            } as f64)
        }
        "u32" => {
            let arr = [b[0], b[1], b[2], b[3]];
            Some(if big_endian {
                u32::from_be_bytes(arr)
            } else {
                u32::from_le_bytes(arr)
            } as f64)
        }
        "f32" => {
            let arr = [b[0], b[1], b[2], b[3]];
            Some(if big_endian {
                f32::from_be_bytes(arr)
            } else {
                f32::from_le_bytes(arr)
            } as f64)
        }
        "i64" => {
            let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
            Some(if big_endian {
                i64::from_be_bytes(arr)
            } else {
                i64::from_le_bytes(arr)
            } as f64)
        }
        "u64" => {
            let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
            Some(if big_endian {
                u64::from_be_bytes(arr)
            } else {
                u64::from_le_bytes(arr)
            } as f64)
        }
        "f64" => {
            let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
            Some(if big_endian {
                f64::from_be_bytes(arr)
            } else {
                f64::from_le_bytes(arr)
            })
        }
        _ => None,
    }
}
