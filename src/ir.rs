use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize)]
pub struct Anomaly {
    pub severity: Severity,
    pub code: String,
    pub target: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SecurityStatus {
    Safe,
    Warn,
    Danger,
}

#[derive(Debug, Clone, Serialize)]
pub struct SecurityVerdict {
    pub status: SecurityStatus,
    pub summary: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub findings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NumericStats {
    pub count: u64,
    pub valid: u64,
    pub nan_count: u64,
    pub inf_count: u64,
    pub zero_count: u64,
    pub min: Option<f64>,
    pub p5: Option<f64>,
    pub median: Option<f64>,
    pub p95: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sparkline: Option<String>,
    pub sampled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub nbytes: u64,
    pub numel: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compression: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<NumericStats>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ColumnInfo {
    pub name: String,
    pub dtype: String,
    pub null_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unique_sample: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<NumericStats>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub top_values: Vec<(String, u64)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DirEntrySummary {
    pub name: String,
    pub format: String,
    pub size_bytes: u64,
    pub summary: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub security: Option<SecurityStatus>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorGroup {
    pub pattern: String,
    pub count: usize,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub nbytes: u64,
    pub numel: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArtifactPayload {
    TensorTree {
        tensor_count: usize,
        total_params: u64,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        dtype_counts: BTreeMap<String, usize>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        dtype_bytes: BTreeMap<String, u64>,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, String>,
        tensors: Vec<TensorInfo>,
        truncated: usize,
    },
    Table {
        rows: u64,
        rows_exact: bool,
        cols: usize,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, String>,
        columns: Vec<ColumnInfo>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        sample_rows: Vec<Vec<String>>,
    },
    Directory {
        total_files: usize,
        total_bytes: u64,
        entries: Vec<DirEntrySummary>,
        truncated: usize,
    },
    LfsPointer {
        oid: String,
        size_bytes: u64,
        resolved_local: bool,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSummary {
    pub arch: String,
    pub attention: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_ctx: Option<u64>,
    pub total_params: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_params: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_experts: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_experts: Option<u64>,
    pub weights_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_bpw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_bytes_per_tok_fp16: Option<u64>,
    pub vram_line: String,
    pub gpu_fit: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_offload_line: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_summary: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoraLayerMetric {
    pub module: String,
    pub rank: usize,
    pub frob_norm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spectral_norm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stable_rank: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_rank: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoraSummary {
    pub peft_type: String,
    pub rank: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    pub scaling: f64,
    pub use_rslora: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub target_modules: Vec<String>,
    pub pair_count: usize,
    pub dead_layers: usize,
    pub collapsed_layers: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_effective_rank: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_frob_norm: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<LoraLayerMetric>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectReport {
    pub path: String,
    pub format: String,
    pub size_bytes: u64,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub security: Option<SecurityVerdict>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_summary: Option<ModelSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_summary: Option<LoraSummary>,
    pub payload: ArtifactPayload,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub anomalies: Vec<Anomaly>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub next_hints: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorDiffEntry {
    pub name: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_a: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_b: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dtype_a: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dtype_b: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_rel: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cosine_sim: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snr_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub norm_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nan_a: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nan_b: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffGroup {
    pub pattern: String,
    pub count: usize,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_max_abs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_cosine_sim: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_snr_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_snr_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_layer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drift_curve: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffReport {
    pub path_a: String,
    pub path_b: String,
    pub format_a: String,
    pub format_b: String,
    pub elapsed_ms: f64,
    pub identical_schema: bool,
    pub passed: bool,
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub entries: Vec<TensorDiffEntry>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl InspectReport {
    pub fn exit_code(&self) -> i32 {
        if let Some(sec) = &self.security {
            if matches!(sec.status, SecurityStatus::Danger) {
                return 1;
            }
        }
        if self
            .anomalies
            .iter()
            .any(|a| matches!(a.severity, Severity::Error))
        {
            return 1;
        }
        if let Some(sec) = &self.security {
            if matches!(sec.status, SecurityStatus::Warn) {
                return 2;
            }
        }
        if !self.anomalies.is_empty() {
            return 2;
        }
        0
    }
}

pub fn truncate_head(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else if max_chars > 3 {
        let prefix: String = s.chars().take(max_chars - 3).collect();
        format!("{prefix}...")
    } else {
        s.chars().take(max_chars).collect()
    }
}

pub fn truncate_tail(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else if max_chars > 3 {
        let skip = count - (max_chars - 3);
        let suffix: String = s.chars().skip(skip).collect();
        format!("...{suffix}")
    } else {
        s.chars().take(max_chars).collect()
    }
}

pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut val = bytes as f64;
    let mut idx = 0;
    while val >= 1024.0 && idx < UNITS.len() - 1 {
        val /= 1024.0;
        idx += 1;
    }
    format!("{val:.2} {}", UNITS[idx])
}

pub fn human_count(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

pub fn format_shape(shape: &[u64]) -> String {
    let inner: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", inner.join(", "))
}

/// Split the first purely numeric path segment (`.` or `/`) into `(prefix, index, suffix)`.
fn split_numeric_segment(name: &str) -> Option<(String, u64, String)> {
    let sep = if name.contains('.') {
        '.'
    } else if name.contains('/') {
        '/'
    } else {
        return None;
    };
    let parts: Vec<&str> = name.split(sep).collect();
    for (i, seg) in parts.iter().enumerate() {
        if !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(idx) = seg.parse::<u64>() {
                let prefix = if i == 0 {
                    String::new()
                } else {
                    format!("{}{sep}", parts[..i].join(&sep.to_string()))
                };
                let suffix = if i + 1 >= parts.len() {
                    String::new()
                } else {
                    format!("{sep}{}", parts[i + 1..].join(&sep.to_string()))
                };
                return Some((prefix, idx, suffix));
            }
        }
    }
    None
}

fn format_index_range(indices: &mut Vec<u64>) -> String {
    indices.sort_unstable();
    indices.dedup();
    if indices.is_empty() {
        return "[]".to_string();
    }
    if indices.len() == 1 {
        return indices[0].to_string();
    }
    let first = indices[0];
    let last = indices[indices.len() - 1];
    let contiguous = (last - first + 1) as usize == indices.len();
    if contiguous {
        format!("[{first}..{last}]")
    } else if indices.len() <= 4 {
        let s: Vec<String> = indices.iter().map(|v| v.to_string()).collect();
        format!("[{}]", s.join(","))
    } else {
        let head: Vec<String> = indices.iter().take(3).map(|v| v.to_string()).collect();
        format!("[{},..,{last}]", head.join(","))
    }
}

/// Collapse repeated numeric-indexed tensors (e.g. `model.layers.0..31.q_proj`) sharing shape & dtype.
pub fn collapse_tensor_groups(tensors: &[TensorInfo]) -> Vec<TensorGroup> {
    type GroupKey = (String, String, Vec<u64>, String);
    struct Acc {
        prefix: String,
        suffix: String,
        indices: Vec<u64>,
        raw_names: Vec<String>,
        shape: Vec<u64>,
        dtype: String,
        nbytes: u64,
        numel: u64,
    }

    let mut order: Vec<Option<GroupKey>> = Vec::new();
    let mut grouped: BTreeMap<GroupKey, Acc> = BTreeMap::new();
    let mut singletons: Vec<TensorGroup> = Vec::new();
    let mut singleton_slots: Vec<usize> = Vec::new();

    for t in tensors {
        if let Some((prefix, idx, suffix)) = split_numeric_segment(&t.name) {
            let key: GroupKey = (
                prefix.clone(),
                suffix.clone(),
                t.shape.clone(),
                t.dtype.clone(),
            );
            if let Some(acc) = grouped.get_mut(&key) {
                acc.indices.push(idx);
                acc.raw_names.push(t.name.clone());
                acc.nbytes = acc.nbytes.saturating_add(t.nbytes);
                acc.numel = acc.numel.saturating_add(t.numel);
            } else {
                order.push(Some(key.clone()));
                grouped.insert(
                    key,
                    Acc {
                        prefix,
                        suffix,
                        indices: vec![idx],
                        raw_names: vec![t.name.clone()],
                        shape: t.shape.clone(),
                        dtype: t.dtype.clone(),
                        nbytes: t.nbytes,
                        numel: t.numel,
                    },
                );
            }
        } else {
            let slot = singletons.len();
            singletons.push(TensorGroup {
                pattern: t.name.clone(),
                count: 1,
                shape: t.shape.clone(),
                dtype: t.dtype.clone(),
                nbytes: t.nbytes,
                numel: t.numel,
            });
            order.push(None);
            singleton_slots.push(slot);
        }
    }

    let mut out = Vec::with_capacity(order.len());
    let mut s_iter = singleton_slots.into_iter();
    for item in order {
        match item {
            Some(key) => {
                if let Some(mut acc) = grouped.remove(&key) {
                    let count = acc.raw_names.len();
                    let pattern = if count == 1 {
                        acc.raw_names.pop().unwrap_or_default()
                    } else {
                        let range = format_index_range(&mut acc.indices);
                        format!("{}{range}{}", acc.prefix, acc.suffix)
                    };
                    out.push(TensorGroup {
                        pattern,
                        count,
                        shape: acc.shape,
                        dtype: acc.dtype,
                        nbytes: acc.nbytes,
                        numel: acc.numel,
                    });
                }
            }
            None => {
                if let Some(idx) = s_iter.next() {
                    out.push(singletons[idx].clone());
                }
            }
        }
    }
    out
}

fn diff_status_rank(status: &str) -> u8 {
    match status {
        "fail" | "shape_mismatch" => 3,
        "changed" | "dtype_changed" => 2,
        "exact" | "schema_match" => 1,
        _ => 0,
    }
}

fn diff_entry_drift_score(e: &TensorDiffEntry) -> f64 {
    if let Some(c) = e.cosine_sim {
        if c.is_finite() {
            return 1.0 - c;
        }
    }
    if let Some(snr) = e.snr_db {
        if snr.is_finite() {
            return 1000.0 - snr;
        }
    }
    e.max_abs.unwrap_or(0.0)
}

fn build_layer_drift_sparkline(mut points: Vec<(u64, f64)>) -> Option<String> {
    const SPARK: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if points.len() < 4 {
        return None;
    }
    points.sort_by_key(|(idx, _)| *idx);
    let bins = points.len().min(8);
    let mut bucket_vals = vec![0.0f64; bins];
    for (pos, (_, score)) in points.iter().enumerate() {
        let b = (pos * bins) / points.len();
        let b = b.min(bins - 1);
        if *score > bucket_vals[b] {
            bucket_vals[b] = *score;
        }
    }
    let lo = bucket_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = bucket_vals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let span = hi - lo;
    let s: String = bucket_vals
        .into_iter()
        .map(|v| {
            let level = if span <= 1e-12 {
                if hi > 0.0 {
                    3
                } else {
                    0
                }
            } else {
                (((v - lo) / span).clamp(0.0, 1.0) * 7.0).round() as usize
            };
            SPARK[level.min(7)]
        })
        .collect();
    Some(s)
}

/// Collapse repeated numeric-indexed diff entries (e.g. `model.layers.[0..31].self_attn.q_proj.weight`)
/// keeping the worst drift, worst cosine, worst/mean SQNR, depth sparkline, and worst layer name per group.
pub fn collapse_diff_groups(entries: &[TensorDiffEntry]) -> Vec<DiffGroup> {
    type Key = (String, String);
    struct Acc {
        prefix: String,
        suffix: String,
        indices: Vec<u64>,
        raw_names: Vec<String>,
        status: String,
        worst_max_abs: Option<f64>,
        worst_cos: Option<f64>,
        worst_snr: Option<f64>,
        snr_sum: f64,
        snr_cnt: usize,
        worst_score: f64,
        worst_layer: Option<String>,
        depth_points: Vec<(u64, f64)>,
    }

    let mut order: Vec<Option<Key>> = Vec::new();
    let mut grouped: BTreeMap<Key, Acc> = BTreeMap::new();
    let mut singletons: Vec<DiffGroup> = Vec::new();
    let mut singleton_slots: Vec<usize> = Vec::new();

    for e in entries {
        if let Some((prefix, idx, suffix)) = split_numeric_segment(&e.name) {
            let key = (prefix.clone(), suffix.clone());
            let has_numeric = e.cosine_sim.is_some() || e.snr_db.is_some() || e.max_abs.is_some();
            let score = diff_entry_drift_score(e);
            if let Some(acc) = grouped.get_mut(&key) {
                acc.indices.push(idx);
                acc.raw_names.push(e.name.clone());
                if has_numeric {
                    acc.depth_points.push((idx, score));
                }
                if diff_status_rank(&e.status) > diff_status_rank(&acc.status) {
                    acc.status = e.status.clone();
                }
                if let Some(ma) = e.max_abs {
                    acc.worst_max_abs = Some(acc.worst_max_abs.map(|c| c.max(ma)).unwrap_or(ma));
                }
                if let Some(cos) = e.cosine_sim {
                    acc.worst_cos = Some(acc.worst_cos.map(|c| c.min(cos)).unwrap_or(cos));
                }
                if let Some(snr) = e.snr_db {
                    if snr.is_finite() {
                        acc.worst_snr = Some(acc.worst_snr.map(|c| c.min(snr)).unwrap_or(snr));
                        acc.snr_sum += snr;
                        acc.snr_cnt += 1;
                    }
                }
                if score > acc.worst_score || acc.worst_layer.is_none() {
                    acc.worst_score = score;
                    acc.worst_layer = Some(e.name.clone());
                }
            } else {
                let snr_finite = e.snr_db.filter(|v| v.is_finite());
                let mut depth_points = Vec::new();
                if has_numeric {
                    depth_points.push((idx, score));
                }
                order.push(Some(key.clone()));
                grouped.insert(
                    key,
                    Acc {
                        prefix,
                        suffix,
                        indices: vec![idx],
                        raw_names: vec![e.name.clone()],
                        status: e.status.clone(),
                        worst_max_abs: e.max_abs,
                        worst_cos: e.cosine_sim,
                        worst_snr: snr_finite,
                        snr_sum: snr_finite.unwrap_or(0.0),
                        snr_cnt: usize::from(snr_finite.is_some()),
                        worst_score: score,
                        worst_layer: Some(e.name.clone()),
                        depth_points,
                    },
                );
            }
        } else {
            let slot = singletons.len();
            let snr_finite = e.snr_db.filter(|v| v.is_finite());
            singletons.push(DiffGroup {
                pattern: e.name.clone(),
                count: 1,
                status: e.status.clone(),
                worst_max_abs: e.max_abs,
                worst_cosine_sim: e.cosine_sim,
                worst_snr_db: snr_finite,
                mean_snr_db: snr_finite,
                worst_layer: None,
                drift_curve: None,
            });
            order.push(None);
            singleton_slots.push(slot);
        }
    }

    let mut out = Vec::with_capacity(order.len());
    let mut s_iter = singleton_slots.into_iter();
    for item in order {
        match item {
            Some(key) => {
                if let Some(mut acc) = grouped.remove(&key) {
                    let count = acc.raw_names.len();
                    let pattern = if count == 1 {
                        acc.raw_names.pop().unwrap_or_default()
                    } else {
                        let range = format_index_range(&mut acc.indices);
                        format!("{}{range}{}", acc.prefix, acc.suffix)
                    };
                    let mean_snr_db = if acc.snr_cnt > 0 {
                        Some(acc.snr_sum / acc.snr_cnt as f64)
                    } else {
                        None
                    };
                    let drift_curve = build_layer_drift_sparkline(acc.depth_points);
                    out.push(DiffGroup {
                        pattern,
                        count,
                        status: acc.status,
                        worst_max_abs: acc.worst_max_abs,
                        worst_cosine_sim: acc.worst_cos,
                        worst_snr_db: acc.worst_snr,
                        mean_snr_db,
                        worst_layer: if count > 1 { acc.worst_layer } else { None },
                        drift_curve,
                    });
                }
            }
            None => {
                if let Some(idx) = s_iter.next() {
                    out.push(singletons[idx].clone());
                }
            }
        }
    }
    out
}
