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
    pub kv_bytes_per_tok_fp16: Option<u64>,
    pub vram_line: String,
    pub gpu_fit: String,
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
    pub nan_a: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nan_b: Option<u64>,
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
