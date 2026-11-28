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
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArtifactPayload {
    TensorTree {
        tensor_count: usize,
        total_params: u64,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        dtype_counts: BTreeMap<String, usize>,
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
    LfsPointer {
        oid: String,
        size_bytes: u64,
        resolved_local: bool,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectReport {
    pub path: String,
    pub format: String,
    pub size_bytes: u64,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub security: Option<SecurityVerdict>,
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
