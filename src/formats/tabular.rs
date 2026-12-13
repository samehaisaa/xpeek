use crate::formats::InspectOptions;
use crate::ir::{truncate_head, Anomaly, ArtifactPayload, ColumnInfo, InspectReport};
use crate::stats::{detect_numeric_anomalies, StatsAccumulator};
use globset::Glob;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

const MAX_SCAN_ROWS: u64 = 100_000;
const MAX_UNIQUE_TRACK: usize = 512;

struct ColTracker {
    name: String,
    nulls: u64,
    non_nulls: u64,
    int_ok: u64,
    float_ok: u64,
    bool_ok: u64,
    stats: StatsAccumulator,
    counts: HashMap<String, u64>,
    counts_overflow: bool,
}

impl ColTracker {
    fn new(name: String) -> Self {
        Self {
            name,
            nulls: 0,
            non_nulls: 0,
            int_ok: 0,
            float_ok: 0,
            bool_ok: 0,
            stats: StatsAccumulator::new(false),
            counts: HashMap::new(),
            counts_overflow: false,
        }
    }

    fn push_str(&mut self, raw: &str) {
        let s = raw.trim();
        if s.is_empty()
            || s.eq_ignore_ascii_case("null")
            || s.eq_ignore_ascii_case("none")
            || s.eq_ignore_ascii_case("na")
            || s.eq_ignore_ascii_case("n/a")
        {
            self.nulls += 1;
            return;
        }
        self.non_nulls += 1;
        if s.eq_ignore_ascii_case("nan") {
            self.float_ok += 1;
            self.stats.push(f64::NAN);
            return;
        }
        if s.eq_ignore_ascii_case("inf")
            || s.eq_ignore_ascii_case("+inf")
            || s.eq_ignore_ascii_case("-inf")
        {
            self.float_ok += 1;
            self.stats.push(if s.starts_with('-') {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
            return;
        }
        if s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("false") {
            self.bool_ok += 1;
        }
        if let Ok(iv) = s.parse::<i64>() {
            self.int_ok += 1;
            self.float_ok += 1;
            self.stats.push(iv as f64);
        } else if let Ok(fv) = s.parse::<f64>() {
            self.float_ok += 1;
            self.stats.push(fv);
        }
        if !self.counts_overflow {
            if self.counts.len() < MAX_UNIQUE_TRACK || self.counts.contains_key(s) {
                *self.counts.entry(s.to_string()).or_insert(0) += 1;
            } else {
                self.counts_overflow = true;
            }
        }
    }

    fn finish(self, with_stats: bool, anomalies: &mut Vec<Anomaly>) -> ColumnInfo {
        let dtype = if self.non_nulls == 0 {
            "null"
        } else if self.int_ok == self.non_nulls {
            "int64"
        } else if self.float_ok == self.non_nulls {
            "float64"
        } else if self.bool_ok == self.non_nulls {
            "bool"
        } else {
            "utf8"
        }
        .to_string();

        let is_numeric = dtype == "int64" || dtype == "float64";
        let stats = if is_numeric && (with_stats || self.non_nulls > 0) {
            let s = self.stats.finish();
            detect_numeric_anomalies(&self.name, &s, anomalies);
            if with_stats || s.nan_count > 0 || s.inf_count > 0 {
                Some(s)
            } else {
                None
            }
        } else {
            None
        };

        let unique_sample = if !self.counts_overflow {
            Some(self.counts.len() as u64)
        } else {
            None
        };
        let mut top_values: Vec<(String, u64)> = if !is_numeric && !self.counts_overflow {
            let mut pairs: Vec<(String, u64)> = self.counts.into_iter().collect();
            pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(3);
            pairs
        } else {
            Vec::new()
        };
        for (val, _) in &mut top_values {
            *val = truncate_head(val, 24);
        }

        ColumnInfo {
            name: self.name,
            dtype,
            null_count: self.nulls,
            unique_sample,
            stats,
            top_values,
        }
    }
}

pub fn inspect_delimited(
    path: &Path,
    delimiter: u8,
    fmt_label: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();

    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .from_reader(BufReader::new(file));

    let headers: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("failed to read {fmt_label} header: {e}"))?
        .iter()
        .enumerate()
        .map(|(i, h)| {
            if h.trim().is_empty() {
                format!("col_{i}")
            } else {
                h.to_string()
            }
        })
        .collect();

    let mut trackers: Vec<ColTracker> = headers.iter().cloned().map(ColTracker::new).collect();
    let mut rows = 0u64;
    let mut rows_exact = true;
    let mut sample_rows = Vec::new();

    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("{fmt_label} parse error at row {}: {e}", rows + 1))?;
        if rows >= MAX_SCAN_ROWS {
            rows_exact = false;
            break;
        }
        rows += 1;
        if sample_rows.len() < opts.sample_rows {
            let row_vals: Vec<String> = (0..headers.len())
                .map(|i| clip_cell(rec.get(i).unwrap_or("")))
                .collect();
            sample_rows.push(row_vals);
        }
        for (i, tr) in trackers.iter_mut().enumerate() {
            tr.push_str(rec.get(i).unwrap_or(""));
        }
    }

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut anomalies = Vec::new();
    let mut columns: Vec<ColumnInfo> = trackers
        .into_iter()
        .filter(|tr| {
            matcher
                .as_ref()
                .map(|m| m.is_match(&tr.name))
                .unwrap_or(true)
        })
        .map(|tr| tr.finish(opts.with_stats, &mut anomalies))
        .collect();

    if opts.limit > 0 && columns.len() > opts.limit {
        columns.truncate(opts.limit);
    }

    Ok(InspectReport {
        path: path.display().to_string(),
        format: fmt_label.to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Table {
            rows,
            rows_exact,
            cols: headers.len(),
            metadata: BTreeMap::new(),
            columns,
            sample_rows,
        },
        anomalies,
        next_hints: vec![
            format!("xpeek stats {}", path.display()),
            format!("xpeek slice {} --head 5", path.display()),
        ],
    })
}

pub fn inspect_jsonl(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    let reader = BufReader::new(file);

    let mut key_order: Vec<String> = Vec::new();
    let mut trackers: HashMap<String, ColTracker> = HashMap::new();
    let mut rows = 0u64;
    let mut rows_exact = true;

    for line in reader.lines() {
        let line = line.map_err(|e| format!("jsonl read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if rows >= MAX_SCAN_ROWS {
            rows_exact = false;
            break;
        }
        let val: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("jsonl parse error at line {}: {e}", rows + 1))?;
        rows += 1;
        if let Some(obj) = val.as_object() {
            for k in obj.keys() {
                if !trackers.contains_key(k) {
                    key_order.push(k.clone());
                    let mut tr = ColTracker::new(k.clone());
                    tr.nulls = rows - 1;
                    trackers.insert(k.clone(), tr);
                }
            }
            for k in &key_order {
                let tr = trackers.get_mut(k).unwrap();
                match obj.get(k) {
                    None | Some(Value::Null) => tr.push_str(""),
                    Some(Value::String(s)) => tr.push_str(s),
                    Some(Value::Number(n)) => tr.push_str(&n.to_string()),
                    Some(Value::Bool(b)) => tr.push_str(if *b { "true" } else { "false" }),
                    Some(other) => tr.push_str(&clip_cell(&other.to_string())),
                }
            }
        }
    }

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut anomalies = Vec::new();
    let total_cols = key_order.len();
    let mut columns = Vec::new();
    for k in key_order {
        if let Some(m) = &matcher {
            if !m.is_match(&k) {
                continue;
            }
        }
        if let Some(tr) = trackers.remove(&k) {
            columns.push(tr.finish(opts.with_stats, &mut anomalies));
        }
    }
    if opts.limit > 0 && columns.len() > opts.limit {
        columns.truncate(opts.limit);
    }

    Ok(InspectReport {
        path: path.display().to_string(),
        format: "jsonl".to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Table {
            rows,
            rows_exact,
            cols: total_cols,
            metadata: BTreeMap::new(),
            columns,
            sample_rows: Vec::new(),
        },
        anomalies,
        next_hints: vec![
            format!("xpeek stats {}", path.display()),
            format!("xpeek slice {} --head 5", path.display()),
        ],
    })
}

pub fn slice_delimited(
    path: &Path,
    delimiter: u8,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .from_reader(BufReader::new(file));
    let headers: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("header error: {e}"))?
        .iter()
        .map(|s| s.to_string())
        .collect();

    let col_indices: Vec<usize> = match selector {
        Some(sel) => {
            let wanted: Vec<&str> = sel.split(',').map(|s| s.trim()).collect();
            let mut idx = Vec::new();
            for w in wanted {
                let pos = headers
                    .iter()
                    .position(|h| h == w)
                    .ok_or_else(|| format!("column '{w}' not found"))?;
                idx.push(pos);
            }
            idx
        }
        None => (0..headers.len().min(12)).collect(),
    };

    let mut lines = Vec::new();
    let header_line: Vec<String> = col_indices.iter().map(|&i| headers[i].clone()).collect();
    lines.push(header_line.join("\t"));

    for rec in rdr.records().take(head) {
        let rec = rec.map_err(|e| format!("parse error: {e}"))?;
        let vals: Vec<String> = col_indices
            .iter()
            .map(|&i| clip_cell(rec.get(i).unwrap_or("")))
            .collect();
        lines.push(vals.join("\t"));
    }
    Ok(lines.join("\n"))
}

pub fn slice_jsonl(path: &Path, _selector: Option<&str>, head: usize) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines().take(head) {
        let line = line.map_err(|e| format!("read error: {e}"))?;
        out.push(truncate_head(&line, 240));
    }
    Ok(out.join("\n"))
}

fn clip_cell(s: &str) -> String {
    truncate_head(s, 48)
}
