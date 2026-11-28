use crate::formats::{
    detect_format, inspect_path, load_named_tensors, FileFormat, InspectOptions, NamedTensorData,
};
use crate::ir::{ArtifactPayload, DiffReport, TensorDiffEntry};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DiffOptions {
    pub atol: Option<f64>,
    pub rtol: Option<f64>,
    pub max_elements: usize,
    pub limit: usize,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            atol: None,
            rtol: None,
            max_elements: 250_000,
            limit: 40,
        }
    }
}

pub fn diff_paths(path_a: &Path, path_b: &Path, opts: &DiffOptions) -> Result<DiffReport, String> {
    let start = Instant::now();
    let fmt_a = detect_format(path_a)?;
    let fmt_b = detect_format(path_b)?;

    let is_table_a = matches!(
        fmt_a,
        FileFormat::Parquet
            | FileFormat::ArrowIpc
            | FileFormat::Csv
            | FileFormat::Tsv
            | FileFormat::Jsonl
    );
    let is_table_b = matches!(
        fmt_b,
        FileFormat::Parquet
            | FileFormat::ArrowIpc
            | FileFormat::Csv
            | FileFormat::Tsv
            | FileFormat::Jsonl
    );

    let mut report = if is_table_a && is_table_b {
        diff_tables(path_a, path_b, opts)?
    } else if !is_table_a && !is_table_b {
        diff_tensors(path_a, path_b, opts)?
    } else {
        return Err(format!(
            "cannot diff table ({:?}) against tensor artifact ({:?})",
            fmt_a, fmt_b
        ));
    };

    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(report)
}

fn diff_tensors(path_a: &Path, path_b: &Path, opts: &DiffOptions) -> Result<DiffReport, String> {
    let (fmt_a, list_a) = load_named_tensors(path_a, opts.max_elements)?;
    let (fmt_b, list_b) = load_named_tensors(path_b, opts.max_elements)?;

    let map_a: BTreeMap<String, NamedTensorData> =
        list_a.into_iter().map(|t| (t.name.clone(), t)).collect();
    let map_b: BTreeMap<String, NamedTensorData> =
        list_b.into_iter().map(|t| (t.name.clone(), t)).collect();

    let keys_a: BTreeSet<&String> = map_a.keys().collect();
    let keys_b: BTreeSet<&String> = map_b.keys().collect();
    let added: Vec<String> = keys_b.difference(&keys_a).map(|s| (*s).clone()).collect();
    let removed: Vec<String> = keys_a.difference(&keys_b).map(|s| (*s).clone()).collect();

    let mut identical_schema = added.is_empty() && removed.is_empty();
    let mut passed = identical_schema;
    let mut entries = Vec::new();

    for name in keys_a.intersection(&keys_b) {
        let ta = &map_a[*name];
        let tb = &map_b[*name];
        let (shape_a, dtype_a, vals_a) = (&ta.shape, &ta.dtype, &ta.values);
        let (shape_b, dtype_b, vals_b) = (&tb.shape, &tb.dtype, &tb.values);
        let shape_eq = shape_a == shape_b;
        let dtype_eq = dtype_a == dtype_b;
        if !shape_eq || !dtype_eq {
            identical_schema = false;
        }

        let (status, max_abs, max_rel, cosine_sim, nan_a, nan_b) = if !shape_eq {
            passed = false;
            ("shape_mismatch".to_string(), None, None, None, None, None)
        } else if let (Some(va), Some(vb)) = (vals_a, vals_b) {
            let (ma, mr, cos, na, nb) = compare_vectors(va, vb);
            let mut ok = true;
            if nb > na {
                ok = false;
            }
            if let Some(atol) = opts.atol {
                if ma > atol {
                    ok = false;
                }
            }
            if let Some(rtol) = opts.rtol {
                if mr > rtol {
                    ok = false;
                }
            }
            if !ok {
                passed = false;
            }
            let st = if !ok {
                "fail"
            } else if ma == 0.0 && na == nb && dtype_eq {
                "exact"
            } else {
                "changed"
            };
            (st.to_string(), Some(ma), Some(mr), cos, Some(na), Some(nb))
        } else {
            let st = if dtype_eq {
                "schema_match"
            } else {
                "dtype_changed"
            };
            (st.to_string(), None, None, None, None, None)
        };

        if opts.limit == 0 || entries.len() < opts.limit {
            entries.push(TensorDiffEntry {
                name: (*name).clone(),
                status,
                shape_a: Some(shape_a.clone()),
                shape_b: Some(shape_b.clone()),
                dtype_a: Some(dtype_a.clone()),
                dtype_b: Some(dtype_b.clone()),
                max_abs,
                max_rel,
                cosine_sim,
                nan_a,
                nan_b,
            });
        }
    }

    Ok(DiffReport {
        path_a: path_a.display().to_string(),
        path_b: path_b.display().to_string(),
        format_a: fmt_a,
        format_b: fmt_b,
        elapsed_ms: 0.0,
        identical_schema,
        passed,
        added,
        removed,
        entries,
        notes: Vec::new(),
    })
}

fn diff_tables(path_a: &Path, path_b: &Path, opts: &DiffOptions) -> Result<DiffReport, String> {
    let iopts = InspectOptions {
        with_stats: true,
        limit: 0,
        ..Default::default()
    };
    let ra = inspect_path(path_a, &iopts)?;
    let rb = inspect_path(path_b, &iopts)?;

    let (rows_a, cols_a) = match ra.payload {
        ArtifactPayload::Table { rows, columns, .. } => (rows, columns),
        _ => return Err("expected table report".to_string()),
    };
    let (rows_b, cols_b) = match rb.payload {
        ArtifactPayload::Table { rows, columns, .. } => (rows, columns),
        _ => return Err("expected table report".to_string()),
    };

    let map_a: BTreeMap<String, _> = cols_a.into_iter().map(|c| (c.name.clone(), c)).collect();
    let map_b: BTreeMap<String, _> = cols_b.into_iter().map(|c| (c.name.clone(), c)).collect();
    let keys_a: BTreeSet<&String> = map_a.keys().collect();
    let keys_b: BTreeSet<&String> = map_b.keys().collect();
    let added: Vec<String> = keys_b.difference(&keys_a).map(|s| (*s).clone()).collect();
    let removed: Vec<String> = keys_a.difference(&keys_b).map(|s| (*s).clone()).collect();

    let mut identical_schema = added.is_empty() && removed.is_empty();
    let mut passed = identical_schema;
    let mut entries = Vec::new();
    let mut notes = Vec::new();
    if rows_a != rows_b {
        notes.push(format!("row count changed: {rows_a} -> {rows_b}"));
    }

    for name in keys_a.intersection(&keys_b) {
        let ca = &map_a[*name];
        let cb = &map_b[*name];
        let dtype_eq = ca.dtype == cb.dtype;
        if !dtype_eq {
            identical_schema = false;
        }
        let nan_a = ca.stats.as_ref().map(|s| s.nan_count).unwrap_or(0);
        let nan_b = cb.stats.as_ref().map(|s| s.nan_count).unwrap_or(0);
        let mean_diff = match (
            ca.stats.as_ref().and_then(|s| s.mean),
            cb.stats.as_ref().and_then(|s| s.mean),
        ) {
            (Some(ma), Some(mb)) => Some((mb - ma).abs()),
            _ => None,
        };
        let mut ok = dtype_eq && nan_b <= nan_a;
        if let (Some(atol), Some(md)) = (opts.atol, mean_diff) {
            if md > atol {
                ok = false;
            }
        }
        if !ok {
            passed = false;
        }
        let status = if !ok {
            "fail"
        } else if mean_diff.unwrap_or(0.0) == 0.0 && ca.null_count == cb.null_count {
            "exact"
        } else {
            "changed"
        };
        if opts.limit == 0 || entries.len() < opts.limit {
            entries.push(TensorDiffEntry {
                name: (*name).clone(),
                status: status.to_string(),
                shape_a: Some(vec![rows_a]),
                shape_b: Some(vec![rows_b]),
                dtype_a: Some(ca.dtype.clone()),
                dtype_b: Some(cb.dtype.clone()),
                max_abs: mean_diff,
                max_rel: None,
                cosine_sim: None,
                nan_a: Some(nan_a),
                nan_b: Some(nan_b),
            });
        }
    }

    Ok(DiffReport {
        path_a: path_a.display().to_string(),
        path_b: path_b.display().to_string(),
        format_a: ra.format,
        format_b: rb.format,
        elapsed_ms: 0.0,
        identical_schema,
        passed,
        added,
        removed,
        entries,
        notes,
    })
}

fn compare_vectors(a: &[f64], b: &[f64]) -> (f64, f64, Option<f64>, u64, u64) {
    let n = a.len().min(b.len());
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut dot = 0.0f64;
    let mut na_sq = 0.0f64;
    let mut nb_sq = 0.0f64;
    let mut nan_a = 0u64;
    let mut nan_b = 0u64;

    for i in 0..n {
        let xa = a[i];
        let xb = b[i];
        if xa.is_nan() {
            nan_a += 1;
        }
        if xb.is_nan() {
            nan_b += 1;
        }
        if xa.is_finite() && xb.is_finite() {
            let diff = (xb - xa).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            let denom = xa.abs().max(xb.abs()).max(1e-12);
            let rel = diff / denom;
            if rel > max_rel {
                max_rel = rel;
            }
            dot += xa * xb;
            na_sq += xa * xa;
            nb_sq += xb * xb;
        }
    }
    let cos = if na_sq > 0.0 && nb_sq > 0.0 {
        Some((dot / (na_sq.sqrt() * nb_sq.sqrt())).clamp(-1.0, 1.0))
    } else {
        None
    };
    (max_abs, max_rel, cos, nan_a, nan_b)
}
