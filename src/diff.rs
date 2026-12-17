use crate::formats::gguf::{read_gguf_arch_meta, GgufArchMeta};
use crate::formats::name_align::{
    canonical_tensor_name, gguf_shape_to_hf, is_gguf_format, unpermute_gguf_rope_qk,
    RopeUnpermuteResult,
};
use crate::formats::{
    detect_format, inspect_path, load_named_tensors_filtered, resolve_diff_target_path,
    resolve_maybe_lfs, FileFormat, InspectOptions, NamedTensorData,
};
use crate::ir::{ArtifactPayload, DiffReport, TensorDiffEntry};
use crate::remote::RemoteDiffLoadOpts;
use globset::Glob;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiffSort {
    #[default]
    Drift,
    Abs,
    Cos,
    Snr,
    Name,
}

impl DiffSort {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "drift" => Ok(Self::Drift),
            "abs" | "max_abs" => Ok(Self::Abs),
            "cos" | "cosine" => Ok(Self::Cos),
            "snr" | "sqnr" => Ok(Self::Snr),
            "name" => Ok(Self::Name),
            other => Err(format!(
                "invalid diff sort '{other}' (expected: drift, abs, cos, snr, name)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiffOptions {
    pub atol: Option<f64>,
    pub rtol: Option<f64>,
    pub max_elements: usize,
    pub limit: usize,
    pub offline: bool,
    pub remote_budget_mb: u64,
    pub filter: Option<String>,
    pub sort: DiffSort,
    pub align_names: Option<bool>,
    pub values: bool,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            atol: None,
            rtol: None,
            max_elements: 250_000,
            limit: 40,
            offline: false,
            remote_budget_mb: 24,
            filter: None,
            sort: DiffSort::Drift,
            align_names: None,
            values: false,
        }
    }
}

fn is_table_format(fmt: FileFormat) -> bool {
    matches!(
        fmt,
        FileFormat::Parquet
            | FileFormat::ArrowIpc
            | FileFormat::Csv
            | FileFormat::Tsv
            | FileFormat::Jsonl
    )
}

pub fn diff_paths(path_a: &Path, path_b: &Path, opts: &DiffOptions) -> Result<DiffReport, String> {
    let start = Instant::now();
    let raw_a = path_a.to_string_lossy();
    let raw_b = path_b.to_string_lossy();
    let remote_a = crate::remote::is_remote_str(&raw_a);
    let remote_b = crate::remote::is_remote_str(&raw_b);

    let is_table_a = if remote_a {
        crate::remote::is_remote_parquet(&raw_a)
    } else {
        let resolved_a = resolve_diff_target_path(path_a)?;
        is_table_format(detect_format(&resolved_a)?)
    };
    let is_table_b = if remote_b {
        crate::remote::is_remote_parquet(&raw_b)
    } else {
        let resolved_b = resolve_diff_target_path(path_b)?;
        is_table_format(detect_format(&resolved_b)?)
    };

    let mut report = if is_table_a && is_table_b {
        diff_tables(path_a, path_b, opts, remote_a || remote_b)?
    } else if !is_table_a && !is_table_b {
        diff_tensors(path_a, path_b, opts)?
    } else {
        return Err("cannot diff table artifact against tensor artifact".to_string());
    };

    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(report)
}

fn local_is_gguf(path: &Path) -> bool {
    let Ok(resolved) = resolve_diff_target_path(path) else {
        return false;
    };
    let (actual, _) = resolve_maybe_lfs(&resolved);
    matches!(
        detect_format(&actual).or_else(|_| detect_format(&resolved)),
        Ok(FileFormat::Gguf)
    )
}

fn local_gguf_meta(path: &Path) -> Option<GgufArchMeta> {
    let resolved = resolve_diff_target_path(path).ok()?;
    let (actual, _) = resolve_maybe_lfs(&resolved);
    read_gguf_arch_meta(&actual)
}

fn local_hf_template_meta(path: &Path) -> Option<GgufArchMeta> {
    let resolved = resolve_diff_target_path(path).ok()?;
    let info = crate::model_meta::load_sibling_chat_template(&resolved)?;
    let meta = GgufArchMeta {
        arch: None,
        head_count: None,
        head_count_kv: None,
        chat_template_sha256: info
            .raw_template
            .as_deref()
            .map(crate::model_meta::hash_chat_template),
        bos_token_id: info.bos_token_id,
        eos_token_id: info.eos_token_id,
    };
    if meta.chat_template_sha256.is_some()
        || meta.bos_token_id.is_some()
        || meta.eos_token_id.is_some()
    {
        Some(meta)
    } else {
        None
    }
}

fn token_id_matches(a: Option<&str>, b: Option<&str>, strict_both_present: bool) -> bool {
    match (a, b) {
        (Some(sa), Some(sb)) => {
            if sa == sb {
                true
            } else if sa.contains(',') && !sb.contains(',') {
                sa.split(',').any(|x| x == sb)
            } else if sb.contains(',') && !sa.contains(',') {
                sb.split(',').any(|x| x == sa)
            } else {
                false
            }
        }
        (None, None) => true,
        _ => !strict_both_present,
    }
}

fn diff_tensors(path_a: &Path, path_b: &Path, opts: &DiffOptions) -> Result<DiffReport, String> {
    let mut notes = Vec::new();
    let raw_a = path_a.to_string_lossy();
    let raw_b = path_b.to_string_lossy();
    let remote_a = crate::remote::is_remote_str(&raw_a);
    let remote_b = crate::remote::is_remote_str(&raw_b);

    let pre_gguf_a = !remote_a && local_is_gguf(path_a);
    let pre_gguf_b = !remote_b && local_is_gguf(path_b);
    let local_cross_gguf = !remote_a && !remote_b && (pre_gguf_a ^ pre_gguf_b);
    // For local GGUF <-> HF comparisons using the default 250k cap, ensure at least 524,288
    // elements are decoded so 1 full Llama/Qwen attention head (e.g. 128 x 4096) unpermutes cleanly.
    let local_load_max = if local_cross_gguf && opts.max_elements == 250_000 {
        524_288
    } else {
        opts.max_elements
    };

    let remote_opts = RemoteDiffLoadOpts {
        offline: opts.offline,
        remote_budget_mb: opts.remote_budget_mb,
        filter: opts.filter.clone(),
        fetch_values: opts.values,
        max_elements: opts.max_elements,
    };

    type LoadedDiffSide = (
        String,
        Vec<NamedTensorData>,
        Option<GgufArchMeta>,
        Option<String>,
    );
    let filter_ref = opts.filter.as_deref();
    let (res_a, res_b) = std::thread::scope(|s| {
        let ha = s.spawn(|| -> Result<LoadedDiffSide, String> {
            if remote_a {
                let (f, t, n, m) =
                    crate::remote::load_remote_named_tensors_opts(&raw_a, &remote_opts)?;
                Ok((f, t, m, Some(format!("side A: {n}"))))
            } else {
                let m = if pre_gguf_a {
                    local_gguf_meta(path_a)
                } else {
                    local_hf_template_meta(path_a)
                };
                let (f, t) = load_named_tensors_filtered(path_a, local_load_max, filter_ref)?;
                Ok((f, t, m, None))
            }
        });
        let hb = s.spawn(|| -> Result<LoadedDiffSide, String> {
            if remote_b {
                let (f, t, n, m) =
                    crate::remote::load_remote_named_tensors_opts(&raw_b, &remote_opts)?;
                Ok((f, t, m, Some(format!("side B: {n}"))))
            } else {
                let m = if pre_gguf_b {
                    local_gguf_meta(path_b)
                } else {
                    local_hf_template_meta(path_b)
                };
                let (f, t) = load_named_tensors_filtered(path_b, local_load_max, filter_ref)?;
                Ok((f, t, m, None))
            }
        });
        (
            ha.join()
                .unwrap_or_else(|_| Err("diff side A loader panicked".to_string())),
            hb.join()
                .unwrap_or_else(|_| Err("diff side B loader panicked".to_string())),
        )
    });
    let (fmt_a, list_a, meta_a, note_a) = res_a?;
    let (fmt_b, list_b, meta_b, note_b) = res_b?;
    if let Some(n) = note_a {
        notes.push(n);
    }
    if let Some(n) = note_b {
        notes.push(n);
    }

    let is_gguf_a = is_gguf_format(&fmt_a);
    let is_gguf_b = is_gguf_format(&fmt_b);
    let both_gguf = is_gguf_a && is_gguf_b;
    if let (Some(ma), Some(mb)) = (&meta_a, &meta_b) {
        if ma.chat_template_sha256.is_some() || mb.chat_template_sha256.is_some() {
            if ma.chat_template_sha256 != mb.chat_template_sha256 {
                notes.push(format!(
                    "chat_template changed: {} -> {}",
                    ma.chat_template_sha256
                        .as_deref()
                        .map(|h| format!("sha256:{h}"))
                        .unwrap_or_else(|| "none".to_string()),
                    mb.chat_template_sha256
                        .as_deref()
                        .map(|h| format!("sha256:{h}"))
                        .unwrap_or_else(|| "none".to_string()),
                ));
            } else if let Some(h) = &ma.chat_template_sha256 {
                notes.push(format!("chat_template identical (sha256:{h})"));
            }
        }
        let has_tok_a = ma.bos_token_id.is_some() || ma.eos_token_id.is_some();
        let has_tok_b = mb.bos_token_id.is_some() || mb.eos_token_id.is_some();
        if has_tok_a
            && has_tok_b
            && (!token_id_matches(
                ma.bos_token_id.as_deref(),
                mb.bos_token_id.as_deref(),
                both_gguf,
            ) || !token_id_matches(
                ma.eos_token_id.as_deref(),
                mb.eos_token_id.as_deref(),
                both_gguf,
            ))
        {
            notes.push(format!(
                "special token IDs changed: bos={}/eos={} -> bos={}/eos={}",
                ma.bos_token_id.as_deref().unwrap_or("-"),
                ma.eos_token_id.as_deref().unwrap_or("-"),
                mb.bos_token_id.as_deref().unwrap_or("-"),
                mb.eos_token_id.as_deref().unwrap_or("-"),
            ));
        }
    }
    let cross_gguf = is_gguf_a ^ is_gguf_b;
    let align_active = opts.align_names.unwrap_or(cross_gguf);
    if align_active {
        if cross_gguf {
            notes.push("aligned HF <-> GGUF tensor names and GGML shapes".to_string());
        } else {
            notes.push("canonical tensor name alignment enabled".to_string());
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

    let mut map_a: BTreeMap<String, NamedTensorData> = BTreeMap::new();
    for mut t in list_a {
        let key = if align_active {
            canonical_tensor_name(&t.name)
        } else {
            t.name.clone()
        };
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) && !m.is_match(&key) {
                continue;
            }
        }
        if align_active && cross_gguf && is_gguf_a {
            t.shape = gguf_shape_to_hf(&t.shape);
        }
        map_a.insert(key, t);
    }

    let mut map_b: BTreeMap<String, NamedTensorData> = BTreeMap::new();
    for mut t in list_b {
        let key = if align_active {
            canonical_tensor_name(&t.name)
        } else {
            t.name.clone()
        };
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) && !m.is_match(&key) {
                continue;
            }
        }
        if align_active && cross_gguf && is_gguf_b {
            t.shape = gguf_shape_to_hf(&t.shape);
        }
        map_b.insert(key, t);
    }

    let keys_a: BTreeSet<&String> = map_a.keys().collect();
    let keys_b: BTreeSet<&String> = map_b.keys().collect();
    let added: Vec<String> = keys_b.difference(&keys_a).map(|s| (*s).clone()).collect();
    let removed: Vec<String> = keys_a.difference(&keys_b).map(|s| (*s).clone()).collect();

    let mut identical_schema = added.is_empty() && removed.is_empty();
    let mut passed = identical_schema;
    let mut entries = Vec::new();
    let mut rope_unpermuted = 0usize;
    let mut rope_skip_notes = 0usize;

    for name in keys_a.intersection(&keys_b) {
        let ta = &map_a[*name];
        let tb = &map_b[*name];
        let shape_a = &ta.shape;
        let shape_b = &tb.shape;
        let dtype_a = &ta.dtype;
        let dtype_b = &tb.dtype;
        let shape_eq = shape_a == shape_b;
        let dtype_eq = dtype_a == dtype_b;
        if !shape_eq || !dtype_eq {
            identical_schema = false;
        }

        let metrics = if !shape_eq {
            passed = false;
            None
        } else if let (Some(va_raw), Some(vb_raw)) = (&ta.values, &tb.values) {
            let mut va_owned: Option<Vec<f64>> = None;
            let mut vb_owned: Option<Vec<f64>> = None;

            if align_active && cross_gguf {
                if is_gguf_a {
                    match unpermute_gguf_rope_qk(name, shape_a, va_raw, meta_a.as_ref()) {
                        RopeUnpermuteResult::Unpermuted(v) => {
                            rope_unpermuted += 1;
                            va_owned = Some(v);
                        }
                        RopeUnpermuteResult::Skipped(msg) => {
                            if rope_skip_notes < 2 {
                                notes.push(msg);
                                rope_skip_notes += 1;
                            }
                        }
                        RopeUnpermuteResult::NotNeeded => {}
                    }
                } else if is_gguf_b {
                    match unpermute_gguf_rope_qk(name, shape_b, vb_raw, meta_b.as_ref()) {
                        RopeUnpermuteResult::Unpermuted(v) => {
                            rope_unpermuted += 1;
                            vb_owned = Some(v);
                        }
                        RopeUnpermuteResult::Skipped(msg) => {
                            if rope_skip_notes < 2 {
                                notes.push(msg);
                                rope_skip_notes += 1;
                            }
                        }
                        RopeUnpermuteResult::NotNeeded => {}
                    }
                }
            }

            let va = va_owned.as_deref().unwrap_or(va_raw.as_slice());
            let vb = vb_owned.as_deref().unwrap_or(vb_raw.as_slice());
            Some(compare_vectors(va, vb))
        } else {
            None
        };

        let (status, max_abs, max_rel, cosine_sim, snr_db, norm_ratio, nan_a, nan_b) = if !shape_eq
        {
            (
                "shape_mismatch".to_string(),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        } else if let Some(m) = metrics {
            let mut ok = true;
            if m.nan_b > m.nan_a {
                ok = false;
            }
            if let Some(atol) = opts.atol {
                if m.max_abs > atol {
                    ok = false;
                }
            }
            if let Some(rtol) = opts.rtol {
                if m.max_rel > rtol {
                    ok = false;
                }
            }
            if !ok {
                passed = false;
            }
            let st = if !ok {
                "fail"
            } else if m.max_abs == 0.0 && m.nan_a == m.nan_b && dtype_eq {
                "exact"
            } else {
                "changed"
            };
            (
                st.to_string(),
                Some(m.max_abs),
                Some(m.max_rel),
                m.cosine_sim,
                m.snr_db,
                m.norm_ratio,
                Some(m.nan_a),
                Some(m.nan_b),
            )
        } else {
            let st = if dtype_eq {
                "schema_match"
            } else {
                "dtype_changed"
            };
            (st.to_string(), None, None, None, None, None, None, None)
        };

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
            snr_db,
            norm_ratio,
            nan_a,
            nan_b,
        });
    }

    if rope_unpermuted > 0 {
        notes.push(format!(
            "unpermuted GGUF RoPE Q/K layout on {rope_unpermuted} tensor(s)"
        ));
    }

    sort_diff_entries(&mut entries, opts.sort);
    if opts.limit > 0 && entries.len() > opts.limit {
        entries.truncate(opts.limit);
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
        notes,
    })
}

fn diff_tables(
    path_a: &Path,
    path_b: &Path,
    opts: &DiffOptions,
    any_remote: bool,
) -> Result<DiffReport, String> {
    let iopts = InspectOptions {
        with_stats: !any_remote,
        limit: 0,
        filter: opts.filter.clone(),
        offline: opts.offline,
        remote_budget_mb: opts.remote_budget_mb,
        ..Default::default()
    };
    let ra = inspect_path(path_a, &iopts)?;
    let rb = inspect_path(path_b, &iopts)?;

    let mut notes = Vec::new();
    let (rows_a, cols_a) = match ra.payload {
        ArtifactPayload::Table {
            rows,
            columns,
            metadata,
            ..
        } => {
            if let Some(rf) = metadata.get("remote_fetched") {
                notes.push(format!("side A fetched {rf}"));
            }
            (rows, columns)
        }
        _ => return Err("expected table report".to_string()),
    };
    let (rows_b, cols_b) = match rb.payload {
        ArtifactPayload::Table {
            rows,
            columns,
            metadata,
            ..
        } => {
            if let Some(rf) = metadata.get("remote_fetched") {
                notes.push(format!("side B fetched {rf}"));
            }
            (rows, columns)
        }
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
            snr_db: None,
            norm_ratio: None,
            nan_a: Some(nan_a),
            nan_b: Some(nan_b),
        });
    }

    sort_diff_entries(&mut entries, opts.sort);
    if opts.limit > 0 && entries.len() > opts.limit {
        entries.truncate(opts.limit);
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

fn status_severity(status: &str) -> u8 {
    match status {
        "fail" | "shape_mismatch" => 3,
        "changed" | "dtype_changed" => 2,
        "exact" | "schema_match" => 1,
        _ => 0,
    }
}

fn sort_diff_entries(entries: &mut [TensorDiffEntry], sort: DiffSort) {
    match sort {
        DiffSort::Name => entries.sort_by(|a, b| a.name.cmp(&b.name)),
        DiffSort::Abs => entries.sort_by(|a, b| {
            let va = a.max_abs.unwrap_or(-1.0);
            let vb = b.max_abs.unwrap_or(-1.0);
            vb.total_cmp(&va).then_with(|| a.name.cmp(&b.name))
        }),
        DiffSort::Cos => entries.sort_by(|a, b| {
            let va = a.cosine_sim.unwrap_or(2.0);
            let vb = b.cosine_sim.unwrap_or(2.0);
            va.total_cmp(&vb).then_with(|| a.name.cmp(&b.name))
        }),
        DiffSort::Snr => entries.sort_by(|a, b| {
            let va = a.snr_db.unwrap_or(f64::INFINITY);
            let vb = b.snr_db.unwrap_or(f64::INFINITY);
            va.total_cmp(&vb).then_with(|| a.name.cmp(&b.name))
        }),
        DiffSort::Drift => entries.sort_by(|a, b| {
            status_severity(&b.status)
                .cmp(&status_severity(&a.status))
                .then_with(|| {
                    let da = a.cosine_sim.map(|c| 1.0 - c).unwrap_or(-1.0);
                    let db = b.cosine_sim.map(|c| 1.0 - c).unwrap_or(-1.0);
                    db.total_cmp(&da)
                })
                .then_with(|| {
                    let sa = a.snr_db.unwrap_or(f64::INFINITY);
                    let sb = b.snr_db.unwrap_or(f64::INFINITY);
                    sa.total_cmp(&sb)
                })
                .then_with(|| {
                    let ma = a.max_abs.unwrap_or(-1.0);
                    let mb = b.max_abs.unwrap_or(-1.0);
                    mb.total_cmp(&ma)
                })
                .then_with(|| a.name.cmp(&b.name))
        }),
    }
}

struct VectorMetrics {
    max_abs: f64,
    max_rel: f64,
    cosine_sim: Option<f64>,
    snr_db: Option<f64>,
    norm_ratio: Option<f64>,
    nan_a: u64,
    nan_b: u64,
}

fn compare_vectors(a: &[f64], b: &[f64]) -> VectorMetrics {
    let n = a.len().min(b.len());
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut dot = 0.0f64;
    let mut na_sq = 0.0f64;
    let mut nb_sq = 0.0f64;
    let mut err_sq = 0.0f64;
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
            let delta = xb - xa;
            let diff = delta.abs();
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
            err_sq += delta * delta;
        }
    }
    let cosine_sim = if na_sq > 0.0 && nb_sq > 0.0 {
        Some((dot / (na_sq.sqrt() * nb_sq.sqrt())).clamp(-1.0, 1.0))
    } else {
        None
    };
    let snr_db = if na_sq > 0.0 && err_sq > 0.0 {
        Some(10.0 * (na_sq / err_sq).log10())
    } else {
        None
    };
    let norm_ratio = if na_sq > 0.0 {
        Some((nb_sq / na_sq).sqrt())
    } else {
        None
    };
    VectorMetrics {
        max_abs,
        max_rel,
        cosine_sim,
        snr_db,
        norm_ratio,
        nan_a,
        nan_b,
    }
}
