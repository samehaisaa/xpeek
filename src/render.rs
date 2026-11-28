use crate::ir::{
    format_shape, human_bytes, human_count, truncate_tail, ArtifactPayload, DiffReport,
    InspectReport, SecurityStatus, Severity,
};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Human,
    Agent,
    Json,
    Textconv,
}

pub fn render_inspect(report: &InspectReport, mode: OutputMode) -> String {
    match mode {
        OutputMode::Json => serde_json::to_string_pretty(report)
            .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}")),
        OutputMode::Agent => render_inspect_agent(report),
        OutputMode::Textconv => render_inspect_textconv(report),
        OutputMode::Human => render_inspect_human(report),
    }
}

pub fn render_diff(report: &DiffReport, mode: OutputMode) -> String {
    match mode {
        OutputMode::Json => serde_json::to_string_pretty(report)
            .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}")),
        OutputMode::Agent => render_diff_agent(report),
        OutputMode::Human | OutputMode::Textconv => render_diff_human(report),
    }
}

fn render_inspect_human(r: &InspectReport) -> String {
    let mut out = String::new();
    match &r.payload {
        ArtifactPayload::TensorTree {
            tensor_count,
            total_params,
            dtype_counts,
            metadata,
            tensors,
            truncated,
        } => {
            let _ = writeln!(
                out,
                "{}  {} | {} | {} tensors | {} params | {:.1} ms",
                r.path,
                r.format,
                human_bytes(r.size_bytes),
                tensor_count,
                human_count(*total_params),
                r.elapsed_ms
            );
            if let Some(sec) = &r.security {
                let tag = match sec.status {
                    SecurityStatus::Safe => "SAFE",
                    SecurityStatus::Warn => "WARN",
                    SecurityStatus::Danger => "DANGER",
                };
                let _ = writeln!(out, "Security: {tag} ({})", sec.summary);
                for f in &sec.findings {
                    let _ = writeln!(out, "  - {f}");
                }
            }
            if !dtype_counts.is_empty() {
                let dts: Vec<String> = dtype_counts
                    .iter()
                    .map(|(k, v)| format!("{k}:{v}"))
                    .collect();
                let _ = writeln!(out, "Dtypes:   {}", dts.join(", "));
            }
            if !metadata.is_empty() {
                let pairs: Vec<String> = metadata
                    .iter()
                    .take(8)
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                let _ = writeln!(out, "Meta:     {}", pairs.join("  "));
            }
            let has_stats = tensors.iter().any(|t| t.stats.is_some());
            if has_stats {
                let _ = writeln!(
                    out,
                    "\n  {:<36} {:<16} {:<6} {:>9} {:>9} {:>9}  {:<8}",
                    "Tensor", "Shape", "Dtype", "Min", "Median", "Max", "Dist"
                );
                for t in tensors {
                    let name = clip_name(&t.name, 36);
                    let shp = format_shape(&t.shape);
                    if let Some(st) = &t.stats {
                        let _ = writeln!(
                            out,
                            "  {:<36} {:<16} {:<6} {:>9} {:>9} {:>9}  {}",
                            name,
                            shp,
                            t.dtype,
                            fmt_opt(st.min),
                            fmt_opt(st.median),
                            fmt_opt(st.max),
                            st.sparkline.as_deref().unwrap_or("")
                        );
                    } else {
                        let _ = writeln!(out, "  {:<36} {:<16} {:<6}", name, shp, t.dtype);
                    }
                }
            } else {
                let _ = writeln!(
                    out,
                    "\n  {:<42} {:<18} {:<8} {:>10}",
                    "Tensor", "Shape", "Dtype", "Size"
                );
                for t in tensors {
                    let _ = writeln!(
                        out,
                        "  {:<42} {:<18} {:<8} {:>10}",
                        clip_name(&t.name, 42),
                        format_shape(&t.shape),
                        t.dtype,
                        human_bytes(t.nbytes)
                    );
                }
            }
            if *truncated > 0 {
                let _ = writeln!(
                    out,
                    "  ... ({truncated} more; use --limit 0 or --filter <glob>)"
                );
            }
        }
        ArtifactPayload::Table {
            rows,
            rows_exact,
            cols,
            metadata,
            columns,
            sample_rows,
        } => {
            let row_str = if *rows_exact {
                format!("{rows}")
            } else {
                format!("{rows}+")
            };
            let _ = writeln!(
                out,
                "{}  {} | {} | {} rows x {} cols | {:.1} ms",
                r.path,
                r.format,
                human_bytes(r.size_bytes),
                row_str,
                cols,
                r.elapsed_ms
            );
            if !metadata.is_empty() {
                let pairs: Vec<String> = metadata
                    .iter()
                    .take(8)
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                let _ = writeln!(out, "Meta:     {}", pairs.join("  "));
            }
            let has_stats = columns.iter().any(|c| c.stats.is_some());
            if has_stats {
                let _ = writeln!(
                    out,
                    "\n  {:<22} {:<8} {:>7} {:>10} {:>10} {:>10}  {:<8}",
                    "Column", "Type", "Nulls", "Min", "Median", "Max", "Dist"
                );
                for c in columns {
                    if let Some(st) = &c.stats {
                        let _ = writeln!(
                            out,
                            "  {:<22} {:<8} {:>7} {:>10} {:>10} {:>10}  {}",
                            clip_name(&c.name, 22),
                            c.dtype,
                            c.null_count,
                            fmt_opt(st.min),
                            fmt_opt(st.median),
                            fmt_opt(st.max),
                            st.sparkline.as_deref().unwrap_or("")
                        );
                    } else {
                        let top: String = c
                            .top_values
                            .iter()
                            .map(|(k, v)| format!("{k}({v})"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let _ = writeln!(
                            out,
                            "  {:<22} {:<8} {:>7}  {}",
                            clip_name(&c.name, 22),
                            c.dtype,
                            c.null_count,
                            top
                        );
                    }
                }
            } else {
                let _ = writeln!(
                    out,
                    "\n  {:<28} {:<10} {:>8}  Top values",
                    "Column", "Type", "Nulls"
                );
                for c in columns {
                    let top: String = c
                        .top_values
                        .iter()
                        .map(|(k, v)| format!("{k}({v})"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(
                        out,
                        "  {:<28} {:<10} {:>8}  {}",
                        clip_name(&c.name, 28),
                        c.dtype,
                        c.null_count,
                        top
                    );
                }
            }
            if !sample_rows.is_empty() {
                let _ = writeln!(out, "\nSample rows:");
                for row in sample_rows {
                    let _ = writeln!(out, "  {}", row.join(" | "));
                }
            }
        }
        ArtifactPayload::LfsPointer {
            oid,
            size_bytes,
            resolved_local,
        } => {
            let _ = writeln!(
                out,
                "{}  git-lfs-pointer | {} | sha256:{} | local_blob={}",
                r.path,
                human_bytes(*size_bytes),
                &oid[..12.min(oid.len())],
                resolved_local
            );
        }
    }

    if !r.anomalies.is_empty() {
        let _ = writeln!(out, "\nFindings ({}):", r.anomalies.len());
        for a in &r.anomalies {
            let sev = match a.severity {
                Severity::Warn => "WARN",
                Severity::Error => "ERR ",
            };
            let _ = writeln!(out, "  [{sev}] {}: {} ({})", a.target, a.message, a.code);
        }
    }
    if !r.next_hints.is_empty() {
        let _ = writeln!(out, "\nNext: {}", r.next_hints.join("  |  "));
    }
    out.trim_end().to_string()
}

fn render_inspect_agent(r: &InspectReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "file: {}", r.path);
    let _ = writeln!(out, "format: {}", r.format);
    let _ = writeln!(out, "size_bytes: {}", r.size_bytes);
    if let Some(sec) = &r.security {
        let _ = writeln!(out, "security: {:?} ({})", sec.status, sec.summary);
        if !sec.findings.is_empty() {
            let _ = writeln!(out, "security_findings:");
            for f in &sec.findings {
                let _ = writeln!(out, "  - {f}");
            }
        }
    }
    match &r.payload {
        ArtifactPayload::TensorTree {
            tensor_count,
            total_params,
            dtype_counts,
            metadata,
            tensors,
            truncated,
        } => {
            let _ = writeln!(out, "tensors_total: {tensor_count}");
            let _ = writeln!(out, "total_params: {total_params}");
            if !dtype_counts.is_empty() {
                let dts: Vec<String> = dtype_counts
                    .iter()
                    .map(|(k, v)| format!("{k}:{v}"))
                    .collect();
                let _ = writeln!(out, "dtypes: [{}]", dts.join(", "));
            }
            if !metadata.is_empty() {
                let _ = writeln!(out, "meta:");
                for (k, v) in metadata.iter().take(8) {
                    let _ = writeln!(out, "  {k}: {v}");
                }
            }
            let _ = writeln!(out, "tensors:");
            for t in tensors {
                if let Some(st) = &t.stats {
                    let _ = writeln!(
                        out,
                        "  - {{name: {}, shape: {}, dtype: {}, min: {}, med: {}, max: {}, nan: {}}}",
                        t.name,
                        format_shape(&t.shape),
                        t.dtype,
                        fmt_opt(st.min),
                        fmt_opt(st.median),
                        fmt_opt(st.max),
                        st.nan_count
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  - {{name: {}, shape: {}, dtype: {}, bytes: {}}}",
                        t.name,
                        format_shape(&t.shape),
                        t.dtype,
                        t.nbytes
                    );
                }
            }
            if *truncated > 0 {
                let _ = writeln!(out, "truncated: {truncated}");
            }
        }
        ArtifactPayload::Table {
            rows,
            rows_exact,
            cols,
            metadata,
            columns,
            ..
        } => {
            let _ = writeln!(out, "rows: {rows} (exact={rows_exact})");
            let _ = writeln!(out, "cols_total: {cols}");
            if !metadata.is_empty() {
                let _ = writeln!(out, "meta:");
                for (k, v) in metadata.iter().take(8) {
                    let _ = writeln!(out, "  {k}: {v}");
                }
            }
            let _ = writeln!(out, "columns:");
            for c in columns {
                if let Some(st) = &c.stats {
                    let _ = writeln!(
                        out,
                        "  - {{name: {}, type: {}, nulls: {}, min: {}, med: {}, max: {}, nan: {}}}",
                        c.name,
                        c.dtype,
                        c.null_count,
                        fmt_opt(st.min),
                        fmt_opt(st.median),
                        fmt_opt(st.max),
                        st.nan_count
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  - {{name: {}, type: {}, nulls: {}}}",
                        c.name, c.dtype, c.null_count
                    );
                }
            }
        }
        ArtifactPayload::LfsPointer {
            oid,
            size_bytes,
            resolved_local,
        } => {
            let _ = writeln!(out, "lfs_oid: sha256:{oid}");
            let _ = writeln!(out, "lfs_size_bytes: {size_bytes}");
            let _ = writeln!(out, "lfs_resolved_local: {resolved_local}");
        }
    }
    if !r.anomalies.is_empty() {
        let _ = writeln!(out, "anomalies:");
        for a in &r.anomalies {
            let _ = writeln!(out, "  - [{:?}] {}: {}", a.severity, a.target, a.message);
        }
    }
    if !r.next_hints.is_empty() {
        let _ = writeln!(out, "next: [{}]", r.next_hints.join(", "));
    }
    out.trim_end().to_string()
}

/// Deterministic, timestamp-free canonical summary for `git diff` textconv.
fn render_inspect_textconv(r: &InspectReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "format: {}", r.format);
    let _ = writeln!(out, "size_bytes: {}", r.size_bytes);
    if let Some(sec) = &r.security {
        let _ = writeln!(out, "security: {:?}", sec.status);
        for f in &sec.findings {
            let _ = writeln!(out, "security_finding: {f}");
        }
    }
    match &r.payload {
        ArtifactPayload::TensorTree {
            tensor_count,
            total_params,
            metadata,
            tensors,
            ..
        } => {
            let _ = writeln!(out, "tensors: {tensor_count}");
            let _ = writeln!(out, "params: {total_params}");
            for (k, v) in metadata {
                let _ = writeln!(out, "meta.{k}: {v}");
            }
            for t in tensors {
                let _ = writeln!(
                    out,
                    "tensor {} shape={} dtype={} bytes={}",
                    t.name,
                    format_shape(&t.shape),
                    t.dtype,
                    t.nbytes
                );
            }
        }
        ArtifactPayload::Table {
            rows,
            cols,
            columns,
            ..
        } => {
            let _ = writeln!(out, "rows: {rows}");
            let _ = writeln!(out, "cols: {cols}");
            for c in columns {
                let _ = writeln!(
                    out,
                    "col {} type={} nulls={}",
                    c.name, c.dtype, c.null_count
                );
            }
        }
        ArtifactPayload::LfsPointer {
            oid, size_bytes, ..
        } => {
            let _ = writeln!(out, "lfs_oid: sha256:{oid}");
            let _ = writeln!(out, "lfs_size_bytes: {size_bytes}");
        }
    }
    out
}

fn render_diff_human(r: &DiffReport) -> String {
    let mut out = String::new();
    let status = if r.passed { "PASS" } else { "FAIL" };
    let _ = writeln!(
        out,
        "diff  {} -> {}  ({} vs {}) | {} | {:.1} ms",
        r.path_a, r.path_b, r.format_a, r.format_b, status, r.elapsed_ms
    );
    for n in &r.notes {
        let _ = writeln!(out, "  note: {n}");
    }
    if !r.added.is_empty() {
        let _ = writeln!(out, "  added ({}): {}", r.added.len(), r.added.join(", "));
    }
    if !r.removed.is_empty() {
        let _ = writeln!(
            out,
            "  removed ({}): {}",
            r.removed.len(),
            r.removed.join(", ")
        );
    }
    if !r.entries.is_empty() {
        let _ = writeln!(
            out,
            "\n  {:<32} {:<10} {:>11} {:>11} {:>10}",
            "Name", "Status", "MaxAbs", "MaxRel", "CosSim"
        );
        for e in &r.entries {
            let _ = writeln!(
                out,
                "  {:<32} {:<10} {:>11} {:>11} {:>10}",
                clip_name(&e.name, 32),
                e.status,
                fmt_sci(e.max_abs),
                fmt_sci(e.max_rel),
                fmt_opt(e.cosine_sim)
            );
        }
    }
    out.trim_end().to_string()
}

fn render_diff_agent(r: &DiffReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "diff: {} -> {}", r.path_a, r.path_b);
    let _ = writeln!(out, "passed: {}", r.passed);
    let _ = writeln!(out, "identical_schema: {}", r.identical_schema);
    if !r.added.is_empty() {
        let _ = writeln!(out, "added: [{}]", r.added.join(", "));
    }
    if !r.removed.is_empty() {
        let _ = writeln!(out, "removed: [{}]", r.removed.join(", "));
    }
    for e in &r.entries {
        let _ = writeln!(
            out,
            "  - {{name: {}, status: {}, max_abs: {}, cosine: {}}}",
            e.name,
            e.status,
            fmt_sci(e.max_abs),
            fmt_opt(e.cosine_sim)
        );
    }
    out.trim_end().to_string()
}

fn clip_name(s: &str, max: usize) -> String {
    truncate_tail(s, max)
}

fn fmt_opt(v: Option<f64>) -> String {
    match v {
        Some(x) if x.abs() >= 1e5 || (x != 0.0 && x.abs() < 1e-3) => format!("{x:.2e}"),
        Some(x) => format!("{x:.4}"),
        None => "-".to_string(),
    }
}

fn fmt_sci(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.2e}"),
        None => "-".to_string(),
    }
}
