use crate::ir::{
    collapse_diff_groups, collapse_tensor_groups, format_shape, human_bytes, human_count,
    truncate_tail, ArtifactPayload, DiffReport, InspectReport, LoraSummary, ModelSummary,
    SecurityStatus, Severity,
};
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Human,
    Agent,
    Json,
    Textconv,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RenderOptions {
    pub color: bool,
    pub group: bool,
    pub limit: usize,
}

#[derive(Clone, Copy)]
struct Style {
    enabled: bool,
}

impl Style {
    fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    fn wrap(&self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    fn bold(&self, s: &str) -> String {
        self.wrap("1", s)
    }

    fn dim(&self, s: &str) -> String {
        self.wrap("2", s)
    }

    fn cyan(&self, s: &str) -> String {
        self.wrap("36", s)
    }

    fn blue(&self, s: &str) -> String {
        self.wrap("34", s)
    }

    fn green_bold(&self, s: &str) -> String {
        self.wrap("1;32", s)
    }

    fn yellow_bold(&self, s: &str) -> String {
        self.wrap("1;33", s)
    }

    fn red_bold(&self, s: &str) -> String {
        self.wrap("1;31", s)
    }

    fn green(&self, s: &str) -> String {
        self.wrap("32", s)
    }

    fn yellow(&self, s: &str) -> String {
        self.wrap("33", s)
    }

    fn red(&self, s: &str) -> String {
        self.wrap("31", s)
    }
}

pub fn render_inspect(report: &InspectReport, mode: OutputMode) -> String {
    render_inspect_with_opts(report, mode, RenderOptions::default())
}

pub fn render_inspect_with_opts(
    report: &InspectReport,
    mode: OutputMode,
    opts: RenderOptions,
) -> String {
    match mode {
        OutputMode::Json => {
            if opts.group {
                if let ArtifactPayload::TensorTree { tensors, .. } = &report.payload {
                    let mut groups = collapse_tensor_groups(tensors);
                    if opts.limit > 0 && groups.len() > opts.limit {
                        groups.truncate(opts.limit);
                    }
                    let val = serde_json::json!({
                        "report": report,
                        "groups": groups,
                    });
                    return serde_json::to_string_pretty(&val)
                        .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"));
                }
            }
            serde_json::to_string_pretty(report)
                .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
        }
        OutputMode::Agent => render_inspect_agent(report, opts),
        OutputMode::Textconv => render_inspect_textconv(report),
        OutputMode::Human => render_inspect_human(report, opts),
    }
}

pub fn render_diff(report: &DiffReport, mode: OutputMode) -> String {
    render_diff_with_opts(report, mode, RenderOptions::default())
}

pub fn render_diff_with_opts(report: &DiffReport, mode: OutputMode, opts: RenderOptions) -> String {
    match mode {
        OutputMode::Json => {
            if opts.group {
                let mut groups = collapse_diff_groups(&report.entries);
                if opts.limit > 0 && groups.len() > opts.limit {
                    groups.truncate(opts.limit);
                }
                let val = serde_json::json!({
                    "report": report,
                    "groups": groups,
                });
                return serde_json::to_string_pretty(&val)
                    .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"));
            }
            serde_json::to_string_pretty(report)
                .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
        }
        OutputMode::Agent => render_diff_agent(report, opts),
        OutputMode::Human | OutputMode::Textconv => render_diff_human(report, opts),
    }
}

fn format_dtype_breakdown(
    dtype_counts: &BTreeMap<String, usize>,
    dtype_bytes: &BTreeMap<String, u64>,
) -> String {
    dtype_counts
        .iter()
        .map(
            |(k, v)| match dtype_bytes.get(k).copied().filter(|&b| b > 0) {
                Some(b) => format!("{k} ({v}, {})", human_bytes(b)),
                None => format!("{k}:{v}"),
            },
        )
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_ctx_label(ctx: u64) -> String {
    if ctx >= 1024 && ctx.is_multiple_of(1024) {
        format!("{}K", ctx / 1024)
    } else {
        ctx.to_string()
    }
}

fn format_arch_summary(ms: &ModelSummary) -> String {
    let mut parts = vec![ms.arch.clone(), ms.attention.clone()];
    match (ms.layers, ms.hidden_size) {
        (Some(l), Some(h)) => parts.push(format!("{l}L x {h}d")),
        (Some(l), None) => parts.push(format!("{l}L")),
        (None, Some(h)) => parts.push(format!("{h}d")),
        (None, None) => {}
    }
    if let Some(ctx) = ms.max_ctx {
        parts.push(format!("ctx {}", format_ctx_label(ctx)));
    }
    if let Some(bpw) = ms.effective_bpw {
        if bpw.is_finite() && bpw > 0.0 && bpw <= 64.0 {
            parts.push(format!("{bpw:.2} bpw"));
        }
    }
    if let (Some(ne), Some(ae)) = (ms.num_experts, ms.active_experts) {
        if let Some(ap) = ms.active_params {
            parts.push(format!(
                "MoE {ae}/{ne} ({} active / {} total)",
                human_count(ap),
                human_count(ms.total_params)
            ));
        } else {
            parts.push(format!("MoE {ae}/{ne}"));
        }
    }
    parts.join(" | ")
}

fn format_lora_summary(ls: &LoraSummary) -> String {
    let mut parts = Vec::new();
    let mut head = format!("{} r={}", ls.peft_type, ls.rank);
    if let Some(a) = ls.alpha {
        if (a - a.round()).abs() < 1e-6 {
            head.push_str(&format!(", alpha={:.0}", a));
        } else {
            head.push_str(&format!(", alpha={a:.2}"));
        }
    }
    if ls.use_rslora {
        head.push_str(&format!(" (rsLoRA scale={:.2})", ls.scaling));
    } else {
        head.push_str(&format!(" (scale={:.2})", ls.scaling));
    }
    parts.push(head);
    if ls.pair_count > 0 {
        parts.push(format!("{} pairs", ls.pair_count));
    }
    if let Some(base) = &ls.base_model {
        parts.push(format!("base={base}"));
    }
    if !ls.target_modules.is_empty() {
        let shown: Vec<&str> = ls
            .target_modules
            .iter()
            .take(6)
            .map(String::as_str)
            .collect();
        let suffix = if ls.target_modules.len() > 6 {
            ",.."
        } else {
            ""
        };
        parts.push(format!("targets={}{suffix}", shown.join(",")));
    }
    if let Some(eff) = ls.mean_effective_rank {
        parts.push(format!("mean_eff_rank={eff:.2}"));
    }
    if let Some(mf) = ls.max_frob_norm {
        parts.push(format!("max_||dW||_F={mf:.4}"));
    }
    if ls.dead_layers > 0 {
        parts.push(format!("dead={}", ls.dead_layers));
    }
    if ls.collapsed_layers > 0 {
        parts.push(format!("collapsed={}", ls.collapsed_layers));
    }
    parts.join(" | ")
}

fn render_inspect_human(r: &InspectReport, opts: RenderOptions) -> String {
    let st = Style::new(opts.color);
    let sep = st.dim("|");
    let mut out = String::new();

    match &r.payload {
        ArtifactPayload::TensorTree {
            tensor_count,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata,
            tensors,
            truncated,
        } => {
            let _ = writeln!(
                out,
                "{}  {} {sep} {} {sep} {} tensors {sep} {} params {sep} {}",
                st.bold(&r.path),
                st.cyan(&r.format),
                human_bytes(r.size_bytes),
                tensor_count,
                human_count(*total_params),
                st.dim(&format!("{:.1} ms", r.elapsed_ms))
            );
            if let Some(sec) = &r.security {
                let tag = match sec.status {
                    SecurityStatus::Safe => st.green_bold("SAFE"),
                    SecurityStatus::Warn => st.yellow_bold("WARN"),
                    SecurityStatus::Danger => st.red_bold("DANGER"),
                };
                let _ = writeln!(out, "{} {tag} ({})", st.dim("Security:"), sec.summary);
                for f in &sec.findings {
                    let _ = writeln!(out, "  - {f}");
                }
            }
            if !dtype_counts.is_empty() {
                let _ = writeln!(
                    out,
                    "{}   {}",
                    st.dim("Dtypes:"),
                    format_dtype_breakdown(dtype_counts, dtype_bytes)
                );
            }
            if let Some(fetched) = metadata.get("remote_fetched") {
                let _ = writeln!(out, "{}   {fetched}", st.dim("Remote:"));
            }
            if let Some(ms) = &r.model_summary {
                let _ = writeln!(out, "{}     {}", st.dim("Arch:"), format_arch_summary(ms));
                let _ = writeln!(
                    out,
                    "{}     {}  [fit: {}]",
                    st.dim("VRAM:"),
                    ms.vram_line,
                    st.green(&ms.gpu_fit)
                );
                if let Some(offload) = &ms.moe_offload_line {
                    let _ = writeln!(out, "{}  {offload}", st.dim("Offload:"));
                }
                if let Some(tpl) = &ms.chat_template_summary {
                    let _ = writeln!(out, "{} {tpl}", st.dim("Template:"));
                }
            } else if let Some(vram) = metadata.get("vram_est") {
                let _ = writeln!(out, "{}     {vram}", st.dim("VRAM:"));
            }
            if let Some(ls) = &r.lora_summary {
                let _ = writeln!(out, "{}  {}", st.dim("Adapter:"), format_lora_summary(ls));
            }
            let meta_pairs: Vec<String> = metadata
                .iter()
                .filter(|(k, _)| k.as_str() != "remote_fetched" && k.as_str() != "vram_est")
                .take(8)
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            if !meta_pairs.is_empty() {
                let _ = writeln!(out, "{}     {}", st.dim("Meta:"), meta_pairs.join("  "));
            }
            let has_stats = tensors.iter().any(|t| t.stats.is_some());
            if tensors.is_empty() {
                // Skip empty tensor table header (e.g. raw or poisoned pickle with no tensors).
            } else if opts.group && !has_stats {
                let groups = collapse_tensor_groups(tensors);
                let total_groups = groups.len();
                let show = if opts.limit > 0 {
                    total_groups.min(opts.limit)
                } else {
                    total_groups
                };
                let hidden = total_groups.saturating_sub(show);
                let hdr = format!(
                    "  {:<42} {:>5} {:<18} {:<8} {:>10}",
                    "Tensor Group", "Count", "Shape", "Dtype", "Size"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
                for g in groups.into_iter().take(show) {
                    let count_str = if g.count > 1 {
                        st.yellow(&format!("{:>5}", format!("x{}", g.count)))
                    } else {
                        st.dim(&format!("{:>5}", "1"))
                    };
                    let shape_str = st.blue(&format!("{:<18}", format_shape(&g.shape)));
                    let dtype_str = st.cyan(&format!("{:<8}", g.dtype));
                    let _ = writeln!(
                        out,
                        "  {:<42} {} {} {} {:>10}",
                        clip_name(&g.pattern, 42),
                        count_str,
                        shape_str,
                        dtype_str,
                        human_bytes(g.nbytes)
                    );
                }
                if hidden > 0 {
                    let _ = writeln!(
                        out,
                        "  {}",
                        st.dim(&format!(
                            "... ({hidden} more groups; use --limit 0 or --filter <glob>)"
                        ))
                    );
                }
            } else if has_stats {
                let hdr = format!(
                    "  {:<36} {:<16} {:<6} {:>9} {:>9} {:>9}  {:<8}",
                    "Tensor", "Shape", "Dtype", "Min", "Median", "Max", "Dist"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
                for t in tensors {
                    let name = clip_name(&t.name, 36);
                    let shp = st.blue(&format!("{:<16}", format_shape(&t.shape)));
                    let dt = st.cyan(&format!("{:<6}", t.dtype));
                    if let Some(ns) = &t.stats {
                        let spark = st.blue(ns.sparkline.as_deref().unwrap_or(""));
                        let _ = writeln!(
                            out,
                            "  {:<36} {} {} {:>9} {:>9} {:>9}  {}",
                            name,
                            shp,
                            dt,
                            fmt_opt(ns.min),
                            fmt_opt(ns.median),
                            fmt_opt(ns.max),
                            spark
                        );
                    } else {
                        let _ = writeln!(out, "  {:<36} {} {}", name, shp, dt);
                    }
                }
                if *truncated > 0 {
                    let _ = writeln!(
                        out,
                        "  {}",
                        st.dim(&format!(
                            "... ({truncated} more; use --limit 0 or --filter <glob>)"
                        ))
                    );
                }
            } else {
                let hdr = format!(
                    "  {:<42} {:<18} {:<8} {:>10}",
                    "Tensor", "Shape", "Dtype", "Size"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
                for t in tensors {
                    let shp = st.blue(&format!("{:<18}", format_shape(&t.shape)));
                    let dt = st.cyan(&format!("{:<8}", t.dtype));
                    let _ = writeln!(
                        out,
                        "  {:<42} {} {} {:>10}",
                        clip_name(&t.name, 42),
                        shp,
                        dt,
                        human_bytes(t.nbytes)
                    );
                }
                if *truncated > 0 {
                    let _ = writeln!(
                        out,
                        "  {}",
                        st.dim(&format!(
                            "... ({truncated} more; use --group, --limit 0, or --filter <glob>)"
                        ))
                    );
                }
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
                "{}  {} {sep} {} {sep} {} rows x {} cols {sep} {}",
                st.bold(&r.path),
                st.cyan(&r.format),
                human_bytes(r.size_bytes),
                row_str,
                cols,
                st.dim(&format!("{:.1} ms", r.elapsed_ms))
            );
            if let Some(fetched) = metadata.get("remote_fetched") {
                let _ = writeln!(out, "{}   {fetched}", st.dim("Remote:"));
            }
            if let Some(ms) = &r.model_summary {
                let _ = writeln!(out, "{}     {}", st.dim("Arch:"), format_arch_summary(ms));
                let _ = writeln!(
                    out,
                    "{}     {}  [fit: {}]",
                    st.dim("VRAM:"),
                    ms.vram_line,
                    st.green(&ms.gpu_fit)
                );
                if let Some(offload) = &ms.moe_offload_line {
                    let _ = writeln!(out, "{}  {offload}", st.dim("Offload:"));
                }
                if let Some(tpl) = &ms.chat_template_summary {
                    let _ = writeln!(out, "{} {tpl}", st.dim("Template:"));
                }
            } else if let Some(vram) = metadata.get("vram_est") {
                let _ = writeln!(out, "{}     {vram}", st.dim("VRAM:"));
            }
            if let Some(ls) = &r.lora_summary {
                let _ = writeln!(out, "{}  {}", st.dim("Adapter:"), format_lora_summary(ls));
            }
            let meta_pairs: Vec<String> = metadata
                .iter()
                .filter(|(k, _)| k.as_str() != "remote_fetched" && k.as_str() != "vram_est")
                .take(8)
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            if !meta_pairs.is_empty() {
                let _ = writeln!(out, "{}     {}", st.dim("Meta:"), meta_pairs.join("  "));
            }
            let has_stats = columns.iter().any(|c| c.stats.is_some());
            if has_stats {
                let hdr = format!(
                    "  {:<22} {:<10} {:>7} {:>10} {:>10} {:>10}  {:<8}",
                    "Column", "Type", "Nulls", "Min", "Median", "Max", "Dist"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
                for c in columns {
                    let dt = st.cyan(&format!("{:<10}", c.dtype));
                    if let Some(ns) = &c.stats {
                        let spark = st.blue(ns.sparkline.as_deref().unwrap_or(""));
                        let _ = writeln!(
                            out,
                            "  {:<22} {} {:>7} {:>10} {:>10} {:>10}  {}",
                            clip_name(&c.name, 22),
                            dt,
                            c.null_count,
                            fmt_opt(ns.min),
                            fmt_opt(ns.median),
                            fmt_opt(ns.max),
                            spark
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
                            "  {:<22} {} {:>7}  {}",
                            clip_name(&c.name, 22),
                            dt,
                            c.null_count,
                            top
                        );
                    }
                }
            } else {
                let hdr = format!(
                    "  {:<28} {:<12} {:>8}  Top values",
                    "Column", "Type", "Nulls"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
                for c in columns {
                    let dt = st.cyan(&format!("{:<12}", c.dtype));
                    let top: String = c
                        .top_values
                        .iter()
                        .map(|(k, v)| format!("{k}({v})"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(
                        out,
                        "  {:<28} {} {:>8}  {}",
                        clip_name(&c.name, 28),
                        dt,
                        c.null_count,
                        top
                    );
                }
            }
            if !sample_rows.is_empty() {
                let _ = writeln!(out, "\n{}", st.dim("Sample rows:"));
                for row in sample_rows {
                    let _ = writeln!(out, "  {}", row.join(" | "));
                }
            }
        }
        ArtifactPayload::Directory {
            total_files,
            total_bytes,
            entries,
            truncated,
        } => {
            let _ = writeln!(
                out,
                "{}  {} {sep} {} files {sep} {} {sep} {}",
                st.bold(&r.path),
                st.cyan(&r.format),
                total_files,
                human_bytes(*total_bytes),
                st.dim(&format!("{:.1} ms", r.elapsed_ms))
            );
            if let Some(sec) = &r.security {
                let tag = match sec.status {
                    SecurityStatus::Safe => st.green_bold("SAFE"),
                    SecurityStatus::Warn => st.yellow_bold("WARN"),
                    SecurityStatus::Danger => st.red_bold("DANGER"),
                };
                let _ = writeln!(out, "{} {tag} ({})", st.dim("Security:"), sec.summary);
            }
            if entries.is_empty() {
                let _ = writeln!(out, "  {}", st.dim("(no supported ML/data files found)"));
            } else {
                let hdr = format!(
                    "  {:<32} {:<20} {:>10}  {:<24} {:<6}",
                    "File", "Format", "Size", "Summary", "Status"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
                for e in entries {
                    let fmt_col = st.cyan(&format!("{:<20}", clip_name(&e.format, 20)));
                    let status_raw = format!("{:<6}", e.status);
                    let status_col = match e.status.as_str() {
                        "SAFE" | "OK" => st.green_bold(&status_raw),
                        "WARN" => st.yellow_bold(&status_raw),
                        "DANGER" | "ERR" => st.red_bold(&status_raw),
                        _ => status_raw,
                    };
                    let _ = writeln!(
                        out,
                        "  {:<32} {} {:>10}  {:<24} {}",
                        clip_name(&e.name, 32),
                        fmt_col,
                        human_bytes(e.size_bytes),
                        clip_name(&e.summary, 24),
                        status_col
                    );
                }
            }
            if *truncated > 0 {
                let _ = writeln!(
                    out,
                    "  {}",
                    st.dim(&format!("... ({truncated} more files; use --limit 0)"))
                );
            }
        }
        ArtifactPayload::LfsPointer {
            oid,
            size_bytes,
            resolved_local,
        } => {
            let _ = writeln!(
                out,
                "{}  {} {sep} {} {sep} sha256:{} {sep} local_blob={}",
                st.bold(&r.path),
                st.cyan("git-lfs-pointer"),
                human_bytes(*size_bytes),
                &oid[..12.min(oid.len())],
                resolved_local
            );
        }
    }

    if let Some(ls) = &r.lora_summary {
        if !ls.layers.is_empty() {
            let mut sorted: Vec<&_> = ls.layers.iter().collect();
            sorted.sort_by(|a, b| {
                b.frob_norm
                    .partial_cmp(&a.frob_norm)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let show = if opts.limit > 0 {
                sorted.len().min(opts.limit.min(16))
            } else {
                sorted.len()
            };
            let hdr = format!(
                "  {:<40} {:>4} {:>10} {:>10} {:>8} {:>8}",
                "LoRA Module", "Rank", "||dW||_F", "||dW||_2", "r_stab", "r_eff"
            );
            let _ = writeln!(out, "\n{}", st.dim(&hdr));
            for m in sorted.iter().take(show) {
                let _ = writeln!(
                    out,
                    "  {:<40} {:>4} {:>10.4} {:>10} {:>8} {:>8}",
                    clip_name(&m.module, 40),
                    m.rank,
                    m.frob_norm,
                    fmt_opt(m.spectral_norm),
                    fmt_opt(m.stable_rank),
                    fmt_opt(m.effective_rank),
                );
            }
            let hidden = sorted.len().saturating_sub(show);
            if hidden > 0 {
                let _ = writeln!(
                    out,
                    "  {}",
                    st.dim(&format!("... ({hidden} more LoRA modules)"))
                );
            }
        }
    }

    if !r.anomalies.is_empty() {
        let _ = writeln!(
            out,
            "\n{}",
            st.bold(&format!("Findings ({}):", r.anomalies.len()))
        );
        for a in &r.anomalies {
            let sev = match a.severity {
                Severity::Warn => st.yellow_bold("WARN"),
                Severity::Error => st.red_bold("ERR "),
            };
            let _ = writeln!(out, "  [{sev}] {}: {} ({})", a.target, a.message, a.code);
        }
    }
    if !r.next_hints.is_empty() {
        let _ = writeln!(
            out,
            "\n{}",
            st.dim(&format!("Next: {}", r.next_hints.join("  |  ")))
        );
    }
    out.trim_end().to_string()
}

fn render_inspect_agent(r: &InspectReport, opts: RenderOptions) -> String {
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
            dtype_bytes,
            metadata,
            tensors,
            truncated,
        } => {
            let _ = writeln!(out, "tensors_total: {tensor_count}");
            let _ = writeln!(out, "total_params: {total_params}");
            if !dtype_counts.is_empty() {
                let _ = writeln!(
                    out,
                    "dtypes: [{}]",
                    format_dtype_breakdown(dtype_counts, dtype_bytes)
                );
            }
            if let Some(fetched) = metadata.get("remote_fetched") {
                let _ = writeln!(out, "remote_fetched: {fetched}");
            }
            if let Some(ms) = &r.model_summary {
                let _ = writeln!(out, "arch: {}", format_arch_summary(ms));
                let _ = writeln!(out, "vram_est: {} (fit: {})", ms.vram_line, ms.gpu_fit);
                if let Some(offload) = &ms.moe_offload_line {
                    let _ = writeln!(out, "moe_offload: {offload}");
                }
                if let Some(tpl) = &ms.chat_template_summary {
                    let _ = writeln!(out, "chat_template: {tpl}");
                }
            } else if let Some(vram) = metadata.get("vram_est") {
                let _ = writeln!(out, "vram_est: {vram}");
            }
            if let Some(ls) = &r.lora_summary {
                let _ = writeln!(out, "adapter: {}", format_lora_summary(ls));
                if !ls.layers.is_empty() {
                    let _ = writeln!(out, "adapter_layers:");
                    for m in ls.layers.iter().take(16) {
                        let _ = writeln!(
                            out,
                            "  - {{module: {}, rank: {}, frob: {:.4}, spec: {}, r_stab: {}, r_eff: {}}}",
                            m.module,
                            m.rank,
                            m.frob_norm,
                            fmt_opt(m.spectral_norm),
                            fmt_opt(m.stable_rank),
                            fmt_opt(m.effective_rank),
                        );
                    }
                }
            }
            let other_meta: Vec<(&String, &String)> = metadata
                .iter()
                .filter(|(k, _)| k.as_str() != "remote_fetched" && k.as_str() != "vram_est")
                .take(8)
                .collect();
            if !other_meta.is_empty() {
                let _ = writeln!(out, "meta:");
                for (k, v) in other_meta {
                    let _ = writeln!(out, "  {k}: {v}");
                }
            }
            let has_stats = tensors.iter().any(|t| t.stats.is_some());
            if tensors.is_empty() {
                // Skip empty tensor table header (e.g. raw or poisoned pickle with no tensors).
            } else if opts.group && !has_stats {
                let groups = collapse_tensor_groups(tensors);
                let show = if opts.limit > 0 {
                    groups.len().min(opts.limit)
                } else {
                    groups.len()
                };
                let hidden = groups.len().saturating_sub(show);
                let _ = writeln!(out, "tensor_groups:");
                for g in groups.into_iter().take(show) {
                    let _ = writeln!(
                        out,
                        "  - {{pattern: {}, count: {}, shape: {}, dtype: {}, bytes: {}}}",
                        g.pattern,
                        g.count,
                        format_shape(&g.shape),
                        g.dtype,
                        g.nbytes
                    );
                }
                if hidden > 0 {
                    let _ = writeln!(out, "truncated_groups: {hidden}");
                }
            } else {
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
            if let Some(fetched) = metadata.get("remote_fetched") {
                let _ = writeln!(out, "remote_fetched: {fetched}");
            }
            if let Some(ms) = &r.model_summary {
                let _ = writeln!(out, "arch: {}", format_arch_summary(ms));
                let _ = writeln!(out, "vram_est: {} (fit: {})", ms.vram_line, ms.gpu_fit);
                if let Some(offload) = &ms.moe_offload_line {
                    let _ = writeln!(out, "moe_offload: {offload}");
                }
                if let Some(tpl) = &ms.chat_template_summary {
                    let _ = writeln!(out, "chat_template: {tpl}");
                }
            } else if let Some(vram) = metadata.get("vram_est") {
                let _ = writeln!(out, "vram_est: {vram}");
            }
            if let Some(ls) = &r.lora_summary {
                let _ = writeln!(out, "adapter: {}", format_lora_summary(ls));
                if !ls.layers.is_empty() {
                    let _ = writeln!(out, "adapter_layers:");
                    for m in ls.layers.iter().take(16) {
                        let _ = writeln!(
                            out,
                            "  - {{module: {}, rank: {}, frob: {:.4}, spec: {}, r_stab: {}, r_eff: {}}}",
                            m.module,
                            m.rank,
                            m.frob_norm,
                            fmt_opt(m.spectral_norm),
                            fmt_opt(m.stable_rank),
                            fmt_opt(m.effective_rank),
                        );
                    }
                }
            }
            let other_meta: Vec<(&String, &String)> = metadata
                .iter()
                .filter(|(k, _)| k.as_str() != "remote_fetched" && k.as_str() != "vram_est")
                .take(8)
                .collect();
            if !other_meta.is_empty() {
                let _ = writeln!(out, "meta:");
                for (k, v) in other_meta {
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
        ArtifactPayload::Directory {
            total_files,
            entries,
            truncated,
            ..
        } => {
            let _ = writeln!(out, "files_total: {total_files}");
            let _ = writeln!(out, "files:");
            for e in entries {
                let _ = writeln!(
                    out,
                    "  - {{name: {}, format: {}, bytes: {}, summary: \"{}\", status: {}}}",
                    e.name, e.format, e.size_bytes, e.summary, e.status
                );
            }
            if *truncated > 0 {
                let _ = writeln!(out, "truncated: {truncated}");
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
        ArtifactPayload::Directory { entries, .. } => {
            for e in entries {
                let _ = writeln!(
                    out,
                    "file {} format={} bytes={} status={}",
                    e.name, e.format, e.size_bytes, e.status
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

fn render_diff_human(r: &DiffReport, opts: RenderOptions) -> String {
    let st = Style::new(opts.color);
    let sep = st.dim("|");
    let mut out = String::new();
    let status = if r.passed {
        st.green_bold("PASS")
    } else {
        st.red_bold("FAIL")
    };
    let _ = writeln!(
        out,
        "{}  {} -> {}  ({} vs {}) {sep} {} {sep} {}",
        st.bold("diff"),
        st.bold(&r.path_a),
        st.bold(&r.path_b),
        st.cyan(&r.format_a),
        st.cyan(&r.format_b),
        status,
        st.dim(&format!("{:.1} ms", r.elapsed_ms))
    );
    for n in &r.notes {
        let _ = writeln!(out, "  {} {n}", st.dim("note:"));
    }
    if !r.added.is_empty() {
        let _ = writeln!(
            out,
            "  {} {}",
            st.green(&format!("added ({}):", r.added.len())),
            r.added.join(", ")
        );
    }
    if !r.removed.is_empty() {
        let _ = writeln!(
            out,
            "  {} {}",
            st.red(&format!("removed ({}):", r.removed.len())),
            r.removed.join(", ")
        );
    }
    if !r.entries.is_empty() {
        if opts.group {
            let groups = collapse_diff_groups(&r.entries);
            let total_groups = groups.len();
            let show = if opts.limit > 0 {
                total_groups.min(opts.limit)
            } else {
                total_groups
            };
            let hidden = total_groups.saturating_sub(show);
            let has_curve = groups.iter().any(|g| g.drift_curve.is_some());
            if has_curve {
                let hdr = format!(
                    "  {:<44} {:>5} {:<13} {:>10} {:>9} {:>9} {:>9}  {:<8}",
                    "Tensor Group",
                    "Count",
                    "Status",
                    "MaxAbs",
                    "WorstCos",
                    "WorstSNR",
                    "MeanSNR",
                    "Depth"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
            } else {
                let hdr = format!(
                    "  {:<44} {:>5} {:<13} {:>10} {:>9} {:>9} {:>9}",
                    "Tensor Group", "Count", "Status", "MaxAbs", "WorstCos", "WorstSNR", "MeanSNR"
                );
                let _ = writeln!(out, "\n{}", st.dim(&hdr));
            }
            for g in groups.into_iter().take(show) {
                let count_str = if g.count > 1 {
                    st.yellow(&format!("{:>5}", format!("x{}", g.count)))
                } else {
                    st.dim(&format!("{:>5}", "1"))
                };
                let raw_st = format!("{:<13}", g.status);
                let styled_st = match g.status.as_str() {
                    "exact" | "schema_match" => st.green(&raw_st),
                    "changed" | "dtype_changed" => st.yellow(&raw_st),
                    "fail" | "shape_mismatch" => st.red_bold(&raw_st),
                    _ => raw_st,
                };
                if has_curve {
                    let curve = g
                        .drift_curve
                        .as_deref()
                        .map(|c| st.blue(c))
                        .unwrap_or_else(|| "-".to_string());
                    let _ = writeln!(
                        out,
                        "  {:<44} {} {} {:>10} {:>9} {:>9} {:>9}  {}",
                        clip_name(&g.pattern, 44),
                        count_str,
                        styled_st,
                        fmt_sci(g.worst_max_abs),
                        fmt_opt(g.worst_cosine_sim),
                        fmt_snr(g.worst_snr_db, g.worst_max_abs == Some(0.0)),
                        fmt_snr(g.mean_snr_db, g.worst_max_abs == Some(0.0)),
                        curve,
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  {:<44} {} {} {:>10} {:>9} {:>9} {:>9}",
                        clip_name(&g.pattern, 44),
                        count_str,
                        styled_st,
                        fmt_sci(g.worst_max_abs),
                        fmt_opt(g.worst_cosine_sim),
                        fmt_snr(g.worst_snr_db, g.worst_max_abs == Some(0.0)),
                        fmt_snr(g.mean_snr_db, g.worst_max_abs == Some(0.0)),
                    );
                }
            }
            if hidden > 0 {
                let _ = writeln!(
                    out,
                    "  {}",
                    st.dim(&format!(
                        "... ({hidden} more groups; use --limit 0 or --filter <glob>)"
                    ))
                );
            }
        } else {
            let hdr = format!(
                "  {:<32} {:<14} {:>10} {:>10} {:>9} {:>9} {:>8}",
                "Name", "Status", "MaxAbs", "MaxRel", "CosSim", "SNR(dB)", "NormRat"
            );
            let _ = writeln!(out, "\n{}", st.dim(&hdr));
            for e in &r.entries {
                let raw_st = format!("{:<14}", e.status);
                let styled_st = match e.status.as_str() {
                    "exact" | "schema_match" => st.green(&raw_st),
                    "changed" | "dtype_changed" => st.yellow(&raw_st),
                    "fail" | "shape_mismatch" => st.red_bold(&raw_st),
                    _ => raw_st,
                };
                let _ = writeln!(
                    out,
                    "  {:<32} {} {:>10} {:>10} {:>9} {:>9} {:>8}",
                    clip_name(&e.name, 32),
                    styled_st,
                    fmt_sci(e.max_abs),
                    fmt_sci(e.max_rel),
                    fmt_opt(e.cosine_sim),
                    fmt_snr(e.snr_db, e.max_abs == Some(0.0)),
                    fmt_opt(e.norm_ratio),
                );
            }
        }
    }
    out.trim_end().to_string()
}

fn render_diff_agent(r: &DiffReport, opts: RenderOptions) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "diff: {} -> {}", r.path_a, r.path_b);
    let _ = writeln!(out, "passed: {}", r.passed);
    let _ = writeln!(out, "identical_schema: {}", r.identical_schema);
    if !r.notes.is_empty() {
        let _ = writeln!(out, "notes:");
        for n in &r.notes {
            let _ = writeln!(out, "  - {n}");
        }
    }
    if !r.added.is_empty() {
        let _ = writeln!(out, "added: [{}]", r.added.join(", "));
    }
    if !r.removed.is_empty() {
        let _ = writeln!(out, "removed: [{}]", r.removed.join(", "));
    }
    if opts.group {
        let groups = collapse_diff_groups(&r.entries);
        let show = if opts.limit > 0 {
            groups.len().min(opts.limit)
        } else {
            groups.len()
        };
        let _ = writeln!(out, "diff_groups:");
        for g in groups.into_iter().take(show) {
            let mut extra = String::new();
            if let Some(wl) = &g.worst_layer {
                extra.push_str(&format!(", worst_layer: {wl}"));
            }
            if let Some(curve) = &g.drift_curve {
                extra.push_str(&format!(", depth: {curve}"));
            }
            let _ = writeln!(
                out,
                "  - {{pattern: {}, count: {}, status: {}, max_abs: {}, worst_cos: {}, worst_snr_db: {}, mean_snr_db: {}{extra}}}",
                g.pattern,
                g.count,
                g.status,
                fmt_sci(g.worst_max_abs),
                fmt_opt(g.worst_cosine_sim),
                fmt_snr(g.worst_snr_db, g.worst_max_abs == Some(0.0)),
                fmt_snr(g.mean_snr_db, g.worst_max_abs == Some(0.0)),
            );
        }
    } else {
        for e in &r.entries {
            let _ = writeln!(
                out,
                "  - {{name: {}, status: {}, max_abs: {}, cosine: {}, snr_db: {}, norm_ratio: {}}}",
                e.name,
                e.status,
                fmt_sci(e.max_abs),
                fmt_opt(e.cosine_sim),
                fmt_snr(e.snr_db, e.max_abs == Some(0.0)),
                fmt_opt(e.norm_ratio),
            );
        }
    }
    out.trim_end().to_string()
}

fn fmt_snr(v: Option<f64>, is_exact: bool) -> String {
    match v {
        Some(x) => format!("{x:.2}"),
        None if is_exact => "inf".to_string(),
        None => "-".to_string(),
    }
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
