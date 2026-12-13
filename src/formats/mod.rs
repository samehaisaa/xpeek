pub mod columnar;
pub mod gguf;
pub mod gguf_dequant;
pub mod name_align;
pub mod numpy;
pub mod onnx;
pub mod pickle;
pub mod pytorch;
pub mod safetensors;
pub mod tabular;

use crate::git;
use crate::ir::{
    human_count, Anomaly, ArtifactPayload, DirEntrySummary, InspectReport, SecurityStatus,
    SecurityVerdict,
};
use globset::Glob;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use zip::ZipArchive;

const MAX_STDIN_BYTES: u64 = 128 * 1024 * 1024;
const MAX_DIR_DEPTH: usize = 4;
const MAX_DIR_FILES: usize = 500;

static STDIN_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileFormat {
    Safetensors,
    SafetensorsIndex,
    Npy,
    Npz,
    Gguf,
    Onnx,
    PyTorchZip,
    Pickle,
    Parquet,
    ArrowIpc,
    Csv,
    Tsv,
    Jsonl,
}

#[derive(Debug, Clone)]
pub struct InspectOptions {
    pub with_stats: bool,
    pub verify_integrity: bool,
    pub filter: Option<String>,
    pub limit: usize,
    pub max_elements: usize,
    pub sample_rows: usize,
    pub recursive: bool,
    pub offline: bool,
    pub remote_budget_mb: u64,
}

impl Default for InspectOptions {
    fn default() -> Self {
        Self {
            with_stats: false,
            verify_integrity: false,
            filter: None,
            limit: 40,
            max_elements: 250_000,
            sample_rows: 0,
            recursive: false,
            offline: false,
            remote_budget_mb: 24,
        }
    }
}

pub fn is_pytorch_bin_filename(path: &Path) -> bool {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !fname.ends_with(".bin") {
        return false;
    }
    fname == "pytorch_model.bin"
        || fname.starts_with("pytorch_model-")
        || fname.starts_with("adapter_model")
        || fname == "model.bin"
        || fname.starts_with("model-")
        || fname == "training_args.bin"
        || fname == "optimizer.bin"
        || fname == "scheduler.bin"
        || fname.starts_with("checkpoint")
        || fname.starts_with("weights")
}

pub fn is_supported_extension(path: &Path) -> bool {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.ends_with(".safetensors.index.json") || is_pytorch_bin_filename(path) {
        return true;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "parquet"
            | "pq"
            | "arrow"
            | "ipc"
            | "feather"
            | "arrows"
            | "safetensors"
            | "onnx"
            | "npy"
            | "npz"
            | "gguf"
            | "pt"
            | "pth"
            | "ckpt"
            | "pkl"
            | "pickle"
            | "csv"
            | "tsv"
            | "jsonl"
            | "ndjson"
    )
}

pub fn detect_format(path: &Path) -> Result<FileFormat, String> {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.ends_with(".safetensors.index.json") {
        return Ok(FileFormat::SafetensorsIndex);
    }

    // Check magic bytes first for binary formats so extensionless or temp files (e.g. git textconv) work.
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 8];
        if let Ok(n) = f.read(&mut magic) {
            if n >= 6 && &magic[..6] == b"\x93NUMPY" {
                return Ok(FileFormat::Npy);
            }
            if n >= 4 && &magic[..4] == b"GGUF" {
                return Ok(FileFormat::Gguf);
            }
            if n >= 4 && &magic[..4] == b"PAR1" {
                return Ok(FileFormat::Parquet);
            }
            if n >= 6 && &magic[..6] == b"ARROW1" {
                return Ok(FileFormat::ArrowIpc);
            }
            if n >= 4 && (&magic[..4] == b"PK\x03\x04" || &magic[..4] == b"PK\x05\x06") {
                if let Ok(zf) = File::open(path) {
                    if let Ok(mut archive) = ZipArchive::new(zf) {
                        if pytorch::find_zip_data_pkl(&mut archive).is_some() {
                            return Ok(FileFormat::PyTorchZip);
                        }
                        let has_npy = (0..archive.len()).any(|i| {
                            archive
                                .by_index(i)
                                .map(|e| e.name().ends_with(".npy"))
                                .unwrap_or(false)
                        });
                        if has_npy {
                            return Ok(FileFormat::Npz);
                        }
                    }
                }
            }
            if n >= 2 && magic[0] == 0x80 && (2..=5).contains(&magic[1]) {
                return Ok(FileFormat::Pickle);
            }
        }
    }

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "safetensors" => Ok(FileFormat::Safetensors),
        "npy" => Ok(FileFormat::Npy),
        "npz" => Ok(FileFormat::Npz),
        "gguf" => Ok(FileFormat::Gguf),
        "onnx" => Ok(FileFormat::Onnx),
        "pt" | "pth" | "ckpt" | "pkl" | "pickle" => Ok(FileFormat::Pickle),
        "bin" if is_pytorch_bin_filename(path) => Ok(FileFormat::Pickle),
        "parquet" | "pq" => Ok(FileFormat::Parquet),
        "arrow" | "ipc" | "feather" | "arrows" => Ok(FileFormat::ArrowIpc),
        "csv" => Ok(FileFormat::Csv),
        "tsv" => Ok(FileFormat::Tsv),
        "jsonl" | "ndjson" => Ok(FileFormat::Jsonl),
        _ => Err(format!(
            "unsupported format for '{}' (supported: .parquet, .arrow, .ipc, .feather, .safetensors, .onnx, .npy, .npz, .gguf, .pt, .pth, .ckpt, .pkl, .csv, .tsv, .jsonl)",
            path.display()
        )),
    }
}

/// Detect format for extensionless buffered stdin bytes.
pub fn detect_format_from_bytes(path: &Path, bytes: &[u8]) -> Result<FileFormat, String> {
    if let Ok(fmt) = detect_format(path) {
        return Ok(fmt);
    }
    // Safetensors heuristic: 8-byte u64 header len followed by `{"`
    if bytes.len() >= 10 {
        let hdr_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if (2..=64 * 1024 * 1024).contains(&hdr_len)
            && 8usize.saturating_add(hdr_len) <= bytes.len()
            && bytes[8] == b'{'
        {
            if let Ok(s) = std::str::from_utf8(&bytes[8..8 + hdr_len]) {
                if serde_json::from_str::<serde_json::Value>(s).is_ok() {
                    return Ok(FileFormat::Safetensors);
                }
            }
        }
    }
    // Arrow IPC Stream continuation marker (0xFFFFFFFF)
    if bytes.len() >= 8 && &bytes[..4] == b"\xff\xff\xff\xff" {
        return Ok(FileFormat::ArrowIpc);
    }
    // Text fallback: JSONL if first non-whitespace byte is '{', else TSV or CSV
    if let Some(&first) = bytes.iter().find(|b| !b.is_ascii_whitespace()) {
        if first == b'{' {
            return Ok(FileFormat::Jsonl);
        }
        let first_line = bytes.split(|&b| b == b'\n').next().unwrap_or(bytes);
        if first_line.contains(&b'\t') && !first_line.contains(&b',') {
            return Ok(FileFormat::Tsv);
        }
        if first_line.contains(&b',') {
            return Ok(FileFormat::Csv);
        }
    }
    Err("could not detect format from stdin stream".to_string())
}

struct TempStdinFile {
    path: PathBuf,
}

impl TempStdinFile {
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let seq = STDIN_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("xpeek-stdin-{}-{seq}.tmp", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut f =
            File::create(&path).map_err(|e| format!("failed to create stdin buffer file: {e}"))?;
        f.write_all(bytes)
            .map_err(|e| format!("failed to write stdin buffer: {e}"))?;
        Ok(Self { path })
    }
}

impl Drop for TempStdinFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn read_stdin_bytes<R: Read>(reader: R) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    reader
        .take(MAX_STDIN_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read stdin: {e}"))?;
    if buf.len() as u64 > MAX_STDIN_BYTES {
        return Err(format!(
            "stdin input exceeds {} MB safety cap",
            MAX_STDIN_BYTES / (1024 * 1024)
        ));
    }
    if buf.is_empty() {
        return Err("stdin is empty".to_string());
    }
    Ok(buf)
}

pub fn inspect_stdin_bytes(bytes: &[u8], opts: &InspectOptions) -> Result<InspectReport, String> {
    let start = Instant::now();
    let tmp = TempStdinFile::from_bytes(bytes)?;
    let fmt = detect_format_from_bytes(&tmp.path, bytes)?;
    let mut report = inspect_with_format(&tmp.path, fmt, opts)?;
    report.path = "<stdin>".to_string();
    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(report)
}

pub fn slice_stdin_bytes(
    bytes: &[u8],
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    let tmp = TempStdinFile::from_bytes(bytes)?;
    let fmt = detect_format_from_bytes(&tmp.path, bytes)?;
    slice_with_format(&tmp.path, fmt, selector, head)
}

pub fn resolve_maybe_lfs(path: &Path) -> (PathBuf, Option<(String, u64, bool)>) {
    if let Some((oid, size)) = git::parse_lfs_pointer(path) {
        if let Some(blob) = git::resolve_local_lfs_object(path, &oid) {
            return (blob, Some((oid, size, true)));
        }
        return (path.to_path_buf(), Some((oid, size, false)));
    }
    (path.to_path_buf(), None)
}

fn inspect_with_format(
    actual_path: &Path,
    fmt: FileFormat,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    match fmt {
        FileFormat::Safetensors => safetensors::inspect(actual_path, opts),
        FileFormat::SafetensorsIndex => safetensors::inspect_index(actual_path, opts),
        FileFormat::Npy => numpy::inspect_npy(actual_path, opts),
        FileFormat::Npz => numpy::inspect_npz(actual_path, opts),
        FileFormat::Gguf => gguf::inspect(actual_path, opts),
        FileFormat::Onnx => onnx::inspect(actual_path, opts),
        FileFormat::PyTorchZip => {
            pytorch::inspect_pytorch_zip(actual_path, opts, opts.verify_integrity)
        }
        FileFormat::Pickle => pytorch::inspect_raw_pickle(actual_path, opts),
        FileFormat::Parquet => columnar::inspect_parquet(actual_path, opts),
        FileFormat::ArrowIpc => columnar::inspect_arrow_ipc(actual_path, opts),
        FileFormat::Csv => tabular::inspect_delimited(actual_path, b',', "csv", opts),
        FileFormat::Tsv => tabular::inspect_delimited(actual_path, b'\t', "tsv", opts),
        FileFormat::Jsonl => tabular::inspect_jsonl(actual_path, opts),
    }
}

fn slice_with_format(
    actual_path: &Path,
    fmt: FileFormat,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    match fmt {
        FileFormat::Safetensors => safetensors::slice_tensor(actual_path, selector, head),
        FileFormat::Npy => numpy::slice_npy(actual_path, head),
        FileFormat::Npz => numpy::slice_npz(actual_path, selector, head),
        FileFormat::Onnx => onnx::slice_tensor(actual_path, selector, head),
        FileFormat::PyTorchZip => pytorch::slice_pytorch_zip(actual_path, selector, head),
        FileFormat::Pickle => Err(
            "tensor slicing is only supported for ZIP-serialized PyTorch checkpoints".to_string(),
        ),
        FileFormat::Parquet => columnar::slice_parquet(actual_path, selector, head),
        FileFormat::ArrowIpc => columnar::slice_arrow_ipc(actual_path, selector, head),
        FileFormat::Csv => tabular::slice_delimited(actual_path, b',', selector, head),
        FileFormat::Tsv => tabular::slice_delimited(actual_path, b'\t', selector, head),
        FileFormat::Jsonl => tabular::slice_jsonl(actual_path, selector, head),
        FileFormat::Gguf => gguf::slice_tensor(actual_path, selector, head),
        FileFormat::SafetensorsIndex => {
            Err("select a concrete .safetensors shard to slice".to_string())
        }
    }
}

fn collect_dir_files(
    cur: &Path,
    depth: usize,
    recursive: bool,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if out.len() >= MAX_DIR_FILES {
        return Ok(());
    }
    let rd = fs::read_dir(cur)
        .map_err(|e| format!("failed to read directory '{}': {e}", cur.display()))?;
    let mut items: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|de| de.path())).collect();
    items.sort();

    for p in items {
        if out.len() >= MAX_DIR_FILES {
            break;
        }
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if p.is_dir() {
            if !recursive || depth >= MAX_DIR_DEPTH {
                continue;
            }
            if fname.starts_with('.')
                || matches!(fname, "target" | "node_modules" | "__pycache__" | "venv")
            {
                continue;
            }
            collect_dir_files(&p, depth + 1, recursive, out)?;
        } else if p.is_file() && is_supported_extension(&p) {
            out.push(p);
        }
    }
    Ok(())
}

pub fn inspect_directory(dir: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let start = Instant::now();
    let mut files = Vec::new();
    collect_dir_files(dir, 0, opts.recursive, &mut files)?;

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let filtered: Vec<PathBuf> = files
        .into_iter()
        .filter(|p| {
            let rel = p
                .strip_prefix(dir)
                .unwrap_or(p)
                .to_string_lossy()
                .replace('\\', "/");
            matcher.as_ref().map(|m| m.is_match(&rel)).unwrap_or(true)
        })
        .collect();

    let total_files = filtered.len();
    let show = if opts.limit == 0 {
        total_files
    } else {
        total_files.min(opts.limit)
    };
    let truncated = total_files.saturating_sub(show);

    let child_opts = InspectOptions {
        with_stats: opts.with_stats,
        verify_integrity: opts.verify_integrity,
        filter: None,
        limit: if opts.verify_integrity { 0 } else { 8 },
        max_elements: opts.max_elements,
        sample_rows: 0,
        recursive: false,
        offline: opts.offline,
        remote_budget_mb: opts.remote_budget_mb,
    };

    let mut entries = Vec::with_capacity(show);
    let mut total_bytes = 0u64;
    let mut anomalies: Vec<Anomaly> = Vec::new();
    let mut worst_sec: Option<SecurityStatus> = None;
    let mut sec_findings: Vec<String> = Vec::new();

    for path in filtered.into_iter().take(show) {
        let rel = path
            .strip_prefix(dir)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        match inspect_path(&path, &child_opts) {
            Ok(rep) => {
                total_bytes = total_bytes.saturating_add(rep.size_bytes);
                let summary = match &rep.payload {
                    ArtifactPayload::TensorTree {
                        tensor_count,
                        total_params,
                        ..
                    } => {
                        if *total_params > 0 {
                            format!(
                                "{tensor_count} tensors, {} params",
                                human_count(*total_params)
                            )
                        } else {
                            format!("{tensor_count} tensors")
                        }
                    }
                    ArtifactPayload::Table {
                        rows,
                        rows_exact,
                        cols,
                        ..
                    } => {
                        let r = if *rows_exact {
                            rows.to_string()
                        } else {
                            format!("{rows}+")
                        };
                        format!("{r} rows x {cols} cols")
                    }
                    ArtifactPayload::LfsPointer { .. } => "git-lfs pointer".to_string(),
                    ArtifactPayload::Directory { total_files, .. } => {
                        format!("{total_files} files")
                    }
                };
                let sec_status = rep.security.as_ref().map(|s| s.status.clone());
                if let Some(sec) = &rep.security {
                    for f in &sec.findings {
                        sec_findings.push(format!("{rel}: {f}"));
                    }
                    worst_sec = Some(match (&worst_sec, &sec.status) {
                        (Some(SecurityStatus::Danger), _) | (_, SecurityStatus::Danger) => {
                            SecurityStatus::Danger
                        }
                        (Some(SecurityStatus::Warn), _) | (_, SecurityStatus::Warn) => {
                            SecurityStatus::Warn
                        }
                        _ => SecurityStatus::Safe,
                    });
                }
                let code = rep.exit_code();
                for mut a in rep.anomalies {
                    a.target = format!("{rel}:{}", a.target);
                    anomalies.push(a);
                }
                let status = match (&sec_status, code) {
                    (Some(SecurityStatus::Danger), _) => "DANGER".to_string(),
                    (Some(SecurityStatus::Warn), _) => "WARN".to_string(),
                    (_, 1) => "ERR".to_string(),
                    (_, 2) => "WARN".to_string(),
                    (Some(SecurityStatus::Safe), 0) => "SAFE".to_string(),
                    _ => "OK".to_string(),
                };
                entries.push(DirEntrySummary {
                    name: rel,
                    format: rep.format,
                    size_bytes: rep.size_bytes,
                    summary,
                    status,
                    security: sec_status,
                });
            }
            Err(err) => {
                let sz = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                total_bytes = total_bytes.saturating_add(sz);
                anomalies.push(Anomaly {
                    severity: crate::ir::Severity::Error,
                    code: "parse_error".to_string(),
                    target: rel.clone(),
                    message: err,
                });
                entries.push(DirEntrySummary {
                    name: rel,
                    format: "error".to_string(),
                    size_bytes: sz,
                    summary: "failed to parse".to_string(),
                    status: "ERR".to_string(),
                    security: None,
                });
            }
        }
    }

    let security = worst_sec.map(|status| {
        let summary = match status {
            SecurityStatus::Safe => "all scanned checkpoints weights_only-compatible".to_string(),
            SecurityStatus::Warn => {
                format!("{} warning finding(s) in directory", sec_findings.len())
            }
            SecurityStatus::Danger => {
                format!(
                    "{} unsafe pickle finding(s) in directory",
                    sec_findings.len()
                )
            }
        };
        SecurityVerdict {
            status,
            summary,
            findings: sec_findings,
        }
    });

    let format = if opts.recursive {
        "directory (recursive)".to_string()
    } else {
        "directory".to_string()
    };

    Ok(InspectReport {
        path: dir.display().to_string(),
        format,
        size_bytes: total_bytes,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        security,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Directory {
            total_files,
            total_bytes,
            entries,
            truncated,
        },
        anomalies,
        next_hints: vec![format!("xpeek check {} -r", dir.display())],
    })
}

pub fn inspect_path(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let raw = path.to_string_lossy();
    if crate::remote::is_remote_str(&raw) {
        return crate::remote::inspect_remote(&raw, opts);
    }

    let start = Instant::now();
    if !path.exists() {
        return Err(format!("file not found: '{}'", path.display()));
    }
    if path.is_dir() {
        return inspect_directory(path, opts);
    }

    let (actual_path, lfs_info) = resolve_maybe_lfs(path);
    if let Some((oid, size_bytes, false)) = lfs_info {
        return Ok(InspectReport {
            path: path.display().to_string(),
            format: "git-lfs-pointer".to_string(),
            size_bytes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            security: None,
            model_summary: None,
            lora_summary: None,
            payload: ArtifactPayload::LfsPointer {
                oid,
                size_bytes,
                resolved_local: false,
            },
            anomalies: Vec::new(),
            next_hints: vec![format!("git lfs pull --include=\"{}\"", path.display())],
        });
    }

    let fmt = detect_format(&actual_path).or_else(|_| detect_format(path))?;
    let mut report = inspect_with_format(&actual_path, fmt, opts)?;

    report.path = path.display().to_string();
    if let Some((oid, _, true)) = lfs_info {
        report.format = format!("{} (git-lfs:{})", report.format, &oid[..8.min(oid.len())]);
    }
    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(report)
}

pub fn slice_tensor_or_table(
    path: &Path,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    slice_tensor_or_table_with_opts(path, selector, head, false)
}

pub fn slice_tensor_or_table_with_opts(
    path: &Path,
    selector: Option<&str>,
    head: usize,
    offline: bool,
) -> Result<String, String> {
    slice_tensor_or_table_with_budget(path, selector, head, offline, 24)
}

pub fn slice_tensor_or_table_with_budget(
    path: &Path,
    selector: Option<&str>,
    head: usize,
    offline: bool,
    remote_budget_mb: u64,
) -> Result<String, String> {
    let raw = path.to_string_lossy();
    if crate::remote::is_remote_str(&raw) {
        return crate::remote::slice_remote_with_budget(
            &raw,
            selector,
            head,
            offline,
            remote_budget_mb,
        );
    }
    let (actual_path, lfs_info) = resolve_maybe_lfs(path);
    if let Some((_, _, false)) = lfs_info {
        return Err("file is an unfetched Git LFS pointer; run `git lfs pull` first".to_string());
    }
    let fmt = detect_format(&actual_path).or_else(|_| detect_format(path))?;
    slice_with_format(&actual_path, fmt, selector, head)
}

#[derive(Debug, Clone)]
pub struct NamedTensorData {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub values: Option<Vec<f64>>,
}

pub fn resolve_diff_target_path(path: &Path) -> Result<PathBuf, String> {
    if !path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let idx_default = path.join("model.safetensors.index.json");
    if idx_default.is_file() {
        return Ok(idx_default);
    }
    let mut index_files = Vec::new();
    let mut st_files = Vec::new();
    let mut gguf_files = Vec::new();
    let entries = fs::read_dir(path)
        .map_err(|e| format!("failed to read directory '{}': {e}", path.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let fname = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if fname.ends_with(".safetensors.index.json") {
            index_files.push(p);
        } else if fname.ends_with(".safetensors") {
            st_files.push(p);
        } else if fname.ends_with(".gguf") {
            gguf_files.push(p);
        }
    }
    index_files.sort();
    st_files.sort();
    gguf_files.sort();
    if let Some(first) = index_files.into_iter().next() {
        return Ok(first);
    }
    let st_default = path.join("model.safetensors");
    if st_default.is_file() {
        return Ok(st_default);
    }
    let adapter_default = path.join("adapter_model.safetensors");
    if adapter_default.is_file() {
        return Ok(adapter_default);
    }
    if st_files.len() == 1 {
        return Ok(st_files.remove(0));
    }
    if gguf_files.len() == 1 {
        return Ok(gguf_files.remove(0));
    }
    Err(format!(
        "directory '{}' does not contain a single model checkpoint or .safetensors.index.json; pass a specific file",
        path.display()
    ))
}

pub fn load_named_tensors(
    path: &Path,
    max_elements: usize,
) -> Result<(String, Vec<NamedTensorData>), String> {
    load_named_tensors_filtered(path, max_elements, None)
}

pub fn load_named_tensors_filtered(
    path: &Path,
    max_elements: usize,
    filter: Option<&str>,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let resolved = resolve_diff_target_path(path)?;
    let (actual_path, lfs_info) = resolve_maybe_lfs(&resolved);
    if let Some((_, _, false)) = lfs_info {
        return Err(format!(
            "'{}' is an unfetched Git LFS pointer",
            path.display()
        ));
    }
    let fmt = detect_format(&actual_path).or_else(|_| detect_format(&resolved))?;
    match fmt {
        FileFormat::Safetensors => {
            safetensors::load_for_diff_filtered(&actual_path, max_elements, filter)
        }
        FileFormat::SafetensorsIndex => {
            safetensors::load_index_for_diff(&actual_path, max_elements, filter)
        }
        FileFormat::Npy => numpy::load_npy_for_diff(&actual_path, max_elements),
        FileFormat::Npz => numpy::load_npz_for_diff(&actual_path, max_elements),
        FileFormat::Gguf => gguf::load_for_diff_filtered(&actual_path, max_elements, filter),
        FileFormat::Onnx => onnx::load_for_diff(&actual_path, max_elements),
        FileFormat::PyTorchZip => pytorch::load_pytorch_zip_for_diff(&actual_path, max_elements),
        FileFormat::Pickle => pytorch::load_raw_pickle_for_diff(&actual_path),
        _ => Err(format!(
            "tensor diff is not supported for format {:?}; use tabular diff for CSV/TSV/JSONL/Parquet/Arrow",
            fmt
        )),
    }
}
