pub mod columnar;
pub mod gguf;
pub mod numpy;
pub mod onnx;
pub mod pickle;
pub mod pytorch;
pub mod safetensors;
pub mod tabular;

use crate::git;
use crate::ir::{ArtifactPayload, InspectReport};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;
use zip::ZipArchive;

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
        }
    }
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

pub fn resolve_maybe_lfs(path: &Path) -> (PathBuf, Option<(String, u64, bool)>) {
    if let Some((oid, size)) = git::parse_lfs_pointer(path) {
        if let Some(blob) = git::resolve_local_lfs_object(path, &oid) {
            return (blob, Some((oid, size, true)));
        }
        return (path.to_path_buf(), Some((oid, size, false)));
    }
    (path.to_path_buf(), None)
}

pub fn inspect_path(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let start = Instant::now();
    if !path.exists() {
        return Err(format!("file not found: '{}'", path.display()));
    }

    let (actual_path, lfs_info) = resolve_maybe_lfs(path);
    if let Some((oid, size_bytes, false)) = lfs_info {
        return Ok(InspectReport {
            path: path.display().to_string(),
            format: "git-lfs-pointer".to_string(),
            size_bytes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            security: None,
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
    let mut report = match fmt {
        FileFormat::Safetensors => safetensors::inspect(&actual_path, opts)?,
        FileFormat::SafetensorsIndex => safetensors::inspect_index(&actual_path, opts)?,
        FileFormat::Npy => numpy::inspect_npy(&actual_path, opts)?,
        FileFormat::Npz => numpy::inspect_npz(&actual_path, opts)?,
        FileFormat::Gguf => gguf::inspect(&actual_path, opts)?,
        FileFormat::Onnx => onnx::inspect(&actual_path, opts)?,
        FileFormat::PyTorchZip => {
            pytorch::inspect_pytorch_zip(&actual_path, opts, opts.verify_integrity)?
        }
        FileFormat::Pickle => pytorch::inspect_raw_pickle(&actual_path, opts)?,
        FileFormat::Parquet => columnar::inspect_parquet(&actual_path, opts)?,
        FileFormat::ArrowIpc => columnar::inspect_arrow_ipc(&actual_path, opts)?,
        FileFormat::Csv => tabular::inspect_delimited(&actual_path, b',', "csv", opts)?,
        FileFormat::Tsv => tabular::inspect_delimited(&actual_path, b'\t', "tsv", opts)?,
        FileFormat::Jsonl => tabular::inspect_jsonl(&actual_path, opts)?,
    };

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
    let (actual_path, lfs_info) = resolve_maybe_lfs(path);
    if let Some((_, _, false)) = lfs_info {
        return Err("file is an unfetched Git LFS pointer; run `git lfs pull` first".to_string());
    }
    let fmt = detect_format(&actual_path).or_else(|_| detect_format(path))?;
    match fmt {
        FileFormat::Safetensors => safetensors::slice_tensor(&actual_path, selector, head),
        FileFormat::Npy => numpy::slice_npy(&actual_path, head),
        FileFormat::Npz => numpy::slice_npz(&actual_path, selector, head),
        FileFormat::Onnx => onnx::slice_tensor(&actual_path, selector, head),
        FileFormat::PyTorchZip => pytorch::slice_pytorch_zip(&actual_path, selector, head),
        FileFormat::Pickle => Err(
            "tensor slicing is only supported for ZIP-serialized PyTorch checkpoints".to_string(),
        ),
        FileFormat::Parquet => columnar::slice_parquet(&actual_path, selector, head),
        FileFormat::ArrowIpc => columnar::slice_arrow_ipc(&actual_path, selector, head),
        FileFormat::Csv => tabular::slice_delimited(&actual_path, b',', selector, head),
        FileFormat::Tsv => tabular::slice_delimited(&actual_path, b'\t', selector, head),
        FileFormat::Jsonl => tabular::slice_jsonl(&actual_path, selector, head),
        FileFormat::Gguf => {
            Err("tensor slicing for quantized GGUF payloads is not yet implemented".to_string())
        }
        FileFormat::SafetensorsIndex => {
            Err("select a concrete .safetensors shard to slice".to_string())
        }
    }
}

#[derive(Debug, Clone)]
pub struct NamedTensorData {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub values: Option<Vec<f64>>,
}

pub fn load_named_tensors(
    path: &Path,
    max_elements: usize,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let (actual_path, lfs_info) = resolve_maybe_lfs(path);
    if let Some((_, _, false)) = lfs_info {
        return Err(format!(
            "'{}' is an unfetched Git LFS pointer",
            path.display()
        ));
    }
    let fmt = detect_format(&actual_path).or_else(|_| detect_format(path))?;
    match fmt {
        FileFormat::Safetensors => safetensors::load_for_diff(&actual_path, max_elements),
        FileFormat::Npy => numpy::load_npy_for_diff(&actual_path, max_elements),
        FileFormat::Npz => numpy::load_npz_for_diff(&actual_path, max_elements),
        FileFormat::Gguf => gguf::load_for_diff(&actual_path),
        FileFormat::Onnx => onnx::load_for_diff(&actual_path, max_elements),
        FileFormat::PyTorchZip => pytorch::load_pytorch_zip_for_diff(&actual_path, max_elements),
        FileFormat::Pickle => pytorch::load_raw_pickle_for_diff(&actual_path),
        _ => Err(format!(
            "tensor diff is not supported for format {:?}; use tabular diff for CSV/TSV/JSONL",
            fmt
        )),
    }
}
