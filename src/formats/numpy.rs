use crate::formats::{InspectOptions, NamedTensorData};
use crate::ir::{Anomaly, ArtifactPayload, InspectReport, Severity, TensorInfo};
use crate::stats::{
    decode_values_from_raw_bytes, detect_numeric_anomalies, dtype_byte_size, stats_from_raw_bytes,
};
use globset::Glob;
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

#[derive(Debug, Clone)]
pub struct NpyHeader {
    pub version: (u8, u8),
    pub dtype: String,
    pub big_endian: bool,
    pub fortran_order: bool,
    pub shape: Vec<u64>,
    pub data_offset: usize,
}

pub fn parse_npy_header(bytes: &[u8]) -> Result<NpyHeader, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("invalid .npy file: missing \\x93NUMPY magic".to_string());
    }
    let major = bytes[6];
    let minor = bytes[7];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("invalid .npy v2/v3 header: truncated".to_string());
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        _ => return Err(format!("unsupported .npy format version {major}.{minor}")),
    };
    let data_offset = hdr_start + hdr_len;
    if data_offset > bytes.len() {
        return Err("truncated .npy header dictionary".to_string());
    }
    let dict = std::str::from_utf8(&bytes[hdr_start..data_offset])
        .map_err(|e| format!("invalid .npy header encoding: {e}"))?;

    let descr = extract_quoted_field(dict, "descr")
        .ok_or_else(|| "missing 'descr' in .npy header".to_string())?;
    let (dtype, big_endian) = parse_numpy_descr(&descr);
    let fortran_order =
        dict.contains("'fortran_order': True") || dict.contains("\"fortran_order\": True");
    let shape = extract_shape(dict).ok_or_else(|| "missing 'shape' in .npy header".to_string())?;

    Ok(NpyHeader {
        version: (major, minor),
        dtype,
        big_endian,
        fortran_order,
        shape,
        data_offset,
    })
}

fn extract_quoted_field(dict: &str, key: &str) -> Option<String> {
    let patterns = [format!("'{key}'"), format!("\"{key}\"")];
    let pos = patterns.iter().find_map(|p| dict.find(p))?;
    let after_colon = dict[pos..].split_once(':')?.1.trim_start();
    let quote = after_colon.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let rest = &after_colon[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_string())
}

fn extract_shape(dict: &str) -> Option<Vec<u64>> {
    let pos = dict.find("'shape'").or_else(|| dict.find("\"shape\""))?;
    let after = dict[pos..].split_once(':')?.1;
    let open = after.find('(')?;
    let close = after[open..].find(')')?;
    let inner = after[open + 1..open + close].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        dims.push(p.parse::<u64>().ok()?);
    }
    Some(dims)
}

fn parse_numpy_descr(descr: &str) -> (String, bool) {
    let big_endian = descr.starts_with('>');
    let core = descr.trim_start_matches(['<', '>', '|', '=']);
    let norm = match core {
        "b1" => "bool",
        "i1" => "i8",
        "u1" => "u8",
        "i2" => "i16",
        "u2" => "u16",
        "f2" => "f16",
        "i4" => "i32",
        "u4" => "u32",
        "f4" => "f32",
        "i8" => "i64",
        "u8" => "u64",
        "f8" => "f64",
        other => return (other.to_string(), big_endian),
    };
    (norm.to_string(), big_endian)
}

pub fn inspect_npy_header_bytes(
    bytes: &[u8],
    display_path: &str,
    size_bytes: u64,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let hdr = parse_npy_header(bytes)?;
    let numel = hdr
        .shape
        .iter()
        .copied()
        .fold(1u64, |a, d| a.saturating_mul(d));
    let payload_bytes = size_bytes.saturating_sub(hdr.data_offset as u64);
    let mut anomalies: Vec<Anomaly> = Vec::new();
    let name = display_path
        .rsplit(['/', '\\'])
        .next()
        .and_then(|s| s.strip_suffix(".npy"))
        .unwrap_or("array")
        .to_string();

    if opts.verify_integrity && size_bytes > 0 {
        if let Some(elem_size) = dtype_byte_size(&hdr.dtype) {
            let expected = numel.saturating_mul(elem_size as u64);
            if payload_bytes < expected {
                anomalies.push(Anomaly {
                    severity: Severity::Error,
                    code: "truncated_payload".to_string(),
                    target: name.clone(),
                    message: format!(
                        "payload has {payload_bytes} bytes, expected at least {expected}"
                    ),
                });
            }
        }
    }

    let mut metadata = BTreeMap::new();
    metadata.insert(
        "npy_version".to_string(),
        format!("{}.{}", hdr.version.0, hdr.version.1),
    );
    metadata.insert(
        "order".to_string(),
        if hdr.fortran_order { "F" } else { "C" }.to_string(),
    );
    let mut dtype_counts = BTreeMap::new();
    dtype_counts.insert(hdr.dtype.clone(), 1);
    let mut dtype_bytes = BTreeMap::new();
    dtype_bytes.insert(hdr.dtype.clone(), payload_bytes);

    Ok(InspectReport {
        path: display_path.to_string(),
        format: "npy".to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::TensorTree {
            tensor_count: 1,
            total_params: numel,
            dtype_counts,
            dtype_bytes,
            metadata,
            tensors: vec![TensorInfo {
                name,
                shape: hdr.shape,
                dtype: hdr.dtype,
                nbytes: payload_bytes,
                numel,
                compression: None,
                stats: None,
            }],
            truncated: 0,
        },
        anomalies,
        next_hints: Vec::new(),
    })
}

pub fn load_npy_header_for_diff(bytes: &[u8]) -> Result<(String, Vec<NamedTensorData>), String> {
    let hdr = parse_npy_header(bytes)?;
    Ok((
        "npy".to_string(),
        vec![NamedTensorData {
            name: "array".to_string(),
            shape: hdr.shape,
            dtype: hdr.dtype,
            values: None,
        }],
    ))
}

pub fn inspect_npy(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 10 {
        return Err("invalid .npy file: smaller than 10-byte header".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    let hdr = parse_npy_header(&mmap)?;

    let numel = hdr
        .shape
        .iter()
        .copied()
        .fold(1u64, |a, d| a.saturating_mul(d));
    let payload_bytes = size_bytes.saturating_sub(hdr.data_offset as u64);
    let mut anomalies: Vec<Anomaly> = Vec::new();
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("array")
        .to_string();

    if opts.verify_integrity {
        if let Some(elem_size) = dtype_byte_size(&hdr.dtype) {
            let expected = numel.saturating_mul(elem_size as u64);
            if payload_bytes < expected {
                anomalies.push(Anomaly {
                    severity: Severity::Error,
                    code: "truncated_payload".to_string(),
                    target: name.clone(),
                    message: format!(
                        "payload has {payload_bytes} bytes, expected at least {expected}"
                    ),
                });
            }
        }
    }

    let stats = if opts.with_stats && hdr.data_offset <= mmap.len() {
        let s = stats_from_raw_bytes(
            &mmap[hdr.data_offset..],
            &hdr.dtype,
            hdr.big_endian,
            opts.max_elements,
        );
        if let Some(ref st) = s {
            detect_numeric_anomalies(&name, st, &mut anomalies);
        }
        s
    } else {
        None
    };

    let mut metadata = BTreeMap::new();
    metadata.insert(
        "npy_version".to_string(),
        format!("{}.{}", hdr.version.0, hdr.version.1),
    );
    metadata.insert(
        "order".to_string(),
        if hdr.fortran_order { "F" } else { "C" }.to_string(),
    );
    let mut dtype_counts = BTreeMap::new();
    dtype_counts.insert(hdr.dtype.clone(), 1);
    let mut dtype_bytes = BTreeMap::new();
    dtype_bytes.insert(hdr.dtype.clone(), payload_bytes);

    Ok(InspectReport {
        path: path.display().to_string(),
        format: "npy".to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::TensorTree {
            tensor_count: 1,
            total_params: numel,
            dtype_counts,
            dtype_bytes,
            metadata,
            tensors: vec![TensorInfo {
                name,
                shape: hdr.shape,
                dtype: hdr.dtype,
                nbytes: payload_bytes,
                numel,
                compression: None,
                stats,
            }],
            truncated: 0,
        },
        anomalies,
        next_hints: vec![
            format!("xpeek stats {}", path.display()),
            format!("xpeek slice {}", path.display()),
        ],
    })
}

pub fn inspect_npz(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    let mut archive =
        ZipArchive::new(file).map_err(|e| format!("invalid .npz zip archive: {e}"))?;

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut names: Vec<(String, usize)> = (0..archive.len())
        .filter_map(|i| {
            let entry = archive.by_index(i).ok()?;
            let raw_name = entry.name().to_string();
            let clean = raw_name
                .strip_suffix(".npy")
                .unwrap_or(&raw_name)
                .to_string();
            Some((clean, i))
        })
        .collect();
    names.sort_by(|a, b| a.0.cmp(&b.0));

    let mut total_params = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut anomalies = Vec::new();
    let mut matched_total = 0usize;

    for (name, idx) in names {
        let mut entry = archive
            .by_index(idx)
            .map_err(|e| format!("zip entry read error: {e}"))?;
        let uncompressed = entry.size();
        let comp = format!("{:?}", entry.compression()).to_ascii_lowercase();

        // Peek only the first 4 KB of the decompressed stream for L1 header inspection.
        let mut prefix = vec![0u8; 4096.min(uncompressed as usize)];
        let read_n = read_exact_or_eof(&mut entry, &mut prefix)?;
        prefix.truncate(read_n);

        let (shape, dtype, big_endian, hdr_offset) = match parse_npy_header(&prefix) {
            Ok(h) => (h.shape, h.dtype, h.big_endian, h.data_offset),
            Err(_) => (Vec::new(), "bytes".to_string(), false, 0),
        };
        let numel = shape.iter().copied().fold(1u64, |a, d| a.saturating_mul(d));
        let entry_nbytes = uncompressed.saturating_sub(hdr_offset as u64);
        total_params = total_params.saturating_add(numel);
        *dtype_counts.entry(dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(dtype.clone()).or_insert(0) += entry_nbytes;

        if let Some(m) = &matcher {
            if !m.is_match(&name) {
                continue;
            }
        }
        matched_total += 1;
        if opts.limit > 0 && tensors.len() >= opts.limit {
            continue;
        }

        let stats = if opts.with_stats && dtype_byte_size(&dtype).is_some() {
            // Read up to 64 MB cap per entry for stats to protect against OOM.
            let max_bytes = (64 * 1024 * 1024usize).min(uncompressed as usize);
            let mut rest = Vec::with_capacity(max_bytes);
            rest.extend_from_slice(&prefix);
            let remaining = max_bytes.saturating_sub(rest.len());
            if remaining > 0 {
                let mut take = entry.take(remaining as u64);
                let _ = take.read_to_end(&mut rest);
            }
            if hdr_offset <= rest.len() {
                let s = stats_from_raw_bytes(
                    &rest[hdr_offset..],
                    &dtype,
                    big_endian,
                    opts.max_elements,
                );
                if let Some(ref st) = s {
                    detect_numeric_anomalies(&name, st, &mut anomalies);
                }
                s
            } else {
                None
            }
        } else {
            None
        };

        tensors.push(TensorInfo {
            name,
            shape,
            dtype,
            nbytes: uncompressed.saturating_sub(hdr_offset as u64),
            numel,
            compression: Some(comp),
            stats,
        });
    }

    let truncated = matched_total.saturating_sub(tensors.len());
    Ok(InspectReport {
        path: path.display().to_string(),
        format: "npz".to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::TensorTree {
            tensor_count: matched_total,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata: BTreeMap::new(),
            tensors,
            truncated,
        },
        anomalies,
        next_hints: vec![format!("xpeek stats {}", path.display())],
    })
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut total = 0;
    while total < buf.len() {
        match r.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) => return Err(format!("read error: {e}")),
        }
    }
    Ok(total)
}

pub fn slice_npy(path: &Path, head: usize) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 10 {
        return Err("invalid .npy file: smaller than 10-byte header".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    let hdr = parse_npy_header(&mmap)?;
    let vals =
        decode_values_from_raw_bytes(&mmap[hdr.data_offset..], &hdr.dtype, hdr.big_endian, head)
            .ok_or_else(|| format!("unsupported dtype '{}' for slicing", hdr.dtype))?;
    let formatted: Vec<String> = vals.iter().map(|v| format!("{v:.6}")).collect();
    Ok(format!(
        "{} ({}, {:?}) first {} values:\n[{}]",
        path.display(),
        hdr.dtype,
        hdr.shape,
        vals.len(),
        formatted.join(", ")
    ))
}

pub fn slice_npz(path: &Path, selector: Option<&str>, head: usize) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut archive = ZipArchive::new(file).map_err(|e| format!("invalid .npz: {e}"))?;
    let target_idx = match selector {
        Some(sel) => {
            let with_ext = format!("{sel}.npy");
            (0..archive.len())
                .find(|&i| {
                    archive
                        .by_index(i)
                        .map(|e| e.name() == sel || e.name() == with_ext)
                        .unwrap_or(false)
                })
                .ok_or_else(|| format!("array '{sel}' not found in '{}'", path.display()))?
        }
        None => 0,
    };
    let entry = archive
        .by_index(target_idx)
        .map_err(|e| format!("zip entry error: {e}"))?;
    let name = entry
        .name()
        .strip_suffix(".npy")
        .unwrap_or(entry.name())
        .to_string();
    let mut buf = Vec::new();
    let elem_cap = (head * 16 + 4096).max(8192) as u64;
    entry
        .take(elem_cap)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read failed: {e}"))?;
    let hdr = parse_npy_header(&buf)?;
    let vals =
        decode_values_from_raw_bytes(&buf[hdr.data_offset..], &hdr.dtype, hdr.big_endian, head)
            .ok_or_else(|| format!("unsupported dtype '{}' for slicing", hdr.dtype))?;
    let formatted: Vec<String> = vals.iter().map(|v| format!("{v:.6}")).collect();
    Ok(format!(
        "{} ({}, {:?}) first {} values:\n[{}]",
        name,
        hdr.dtype,
        hdr.shape,
        vals.len(),
        formatted.join(", ")
    ))
}

pub fn load_npy_for_diff(
    path: &Path,
    max_elements: usize,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 10 {
        return Err("invalid .npy file: smaller than 10-byte header".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    let hdr = parse_npy_header(&mmap)?;
    let values = decode_values_from_raw_bytes(
        &mmap[hdr.data_offset..],
        &hdr.dtype,
        hdr.big_endian,
        max_elements,
    );
    Ok((
        "npy".to_string(),
        vec![NamedTensorData {
            name: "array".to_string(),
            shape: hdr.shape,
            dtype: hdr.dtype,
            values,
        }],
    ))
}

pub fn load_npz_for_diff(
    path: &Path,
    max_elements: usize,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut archive = ZipArchive::new(file).map_err(|e| format!("invalid .npz: {e}"))?;
    let mut out = Vec::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| format!("zip error: {e}"))?;
        let name = entry
            .name()
            .strip_suffix(".npy")
            .unwrap_or(entry.name())
            .to_string();
        let cap = ((max_elements * 8) + 4096).min(64 * 1024 * 1024) as u64;
        let mut buf = Vec::new();
        entry
            .take(cap)
            .read_to_end(&mut buf)
            .map_err(|e| format!("read error: {e}"))?;
        if let Ok(hdr) = parse_npy_header(&buf) {
            let values = decode_values_from_raw_bytes(
                &buf[hdr.data_offset..],
                &hdr.dtype,
                hdr.big_endian,
                max_elements,
            );
            out.push(NamedTensorData {
                name,
                shape: hdr.shape,
                dtype: hdr.dtype,
                values,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(("npz".to_string(), out))
}
