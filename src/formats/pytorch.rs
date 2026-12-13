use crate::formats::pickle::{
    analyze_pickle, ObjectNode, PickleAnalysis, PickleArena, PickleValue,
};
use crate::formats::{InspectOptions, NamedTensorData};
use crate::ir::{Anomaly, ArtifactPayload, InspectReport, Severity, TensorInfo};
use crate::stats::{
    decode_values_from_raw_bytes, detect_numeric_anomalies, dtype_byte_size, stats_from_raw_bytes,
};
use globset::Glob;
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

const MAX_PICKLE_READ_BYTES: u64 = 128 * 1024 * 1024;
const MAX_TENSOR_ZIP_READ_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
struct ExtractedTensor {
    name: String,
    shape: Vec<u64>,
    dtype: String,
    numel: u64,
    nbytes: u64,
    storage_key: Option<String>,
    storage_offset: u64,
    contiguous: bool,
}

fn storage_class_to_dtype(name: &str) -> &'static str {
    match name {
        "FloatStorage" => "f32",
        "DoubleStorage" => "f64",
        "HalfStorage" => "f16",
        "BFloat16Storage" => "bf16",
        "LongStorage" => "i64",
        "IntStorage" => "i32",
        "ShortStorage" => "i16",
        "CharStorage" => "i8",
        "ByteStorage" | "UntypedStorage" | "_UntypedStorage" => "u8",
        "BoolStorage" => "bool",
        "Float8_e4m3fnStorage" => "f8_e4m3",
        "Float8_e5m2Storage" => "f8_e5m2",
        "ComplexFloatStorage" => "c64",
        "ComplexDoubleStorage" => "c128",
        "QUInt8Storage" => "qu8",
        "QInt8Storage" => "qi8",
        "QInt32Storage" => "qi32",
        _ => "unknown",
    }
}

fn is_row_major_contiguous(shape: &[u64], stride: &[u64]) -> bool {
    if shape.is_empty() {
        return true;
    }
    if stride.is_empty() {
        return true;
    }
    if shape.len() != stride.len() {
        return false;
    }
    let mut expected = 1u64;
    for (&dim, &st) in shape.iter().rev().zip(stride.iter().rev()) {
        if dim > 1 && st != expected {
            return false;
        }
        expected = expected.saturating_mul(dim.max(1));
    }
    true
}

fn extract_u64_seq(val: &PickleValue, arena: &PickleArena) -> Option<Vec<u64>> {
    let items: &[PickleValue] = match val {
        PickleValue::Tuple(v) => v,
        PickleValue::List(id) => &arena.lists[*id],
        PickleValue::Object(id) => {
            let obj = &arena.objects[*id];
            if obj.module == "torch" && obj.name == "Size" {
                if let Some(first) = obj.args.first() {
                    return extract_u64_seq(first, arena);
                }
            }
            return None;
        }
        _ => return None,
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            PickleValue::Int(i) if *i >= 0 => out.push(*i as u64),
            _ => return None,
        }
    }
    Some(out)
}

fn torch_dtype_name_to_dtype(raw: &str) -> Option<&'static str> {
    let clean = raw.strip_prefix("torch.").unwrap_or(raw);
    match clean {
        "float32" | "float" | "f32" => Some("f32"),
        "float64" | "double" | "f64" => Some("f64"),
        "float16" | "half" | "f16" => Some("f16"),
        "bfloat16" | "bf16" => Some("bf16"),
        "int64" | "long" | "i64" => Some("i64"),
        "int32" | "int" | "i32" => Some("i32"),
        "int16" | "short" | "i16" => Some("i16"),
        "int8" | "i8" => Some("i8"),
        "uint8" | "u8" => Some("u8"),
        "uint16" | "u16" => Some("u16"),
        "uint32" | "u32" => Some("u32"),
        "uint64" | "u64" => Some("u64"),
        "bool" => Some("bool"),
        "float8_e4m3fn" | "f8_e4m3" => Some("f8_e4m3"),
        "float8_e5m2" | "f8_e5m2" => Some("f8_e5m2"),
        "complex64" | "cfloat" | "c64" => Some("c64"),
        "complex128" | "cdouble" | "c128" => Some("c128"),
        "quint8" | "qu8" => Some("qu8"),
        "qint8" | "qi8" => Some("qi8"),
        "qint32" | "qi32" => Some("qi32"),
        _ => None,
    }
}

fn extract_dtype_from_value(val: &PickleValue, arena: &PickleArena) -> Option<&'static str> {
    match val {
        PickleValue::Global { module, name } if module == "torch" => {
            torch_dtype_name_to_dtype(name)
        }
        PickleValue::Str(s) => torch_dtype_name_to_dtype(s),
        PickleValue::Object(id) => {
            let obj = &arena.objects[*id];
            if obj.module == "torch" && obj.name == "dtype" {
                return obj
                    .args
                    .first()
                    .and_then(|arg| extract_dtype_from_value(arg, arena));
            }
            None
        }
        _ => None,
    }
}

fn extract_dtype_from_dict(dict_id: usize, arena: &PickleArena) -> Option<&'static str> {
    for (k, v) in &arena.dicts[dict_id] {
        if let PickleValue::Str(key) = k {
            if matches!(key.as_str(), "dtype" | "_dtype") {
                if let Some(dt) = extract_dtype_from_value(v, arena) {
                    return Some(dt);
                }
            }
        }
    }
    None
}

fn extract_typed_storage_dtype(obj: &ObjectNode, arena: &PickleArena) -> Option<&'static str> {
    for arg in &obj.args {
        if let Some(dt) = extract_dtype_from_value(arg, arena) {
            return Some(dt);
        }
    }
    if let Some(state) = &obj.state {
        match state {
            PickleValue::Dict(id) => {
                if let Some(dt) = extract_dtype_from_dict(*id, arena) {
                    return Some(dt);
                }
            }
            PickleValue::Tuple(items) => {
                for item in items {
                    if let PickleValue::Dict(id) = item {
                        if let Some(dt) = extract_dtype_from_dict(*id, arena) {
                            return Some(dt);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_storage_from_dict(
    dict_id: usize,
    arena: &PickleArena,
) -> Option<(String, Option<String>)> {
    for (k, v) in &arena.dicts[dict_id] {
        if let PickleValue::Str(key) = k {
            if matches!(
                key.as_str(),
                "wrap_storage" | "_untyped_storage" | "storage"
            ) {
                if let Some(info) = extract_storage_info(v, arena) {
                    return Some(info);
                }
            }
        }
    }
    None
}

fn extract_storage_from_state(
    state: &PickleValue,
    arena: &PickleArena,
) -> Option<(String, Option<String>)> {
    match state {
        PickleValue::Dict(id) => extract_storage_from_dict(*id, arena),
        PickleValue::Tuple(items) => {
            for item in items {
                if let PickleValue::Dict(id) = item {
                    if let Some(info) = extract_storage_from_dict(*id, arena) {
                        return Some(info);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn extract_storage_info(
    val: &PickleValue,
    arena: &PickleArena,
) -> Option<(String, Option<String>)> {
    match val {
        PickleValue::PersId(inner) => match inner.as_ref() {
            // PyTorch ZIP persistent ID: ('storage', <StorageClass>, <key>, <location>, <numel>)
            PickleValue::Tuple(parts) if parts.len() >= 3 => {
                let dtype = match &parts[1] {
                    PickleValue::Global { name, .. } => storage_class_to_dtype(name).to_string(),
                    PickleValue::Str(s) => storage_class_to_dtype(s).to_string(),
                    _ => "unknown".to_string(),
                };
                let key = match &parts[2] {
                    PickleValue::Str(s) => Some(s.clone()),
                    PickleValue::Int(i) => Some(i.to_string()),
                    _ => None,
                };
                Some((dtype, key))
            }
            _ => None,
        },
        PickleValue::Object(id) => {
            let obj = &arena.objects[*id];
            if obj.name == "TypedStorage" || obj.name == "_TypedStorage" {
                let explicit_dtype = extract_typed_storage_dtype(obj, arena);
                let inner = obj
                    .args
                    .first()
                    .and_then(|arg0| extract_storage_info(arg0, arena))
                    .or_else(|| {
                        obj.state
                            .as_ref()
                            .and_then(|st| extract_storage_from_state(st, arena))
                    });
                return match (inner, explicit_dtype) {
                    (Some((_, key)), Some(dt)) => Some((dt.to_string(), key)),
                    (Some(pair), None) => Some(pair),
                    (None, Some(dt)) => Some((dt.to_string(), None)),
                    (None, None) => None,
                };
            }
            None
        }
        _ => None,
    }
}

fn try_extract_tensor(
    name: &str,
    val: &PickleValue,
    arena: &PickleArena,
) -> Option<ExtractedTensor> {
    let PickleValue::Object(id) = val else {
        return None;
    };
    let obj = &arena.objects[*id];

    // Unwrap _rebuild_parameter(tensor, requires_grad, backward_hooks)
    if obj.module == "torch._utils"
        && (obj.name == "_rebuild_parameter" || obj.name == "_rebuild_parameter_with_state")
    {
        return obj
            .args
            .first()
            .and_then(|inner| try_extract_tensor(name, inner, arena));
    }

    if obj.module == "torch._utils"
        && matches!(
            obj.name.as_str(),
            "_rebuild_tensor" | "_rebuild_tensor_v2" | "_rebuild_tensor_v3"
        )
    {
        let (dtype, storage_key) = obj
            .args
            .first()
            .and_then(|s| extract_storage_info(s, arena))
            .unwrap_or_else(|| ("unknown".to_string(), None));
        let storage_offset = match obj.args.get(1) {
            Some(PickleValue::Int(i)) if *i >= 0 => *i as u64,
            _ => 0,
        };
        let shape = obj
            .args
            .get(2)
            .and_then(|s| extract_u64_seq(s, arena))
            .unwrap_or_default();
        let stride = obj
            .args
            .get(3)
            .and_then(|s| extract_u64_seq(s, arena))
            .unwrap_or_default();
        let numel = shape.iter().copied().fold(1u64, |a, d| a.saturating_mul(d));
        let elem_bytes = dtype_byte_size(&dtype).unwrap_or(0) as u64;
        let nbytes = numel.saturating_mul(elem_bytes);
        let contiguous = is_row_major_contiguous(&shape, &stride);
        return Some(ExtractedTensor {
            name: name.to_string(),
            shape,
            dtype,
            numel,
            nbytes,
            storage_key,
            storage_offset,
            contiguous,
        });
    }

    None
}

struct WalkCtx<'a> {
    arena: &'a PickleArena,
    visited_dicts: HashSet<usize>,
    visited_lists: HashSet<usize>,
    visited_objs: HashSet<usize>,
    tensors: Vec<ExtractedTensor>,
    metadata: BTreeMap<String, String>,
}

impl<'a> WalkCtx<'a> {
    fn walk(&mut self, prefix: &str, val: &PickleValue, depth: usize) {
        if depth > 32 {
            return;
        }
        let default_name = if prefix.is_empty() { "tensor" } else { prefix };
        if let Some(t) = try_extract_tensor(default_name, val, self.arena) {
            self.tensors.push(t);
            return;
        }

        match val {
            PickleValue::Dict(id) => {
                if !self.visited_dicts.insert(*id) {
                    return;
                }
                for (k, v) in &self.arena.dicts[*id] {
                    let key_str = match k {
                        PickleValue::Str(s) => s.clone(),
                        PickleValue::Int(i) => i.to_string(),
                        _ => continue,
                    };
                    let child = if prefix.is_empty() {
                        key_str.clone()
                    } else {
                        format!("{prefix}.{key_str}")
                    };
                    if depth == 0 {
                        match v {
                            PickleValue::Int(i) => {
                                self.metadata.insert(key_str, i.to_string());
                                continue;
                            }
                            PickleValue::Float(f) => {
                                self.metadata.insert(key_str, format!("{f:.6}"));
                                continue;
                            }
                            PickleValue::Bool(b) => {
                                self.metadata.insert(key_str, b.to_string());
                                continue;
                            }
                            PickleValue::Str(s) if s.len() <= 80 => {
                                self.metadata.insert(key_str, s.clone());
                                continue;
                            }
                            _ => {}
                        }
                    }
                    self.walk(&child, v, depth + 1);
                }
            }
            PickleValue::List(id) => {
                if !self.visited_lists.insert(*id) {
                    return;
                }
                for (i, item) in self.arena.lists[*id].iter().enumerate() {
                    let child = if prefix.is_empty() {
                        format!("item_{i}")
                    } else {
                        format!("{prefix}.{i}")
                    };
                    self.walk(&child, item, depth + 1);
                }
            }
            PickleValue::Tuple(items) => {
                for (i, item) in items.iter().enumerate() {
                    let child = if prefix.is_empty() {
                        format!("item_{i}")
                    } else {
                        format!("{prefix}.{i}")
                    };
                    self.walk(&child, item, depth + 1);
                }
            }
            PickleValue::Object(id) => {
                if !self.visited_objs.insert(*id) {
                    return;
                }
                if let Some(ref state) = self.arena.objects[*id].state {
                    self.walk(prefix, state, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn collect_tensors(analysis: &PickleAnalysis) -> (Vec<ExtractedTensor>, BTreeMap<String, String>) {
    let mut ctx = WalkCtx {
        arena: &analysis.arena,
        visited_dicts: HashSet::new(),
        visited_lists: HashSet::new(),
        visited_objs: HashSet::new(),
        tensors: Vec::new(),
        metadata: BTreeMap::new(),
    };
    for root in &analysis.roots {
        ctx.walk("", root, 0);
    }
    ctx.tensors.sort_by(|a, b| a.name.cmp(&b.name));
    (ctx.tensors, ctx.metadata)
}

/// Find the `<prefix>data.pkl` entry inside a PyTorch ZIP archive (works with any prefix).
pub fn find_zip_data_pkl(archive: &mut ZipArchive<File>) -> Option<(String, String)> {
    for i in 0..archive.len() {
        if let Ok(entry) = archive.by_index(i) {
            let name = entry.name().to_string();
            if name == "data.pkl" {
                return Some((String::new(), name));
            }
            if let Some(prefix) = name.strip_suffix("/data.pkl") {
                return Some((format!("{prefix}/"), name));
            }
        }
    }
    None
}

fn read_zip_big_endian(archive: &mut ZipArchive<File>, zip_prefix: &str) -> bool {
    let entry_name = format!("{zip_prefix}byteorder");
    let Ok(entry) = archive.by_name(&entry_name) else {
        return false;
    };
    let mut buf = String::new();
    if entry.take(32).read_to_string(&mut buf).is_ok() {
        return buf.trim().eq_ignore_ascii_case("big");
    }
    false
}

fn read_zip_tensor_bytes(
    archive: &mut ZipArchive<File>,
    zip_prefix: &str,
    t: &ExtractedTensor,
    max_elements: usize,
) -> Option<Vec<u8>> {
    if !t.contiguous {
        return None;
    }
    let key = t.storage_key.as_deref()?;
    let elem_size = dtype_byte_size(&t.dtype)?;
    if elem_size == 0 || t.numel == 0 {
        return None;
    }
    let entry_name = format!("{zip_prefix}data/{key}");
    let mut entry = archive.by_name(&entry_name).ok()?;
    let skip_bytes = t.storage_offset.checked_mul(elem_size as u64)?;
    let want_elems = if max_elements > 0 {
        (t.numel as usize).min(max_elements)
    } else {
        t.numel as usize
    };
    let want_bytes = want_elems
        .checked_mul(elem_size)?
        .min(MAX_TENSOR_ZIP_READ_BYTES);
    if skip_bytes > MAX_TENSOR_ZIP_READ_BYTES as u64 {
        return None;
    }

    // Stream past storage_offset without allocating the full storage blob.
    if skip_bytes > 0 {
        let mut discarded = 0u64;
        let mut scratch = [0u8; 8192];
        while discarded < skip_bytes {
            let to_read = ((skip_bytes - discarded) as usize).min(scratch.len());
            let n = entry.read(&mut scratch[..to_read]).ok()?;
            if n == 0 {
                return None;
            }
            discarded += n as u64;
        }
    }

    let mut buf = Vec::with_capacity(want_bytes);
    entry.take(want_bytes as u64).read_to_end(&mut buf).ok()?;
    Some(buf)
}

pub fn inspect_pytorch_zip(
    path: &Path,
    opts: &InspectOptions,
    verify_storages: bool,
) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    let mut archive =
        ZipArchive::new(file).map_err(|e| format!("invalid PyTorch ZIP archive: {e}"))?;

    let (zip_prefix, pkl_name) = find_zip_data_pkl(&mut archive)
        .ok_or_else(|| "ZIP archive does not contain a PyTorch data.pkl entry".to_string())?;

    let mut pkl_bytes = Vec::new();
    {
        let pkl_entry = archive
            .by_name(&pkl_name)
            .map_err(|e| format!("failed to open {pkl_name}: {e}"))?;
        if pkl_entry.size() > MAX_PICKLE_READ_BYTES {
            return Err(format!(
                "{pkl_name} is too large ({} bytes)",
                pkl_entry.size()
            ));
        }
        pkl_entry
            .take(MAX_PICKLE_READ_BYTES)
            .read_to_end(&mut pkl_bytes)
            .map_err(|e| format!("failed to read {pkl_name}: {e}"))?;
    }

    let big_endian = read_zip_big_endian(&mut archive, &zip_prefix);
    let analysis = analyze_pickle(&pkl_bytes)?;
    let (all_tensors, mut metadata) = collect_tensors(&analysis);
    metadata.insert("pickle_protocol".to_string(), analysis.protocol.to_string());
    if big_endian {
        metadata.insert("byteorder".to_string(), "big".to_string());
    }

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut anomalies: Vec<Anomaly> = Vec::new();
    if verify_storages {
        for t in &all_tensors {
            if let Some(key) = &t.storage_key {
                let entry_name = format!("{zip_prefix}data/{key}");
                match archive.by_name(&entry_name) {
                    Ok(entry) => {
                        let elem_size = dtype_byte_size(&t.dtype).unwrap_or(0) as u64;
                        let needed = t
                            .storage_offset
                            .saturating_mul(elem_size)
                            .saturating_add(t.nbytes);
                        if elem_size > 0 && entry.size() < needed {
                            anomalies.push(Anomaly {
                                severity: Severity::Error,
                                code: "truncated_storage".to_string(),
                                target: t.name.clone(),
                                message: format!(
                                    "storage {entry_name} has {} bytes, needs at least {needed}",
                                    entry.size()
                                ),
                            });
                        }
                    }
                    Err(_) => {
                        anomalies.push(Anomaly {
                            severity: Severity::Error,
                            code: "missing_storage".to_string(),
                            target: t.name.clone(),
                            message: format!("missing ZIP storage blob '{entry_name}'"),
                        });
                    }
                }
            }
        }
    }

    let mut total_params = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_tensor_numels: Vec<(String, u64)> = Vec::with_capacity(all_tensors.len());
    let mut all_tensor_shapes: Vec<(String, Vec<u64>)> = Vec::with_capacity(all_tensors.len());
    let mut matched = Vec::new();
    for t in all_tensors {
        total_params = total_params.saturating_add(t.numel);
        all_tensor_numels.push((t.name.clone(), t.numel));
        all_tensor_shapes.push((t.name.clone(), t.shape.clone()));
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t.nbytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        matched.push(t);
    }

    let total_matched = matched.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);

    let mut tensors = Vec::with_capacity(show);
    for t in matched.into_iter().take(show) {
        let stats = if opts.with_stats {
            read_zip_tensor_bytes(&mut archive, &zip_prefix, &t, opts.max_elements).and_then(
                |raw| {
                    let s = stats_from_raw_bytes(&raw, &t.dtype, big_endian, opts.max_elements);
                    if let Some(ref st) = s {
                        detect_numeric_anomalies(&t.name, st, &mut anomalies);
                    }
                    s
                },
            )
        } else {
            None
        };
        tensors.push(TensorInfo {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            nbytes: t.nbytes,
            numel: t.numel,
            compression: None,
            stats,
        });
    }

    let first_name = tensors
        .first()
        .map(|t| t.name.clone())
        .unwrap_or_else(|| "<tensor>".to_string());
    let hints = vec![
        format!("xpeek check {}", path.display()),
        format!("xpeek stats {} --filter \"{}\"", path.display(), first_name),
    ];

    let model_summary = crate::model_meta::load_sibling_config(path).and_then(|cfg| {
        crate::model_meta::analyze_model_config(&cfg, size_bytes, total_params, &all_tensor_numels)
    });
    let adapter_cfg = crate::model_meta::load_sibling_adapter_config(path);
    let lora_summary = crate::model_meta::build_lora_summary(
        adapter_cfg.as_deref(),
        &all_tensor_shapes,
        Vec::new(),
        &mut anomalies,
    );

    Ok(InspectReport {
        path: path.display().to_string(),
        format: format!("pytorch-zip (pickle v{})", analysis.protocol),
        size_bytes,
        elapsed_ms: 0.0,
        security: Some(analysis.security),
        model_summary,
        lora_summary,
        payload: ArtifactPayload::TensorTree {
            tensor_count: total_matched,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata,
            tensors,
            truncated,
        },
        anomalies,
        next_hints: hints,
    })
}

pub fn inspect_pickle_bytes(
    bytes: &[u8],
    display_path: &str,
    format_prefix: &str,
    size_bytes: u64,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let analysis = analyze_pickle(bytes)?;
    let (all_tensors, mut metadata) = collect_tensors(&analysis);
    metadata.insert("pickle_protocol".to_string(), analysis.protocol.to_string());
    metadata.insert("opcodes_scanned".to_string(), analysis.op_count.to_string());

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut total_params = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_tensor_numels: Vec<(String, u64)> = Vec::with_capacity(all_tensors.len());
    let mut all_tensor_shapes: Vec<(String, Vec<u64>)> = Vec::with_capacity(all_tensors.len());
    let mut matched = Vec::new();
    for t in all_tensors {
        total_params = total_params.saturating_add(t.numel);
        all_tensor_numels.push((t.name.clone(), t.numel));
        all_tensor_shapes.push((t.name.clone(), t.shape.clone()));
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t.nbytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        matched.push(t);
    }

    let total_matched = matched.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);
    let tensors: Vec<TensorInfo> = matched
        .into_iter()
        .take(show)
        .map(|t| TensorInfo {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            nbytes: t.nbytes,
            numel: t.numel,
            compression: None,
            stats: None,
        })
        .collect();

    let mut anomalies = Vec::new();
    let lora_summary =
        crate::model_meta::build_lora_summary(None, &all_tensor_shapes, Vec::new(), &mut anomalies);
    let _ = all_tensor_numels;

    Ok(InspectReport {
        path: display_path.to_string(),
        format: format!("{format_prefix} (pickle v{})", analysis.protocol),
        size_bytes,
        elapsed_ms: 0.0,
        security: Some(analysis.security),
        model_summary: None,
        lora_summary,
        payload: ArtifactPayload::TensorTree {
            tensor_count: total_matched,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata,
            tensors,
            truncated,
        },
        anomalies,
        next_hints: vec![format!("xpeek check {display_path}")],
    })
}

pub fn load_pickle_bytes_for_diff(
    bytes: &[u8],
    format_prefix: &str,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let analysis = analyze_pickle(bytes)?;
    let (tensors, _) = collect_tensors(&analysis);
    let out = tensors
        .into_iter()
        .map(|t| NamedTensorData {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            values: None,
        })
        .collect();
    Ok((
        format!("{format_prefix} (pickle v{})", analysis.protocol),
        out,
    ))
}

pub fn inspect_raw_pickle(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes == 0 {
        return Err("empty pickle file".to_string());
    }

    let mut bytes = Vec::new();
    file.take(MAX_PICKLE_READ_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;

    let analysis = analyze_pickle(&bytes)?;
    let (all_tensors, mut metadata) = collect_tensors(&analysis);
    metadata.insert("pickle_protocol".to_string(), analysis.protocol.to_string());
    metadata.insert("opcodes_scanned".to_string(), analysis.op_count.to_string());

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut total_params = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_tensor_numels: Vec<(String, u64)> = Vec::with_capacity(all_tensors.len());
    let mut all_tensor_shapes: Vec<(String, Vec<u64>)> = Vec::with_capacity(all_tensors.len());
    let mut matched = Vec::new();
    for t in all_tensors {
        total_params = total_params.saturating_add(t.numel);
        all_tensor_numels.push((t.name.clone(), t.numel));
        all_tensor_shapes.push((t.name.clone(), t.shape.clone()));
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t.nbytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        matched.push(t);
    }

    let total_matched = matched.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);
    let tensors: Vec<TensorInfo> = matched
        .into_iter()
        .take(show)
        .map(|t| TensorInfo {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            nbytes: t.nbytes,
            numel: t.numel,
            compression: None,
            stats: None,
        })
        .collect();

    let mut anomalies = Vec::new();
    let model_summary = crate::model_meta::load_sibling_config(path).and_then(|cfg| {
        crate::model_meta::analyze_model_config(&cfg, size_bytes, total_params, &all_tensor_numels)
    });
    let adapter_cfg = crate::model_meta::load_sibling_adapter_config(path);
    let lora_summary = crate::model_meta::build_lora_summary(
        adapter_cfg.as_deref(),
        &all_tensor_shapes,
        Vec::new(),
        &mut anomalies,
    );

    Ok(InspectReport {
        path: path.display().to_string(),
        format: format!("pickle v{}", analysis.protocol),
        size_bytes,
        elapsed_ms: 0.0,
        security: Some(analysis.security),
        model_summary,
        lora_summary,
        payload: ArtifactPayload::TensorTree {
            tensor_count: total_matched,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata,
            tensors,
            truncated,
        },
        anomalies,
        next_hints: vec![format!("xpeek check {}", path.display())],
    })
}

pub fn slice_pytorch_zip(
    path: &Path,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut archive =
        ZipArchive::new(file).map_err(|e| format!("invalid PyTorch ZIP archive: {e}"))?;
    let (zip_prefix, pkl_name) = find_zip_data_pkl(&mut archive)
        .ok_or_else(|| "ZIP archive does not contain data.pkl".to_string())?;
    let mut pkl_bytes = Vec::new();
    archive
        .by_name(&pkl_name)
        .map_err(|e| format!("failed to read {pkl_name}: {e}"))?
        .take(MAX_PICKLE_READ_BYTES)
        .read_to_end(&mut pkl_bytes)
        .map_err(|e| format!("read error: {e}"))?;

    let big_endian = read_zip_big_endian(&mut archive, &zip_prefix);
    let analysis = analyze_pickle(&pkl_bytes)?;
    let (tensors, _) = collect_tensors(&analysis);
    let target = match selector {
        Some(sel) => tensors
            .iter()
            .find(|t| t.name == sel)
            .ok_or_else(|| format!("tensor '{sel}' not found in '{}'", path.display()))?,
        None => tensors
            .first()
            .ok_or_else(|| "no tensors found in PyTorch checkpoint".to_string())?,
    };
    let raw = read_zip_tensor_bytes(&mut archive, &zip_prefix, target, head).ok_or_else(|| {
        format!(
            "cannot slice tensor '{}' (non-contiguous or missing storage)",
            target.name
        )
    })?;
    let vals = decode_values_from_raw_bytes(&raw, &target.dtype, big_endian, head)
        .ok_or_else(|| format!("unsupported dtype '{}' for slicing", target.dtype))?;
    let formatted: Vec<String> = vals.iter().map(|v| format!("{v:.6}")).collect();
    Ok(format!(
        "{} ({}, {:?}) first {} values:\n[{}]",
        target.name,
        target.dtype,
        target.shape,
        vals.len(),
        formatted.join(", ")
    ))
}

pub fn load_pytorch_zip_for_diff(
    path: &Path,
    max_elements: usize,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut archive =
        ZipArchive::new(file).map_err(|e| format!("invalid PyTorch ZIP archive: {e}"))?;
    let (zip_prefix, pkl_name) = find_zip_data_pkl(&mut archive)
        .ok_or_else(|| "ZIP archive does not contain data.pkl".to_string())?;
    let mut pkl_bytes = Vec::new();
    archive
        .by_name(&pkl_name)
        .map_err(|e| format!("failed to read {pkl_name}: {e}"))?
        .take(MAX_PICKLE_READ_BYTES)
        .read_to_end(&mut pkl_bytes)
        .map_err(|e| format!("read error: {e}"))?;

    let big_endian = read_zip_big_endian(&mut archive, &zip_prefix);
    let analysis = analyze_pickle(&pkl_bytes)?;
    let (tensors, _) = collect_tensors(&analysis);
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        let values = read_zip_tensor_bytes(&mut archive, &zip_prefix, &t, max_elements)
            .and_then(|raw| decode_values_from_raw_bytes(&raw, &t.dtype, big_endian, max_elements));
        out.push(NamedTensorData {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            values,
        });
    }
    Ok((format!("pytorch-zip (pickle v{})", analysis.protocol), out))
}

pub fn load_raw_pickle_for_diff(path: &Path) -> Result<(String, Vec<NamedTensorData>), String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PICKLE_READ_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let analysis = analyze_pickle(&bytes)?;
    let (tensors, _) = collect_tensors(&analysis);
    let out = tensors
        .into_iter()
        .map(|t| NamedTensorData {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            values: None,
        })
        .collect();
    Ok((format!("pickle v{}", analysis.protocol), out))
}
