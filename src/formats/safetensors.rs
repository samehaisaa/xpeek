use crate::formats::{InspectOptions, NamedTensorData};
use crate::ir::{Anomaly, ArtifactPayload, InspectReport, Severity, TensorInfo};
use crate::stats::{
    decode_values_from_raw_bytes, detect_numeric_anomalies, dtype_byte_size, stats_from_raw_bytes,
};
use globset::Glob;
use memmap2::Mmap;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Component, Path, PathBuf};

pub(crate) struct RawTensorMeta {
    pub(crate) name: String,
    pub(crate) dtype: String,
    pub(crate) shape: Vec<u64>,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

fn norm_dtype(st: &str) -> String {
    match st {
        "F64" => "f64",
        "F32" => "f32",
        "F16" => "f16",
        "BF16" => "bf16",
        "I64" => "i64",
        "I32" => "i32",
        "I16" => "i16",
        "I8" => "i8",
        "U64" => "u64",
        "U32" => "u32",
        "U16" => "u16",
        "U8" => "u8",
        "BOOL" => "bool",
        "F8_E4M3" => "f8_e4m3",
        "F8_E5M2" => "f8_e5m2",
        other => return other.to_ascii_lowercase(),
    }
    .to_string()
}

pub(crate) struct ParsedHeader {
    pub(crate) data_offset: usize,
    pub(crate) metadata: BTreeMap<String, String>,
    pub(crate) tensors: Vec<RawTensorMeta>,
}

pub(crate) fn parse_header(mmap: &[u8]) -> Result<ParsedHeader, String> {
    if mmap.len() < 8 {
        return Err("invalid safetensors file: smaller than 8-byte header length".to_string());
    }
    let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
    let data_offset = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "invalid safetensors header length overflow".to_string())?;
    if data_offset > mmap.len() {
        return Err(format!(
            "invalid safetensors header: claims {} bytes but file is {} bytes",
            data_offset,
            mmap.len()
        ));
    }
    let header_str = std::str::from_utf8(&mmap[8..data_offset])
        .map_err(|e| format!("invalid UTF-8 in safetensors header: {e}"))?;
    let root: Value = serde_json::from_str(header_str)
        .map_err(|e| format!("invalid JSON in safetensors header: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "safetensors header root must be a JSON object".to_string())?;

    let mut metadata = BTreeMap::new();
    let mut tensors = Vec::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            if let Some(m) = v.as_object() {
                for (mk, mv) in m {
                    let s = mv
                        .as_str()
                        .map(|x| x.to_string())
                        .unwrap_or_else(|| mv.to_string());
                    metadata.insert(mk.clone(), s);
                }
            }
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|x| x.as_str())
            .map(norm_dtype)
            .ok_or_else(|| format!("tensor '{k}' missing dtype"))?;
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("tensor '{k}' missing shape"))?
            .iter()
            .filter_map(|d| d.as_u64())
            .collect();
        let offsets = v
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("tensor '{k}' missing data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor '{k}' has malformed data_offsets"));
        }
        let start = offsets[0].as_u64().unwrap_or(0) as usize;
        let end = offsets[1].as_u64().unwrap_or(0) as usize;
        tensors.push(RawTensorMeta {
            name: k.clone(),
            dtype,
            shape,
            start,
            end,
        });
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(ParsedHeader {
        data_offset,
        metadata,
        tensors,
    })
}

pub fn inspect(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 8 {
        return Err("invalid safetensors file: smaller than 8-byte header length".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;

    let ParsedHeader {
        data_offset,
        metadata,
        tensors: raw_tensors,
    } = parse_header(&mmap)?;
    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut total_params = 0u64;
    let mut routed_expert_bytes = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_tensor_numels: Vec<(String, u64)> = Vec::with_capacity(raw_tensors.len());
    let mut all_tensor_shapes: Vec<(String, Vec<u64>)> = Vec::with_capacity(raw_tensors.len());
    let mut raw_by_name: BTreeMap<String, (usize, usize, String, Vec<u64>)> = BTreeMap::new();
    let mut matched = Vec::new();
    let mut anomalies: Vec<Anomaly> = Vec::new();

    for t in raw_tensors {
        let numel = t
            .shape
            .iter()
            .copied()
            .fold(1u64, |acc, d| acc.saturating_mul(d));
        let t_bytes = t.end.saturating_sub(t.start) as u64;
        total_params = total_params.saturating_add(numel);
        if crate::model_meta::is_routed_expert_tensor(&t.name) {
            routed_expert_bytes = routed_expert_bytes.saturating_add(t_bytes);
        }
        all_tensor_numels.push((t.name.clone(), numel));
        all_tensor_shapes.push((t.name.clone(), t.shape.clone()));
        if crate::model_meta::parse_lora_tensor_name(&t.name).is_some() {
            raw_by_name.insert(
                t.name.clone(),
                (t.start, t.end, t.dtype.clone(), t.shape.clone()),
            );
        }
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t_bytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        matched.push((t, numel));
    }

    let total_matched = matched.len();
    let show_count = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show_count);

    let mut tensors = Vec::with_capacity(show_count);
    for (t, numel) in matched.into_iter().take(show_count) {
        let nbytes = t.end.saturating_sub(t.start) as u64;
        let bounds_ok = t.start <= t.end
            && data_offset
                .checked_add(t.end)
                .map(|end| end <= mmap.len())
                .unwrap_or(false);
        if opts.verify_integrity {
            if !bounds_ok {
                anomalies.push(Anomaly {
                    severity: Severity::Error,
                    code: "bad_offsets".to_string(),
                    target: t.name.clone(),
                    message: format!(
                        "data_offsets [{}, {}] out of bounds for {}-byte file",
                        t.start,
                        t.end,
                        mmap.len()
                    ),
                });
            } else if let Some(elem_size) = dtype_byte_size(&t.dtype) {
                let expected = numel.saturating_mul(elem_size as u64);
                if nbytes != expected {
                    anomalies.push(Anomaly {
                        severity: Severity::Error,
                        code: "size_mismatch".to_string(),
                        target: t.name.clone(),
                        message: format!("expected {expected} bytes for shape/dtype, got {nbytes}"),
                    });
                }
            }
        }
        let stats = if opts.with_stats && bounds_ok {
            let slice = &mmap[data_offset + t.start..data_offset + t.end];
            let s = stats_from_raw_bytes(slice, &t.dtype, false, opts.max_elements);
            if let Some(ref st) = s {
                detect_numeric_anomalies(&t.name, st, &mut anomalies);
            }
            s
        } else {
            None
        };
        tensors.push(TensorInfo {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            nbytes,
            numel,
            compression: None,
            stats,
        });
    }

    let mut model_summary = crate::model_meta::load_sibling_config(path).and_then(|cfg| {
        crate::model_meta::analyze_model_config(&cfg, size_bytes, total_params, &all_tensor_numels)
    });
    if let Some(ref mut ms) = model_summary {
        crate::model_meta::attach_moe_offload_line(ms, routed_expert_bytes, false);
    }
    if let Some(tpl_info) = crate::model_meta::load_sibling_chat_template(path) {
        if opts.verify_integrity {
            if let Some(ref tpl) = tpl_info.raw_template {
                let target = tpl_info
                    .source
                    .as_deref()
                    .unwrap_or("tokenizer_config.json");
                crate::model_meta::audit_chat_template(target, tpl, &mut anomalies);
            }
        }
        if let Some(ref mut ms) = model_summary {
            ms.chat_template_summary = crate::model_meta::summarize_chat_template_info(&tpl_info);
        }
    }

    let adapter_cfg_str = crate::model_meta::load_sibling_adapter_config(path);
    let lora_layers = if (opts.with_stats || opts.verify_integrity) && !raw_by_name.is_empty() {
        let pairs = crate::model_meta::find_lora_pairs(&all_tensor_shapes);
        let parsed_cfg = adapter_cfg_str
            .as_deref()
            .and_then(crate::model_meta::parse_adapter_config);
        let alpha = parsed_cfg.as_ref().and_then(|c| c.lora_alpha);
        let use_rslora = parsed_cfg.as_ref().map(|c| c.use_rslora).unwrap_or(false);
        let mut metrics = Vec::with_capacity(pairs.len());
        for (stem, a_name, b_name, r) in pairs {
            if let (Some((a_s, a_e, a_dt, a_sh)), Some((b_s, b_e, b_dt, b_sh))) =
                (raw_by_name.get(&a_name), raw_by_name.get(&b_name))
            {
                let a_ok = *a_s <= *a_e && data_offset.saturating_add(*a_e) <= mmap.len();
                let b_ok = *b_s <= *b_e && data_offset.saturating_add(*b_e) <= mmap.len();
                if !a_ok || !b_ok || a_sh.len() != 2 || b_sh.len() != 2 {
                    continue;
                }
                let d_in = a_sh[1] as usize;
                let d_out = b_sh[0] as usize;
                let max_adapter_elems = 64 * 1024 * 1024usize;
                if r.saturating_mul(d_in) > max_adapter_elems
                    || d_out.saturating_mul(r) > max_adapter_elems
                {
                    continue;
                }
                let a_slice = &mmap[data_offset + *a_s..data_offset + *a_e];
                let b_slice = &mmap[data_offset + *b_s..data_offset + *b_e];
                if let (Some(a_vals), Some(b_vals)) = (
                    decode_values_from_raw_bytes(a_slice, a_dt, false, 0),
                    decode_values_from_raw_bytes(b_slice, b_dt, false, 0),
                ) {
                    let scale = crate::model_meta::lora_scaling(r, alpha, use_rslora);
                    if let Some(m) = crate::model_meta::compute_lora_pair_metrics(
                        stem, r, d_in, d_out, &a_vals, &b_vals, scale,
                    ) {
                        metrics.push(m);
                    }
                }
            }
        }
        metrics
    } else {
        Vec::new()
    };
    let lora_summary = crate::model_meta::build_lora_summary(
        adapter_cfg_str.as_deref(),
        &all_tensor_shapes,
        lora_layers,
        &mut anomalies,
    );

    let first_name = tensors
        .first()
        .map(|t| t.name.clone())
        .unwrap_or_else(|| "<tensor>".to_string());
    let hints = vec![
        format!("xpeek stats {} --filter \"{}\"", path.display(), first_name),
        format!("xpeek slice {} \"{}\"", path.display(), first_name),
    ];

    Ok(InspectReport {
        path: path.display().to_string(),
        format: "safetensors".to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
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

pub(crate) fn build_report_from_header(
    display_path: &str,
    size_bytes: u64,
    parsed: ParsedHeader,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let ParsedHeader {
        data_offset,
        metadata,
        tensors: raw_tensors,
    } = parsed;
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
    let mut all_tensor_shapes: Vec<(String, Vec<u64>)> = Vec::with_capacity(raw_tensors.len());
    let mut matched = Vec::new();
    let mut anomalies: Vec<Anomaly> = Vec::new();

    for t in raw_tensors {
        let numel = t
            .shape
            .iter()
            .copied()
            .fold(1u64, |acc, d| acc.saturating_mul(d));
        let t_bytes = t.end.saturating_sub(t.start) as u64;
        total_params = total_params.saturating_add(numel);
        all_tensor_shapes.push((t.name.clone(), t.shape.clone()));
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t_bytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        matched.push((t, numel));
    }

    let total_matched = matched.len();
    let show_count = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show_count);

    let mut tensors = Vec::with_capacity(show_count);
    for (t, numel) in matched.into_iter().take(show_count) {
        let nbytes = t.end.saturating_sub(t.start) as u64;
        if opts.verify_integrity && size_bytes > 0 {
            let bounds_ok = t.start <= t.end
                && (data_offset as u64)
                    .checked_add(t.end as u64)
                    .map(|end| end <= size_bytes)
                    .unwrap_or(false);
            if !bounds_ok {
                anomalies.push(Anomaly {
                    severity: Severity::Error,
                    code: "bad_offsets".to_string(),
                    target: t.name.clone(),
                    message: format!(
                        "data_offsets [{}, {}] out of bounds for {}-byte file",
                        t.start, t.end, size_bytes
                    ),
                });
            } else if let Some(elem_size) = dtype_byte_size(&t.dtype) {
                let expected = numel.saturating_mul(elem_size as u64);
                if nbytes != expected {
                    anomalies.push(Anomaly {
                        severity: Severity::Error,
                        code: "size_mismatch".to_string(),
                        target: t.name.clone(),
                        message: format!("expected {expected} bytes for shape/dtype, got {nbytes}"),
                    });
                }
            }
        }
        tensors.push(TensorInfo {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            nbytes,
            numel,
            compression: None,
            stats: None,
        });
    }

    let first_name = tensors
        .first()
        .map(|t| t.name.clone())
        .unwrap_or_else(|| "<tensor>".to_string());
    let hints = vec![format!("xpeek slice {display_path} \"{first_name}\"")];

    let lora_summary =
        crate::model_meta::build_lora_summary(None, &all_tensor_shapes, Vec::new(), &mut anomalies);

    Ok(InspectReport {
        path: display_path.to_string(),
        format: "safetensors".to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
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
        next_hints: hints,
    })
}

pub fn inspect_index_str(
    raw: &str,
    display_path: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let size_bytes = raw.len() as u64;
    let val: Value = serde_json::from_str(raw).map_err(|e| format!("invalid index JSON: {e}"))?;
    let weight_map = val
        .get("weight_map")
        .and_then(|x| x.as_object())
        .ok_or_else(|| "missing weight_map in safetensors index".to_string())?;

    let mut metadata = BTreeMap::new();
    if let Some(meta) = val.get("metadata").and_then(|x| x.as_object()) {
        for (k, v) in meta {
            metadata.insert(k.clone(), v.to_string().trim_matches('"').to_string());
        }
    }

    let mut shard_counts: BTreeMap<String, usize> = BTreeMap::new();
    for shard in weight_map.values().filter_map(|v| v.as_str()) {
        *shard_counts.entry(shard.to_string()).or_insert(0) += 1;
    }
    metadata.insert("shards".to_string(), shard_counts.len().to_string());

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut keys: Vec<(&String, &str)> = weight_map
        .iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k, s)))
        .filter(|(k, _)| matcher.as_ref().map(|m| m.is_match(k)).unwrap_or(true))
        .collect();
    keys.sort_by(|a, b| a.0.cmp(b.0));

    let total_matched = keys.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);
    let tensors: Vec<TensorInfo> = keys
        .into_iter()
        .take(show)
        .map(|(name, shard)| TensorInfo {
            name: name.clone(),
            shape: Vec::new(),
            dtype: shard.to_string(),
            nbytes: 0,
            numel: 0,
            compression: None,
            stats: None,
        })
        .collect();

    Ok(InspectReport {
        path: display_path.to_string(),
        format: "safetensors-index".to_string(),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::TensorTree {
            tensor_count: total_matched,
            total_params: 0,
            dtype_counts: shard_counts,
            dtype_bytes: BTreeMap::new(),
            metadata,
            tensors,
            truncated,
        },
        anomalies: Vec::new(),
        next_hints: Vec::new(),
    })
}

fn safe_sibling_shard(base_dir: &Path, shard_name: &str) -> Option<PathBuf> {
    if shard_name.is_empty() || shard_name.contains('\\') {
        return None;
    }
    let rel = Path::new(shard_name);
    if rel.is_absolute() {
        return None;
    }
    let mut has_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            _ => return None,
        }
    }
    if !has_normal {
        return None;
    }
    Some(base_dir.join(rel))
}

struct LocalShardTensor {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    start: usize,
    end: usize,
    data_offset: usize,
    bounds_ok: bool,
    shard_path: PathBuf,
}

pub fn inspect_index(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("invalid index JSON: {e}"))?;
    let weight_map = val
        .get("weight_map")
        .and_then(|x| x.as_object())
        .ok_or_else(|| "missing weight_map in safetensors index".to_string())?;

    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut unique_shards: BTreeSet<String> = BTreeSet::new();
    for shard in weight_map.values().filter_map(|v| v.as_str()) {
        unique_shards.insert(shard.to_string());
    }

    let mut shard_paths: Vec<(String, PathBuf)> = Vec::with_capacity(unique_shards.len());
    let mut all_shards_present = !unique_shards.is_empty();
    for shard_name in &unique_shards {
        let Some(candidate) = safe_sibling_shard(base_dir, shard_name) else {
            all_shards_present = false;
            break;
        };
        if !candidate.is_file() {
            all_shards_present = false;
            break;
        }
        let (actual, lfs_info) = crate::formats::resolve_maybe_lfs(&candidate);
        if matches!(lfs_info, Some((_, _, false))) {
            all_shards_present = false;
            break;
        }
        shard_paths.push((shard_name.clone(), actual));
    }

    if !all_shards_present {
        let mut rep = inspect_index_str(&raw, &path.display().to_string(), opts)?;
        if let Some(cfg) = crate::model_meta::load_sibling_config(path) {
            let total_size = if let ArtifactPayload::TensorTree { metadata, .. } = &rep.payload {
                metadata
                    .get("total_size")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(rep.size_bytes)
            } else {
                rep.size_bytes
            };
            rep.model_summary = crate::model_meta::analyze_model_config(&cfg, total_size, 0, &[]);
        }
        if let Some(tpl_info) = crate::model_meta::load_sibling_chat_template(path) {
            if opts.verify_integrity {
                if let Some(ref tpl) = tpl_info.raw_template {
                    let target = tpl_info
                        .source
                        .as_deref()
                        .unwrap_or("tokenizer_config.json");
                    crate::model_meta::audit_chat_template(target, tpl, &mut rep.anomalies);
                }
            }
            if let Some(ref mut ms) = rep.model_summary {
                ms.chat_template_summary =
                    crate::model_meta::summarize_chat_template_info(&tpl_info);
            }
        }
        return Ok(rep);
    }

    let mut combined_meta: BTreeMap<String, String> = BTreeMap::new();
    if let Some(meta) = val.get("metadata").and_then(|x| x.as_object()) {
        for (k, v) in meta {
            combined_meta.insert(k.clone(), v.to_string().trim_matches('"').to_string());
        }
    }

    let mut total_model_bytes = 0u64;
    let mut all_tensors: Vec<LocalShardTensor> = Vec::with_capacity(weight_map.len());
    let mut anomalies: Vec<Anomaly> = Vec::new();

    for (shard_name, shard_path) in &shard_paths {
        let file = File::open(shard_path)
            .map_err(|e| format!("failed to open shard '{}': {e}", shard_path.display()))?;
        let shard_len = file
            .metadata()
            .map_err(|e| format!("failed to stat shard '{}': {e}", shard_path.display()))?
            .len();
        if shard_len < 8 {
            return Err(format!(
                "invalid safetensors shard '{}': smaller than 8-byte header length",
                shard_path.display()
            ));
        }
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("mmap failed for '{}': {e}", shard_path.display()))?;
        let ParsedHeader {
            data_offset,
            metadata,
            tensors,
        } = parse_header(&mmap)?;
        total_model_bytes = total_model_bytes.saturating_add(shard_len);
        for (k, v) in metadata {
            combined_meta.entry(k).or_insert(v);
        }
        for t in tensors {
            let mapped = weight_map.get(&t.name).and_then(|v| v.as_str());
            if mapped != Some(shard_name.as_str()) {
                continue;
            }
            let numel = t
                .shape
                .iter()
                .copied()
                .fold(1u64, |acc, d| acc.saturating_mul(d));
            let nbytes = t.end.saturating_sub(t.start) as u64;
            let bounds_ok = t.start <= t.end
                && data_offset
                    .checked_add(t.end)
                    .map(|end| end <= mmap.len())
                    .unwrap_or(false);
            if opts.verify_integrity {
                if !bounds_ok {
                    anomalies.push(Anomaly {
                        severity: Severity::Error,
                        code: "bad_offsets".to_string(),
                        target: t.name.clone(),
                        message: format!(
                            "data_offsets [{}, {}] out of bounds for {}-byte shard {}",
                            t.start,
                            t.end,
                            mmap.len(),
                            shard_name
                        ),
                    });
                } else if let Some(elem_size) = dtype_byte_size(&t.dtype) {
                    let expected = numel.saturating_mul(elem_size as u64);
                    if nbytes != expected {
                        anomalies.push(Anomaly {
                            severity: Severity::Error,
                            code: "size_mismatch".to_string(),
                            target: t.name.clone(),
                            message: format!(
                                "expected {expected} bytes for shape/dtype, got {nbytes}"
                            ),
                        });
                    }
                }
            }
            all_tensors.push(LocalShardTensor {
                name: t.name,
                dtype: t.dtype,
                shape: t.shape,
                start: t.start,
                end: t.end,
                data_offset,
                bounds_ok,
                shard_path: shard_path.clone(),
            });
        }
    }

    combined_meta.insert("shards".to_string(), shard_paths.len().to_string());
    all_tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut total_params = 0u64;
    let mut routed_expert_bytes = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut all_tensor_numels: Vec<(String, u64)> = Vec::with_capacity(all_tensors.len());
    let mut all_tensor_shapes: Vec<(String, Vec<u64>)> = Vec::with_capacity(all_tensors.len());
    let mut matched_indices: Vec<(usize, u64)> = Vec::new();

    for (idx, t) in all_tensors.iter().enumerate() {
        let numel = t
            .shape
            .iter()
            .copied()
            .fold(1u64, |acc, d| acc.saturating_mul(d));
        let t_bytes = t.end.saturating_sub(t.start) as u64;
        total_params = total_params.saturating_add(numel);
        if crate::model_meta::is_routed_expert_tensor(&t.name) {
            routed_expert_bytes = routed_expert_bytes.saturating_add(t_bytes);
        }
        all_tensor_numels.push((t.name.clone(), numel));
        all_tensor_shapes.push((t.name.clone(), t.shape.clone()));
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t_bytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        matched_indices.push((idx, numel));
    }

    let total_matched = matched_indices.len();
    let show_count = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show_count);
    let selected = &matched_indices[..show_count];

    let mut computed_stats: Vec<Option<crate::ir::NumericStats>> = vec![None; show_count];
    if opts.with_stats && show_count > 0 {
        let mut by_shard: BTreeMap<PathBuf, Vec<(usize, usize)>> = BTreeMap::new();
        for (out_idx, &(tensor_idx, _)) in selected.iter().enumerate() {
            if all_tensors[tensor_idx].bounds_ok {
                by_shard
                    .entry(all_tensors[tensor_idx].shard_path.clone())
                    .or_default()
                    .push((out_idx, tensor_idx));
            }
        }
        for (shard_path, items) in by_shard {
            if let Ok(file) = File::open(&shard_path) {
                if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                    for (out_idx, tensor_idx) in items {
                        let t = &all_tensors[tensor_idx];
                        let s_start = t.data_offset + t.start;
                        let s_end = t.data_offset + t.end;
                        if s_end <= mmap.len() {
                            let st = stats_from_raw_bytes(
                                &mmap[s_start..s_end],
                                &t.dtype,
                                false,
                                opts.max_elements,
                            );
                            if let Some(ref ns) = st {
                                detect_numeric_anomalies(&t.name, ns, &mut anomalies);
                            }
                            computed_stats[out_idx] = st;
                        }
                    }
                }
            }
        }
    }

    let mut tensors = Vec::with_capacity(show_count);
    for (out_idx, &(tensor_idx, numel)) in selected.iter().enumerate() {
        let t = &all_tensors[tensor_idx];
        let nbytes = t.end.saturating_sub(t.start) as u64;
        tensors.push(TensorInfo {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype.clone(),
            nbytes,
            numel,
            compression: None,
            stats: computed_stats[out_idx].take(),
        });
    }

    let mut model_summary = crate::model_meta::load_sibling_config(path).and_then(|cfg| {
        crate::model_meta::analyze_model_config(
            &cfg,
            total_model_bytes,
            total_params,
            &all_tensor_numels,
        )
    });
    if let Some(ref mut ms) = model_summary {
        crate::model_meta::attach_moe_offload_line(ms, routed_expert_bytes, false);
    }
    if let Some(tpl_info) = crate::model_meta::load_sibling_chat_template(path) {
        if opts.verify_integrity {
            if let Some(ref tpl) = tpl_info.raw_template {
                let target = tpl_info
                    .source
                    .as_deref()
                    .unwrap_or("tokenizer_config.json");
                crate::model_meta::audit_chat_template(target, tpl, &mut anomalies);
            }
        }
        if let Some(ref mut ms) = model_summary {
            ms.chat_template_summary = crate::model_meta::summarize_chat_template_info(&tpl_info);
        }
    }

    let adapter_cfg_str = crate::model_meta::load_sibling_adapter_config(path);
    let lora_summary = crate::model_meta::build_lora_summary(
        adapter_cfg_str.as_deref(),
        &all_tensor_shapes,
        Vec::new(),
        &mut anomalies,
    );

    let first_name = tensors
        .first()
        .map(|t| t.name.clone())
        .unwrap_or_else(|| "<tensor>".to_string());
    let hints = vec![
        format!("xpeek {} --group", path.display()),
        format!("xpeek slice {} \"{}\"", path.display(), first_name),
    ];

    Ok(InspectReport {
        path: path.display().to_string(),
        format: format!("safetensors ({} shards)", shard_paths.len()),
        size_bytes: total_model_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary,
        lora_summary,
        payload: ArtifactPayload::TensorTree {
            tensor_count: total_matched,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata: combined_meta,
            tensors,
            truncated,
        },
        anomalies,
        next_hints: hints,
    })
}

pub fn slice_index_tensor(
    index_path: &Path,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    let raw = std::fs::read_to_string(index_path)
        .map_err(|e| format!("failed to read '{}': {e}", index_path.display()))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("invalid index JSON: {e}"))?;
    let weight_map = val
        .get("weight_map")
        .and_then(|x| x.as_object())
        .ok_or_else(|| "missing weight_map in safetensors index".to_string())?;
    let base_dir = index_path.parent().unwrap_or_else(|| Path::new("."));

    let (tensor_name, shard_name) = match selector {
        Some(sel) => {
            let shard = weight_map
                .get(sel)
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("tensor '{sel}' not found in '{}'", index_path.display()))?;
            (sel.to_string(), shard.to_string())
        }
        None => {
            let mut entries: Vec<(&String, &str)> = weight_map
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k, s)))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let (name, shard) = entries
                .first()
                .ok_or_else(|| "no tensors in safetensors index".to_string())?;
            ((*name).clone(), (*shard).to_string())
        }
    };
    let shard_path = safe_sibling_shard(base_dir, &shard_name)
        .ok_or_else(|| format!("unsafe shard path '{shard_name}' in index"))?;
    let (actual, lfs_info) = crate::formats::resolve_maybe_lfs(&shard_path);
    if matches!(lfs_info, Some((_, _, false))) {
        return Err(format!(
            "shard '{}' is an unfetched Git LFS pointer; run `git lfs pull` first",
            shard_path.display()
        ));
    }
    if !actual.is_file() {
        return Err(format!(
            "missing shard '{}' referenced by '{}'",
            shard_path.display(),
            index_path.display()
        ));
    }
    slice_tensor(&actual, Some(&tensor_name), head)
}

pub fn slice_tensor(path: &Path, selector: Option<&str>, head: usize) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 8 {
        return Err("invalid safetensors file: smaller than 8-byte header length".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    let ParsedHeader {
        data_offset,
        tensors: raw_tensors,
        ..
    } = parse_header(&mmap)?;
    let target = match selector {
        Some(sel) => raw_tensors
            .iter()
            .find(|t| t.name == sel)
            .ok_or_else(|| format!("tensor '{sel}' not found in '{}'", path.display()))?,
        None => raw_tensors
            .first()
            .ok_or_else(|| "no tensors in safetensors file".to_string())?,
    };
    let slice_start = data_offset
        .checked_add(target.start)
        .ok_or_else(|| format!("tensor '{}' start offset overflow", target.name))?;
    let slice_end = data_offset
        .checked_add(target.end)
        .ok_or_else(|| format!("tensor '{}' end offset overflow", target.name))?;
    if target.start > target.end || slice_end > mmap.len() {
        return Err(format!(
            "tensor '{}' has out-of-bounds data_offsets [{}, {}] for {}-byte file",
            target.name,
            target.start,
            target.end,
            mmap.len()
        ));
    }
    let slice = &mmap[slice_start..slice_end];
    let vals = decode_values_from_raw_bytes(slice, &target.dtype, false, head)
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

pub fn load_for_diff(
    path: &Path,
    max_elements: usize,
) -> Result<(String, Vec<NamedTensorData>), String> {
    load_for_diff_filtered(path, max_elements, None)
}

pub fn load_for_diff_filtered(
    path: &Path,
    max_elements: usize,
    filter: Option<&str>,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 8 {
        return Err("invalid safetensors file: smaller than 8-byte header length".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    let ParsedHeader {
        data_offset,
        tensors: raw_tensors,
        ..
    } = parse_header(&mmap)?;

    let matcher = match filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };
    let filtered: Vec<RawTensorMeta> = raw_tensors
        .into_iter()
        .filter(|t| match &matcher {
            Some(m) => {
                m.is_match(&t.name)
                    || m.is_match(crate::formats::name_align::canonical_tensor_name(&t.name))
            }
            None => true,
        })
        .collect();

    let decode_one = |t: &RawTensorMeta| -> NamedTensorData {
        let bounds_ok = t.start <= t.end
            && data_offset
                .checked_add(t.end)
                .map(|end| end <= mmap.len())
                .unwrap_or(false);
        let values = if bounds_ok {
            decode_values_from_raw_bytes(
                &mmap[data_offset + t.start..data_offset + t.end],
                &t.dtype,
                false,
                max_elements,
            )
        } else {
            None
        };
        NamedTensorData {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype.clone(),
            values,
        }
    };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);
    let out: Vec<NamedTensorData> = if filtered.len() >= 8 && workers > 1 {
        let chunk_size = filtered.len().div_ceil(workers);
        std::thread::scope(|s| {
            let handles: Vec<_> = filtered
                .chunks(chunk_size)
                .map(|chunk| s.spawn(move || chunk.iter().map(decode_one).collect::<Vec<_>>()))
                .collect();
            let mut merged = Vec::with_capacity(filtered.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    merged.extend(part);
                }
            }
            merged
        })
    } else {
        filtered.iter().map(decode_one).collect()
    };
    Ok(("safetensors".to_string(), out))
}

pub fn load_index_for_diff(
    index_path: &Path,
    max_elements: usize,
    filter: Option<&str>,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let raw = std::fs::read_to_string(index_path)
        .map_err(|e| format!("failed to read '{}': {e}", index_path.display()))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("invalid index JSON: {e}"))?;
    let weight_map = val
        .get("weight_map")
        .and_then(|x| x.as_object())
        .ok_or_else(|| "missing weight_map in safetensors index".to_string())?;
    let base_dir = index_path.parent().unwrap_or_else(|| Path::new("."));

    let matcher = match filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut shards_needed: BTreeMap<String, std::collections::HashSet<String>> = BTreeMap::new();
    for (tname, shard_val) in weight_map {
        let Some(shard) = shard_val.as_str() else {
            continue;
        };
        if let Some(m) = &matcher {
            if !m.is_match(tname)
                && !m.is_match(crate::formats::name_align::canonical_tensor_name(tname))
            {
                continue;
            }
        }
        shards_needed
            .entry(shard.to_string())
            .or_default()
            .insert(tname.clone());
    }

    let shard_list: Vec<(String, std::collections::HashSet<String>)> =
        shards_needed.into_iter().collect();
    let shard_count = shard_list.len();
    let mut out = Vec::new();
    for (shard_name, wanted_names) in shard_list {
        let shard_path = safe_sibling_shard(base_dir, &shard_name)
            .ok_or_else(|| format!("unsafe shard path '{shard_name}' in index"))?;
        if !shard_path.exists() {
            return Err(format!(
                "missing shard '{}' referenced by '{}'",
                shard_path.display(),
                index_path.display()
            ));
        }
        let (_, shard_tensors) = load_for_diff_filtered(&shard_path, max_elements, filter)?;
        for t in shard_tensors {
            if wanted_names.contains(&t.name) {
                out.push(t);
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((format!("safetensors ({shard_count} shards)"), out))
}
