use crate::formats::gguf_dequant::{decode_gguf_values, stats_gguf_tensor, supports_dequant};
use crate::formats::{InspectOptions, NamedTensorData};
use crate::ir::{truncate_head, Anomaly, ArtifactPayload, InspectReport, Severity, TensorInfo};
use crate::stats::detect_numeric_anomalies;
use globset::Glob;
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "gguf cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF while parsing GGUF header".to_string());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.take(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_str(&mut self, version: u32) -> Result<String, String> {
        let len = if version == 1 {
            self.read_u32()? as usize
        } else {
            self.read_u64()? as usize
        };
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn read_kv_value(cur: &mut Cursor<'_>, vtype: u32, version: u32) -> Result<String, String> {
    match vtype {
        0 => Ok(cur.read_u8()?.to_string()),
        1 => Ok(cur.read_i8()?.to_string()),
        2 => Ok(cur.read_u16()?.to_string()),
        3 => Ok(cur.read_i16()?.to_string()),
        4 => Ok(cur.read_u32()?.to_string()),
        5 => Ok(cur.read_i32()?.to_string()),
        6 => Ok(format!("{:.6}", cur.read_f32()?)),
        7 => Ok((cur.read_u8()? != 0).to_string()),
        8 => cur.read_str(version),
        9 => {
            let elem_type = cur.read_u32()?;
            let count = if version == 1 {
                cur.read_u32()? as usize
            } else {
                cur.read_u64()? as usize
            };
            let mut preview = Vec::new();
            for i in 0..count {
                let s = read_kv_value(cur, elem_type, version)?;
                if i < 3 {
                    preview.push(s);
                }
            }
            Ok(format!("[{} items: {}...]", count, preview.join(", ")))
        }
        10 => Ok(cur.read_u64()?.to_string()),
        11 => Ok(cur.read_i64()?.to_string()),
        12 => Ok(format!("{:.6}", cur.read_f64()?)),
        other => Err(format!("unknown GGUF metadata value type {other}")),
    }
}

fn should_capture_layer_array(key: &str) -> bool {
    key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.sliding_window_pattern")
}

fn read_kv_value_ext(
    cur: &mut Cursor<'_>,
    vtype: u32,
    version: u32,
    capture_array: bool,
) -> Result<(String, Option<Vec<u64>>), String> {
    if vtype == 9 && capture_array {
        let elem_type = cur.read_u32()?;
        let count = if version == 1 {
            cur.read_u32()? as usize
        } else {
            cur.read_u64()? as usize
        };
        let mut preview = Vec::new();
        let can_num = count <= 512 && matches!(elem_type, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 | 11);
        let mut nums = if can_num {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        for i in 0..count {
            let (s, num_val) = match elem_type {
                0 => {
                    let v = cur.read_u8()?;
                    (v.to_string(), Some(v as u64))
                }
                1 => {
                    let v = cur.read_i8()?;
                    (v.to_string(), Some(v.max(0) as u64))
                }
                2 => {
                    let v = cur.read_u16()?;
                    (v.to_string(), Some(v as u64))
                }
                3 => {
                    let v = cur.read_i16()?;
                    (v.to_string(), Some(v.max(0) as u64))
                }
                4 => {
                    let v = cur.read_u32()?;
                    (v.to_string(), Some(v as u64))
                }
                5 => {
                    let v = cur.read_i32()?;
                    (v.to_string(), Some(v.max(0) as u64))
                }
                7 => {
                    let v = cur.read_u8()? != 0;
                    (v.to_string(), Some(if v { 1 } else { 0 }))
                }
                10 => {
                    let v = cur.read_u64()?;
                    (v.to_string(), Some(v))
                }
                11 => {
                    let v = cur.read_i64()?;
                    (v.to_string(), Some(v.max(0) as u64))
                }
                other => (read_kv_value(cur, other, version)?, None),
            };
            if can_num {
                if let Some(n) = num_val {
                    nums.push(n);
                }
            }
            if i < 3 {
                preview.push(s);
            }
        }
        let arr = if can_num && nums.len() == count {
            Some(nums)
        } else {
            None
        };
        return Ok((format!("[{} items: {}...]", count, preview.join(", ")), arr));
    }
    Ok((read_kv_value(cur, vtype, version)?, None))
}

/// Maps ggml_type ID -> (name, block_elements, bytes_per_block).
pub(crate) fn ggml_type_info(id: u32) -> (String, u64, u64) {
    match id {
        0 => ("f32".into(), 1, 4),
        1 => ("f16".into(), 1, 2),
        2 => ("q4_0".into(), 32, 18),
        3 => ("q4_1".into(), 32, 20),
        6 => ("q5_0".into(), 32, 22),
        7 => ("q5_1".into(), 32, 24),
        8 => ("q8_0".into(), 32, 34),
        9 => ("q8_1".into(), 32, 36),
        10 => ("q2_k".into(), 256, 84),
        11 => ("q3_k".into(), 256, 110),
        12 => ("q4_k".into(), 256, 144),
        13 => ("q5_k".into(), 256, 176),
        14 => ("q6_k".into(), 256, 210),
        15 => ("q8_k".into(), 256, 292),
        16 => ("iq2_xxs".into(), 256, 66),
        17 => ("iq2_xs".into(), 256, 74),
        18 => ("iq3_xxs".into(), 256, 98),
        19 => ("iq1_s".into(), 256, 50),
        20 => ("iq4_nl".into(), 32, 18),
        21 => ("iq3_s".into(), 256, 110),
        22 => ("iq2_s".into(), 256, 82),
        23 => ("iq4_xs".into(), 256, 136),
        24 => ("i8".into(), 1, 1),
        25 => ("i16".into(), 1, 2),
        26 => ("i32".into(), 1, 4),
        27 => ("i64".into(), 1, 8),
        28 => ("f64".into(), 1, 8),
        29 => ("iq1_m".into(), 256, 56),
        30 => ("bf16".into(), 1, 2),
        34 => ("tq1_0".into(), 256, 54),
        35 => ("tq2_0".into(), 256, 66),
        39 => ("mxfp4".into(), 32, 17),
        40 => ("nvfp4".into(), 64, 36),
        43 => ("f8_e4m3".into(), 1, 1),
        other => (format!("unknown({other})"), 1, 0),
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RawGgufTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub nbytes: u64,
    pub numel: u64,
    pub offset: u64,
    pub block_elems: u64,
    pub bytes_per_block: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedGguf {
    pub version: u32,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, String>,
    pub layer_arrays: BTreeMap<String, Vec<u64>>,
    pub chat_template_raw: Option<String>,
    pub tensors: Vec<RawGgufTensor>,
}

pub(crate) fn parse_gguf_header(mmap: &[u8]) -> Result<ParsedGguf, String> {
    let mut cur = Cursor::new(mmap);
    if cur.take(4)? != b"GGUF" {
        return Err("invalid GGUF file: missing GGUF magic".to_string());
    }
    let version = cur.read_u32()?;
    if !(1..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensor_count = if version == 1 {
        cur.read_u32()? as usize
    } else {
        cur.read_u64()? as usize
    };
    let kv_count = if version == 1 {
        cur.read_u32()? as usize
    } else {
        cur.read_u64()? as usize
    };

    let mut metadata = BTreeMap::new();
    let mut layer_arrays = BTreeMap::new();
    let mut chat_template_raw: Option<String> = None;
    for _ in 0..kv_count {
        let key = cur.read_str(version)?;
        let vtype = cur.read_u32()?;
        let capture = should_capture_layer_array(&key);
        let (val, arr) = read_kv_value_ext(&mut cur, vtype, version, capture)?;
        if let Some(nums) = arr {
            layer_arrays.insert(key.clone(), nums);
        }
        if key == "tokenizer.chat_template" {
            chat_template_raw = Some(val);
            continue;
        }
        // Keep compact, high-signal metadata keys and avoid dumping 128k-entry tokenizer arrays.
        if !key.starts_with("tokenizer.ggml.tokens")
            && !key.starts_with("tokenizer.ggml.merges")
            && !key.starts_with("tokenizer.ggml.scores")
            && !key.starts_with("tokenizer.ggml.token_type")
        {
            metadata.insert(key, truncate_head(&val, 80));
        }
    }

    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = cur.read_str(version)?;
        let n_dims = cur.read_u32()? as usize;
        let mut shape = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let d = if version == 1 {
                cur.read_u32()? as u64
            } else {
                cur.read_u64()?
            };
            shape.push(d);
        }
        let type_id = cur.read_u32()?;
        let offset = cur.read_u64()?;
        let (dtype, blk, bpb) = ggml_type_info(type_id);
        let numel = shape.iter().copied().fold(1u64, |a, d| a.saturating_mul(d));
        let nbytes = if bpb > 0 && blk > 0 {
            numel.div_ceil(blk).saturating_mul(bpb)
        } else {
            0
        };
        tensors.push(RawGgufTensor {
            name,
            shape,
            dtype,
            nbytes,
            numel,
            offset,
            block_elems: blk,
            bytes_per_block: bpb,
        });
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&a| a > 0)
        .unwrap_or(32);
    let pos = cur.pos as u64;
    let rem = pos % alignment;
    let data_offset = if rem == 0 {
        pos
    } else {
        pos.saturating_add(alignment - rem)
    };

    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(ParsedGguf {
        version,
        data_offset,
        metadata,
        layer_arrays,
        chat_template_raw,
        tensors,
    })
}

pub fn inspect_bytes(
    bytes: &[u8],
    display_path: &str,
    size_bytes: u64,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let ParsedGguf {
        version,
        data_offset,
        mut metadata,
        layer_arrays,
        chat_template_raw,
        tensors: all_tensors,
    } = parse_gguf_header(bytes)?;
    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut total_params = 0u64;
    let mut total_weight_bytes = 0u64;
    let mut routed_expert_bytes = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut tensor_numels: Vec<(String, u64)> = Vec::with_capacity(all_tensors.len());
    let mut tensor_dtypes: Vec<(String, String)> = Vec::with_capacity(all_tensors.len());
    let mut filtered = Vec::new();
    let mut anomalies: Vec<Anomaly> = Vec::new();

    for t in all_tensors {
        total_params = total_params.saturating_add(t.numel);
        total_weight_bytes = total_weight_bytes.saturating_add(t.nbytes);
        if crate::model_meta::is_routed_expert_tensor(&t.name) {
            routed_expert_bytes = routed_expert_bytes.saturating_add(t.nbytes);
        }
        tensor_numels.push((t.name.clone(), t.numel));
        tensor_dtypes.push((t.name.clone(), t.dtype.clone()));
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t.nbytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        filtered.push(t);
    }

    if opts.verify_integrity {
        crate::model_meta::audit_gguf_quant_sensitivity(&tensor_dtypes, &mut anomalies);
        if let Some(tpl) = chat_template_raw.as_deref() {
            crate::model_meta::audit_chat_template("tokenizer.chat_template", tpl, &mut anomalies);
        }
    }

    let eff_weight_bytes = if total_weight_bytes > 0 {
        total_weight_bytes
    } else {
        size_bytes
    };
    let mut model_summary = crate::model_meta::summarize_gguf_metadata_with_arrays(
        &metadata,
        &layer_arrays,
        eff_weight_bytes,
        total_params,
        &tensor_numels,
    );
    if let Some(ref mut ms) = model_summary {
        crate::model_meta::attach_moe_offload_line(ms, routed_expert_bytes, true);
        ms.chat_template_summary = crate::model_meta::summarize_chat_template(
            chat_template_raw.as_deref(),
            metadata
                .get("tokenizer.ggml.bos_token_id")
                .map(String::as_str),
            metadata
                .get("tokenizer.ggml.eos_token_id")
                .map(String::as_str),
        );
    }

    let total_matched = filtered.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);

    let mut tensors: Vec<TensorInfo> = Vec::with_capacity(show);
    for t in filtered.into_iter().take(show) {
        let abs_start = data_offset.checked_add(t.offset);
        let abs_end = abs_start.and_then(|s| s.checked_add(t.nbytes));
        let size_ok = match abs_end {
            Some(end) if size_bytes > 0 => end <= size_bytes,
            Some(_) => true,
            None => false,
        };
        if opts.verify_integrity && size_bytes > 0 && !size_ok {
            anomalies.push(Anomaly {
                severity: Severity::Error,
                code: "bad_offsets".to_string(),
                target: t.name.clone(),
                message: format!(
                    "tensor payload [{}, +{}] out of bounds for {}-byte GGUF file",
                    data_offset.saturating_add(t.offset),
                    t.nbytes,
                    size_bytes
                ),
            });
        }
        let stats = if opts.with_stats && supports_dequant(&t.dtype) {
            if let (Some(s), Some(e)) = (abs_start, abs_end) {
                if e <= bytes.len() as u64 {
                    let slice = &bytes[s as usize..e as usize];
                    let st = stats_gguf_tensor(slice, &t.dtype, t.numel, opts.max_elements);
                    if let Some(ref ns) = st {
                        detect_numeric_anomalies(&t.name, ns, &mut anomalies);
                    }
                    st
                } else {
                    None
                }
            } else {
                None
            }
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

    // Trim metadata to the most informative keys if very large.
    if metadata.len() > 8 {
        let kept: BTreeMap<String, String> = metadata
            .into_iter()
            .filter(|(k, _)| {
                matches!(k.as_str(), "general.architecture" | "general.name")
                    || k.ends_with(".context_length")
                    || k.ends_with(".embedding_length")
                    || k.ends_with(".block_count")
                    || k.ends_with(".attention.head_count")
                    || k.ends_with(".attention.head_count_kv")
                    || k.ends_with(".attention.sliding_window")
                    || k.ends_with(".full_attention_interval")
            })
            .collect();
        metadata = kept;
    }

    let first_name = tensors
        .first()
        .map(|t| t.name.clone())
        .unwrap_or_else(|| "<tensor>".to_string());

    Ok(InspectReport {
        path: display_path.to_string(),
        format: format!("gguf v{version}"),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary,
        lora_summary: None,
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
        next_hints: vec![
            format!("xpeek {display_path} --filter \"*attn*\""),
            format!("xpeek slice {display_path} \"{first_name}\""),
        ],
    })
}

pub fn inspect(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 4 {
        return Err("invalid GGUF file: smaller than 4-byte magic".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    inspect_bytes(&mmap, &path.display().to_string(), size_bytes, opts)
}

pub fn slice_tensor(path: &Path, selector: Option<&str>, head: usize) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 4 {
        return Err("invalid GGUF file: smaller than 4-byte magic".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    let parsed = parse_gguf_header(&mmap)?;
    let target = match selector {
        Some(sel) => parsed
            .tensors
            .iter()
            .find(|t| t.name == sel)
            .ok_or_else(|| format!("tensor '{sel}' not found in '{}'", path.display()))?,
        None => parsed
            .tensors
            .first()
            .ok_or_else(|| "no tensors in GGUF file".to_string())?,
    };
    if !supports_dequant(&target.dtype) {
        return Err(format!(
            "GGUF dtype '{}' is not yet supported for dequantization/slicing",
            target.dtype
        ));
    }
    let abs_start = parsed
        .data_offset
        .checked_add(target.offset)
        .ok_or_else(|| format!("tensor '{}' start offset overflow", target.name))?;
    let abs_end = abs_start
        .checked_add(target.nbytes)
        .ok_or_else(|| format!("tensor '{}' end offset overflow", target.name))?;
    if abs_end > mmap.len() as u64 {
        return Err(format!(
            "tensor '{}' payload [{abs_start}..{abs_end}] out of bounds for {}-byte GGUF file",
            target.name,
            mmap.len()
        ));
    }
    let slice = &mmap[abs_start as usize..abs_end as usize];
    let vals = decode_gguf_values(slice, &target.dtype, target.numel, head).ok_or_else(|| {
        format!(
            "failed to decode GGUF tensor '{}' ({})",
            target.name, target.dtype
        )
    })?;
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

#[derive(Debug, Clone, Default)]
pub struct GgufArchMeta {
    pub arch: Option<String>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub chat_template_sha256: Option<String>,
    pub bos_token_id: Option<String>,
    pub eos_token_id: Option<String>,
}

pub fn extract_gguf_arch_meta(
    metadata: &BTreeMap<String, String>,
    chat_template_raw: Option<&str>,
) -> GgufArchMeta {
    extract_gguf_arch_meta_with_arrays(metadata, &BTreeMap::new(), chat_template_raw)
}

pub(crate) fn extract_gguf_arch_meta_with_arrays(
    metadata: &BTreeMap<String, String>,
    layer_arrays: &BTreeMap<String, Vec<u64>>,
    chat_template_raw: Option<&str>,
) -> GgufArchMeta {
    let arch = metadata.get("general.architecture").cloned();
    let head_count = arch.as_deref().and_then(|a| {
        let key = format!("{a}.attention.head_count");
        metadata
            .get(&key)
            .and_then(|v| v.parse::<u64>().ok())
            .or_else(|| {
                layer_arrays
                    .get(&key)
                    .and_then(|arr| arr.iter().copied().find(|&v| v > 0))
            })
    });
    let head_count_kv = arch.as_deref().and_then(|a| {
        let key = format!("{a}.attention.head_count_kv");
        metadata
            .get(&key)
            .and_then(|v| v.parse::<u64>().ok())
            .or_else(|| {
                layer_arrays
                    .get(&key)
                    .and_then(|arr| arr.iter().copied().find(|&v| v > 0))
            })
    });
    let chat_template_sha256 = chat_template_raw.map(crate::model_meta::hash_chat_template);
    let bos_token_id = metadata.get("tokenizer.ggml.bos_token_id").cloned();
    let eos_token_id = metadata.get("tokenizer.ggml.eos_token_id").cloned();
    GgufArchMeta {
        arch,
        head_count,
        head_count_kv,
        chat_template_sha256,
        bos_token_id,
        eos_token_id,
    }
}

pub fn read_gguf_arch_meta(path: &Path) -> Option<GgufArchMeta> {
    let file = File::open(path).ok()?;
    let mmap = unsafe { Mmap::map(&file) }.ok()?;
    let parsed = parse_gguf_header(&mmap).ok()?;
    Some(extract_gguf_arch_meta_with_arrays(
        &parsed.metadata,
        &parsed.layer_arrays,
        parsed.chat_template_raw.as_deref(),
    ))
}

pub fn load_for_diff_bytes(
    bytes: &[u8],
    max_elements: usize,
) -> Result<(String, Vec<NamedTensorData>), String> {
    load_for_diff_bytes_filtered(bytes, max_elements, None)
}

pub fn load_for_diff_bytes_filtered(
    bytes: &[u8],
    max_elements: usize,
    filter: Option<&str>,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let ParsedGguf {
        version,
        data_offset,
        tensors,
        ..
    } = parse_gguf_header(bytes)?;
    let matcher = match filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };
    let filtered: Vec<RawGgufTensor> = tensors
        .into_iter()
        .filter(|t| match &matcher {
            Some(m) => {
                m.is_match(&t.name)
                    || m.is_match(crate::formats::name_align::canonical_tensor_name(&t.name))
            }
            None => true,
        })
        .collect();

    let decode_one = |t: &RawGgufTensor| -> NamedTensorData {
        let values = if supports_dequant(&t.dtype) {
            let start = data_offset.checked_add(t.offset);
            let end = start.and_then(|s| s.checked_add(t.nbytes));
            match (start, end) {
                (Some(s), Some(e)) if e <= bytes.len() as u64 => {
                    let raw = &bytes[s as usize..e as usize];
                    decode_gguf_values(raw, &t.dtype, t.numel, max_elements)
                }
                _ => None,
            }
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
    Ok((format!("gguf v{version}"), out))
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
    if size_bytes < 4 {
        return Err("invalid GGUF file: smaller than 4-byte magic".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    load_for_diff_bytes_filtered(&mmap, max_elements, filter)
}
