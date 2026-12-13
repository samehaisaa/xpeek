use crate::formats::{InspectOptions, NamedTensorData};
use crate::ir::{human_bytes, truncate_head, ArtifactPayload, InspectReport, TensorInfo};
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

/// Maps ggml_type ID -> (name, block_elements, bytes_per_block).
fn ggml_type_info(id: u32) -> (String, u64, u64) {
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
        other => (format!("unknown({other})"), 1, 0),
    }
}

struct ParsedGguf {
    version: u32,
    metadata: BTreeMap<String, String>,
    tensors: Vec<TensorInfo>,
}

fn parse_gguf(mmap: &[u8]) -> Result<ParsedGguf, String> {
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
    for _ in 0..kv_count {
        let key = cur.read_str(version)?;
        let vtype = cur.read_u32()?;
        let val = read_kv_value(&mut cur, vtype, version)?;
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
        let _offset = cur.read_u64()?;
        let (dtype, blk, bpb) = ggml_type_info(type_id);
        let numel = shape.iter().copied().fold(1u64, |a, d| a.saturating_mul(d));
        let nbytes = if bpb > 0 && blk > 0 {
            numel.div_ceil(blk).saturating_mul(bpb)
        } else {
            0
        };
        tensors.push(TensorInfo {
            name,
            shape,
            dtype,
            nbytes,
            numel,
            compression: None,
            stats: None,
        });
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(ParsedGguf {
        version,
        metadata,
        tensors,
    })
}

fn estimate_gguf_vram(metadata: &BTreeMap<String, String>, weights_bytes: u64) -> Option<String> {
    if weights_bytes == 0 {
        return None;
    }
    let arch = metadata.get("general.architecture")?;
    let get_u64 = |suffix: &str| -> Option<u64> {
        metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(|v| v.parse::<u64>().ok())
    };
    let n_layers = get_u64("block_count")?;
    let n_embd = get_u64("embedding_length")?;
    let n_heads = get_u64("attention.head_count")?;
    if n_layers == 0 || n_heads == 0 {
        return None;
    }
    let kv_key = format!("{arch}.attention.head_count_kv");
    let n_kv_heads = match metadata.get(&kv_key) {
        Some(raw) => raw.parse::<u64>().ok()?,
        None => n_heads,
    };
    let head_dim_k = get_u64("attention.key_length").unwrap_or(n_embd / n_heads);
    let head_dim_v = get_u64("attention.value_length").unwrap_or(head_dim_k);
    if n_kv_heads == 0 || head_dim_k == 0 {
        return None;
    }
    // FP16 KV cache: 2 bytes per scalar across K and V for each layer & KV head.
    let kv_bytes_per_tok = n_layers
        .saturating_mul(n_kv_heads)
        .saturating_mul(head_dim_k.saturating_add(head_dim_v))
        .saturating_mul(2);
    if kv_bytes_per_tok == 0 {
        return None;
    }

    let max_ctx = get_u64("context_length").unwrap_or(32_768);
    let mut ctx_tiers: Vec<(u64, String)> = Vec::new();
    for &(ctx, label) in &[(4096u64, "4K"), (8192u64, "8K"), (32768u64, "32K")] {
        if ctx <= max_ctx {
            ctx_tiers.push((ctx, label.to_string()));
        }
    }
    if ctx_tiers.is_empty() && max_ctx > 0 {
        ctx_tiers.push((max_ctx, format!("{max_ctx}")));
    }
    let kv_parts: Vec<String> = ctx_tiers
        .into_iter()
        .map(|(ctx, lbl)| {
            format!(
                "+{} @{lbl}",
                human_bytes(kv_bytes_per_tok.saturating_mul(ctx))
            )
        })
        .collect();
    Some(format!(
        "{} weights ({} fp16 kv)",
        human_bytes(weights_bytes),
        kv_parts.join(", ")
    ))
}

pub fn inspect_bytes(
    bytes: &[u8],
    display_path: &str,
    size_bytes: u64,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let ParsedGguf {
        version,
        mut metadata,
        tensors: all_tensors,
    } = parse_gguf(bytes)?;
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
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut tensor_numels: Vec<(String, u64)> = Vec::with_capacity(all_tensors.len());
    let mut filtered = Vec::new();
    for t in all_tensors {
        total_params = total_params.saturating_add(t.numel);
        total_weight_bytes = total_weight_bytes.saturating_add(t.nbytes);
        tensor_numels.push((t.name.clone(), t.numel));
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += t.nbytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        filtered.push(t);
    }

    let eff_weight_bytes = if total_weight_bytes > 0 {
        total_weight_bytes
    } else {
        size_bytes
    };
    let model_summary = crate::model_meta::summarize_gguf_metadata(
        &metadata,
        eff_weight_bytes,
        total_params,
        &tensor_numels,
    );
    let vram_est = estimate_gguf_vram(&metadata, eff_weight_bytes);

    let total_matched = filtered.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);
    let tensors: Vec<TensorInfo> = filtered.into_iter().take(show).collect();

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
            })
            .collect();
        metadata = kept;
    }
    if let Some(vram) = vram_est {
        metadata.insert("vram_est".to_string(), vram);
    }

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
        anomalies: Vec::new(),
        next_hints: vec![format!("xpeek {display_path} --filter \"*attn*\"")],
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

pub fn load_for_diff_bytes(bytes: &[u8]) -> Result<(String, Vec<NamedTensorData>), String> {
    let ParsedGguf {
        version, tensors, ..
    } = parse_gguf(bytes)?;
    let out = tensors
        .into_iter()
        .map(|t| NamedTensorData {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            values: None,
        })
        .collect();
    Ok((format!("gguf v{version}"), out))
}

pub fn load_for_diff(path: &Path) -> Result<(String, Vec<NamedTensorData>), String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 4 {
        return Err("invalid GGUF file: smaller than 4-byte magic".to_string());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
    load_for_diff_bytes(&mmap)
}
