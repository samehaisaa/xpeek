use crate::formats::{InspectOptions, NamedTensorData};
use crate::ir::{truncate_head, Anomaly, ArtifactPayload, InspectReport, Severity, TensorInfo};
use crate::stats::{
    decode_scalar, decode_values_from_raw_bytes, detect_numeric_anomalies, dtype_byte_size,
    stats_from_raw_bytes, StatsAccumulator,
};
use globset::Glob;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

const MAX_PROTO_ITEMS: usize = 2_000_000;
const MAX_TENSOR_DIMS: usize = 64;
const MAX_SMALL_MSG_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TENSOR_READ_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
enum TensorDataSource {
    RawFile {
        offset: u64,
        len: u64,
    },
    InlineTyped {
        proto_offset: u64,
        proto_len: u64,
    },
    External {
        location: String,
        offset: u64,
        length: Option<u64>,
    },
    Empty,
}

#[derive(Debug, Clone)]
struct ParsedOnnxTensor {
    name: String,
    shape: Vec<u64>,
    dtype: String,
    nbytes: u64,
    numel: u64,
    external_location: Option<String>,
    source: TensorDataSource,
}

#[derive(Debug, Clone)]
struct ValueSignature {
    name: String,
    dtype: String,
    dims: Vec<String>,
}

struct ParsedOnnxModel {
    ir_version: Option<i64>,
    producer_name: String,
    producer_version: String,
    domain: String,
    model_version: Option<i64>,
    opsets: Vec<(String, i64)>,
    metadata_props: BTreeMap<String, String>,
    graph_name: String,
    node_count: usize,
    op_counts: BTreeMap<String, usize>,
    inputs: Vec<ValueSignature>,
    outputs: Vec<ValueSignature>,
    tensors: Vec<ParsedOnnxTensor>,
}

/// Slice-backed wire reader for small metadata submessages and inline typed payloads.
struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    #[inline]
    fn read_varint(&mut self) -> Result<u64, String> {
        let mut result = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            if self.pos >= self.buf.len() {
                return Err("truncated protobuf varint".to_string());
            }
            let b = self.buf[self.pos];
            self.pos += 1;
            if shift == 63 && (b & 0xFE) != 0 {
                return Err("protobuf varint overflow".to_string());
            }
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err("protobuf varint exceeds 10 bytes".to_string())
    }

    #[inline]
    fn read_tag(&mut self) -> Result<(u32, u8), String> {
        let key = self.read_varint()?;
        let field = (key >> 3) as u32;
        let wire_type = (key & 0x07) as u8;
        if field == 0 {
            return Err("invalid protobuf field number 0".to_string());
        }
        Ok((field, wire_type))
    }

    #[inline]
    fn read_bytes(&mut self) -> Result<&'a [u8], String> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| "protobuf length exceeds platform pointer size".to_string())?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "protobuf length overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "truncated protobuf length-delimited field: need {} bytes, have {}",
                len,
                self.buf.len().saturating_sub(self.pos)
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_string(&mut self) -> Result<String, String> {
        let bytes = self.read_bytes()?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    #[inline]
    fn read_fixed32(&mut self) -> Result<[u8; 4], String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "protobuf fixed32 overflow".to_string())?;
        if end > self.buf.len() {
            return Err("truncated protobuf fixed32".to_string());
        }
        let arr: [u8; 4] = self.buf[self.pos..end].try_into().unwrap();
        self.pos = end;
        Ok(arr)
    }

    #[inline]
    fn read_fixed64(&mut self) -> Result<[u8; 8], String> {
        let end = self
            .pos
            .checked_add(8)
            .ok_or_else(|| "protobuf fixed64 overflow".to_string())?;
        if end > self.buf.len() {
            return Err("truncated protobuf fixed64".to_string());
        }
        let arr: [u8; 8] = self.buf[self.pos..end].try_into().unwrap();
        self.pos = end;
        Ok(arr)
    }

    #[inline]
    fn skip_field(&mut self, wire_type: u8) -> Result<(), String> {
        match wire_type {
            0 => {
                self.read_varint()?;
                Ok(())
            }
            1 => {
                self.read_fixed64()?;
                Ok(())
            }
            2 => {
                self.read_bytes()?;
                Ok(())
            }
            5 => {
                self.read_fixed32()?;
                Ok(())
            }
            other => Err(format!("unsupported protobuf wire type {other}")),
        }
    }
}

/// Streaming seek-based wire reader avoiding full-file mmap page faults on multi-GB models.
struct StreamWire<R: Read + Seek> {
    reader: BufReader<R>,
    pos: u64,
    file_len: u64,
}

impl<R: Read + Seek> StreamWire<R> {
    fn new(inner: R, file_len: u64) -> Self {
        Self {
            reader: BufReader::with_capacity(8192, inner),
            pos: 0,
            file_len,
        }
    }

    #[inline]
    fn read_byte(&mut self, limit: u64) -> Result<u8, String> {
        if self.pos >= limit {
            return Err("truncated protobuf varint".to_string());
        }
        let mut b = [0u8; 1];
        self.reader
            .read_exact(&mut b)
            .map_err(|e| format!("onnx read error: {e}"))?;
        self.pos += 1;
        Ok(b[0])
    }

    #[inline]
    fn read_varint(&mut self, limit: u64) -> Result<u64, String> {
        let mut result = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_byte(limit)?;
            if shift == 63 && (b & 0xFE) != 0 {
                return Err("protobuf varint overflow".to_string());
            }
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err("protobuf varint exceeds 10 bytes".to_string())
    }

    #[inline]
    fn read_tag(&mut self, limit: u64) -> Result<(u32, u8), String> {
        let key = self.read_varint(limit)?;
        let field = (key >> 3) as u32;
        let wire_type = (key & 0x07) as u8;
        if field == 0 {
            return Err("invalid protobuf field number 0".to_string());
        }
        Ok((field, wire_type))
    }

    #[inline]
    fn skip_exact(&mut self, n: u64, limit: u64) -> Result<(), String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "protobuf length overflow".to_string())?;
        if end > limit || end > self.file_len {
            return Err(format!(
                "truncated protobuf length-delimited field: need {n} bytes, have {}",
                limit.saturating_sub(self.pos)
            ));
        }
        let delta = i64::try_from(n).map_err(|_| "protobuf skip length exceeds i64".to_string())?;
        self.reader
            .seek_relative(delta)
            .map_err(|e| format!("onnx seek error: {e}"))?;
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn read_len_bounds(&mut self, limit: u64) -> Result<(u64, u64), String> {
        let len = self.read_varint(limit)?;
        let start = self.pos;
        let end = start
            .checked_add(len)
            .ok_or_else(|| "protobuf length overflow".to_string())?;
        if end > limit || end > self.file_len {
            return Err(format!(
                "truncated protobuf length-delimited field: need {len} bytes, have {}",
                limit.saturating_sub(start)
            ));
        }
        Ok((start, len))
    }

    fn read_small_bytes(&mut self, limit: u64) -> Result<Vec<u8>, String> {
        let (_, len) = self.read_len_bounds(limit)?;
        if len > MAX_SMALL_MSG_BYTES {
            return Err(format!("onnx metadata field exceeds cap ({len} bytes)"));
        }
        let mut buf = vec![0u8; len as usize];
        self.reader
            .read_exact(&mut buf)
            .map_err(|e| format!("onnx read error: {e}"))?;
        self.pos += len;
        Ok(buf)
    }

    fn read_string(&mut self, limit: u64) -> Result<String, String> {
        let bytes = self.read_small_bytes(limit)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn skip_field(&mut self, wire_type: u8, limit: u64) -> Result<(), String> {
        match wire_type {
            0 => {
                self.read_varint(limit)?;
                Ok(())
            }
            1 => self.skip_exact(8, limit),
            2 => {
                let (_, len) = self.read_len_bounds(limit)?;
                self.skip_exact(len, limit)
            }
            5 => self.skip_exact(4, limit),
            other => Err(format!("unsupported protobuf wire type {other}")),
        }
    }
}

fn onnx_dtype_name(code: i32) -> String {
    match code {
        0 => "unknown".to_string(),
        1 => "f32".to_string(),
        2 => "u8".to_string(),
        3 => "i8".to_string(),
        4 => "u16".to_string(),
        5 => "i16".to_string(),
        6 => "i32".to_string(),
        7 => "i64".to_string(),
        8 => "string".to_string(),
        9 => "bool".to_string(),
        10 => "f16".to_string(),
        11 => "f64".to_string(),
        12 => "u32".to_string(),
        13 => "u64".to_string(),
        14 => "c64".to_string(),
        15 => "c128".to_string(),
        16 => "bf16".to_string(),
        17 => "f8_e4m3".to_string(),
        18 => "f8_e4m3fnuz".to_string(),
        19 => "f8_e5m2".to_string(),
        20 => "f8_e5m2fnuz".to_string(),
        21 => "u4".to_string(),
        22 => "i4".to_string(),
        23 => "f4_e2m1".to_string(),
        other => format!("onnx_dtype_{other}"),
    }
}

fn parse_string_string_entry(bytes: &[u8]) -> Result<(String, String), String> {
    let mut r = WireReader::new(bytes);
    let mut key = String::new();
    let mut val = String::new();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => key = r.read_string()?,
            (2, 2) => val = r.read_string()?,
            _ => r.skip_field(wt)?,
        }
    }
    Ok((key, val))
}

fn parse_opset_import(bytes: &[u8]) -> Result<(String, i64), String> {
    let mut r = WireReader::new(bytes);
    let mut domain = String::new();
    let mut version = 0i64;
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => domain = r.read_string()?,
            (2, 0) => version = r.read_varint()? as i64,
            _ => r.skip_field(wt)?,
        }
    }
    if domain.is_empty() {
        domain = "ai.onnx".to_string();
    }
    Ok((domain, version))
}

fn parse_node_op_type_stream<R: Read + Seek>(
    sw: &mut StreamWire<R>,
    limit: u64,
) -> Result<String, String> {
    let mut op_type = String::new();
    while sw.pos < limit {
        let (field, wt) = sw.read_tag(limit)?;
        match (field, wt) {
            (4, 2) => op_type = sw.read_string(limit)?,
            _ => sw.skip_field(wt, limit)?,
        }
    }
    Ok(op_type)
}

fn parse_tensor_shape_proto(bytes: &[u8]) -> Result<Vec<String>, String> {
    let mut r = WireReader::new(bytes);
    let mut dims = Vec::new();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => {
                if dims.len() >= MAX_TENSOR_DIMS {
                    return Err("tensor rank exceeds safety cap".to_string());
                }
                let dim_bytes = r.read_bytes()?;
                let mut dr = WireReader::new(dim_bytes);
                let mut dim_str = "?".to_string();
                while !dr.is_eof() {
                    let (df, dwt) = dr.read_tag()?;
                    match (df, dwt) {
                        (1, 0) => dim_str = (dr.read_varint()? as i64).to_string(),
                        (2, 2) => dim_str = dr.read_string()?,
                        _ => dr.skip_field(dwt)?,
                    }
                }
                dims.push(dim_str);
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(dims)
}

fn parse_type_proto_tensor(bytes: &[u8]) -> Result<(String, Vec<String>), String> {
    let mut r = WireReader::new(bytes);
    let mut dtype = "unknown".to_string();
    let mut dims = Vec::new();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 0) => dtype = onnx_dtype_name(r.read_varint()? as i32),
            (2, 2) => {
                let shape_bytes = r.read_bytes()?;
                dims = parse_tensor_shape_proto(shape_bytes)?;
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok((dtype, dims))
}

fn parse_value_info(bytes: &[u8]) -> Result<ValueSignature, String> {
    let mut r = WireReader::new(bytes);
    let mut name = String::new();
    let mut dtype = "unknown".to_string();
    let mut dims = Vec::new();
    while !r.is_eof() {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            (1, 2) => name = r.read_string()?,
            (2, 2) => {
                let type_bytes = r.read_bytes()?;
                let mut tr = WireReader::new(type_bytes);
                while !tr.is_eof() {
                    let (tf, twt) = tr.read_tag()?;
                    match (tf, twt) {
                        (1, 2) => {
                            let tensor_bytes = tr.read_bytes()?;
                            let (dt, ds) = parse_type_proto_tensor(tensor_bytes)?;
                            dtype = dt;
                            dims = ds;
                        }
                        _ => tr.skip_field(twt)?,
                    }
                }
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(ValueSignature { name, dtype, dims })
}

fn parse_tensor_meta_stream<R: Read + Seek>(
    sw: &mut StreamWire<R>,
    proto_offset: u64,
    proto_len: u64,
    index: usize,
) -> Result<ParsedOnnxTensor, String> {
    let limit = proto_offset + proto_len;
    let mut dims: Vec<u64> = Vec::new();
    let mut data_type: i32 = 0;
    let mut name = String::new();
    let mut raw_data: Option<(u64, u64)> = None;
    let mut has_inline_typed = false;
    let mut data_location: i32 = 0;
    let mut ext_location: Option<String> = None;
    let mut ext_offset: u64 = 0;
    let mut ext_length: Option<u64> = None;

    while sw.pos < limit {
        let (field, wt) = sw.read_tag(limit)?;
        match (field, wt) {
            // dims (unpacked varint)
            (1, 0) => {
                if dims.len() >= MAX_TENSOR_DIMS {
                    return Err("onnx tensor rank exceeds safety cap".to_string());
                }
                let d = sw.read_varint(limit)? as i64;
                if d < 0 {
                    return Err(format!("invalid negative onnx tensor dimension {d}"));
                }
                dims.push(d as u64);
            }
            // dims (packed varints)
            (1, 2) => {
                let packed = sw.read_small_bytes(limit)?;
                let mut pr = WireReader::new(&packed);
                while !pr.is_eof() {
                    if dims.len() >= MAX_TENSOR_DIMS {
                        return Err("onnx tensor rank exceeds safety cap".to_string());
                    }
                    let d = pr.read_varint()? as i64;
                    if d < 0 {
                        return Err(format!("invalid negative onnx tensor dimension {d}"));
                    }
                    dims.push(d as u64);
                }
            }
            // data_type
            (2, 0) => {
                data_type = sw.read_varint(limit)? as i32;
            }
            // Typed inline payload fields: seek over in O(1) during L1 metadata pass.
            (4, 2)
            | (4, 5)
            | (5, 0)
            | (5, 2)
            | (7, 0)
            | (7, 2)
            | (10, 1)
            | (10, 2)
            | (11, 0)
            | (11, 2) => {
                has_inline_typed = true;
                sw.skip_field(wt, limit)?;
            }
            // name
            (8, 2) => {
                name = sw.read_string(limit)?;
            }
            // raw_data: O(1) lseek jump over weight payload with zero page faults.
            (9, 2) => {
                let (abs_off, len) = sw.read_len_bounds(limit)?;
                sw.skip_exact(len, limit)?;
                raw_data = Some((abs_off, len));
            }
            // external_data key/value pairs
            (13, 2) => {
                let kv_bytes = sw.read_small_bytes(limit)?;
                let (k, v) = parse_string_string_entry(&kv_bytes)?;
                match k.as_str() {
                    "location" => ext_location = Some(v),
                    "offset" => ext_offset = v.trim().parse::<u64>().unwrap_or(0),
                    "length" => ext_length = v.trim().parse::<u64>().ok(),
                    _ => {}
                }
            }
            // data_location (0 = DEFAULT, 1 = EXTERNAL)
            (14, 0) => {
                data_location = sw.read_varint(limit)? as i32;
            }
            _ => sw.skip_field(wt, limit)?,
        }
    }

    if name.is_empty() {
        name = format!("initializer_{index}");
    }
    let dtype = onnx_dtype_name(data_type);
    let numel = dims
        .iter()
        .copied()
        .fold(1u64, |acc, d| acc.saturating_mul(d));
    let expected_bytes = dtype_byte_size(&dtype)
        .map(|es| numel.saturating_mul(es as u64))
        .unwrap_or(0);

    let (source, nbytes, external_location) = if data_location == 1 {
        let loc = ext_location.unwrap_or_default();
        let nb = ext_length.unwrap_or(expected_bytes);
        (
            TensorDataSource::External {
                location: loc.clone(),
                offset: ext_offset,
                length: ext_length,
            },
            nb,
            Some(loc),
        )
    } else if let Some((offset, len)) = raw_data {
        (TensorDataSource::RawFile { offset, len }, len, None)
    } else if has_inline_typed {
        (
            TensorDataSource::InlineTyped {
                proto_offset,
                proto_len,
            },
            expected_bytes,
            None,
        )
    } else {
        (TensorDataSource::Empty, 0, None)
    };

    Ok(ParsedOnnxTensor {
        name,
        shape: dims,
        dtype,
        nbytes,
        numel,
        external_location,
        source,
    })
}

fn parse_graph_proto_stream<R: Read + Seek>(
    sw: &mut StreamWire<R>,
    limit: u64,
    model: &mut ParsedOnnxModel,
) -> Result<(), String> {
    while sw.pos < limit {
        let (field, wt) = sw.read_tag(limit)?;
        match (field, wt) {
            // node
            (1, 2) => {
                if model.node_count >= MAX_PROTO_ITEMS {
                    return Err("onnx graph node count exceeds safety cap".to_string());
                }
                let (node_start, node_len) = sw.read_len_bounds(limit)?;
                let op = parse_node_op_type_stream(sw, node_start + node_len)?;
                model.node_count += 1;
                if !op.is_empty() {
                    *model.op_counts.entry(op).or_insert(0) += 1;
                }
            }
            // graph name
            (2, 2) => {
                model.graph_name = sw.read_string(limit)?;
            }
            // initializer TensorProto
            (5, 2) => {
                if model.tensors.len() >= MAX_PROTO_ITEMS {
                    return Err("onnx initializer count exceeds safety cap".to_string());
                }
                let (t_start, t_len) = sw.read_len_bounds(limit)?;
                let t = parse_tensor_meta_stream(sw, t_start, t_len, model.tensors.len())?;
                model.tensors.push(t);
            }
            // graph inputs
            (11, 2) => {
                if model.inputs.len() < 1024 {
                    let vi_bytes = sw.read_small_bytes(limit)?;
                    model.inputs.push(parse_value_info(&vi_bytes)?);
                } else {
                    sw.skip_field(wt, limit)?;
                }
            }
            // graph outputs
            (12, 2) => {
                if model.outputs.len() < 1024 {
                    let vi_bytes = sw.read_small_bytes(limit)?;
                    model.outputs.push(parse_value_info(&vi_bytes)?);
                } else {
                    sw.skip_field(wt, limit)?;
                }
            }
            _ => sw.skip_field(wt, limit)?,
        }
    }
    Ok(())
}

fn parse_model_stream<R: Read + Seek>(
    reader: R,
    size_bytes: u64,
) -> Result<ParsedOnnxModel, String> {
    if size_bytes == 0 {
        return Err("invalid onnx file: empty file".to_string());
    }

    let mut model = ParsedOnnxModel {
        ir_version: None,
        producer_name: String::new(),
        producer_version: String::new(),
        domain: String::new(),
        model_version: None,
        opsets: Vec::new(),
        metadata_props: BTreeMap::new(),
        graph_name: String::new(),
        node_count: 0,
        op_counts: BTreeMap::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        tensors: Vec::new(),
    };

    let mut sw = StreamWire::new(reader, size_bytes);
    let mut saw_graph = false;
    while sw.pos < size_bytes {
        let (field, wt) = sw.read_tag(size_bytes)?;
        match (field, wt) {
            (1, 0) => model.ir_version = Some(sw.read_varint(size_bytes)? as i64),
            (2, 2) => model.producer_name = sw.read_string(size_bytes)?,
            (3, 2) => model.producer_version = sw.read_string(size_bytes)?,
            (4, 2) => model.domain = sw.read_string(size_bytes)?,
            (5, 0) => model.model_version = Some(sw.read_varint(size_bytes)? as i64),
            (7, 2) => {
                saw_graph = true;
                let (g_start, g_len) = sw.read_len_bounds(size_bytes)?;
                parse_graph_proto_stream(&mut sw, g_start + g_len, &mut model)?;
            }
            (8, 2) => {
                let opset_bytes = sw.read_small_bytes(size_bytes)?;
                model.opsets.push(parse_opset_import(&opset_bytes)?);
            }
            (14, 2) => {
                let kv_bytes = sw.read_small_bytes(size_bytes)?;
                let (k, v) = parse_string_string_entry(&kv_bytes)?;
                if !k.is_empty() && model.metadata_props.len() < 64 {
                    model.metadata_props.insert(k, v);
                }
            }
            _ => sw.skip_field(wt, size_bytes)?,
        }
    }

    if model.ir_version.is_none() && !saw_graph && model.opsets.is_empty() {
        return Err("invalid onnx file: missing ir_version, opset_import, and graph".to_string());
    }
    if let Some(ir) = model.ir_version {
        if !(1..=100).contains(&ir) {
            return Err(format!("invalid onnx ir_version: {ir}"));
        }
    }
    Ok(model)
}

fn parse_model_file(path: &Path) -> Result<(u64, ParsedOnnxModel), String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    let model = parse_model_stream(file, size_bytes)?;
    Ok((size_bytes, model))
}

fn read_file_range(
    file: &mut File,
    offset: u64,
    len: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let want = usize::try_from(len).unwrap_or(max_bytes).min(max_bytes);
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("failed to seek onnx payload: {e}"))?;
    let mut buf = vec![0u8; want];
    file.read_exact(&mut buf)
        .map_err(|e| format!("failed to read onnx payload: {e}"))?;
    Ok(buf)
}

fn decode_int32_element(raw_v: u64, dtype: &str) -> Option<f64> {
    match dtype {
        "f16" => Some(half::f16::from_bits(raw_v as u16).to_f64()),
        "bf16" => Some(half::bf16::from_bits(raw_v as u16).to_f64()),
        "f8_e4m3" | "f8_e5m2" => decode_scalar(&[raw_v as u8], dtype, false),
        "bool" => Some(if raw_v != 0 { 1.0 } else { 0.0 }),
        "u8" => Some((raw_v as u8) as f64),
        "i8" => Some((raw_v as i8) as f64),
        "u16" => Some((raw_v as u16) as f64),
        "i16" => Some((raw_v as i16) as f64),
        "i32" => Some((raw_v as i32) as f64),
        _ => Some((raw_v as i32) as f64),
    }
}

fn decode_inline_typed_values(
    proto_slice: &[u8],
    dtype: &str,
    limit: usize,
) -> Result<Vec<f64>, String> {
    let mut r = WireReader::new(proto_slice);
    let mut out = Vec::new();
    let capped = |v: &Vec<f64>| limit > 0 && v.len() >= limit;

    while !r.is_eof() && !capped(&out) {
        let (field, wt) = r.read_tag()?;
        match (field, wt) {
            // float_data unpacked / packed
            (4, 5) => {
                let arr = r.read_fixed32()?;
                out.push(f32::from_le_bytes(arr) as f64);
            }
            (4, 2) => {
                let packed = r.read_bytes()?;
                for chunk in packed.as_chunks::<4>().0 {
                    if capped(&out) {
                        break;
                    }
                    out.push(f32::from_le_bytes(*chunk) as f64);
                }
            }
            // int32_data unpacked / packed
            (5, 0) => {
                let v = r.read_varint()?;
                if let Some(f) = decode_int32_element(v, dtype) {
                    out.push(f);
                }
            }
            (5, 2) => {
                let packed = r.read_bytes()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() && !capped(&out) {
                    let v = pr.read_varint()?;
                    if let Some(f) = decode_int32_element(v, dtype) {
                        out.push(f);
                    }
                }
            }
            // int64_data unpacked / packed
            (7, 0) => {
                let v = r.read_varint()? as i64;
                out.push(v as f64);
            }
            (7, 2) => {
                let packed = r.read_bytes()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() && !capped(&out) {
                    let v = pr.read_varint()? as i64;
                    out.push(v as f64);
                }
            }
            // double_data unpacked / packed
            (10, 1) => {
                let arr = r.read_fixed64()?;
                out.push(f64::from_le_bytes(arr));
            }
            (10, 2) => {
                let packed = r.read_bytes()?;
                for chunk in packed.as_chunks::<8>().0 {
                    if capped(&out) {
                        break;
                    }
                    out.push(f64::from_le_bytes(*chunk));
                }
            }
            // uint64_data unpacked / packed
            (11, 0) => {
                let v = r.read_varint()?;
                out.push(v as f64);
            }
            (11, 2) => {
                let packed = r.read_bytes()?;
                let mut pr = WireReader::new(packed);
                while !pr.is_eof() && !capped(&out) {
                    let v = pr.read_varint()?;
                    out.push(v as f64);
                }
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(out)
}

fn resolve_safe_external_path(model_path: &Path, location: &str) -> Result<PathBuf, String> {
    if location.is_empty() {
        return Err("empty external_data location".to_string());
    }
    let rel = Path::new(location);
    if rel.is_absolute() {
        return Err(format!(
            "unsafe absolute external_data location '{location}'"
        ));
    }
    for comp in rel.components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "unsafe path traversal in external_data location '{location}'"
                ));
            }
            _ => {}
        }
    }
    let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
    Ok(parent.join(rel))
}

fn read_external_bytes(
    model_path: &Path,
    location: &str,
    offset: u64,
    length: Option<u64>,
    expected_bytes: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let ext_path = resolve_safe_external_path(model_path, location)?;
    let mut f = File::open(&ext_path)
        .map_err(|e| format!("missing external data file '{}': {e}", ext_path.display()))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", ext_path.display()))?
        .len();
    let want_len = length.unwrap_or(expected_bytes);
    let end = offset
        .checked_add(want_len)
        .ok_or_else(|| "external data offset overflow".to_string())?;
    if end > file_len {
        return Err(format!(
            "external data range [{offset}..{end}] exceeds '{}' ({file_len} bytes)",
            ext_path.display()
        ));
    }
    let read_len = usize::try_from(want_len)
        .unwrap_or(max_bytes)
        .min(max_bytes);
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("failed to seek '{}': {e}", ext_path.display()))?;
    let mut buf = vec![0u8; read_len];
    f.read_exact(&mut buf)
        .map_err(|e| format!("failed to read '{}': {e}", ext_path.display()))?;
    Ok(buf)
}

fn compute_tensor_stats(
    model_path: &Path,
    file: &mut File,
    t: &ParsedOnnxTensor,
    max_elements: usize,
) -> Option<crate::ir::NumericStats> {
    match &t.source {
        TensorDataSource::RawFile { offset, len } => {
            let elem_size = dtype_byte_size(&t.dtype)?;
            let max_bytes = if max_elements > 0 {
                max_elements
                    .saturating_mul(elem_size)
                    .min(MAX_TENSOR_READ_BYTES)
            } else {
                MAX_TENSOR_READ_BYTES
            };
            let bytes = read_file_range(file, *offset, *len, max_bytes).ok()?;
            stats_from_raw_bytes(&bytes, &t.dtype, false, max_elements)
        }
        TensorDataSource::InlineTyped {
            proto_offset,
            proto_len,
        } => {
            let proto_slice =
                read_file_range(file, *proto_offset, *proto_len, MAX_TENSOR_READ_BYTES).ok()?;
            let vals = decode_inline_typed_values(&proto_slice, &t.dtype, max_elements).ok()?;
            if vals.is_empty() {
                return None;
            }
            let sampled = max_elements > 0 && t.numel > max_elements as u64;
            let mut acc = StatsAccumulator::new(sampled);
            for v in vals {
                acc.push(v);
            }
            Some(acc.finish())
        }
        TensorDataSource::External {
            location,
            offset,
            length,
        } => {
            let elem_size = dtype_byte_size(&t.dtype)?;
            let expected = t.numel.saturating_mul(elem_size as u64);
            let max_bytes = if max_elements > 0 {
                max_elements
                    .saturating_mul(elem_size)
                    .min(MAX_TENSOR_READ_BYTES)
            } else {
                MAX_TENSOR_READ_BYTES
            };
            let bytes =
                read_external_bytes(model_path, location, *offset, *length, expected, max_bytes)
                    .ok()?;
            stats_from_raw_bytes(&bytes, &t.dtype, false, max_elements)
        }
        TensorDataSource::Empty => None,
    }
}

fn decode_tensor_values(
    model_path: &Path,
    file: &mut File,
    t: &ParsedOnnxTensor,
    limit: usize,
) -> Result<Vec<f64>, String> {
    match &t.source {
        TensorDataSource::RawFile { offset, len } => {
            let elem_size = dtype_byte_size(&t.dtype)
                .ok_or_else(|| format!("unsupported dtype '{}' for decoding", t.dtype))?;
            let max_bytes = if limit > 0 {
                limit.saturating_mul(elem_size).min(MAX_TENSOR_READ_BYTES)
            } else {
                MAX_TENSOR_READ_BYTES
            };
            let bytes = read_file_range(file, *offset, *len, max_bytes)?;
            decode_values_from_raw_bytes(&bytes, &t.dtype, false, limit)
                .ok_or_else(|| format!("unsupported dtype '{}' for decoding", t.dtype))
        }
        TensorDataSource::InlineTyped {
            proto_offset,
            proto_len,
        } => {
            let proto_slice =
                read_file_range(file, *proto_offset, *proto_len, MAX_TENSOR_READ_BYTES)?;
            decode_inline_typed_values(&proto_slice, &t.dtype, limit)
        }
        TensorDataSource::External {
            location,
            offset,
            length,
        } => {
            let elem_size = dtype_byte_size(&t.dtype)
                .ok_or_else(|| format!("unsupported dtype '{}' for external slicing", t.dtype))?;
            let expected = t.numel.saturating_mul(elem_size as u64);
            let max_bytes = if limit > 0 {
                limit.saturating_mul(elem_size).min(MAX_TENSOR_READ_BYTES)
            } else {
                MAX_TENSOR_READ_BYTES
            };
            let bytes =
                read_external_bytes(model_path, location, *offset, *length, expected, max_bytes)?;
            decode_values_from_raw_bytes(&bytes, &t.dtype, false, limit)
                .ok_or_else(|| format!("unsupported dtype '{}' for decoding", t.dtype))
        }
        TensorDataSource::Empty => Err(format!("tensor '{}' has no stored payload data", t.name)),
    }
}

fn format_signatures(sigs: &[ValueSignature], max_items: usize) -> String {
    let mut parts = Vec::new();
    for s in sigs.iter().take(max_items) {
        let shape = if s.dims.is_empty() {
            String::new()
        } else {
            format!("[{}]", s.dims.join(","))
        };
        parts.push(format!("{}:{}{}", s.name, s.dtype, shape));
    }
    if sigs.len() > max_items {
        parts.push(format!("+{} more", sigs.len() - max_items));
    }
    truncate_head(&parts.join(", "), 120)
}

fn build_model_metadata(model: &ParsedOnnxModel) -> BTreeMap<String, String> {
    let mut meta = BTreeMap::new();
    if let Some(ir) = model.ir_version {
        meta.insert("ir_version".to_string(), ir.to_string());
    }
    if !model.opsets.is_empty() {
        let opset_str: Vec<String> = model
            .opsets
            .iter()
            .map(|(d, v)| {
                if d == "ai.onnx" {
                    v.to_string()
                } else {
                    format!("{d}:{v}")
                }
            })
            .collect();
        meta.insert("opset".to_string(), opset_str.join(", "));
    }
    if !model.producer_name.is_empty() {
        let prod = if model.producer_version.is_empty() {
            model.producer_name.clone()
        } else {
            format!("{} {}", model.producer_name, model.producer_version)
        };
        meta.insert("producer".to_string(), truncate_head(&prod, 60));
    }
    if !model.domain.is_empty() {
        meta.insert("domain".to_string(), truncate_head(&model.domain, 60));
    }
    if let Some(mv) = model.model_version {
        if mv != 0 {
            meta.insert("model_version".to_string(), mv.to_string());
        }
    }
    if !model.graph_name.is_empty() {
        meta.insert("graph".to_string(), truncate_head(&model.graph_name, 60));
    }
    meta.insert("nodes".to_string(), model.node_count.to_string());

    if !model.op_counts.is_empty() {
        let mut ops: Vec<(&String, &usize)> = model.op_counts.iter().collect();
        ops.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let top: Vec<String> = ops
            .into_iter()
            .take(5)
            .map(|(op, c)| format!("{op}:{c}"))
            .collect();
        meta.insert("top_ops".to_string(), top.join(", "));
    }

    // Filter out initializers that older ONNX IR versions duplicate inside graph.input.
    let init_names: BTreeSet<&str> = model.tensors.iter().map(|t| t.name.as_str()).collect();
    let real_inputs: Vec<ValueSignature> = model
        .inputs
        .iter()
        .filter(|i| !init_names.contains(i.name.as_str()))
        .cloned()
        .collect();
    if !real_inputs.is_empty() {
        meta.insert("inputs".to_string(), format_signatures(&real_inputs, 4));
    }
    if !model.outputs.is_empty() {
        meta.insert("outputs".to_string(), format_signatures(&model.outputs, 4));
    }

    let ext_files: BTreeSet<&str> = model
        .tensors
        .iter()
        .filter_map(|t| t.external_location.as_deref())
        .filter(|s| !s.is_empty())
        .collect();
    if !ext_files.is_empty() {
        let files: Vec<&str> = ext_files.into_iter().take(4).collect();
        meta.insert("external_data".to_string(), files.join(", "));
    }

    for (k, v) in model.metadata_props.iter().take(4) {
        meta.entry(format!("prop.{k}"))
            .or_insert_with(|| truncate_head(v, 60));
    }
    meta
}

fn build_report_from_model(
    mut model: ParsedOnnxModel,
    display_path: &str,
    size_bytes: u64,
    local_path: Option<&Path>,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let metadata = build_model_metadata(&model);
    let format = match model.ir_version {
        Some(ir) => format!("onnx (ir v{ir})"),
        None => "onnx".to_string(),
    };

    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    model.tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let mut total_params = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut matched = Vec::new();
    let mut anomalies: Vec<Anomaly> = Vec::new();

    for t in model.tensors {
        total_params = total_params.saturating_add(t.numel);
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
    let show_count = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show_count);

    let mut stats_file = if opts.with_stats {
        if let Some(p) = local_path {
            Some(File::open(p).map_err(|e| format!("failed to open '{}': {e}", p.display()))?)
        } else {
            None
        }
    } else {
        None
    };

    let mut tensors = Vec::with_capacity(show_count);
    for t in matched.into_iter().take(show_count) {
        if opts.verify_integrity {
            if let Some(p) = local_path {
                verify_tensor_integrity(p, &t, &mut anomalies);
            } else if let TensorDataSource::RawFile { len, .. } = &t.source {
                if let Some(elem_size) = dtype_byte_size(&t.dtype) {
                    let expected = t.numel.saturating_mul(elem_size as u64);
                    if *len != expected {
                        anomalies.push(Anomaly {
                            severity: Severity::Error,
                            code: "size_mismatch".to_string(),
                            target: t.name.clone(),
                            message: format!(
                                "expected {expected} raw_data bytes for shape/dtype, got {len}"
                            ),
                        });
                    }
                }
            }
        }
        let stats = if let (Some(p), Some(ref mut f)) = (local_path, &mut stats_file) {
            let s = compute_tensor_stats(p, f, &t, opts.max_elements);
            if let Some(ref st) = s {
                detect_numeric_anomalies(&t.name, st, &mut anomalies);
            }
            s
        } else {
            None
        };
        let compression = t
            .external_location
            .as_ref()
            .map(|loc| format!("external:{loc}"));
        tensors.push(TensorInfo {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            nbytes: t.nbytes,
            numel: t.numel,
            compression,
            stats,
        });
    }

    let first_name = tensors
        .first()
        .map(|t| t.name.clone())
        .unwrap_or_else(|| "<tensor>".to_string());
    let hints = if local_path.is_some() {
        vec![
            format!("xpeek stats {display_path} --filter \"{first_name}\""),
            format!("xpeek slice {display_path} \"{first_name}\""),
            format!("xpeek check {display_path}"),
        ]
    } else {
        vec![format!("xpeek {display_path} --group")]
    };

    Ok(InspectReport {
        path: display_path.to_string(),
        format,
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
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
        next_hints: hints,
    })
}

pub fn inspect_stream<R: Read + Seek>(
    reader: R,
    file_len: u64,
    display_path: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let model = parse_model_stream(reader, file_len)?;
    build_report_from_model(model, display_path, file_len, None, opts)
}

pub fn load_for_diff_stream<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<(String, Vec<NamedTensorData>), String> {
    let mut model = parse_model_stream(reader, file_len)?;
    model.tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let out = model
        .tensors
        .into_iter()
        .map(|t| NamedTensorData {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            values: None,
        })
        .collect();
    Ok(("onnx".to_string(), out))
}

pub fn inspect(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let (size_bytes, model) = parse_model_file(path)?;
    build_report_from_model(
        model,
        &path.display().to_string(),
        size_bytes,
        Some(path),
        opts,
    )
}

fn verify_tensor_integrity(model_path: &Path, t: &ParsedOnnxTensor, anomalies: &mut Vec<Anomaly>) {
    match &t.source {
        TensorDataSource::RawFile { len, .. } => {
            if let Some(elem_size) = dtype_byte_size(&t.dtype) {
                let expected = t.numel.saturating_mul(elem_size as u64);
                if *len != expected {
                    anomalies.push(Anomaly {
                        severity: Severity::Error,
                        code: "size_mismatch".to_string(),
                        target: t.name.clone(),
                        message: format!(
                            "expected {expected} raw_data bytes for shape/dtype, got {len}"
                        ),
                    });
                }
            }
        }
        TensorDataSource::External {
            location,
            offset,
            length,
        } => match resolve_safe_external_path(model_path, location) {
            Err(msg) => anomalies.push(Anomaly {
                severity: Severity::Error,
                code: "unsafe_external_path".to_string(),
                target: t.name.clone(),
                message: msg,
            }),
            Ok(ext_path) => match std::fs::metadata(&ext_path) {
                Err(_) => anomalies.push(Anomaly {
                    severity: Severity::Error,
                    code: "missing_external_data".to_string(),
                    target: t.name.clone(),
                    message: format!("external data sidecar '{}' not found", location),
                }),
                Ok(meta) => {
                    let expected = length.unwrap_or_else(|| {
                        dtype_byte_size(&t.dtype)
                            .map(|es| t.numel.saturating_mul(es as u64))
                            .unwrap_or(0)
                    });
                    let end = offset.checked_add(expected);
                    if end.map(|e| e > meta.len()).unwrap_or(true) {
                        anomalies.push(Anomaly {
                            severity: Severity::Error,
                            code: "truncated_external_data".to_string(),
                            target: t.name.clone(),
                            message: format!(
                                "external data range [{offset}..+{expected}] exceeds '{}' ({} bytes)",
                                location,
                                meta.len()
                            ),
                        });
                    }
                }
            },
        },
        TensorDataSource::InlineTyped { .. } | TensorDataSource::Empty => {}
    }
}

pub fn slice_tensor(path: &Path, selector: Option<&str>, head: usize) -> Result<String, String> {
    let (_, mut model) = parse_model_file(path)?;
    model.tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let target = match selector {
        Some(sel) => model
            .tensors
            .iter()
            .find(|t| t.name == sel)
            .ok_or_else(|| format!("tensor '{sel}' not found in '{}'", path.display()))?,
        None => model
            .tensors
            .first()
            .ok_or_else(|| "no initializer tensors in onnx file".to_string())?,
    };
    let mut file =
        File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let vals = decode_tensor_values(path, &mut file, target, head)?;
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
    let (_, mut model) = parse_model_file(path)?;
    model.tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let mut file =
        File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut out = Vec::with_capacity(model.tensors.len());
    for t in model.tensors {
        let values = decode_tensor_values(path, &mut file, &t, max_elements).ok();
        out.push(NamedTensorData {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            values,
        });
    }
    Ok(("onnx".to_string(), out))
}
