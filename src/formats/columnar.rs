use crate::formats::InspectOptions;
use crate::ir::{
    human_bytes, truncate_head, Anomaly, ArtifactPayload, ColumnInfo, InspectReport, Severity,
};
use crate::stats::{detect_numeric_anomalies, StatsAccumulator};
use arrow_array::{
    Array, BooleanArray, FixedSizeListArray, Float16Array, Float32Array, Float64Array, Int16Array,
    Int32Array, Int64Array, Int8Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
    UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow_cast::display::array_value_to_string;
use arrow_ipc::reader::{FileReader as ArrowFileReader, StreamReader as ArrowStreamReader};
use arrow_schema::{DataType, Schema, TimeUnit};
use globset::Glob;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{parquet_to_arrow_schema, ProjectionMask};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::reader::{ChunkReader, FileReader as ParquetFileReader, SerializedFileReader};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAX_ARROW_L1_ROWS: usize = 100_000;
const MAX_UNIQUE_TRACK: usize = 512;

fn fmt_arrow_type(dt: &DataType) -> String {
    match dt {
        DataType::Null => "null".to_string(),
        DataType::Boolean => "bool".to_string(),
        DataType::Int8 => "i8".to_string(),
        DataType::Int16 => "i16".to_string(),
        DataType::Int32 => "i32".to_string(),
        DataType::Int64 => "i64".to_string(),
        DataType::UInt8 => "u8".to_string(),
        DataType::UInt16 => "u16".to_string(),
        DataType::UInt32 => "u32".to_string(),
        DataType::UInt64 => "u64".to_string(),
        DataType::Float16 => "f16".to_string(),
        DataType::Float32 => "f32".to_string(),
        DataType::Float64 => "f64".to_string(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "utf8".to_string(),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => "binary".to_string(),
        DataType::FixedSizeBinary(n) => format!("binary[{n}]"),
        DataType::FixedSizeList(field, n) => format!("{}[{n}]", fmt_arrow_type(field.data_type())),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field) => format!("list<{}>", fmt_arrow_type(field.data_type())),
        DataType::Struct(fields) => format!("struct<{}>", fields.len()),
        DataType::Map(_, _) => "map".to_string(),
        DataType::Dictionary(_, val) => format!("dict<{}>", fmt_arrow_type(val)),
        DataType::Decimal128(p, s) => format!("dec({p},{s})"),
        DataType::Decimal256(p, s) => format!("dec256({p},{s})"),
        DataType::Date32 | DataType::Date64 => "date".to_string(),
        DataType::Time32(_) | DataType::Time64(_) => "time".to_string(),
        DataType::Duration(_) => "duration".to_string(),
        DataType::Timestamp(unit, tz) => {
            let u = match unit {
                TimeUnit::Second => "s",
                TimeUnit::Millisecond => "ms",
                TimeUnit::Microsecond => "us",
                TimeUnit::Nanosecond => "ns",
            };
            if tz.is_some() {
                format!("ts({u},tz)")
            } else {
                format!("ts({u})")
            }
        }
        other => truncate_head(&format!("{other:?}").to_ascii_lowercase(), 20),
    }
}

struct ArrowColTracker {
    name: String,
    dtype: String,
    nulls: u64,
    is_numeric: bool,
    is_embedding: bool,
    zero_norm_rows: u64,
    stats: StatsAccumulator,
    counts: HashMap<String, u64>,
    counts_overflow: bool,
}

impl ArrowColTracker {
    fn new(name: String, dt: &DataType, sampled: bool) -> Self {
        let is_numeric = matches!(
            dt,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float16
                | DataType::Float32
                | DataType::Float64
        );
        let is_embedding = matches!(
            dt,
            DataType::FixedSizeList(inner, _)
                if matches!(
                    inner.data_type(),
                    DataType::Float16 | DataType::Float32 | DataType::Float64
                )
        );
        Self {
            name,
            dtype: fmt_arrow_type(dt),
            nulls: 0,
            is_numeric,
            is_embedding,
            zero_norm_rows: 0,
            stats: StatsAccumulator::new(sampled),
            counts: HashMap::new(),
            counts_overflow: false,
        }
    }

    fn track_cat(&mut self, s: &str) {
        if self.counts_overflow {
            return;
        }
        if self.counts.len() < MAX_UNIQUE_TRACK || self.counts.contains_key(s) {
            *self.counts.entry(s.to_string()).or_insert(0) += 1;
        } else {
            self.counts_overflow = true;
        }
    }

    fn push_array(&mut self, arr: &dyn Array, compute_stats: bool) {
        self.nulls += arr.null_count() as u64;
        if !compute_stats {
            return;
        }

        match arr.data_type() {
            DataType::Int8 => {
                if let Some(a) = arr.as_any().downcast_ref::<Int8Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::Int16 => {
                if let Some(a) = arr.as_any().downcast_ref::<Int16Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::Int32 => {
                if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::Int64 => {
                if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::UInt8 => {
                if let Some(a) = arr.as_any().downcast_ref::<UInt8Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::UInt16 => {
                if let Some(a) = arr.as_any().downcast_ref::<UInt16Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::UInt32 => {
                if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::UInt64 => {
                if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::Float16 => {
                if let Some(a) = arr.as_any().downcast_ref::<Float16Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v.to_f64());
                    }
                }
            }
            DataType::Float32 => {
                if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v as f64);
                    }
                }
            }
            DataType::Float64 => {
                if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
                    for v in a.iter().flatten() {
                        self.stats.push(v);
                    }
                }
            }
            DataType::Boolean => {
                if let Some(a) = arr.as_any().downcast_ref::<BooleanArray>() {
                    for v in a.iter().flatten() {
                        self.track_cat(if v { "true" } else { "false" });
                    }
                }
            }
            DataType::Utf8 => {
                if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
                    for v in a.iter().flatten() {
                        self.track_cat(v);
                    }
                }
            }
            DataType::LargeUtf8 => {
                if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
                    for v in a.iter().flatten() {
                        self.track_cat(v);
                    }
                }
            }
            DataType::Utf8View => {
                if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
                    for v in a.iter().flatten() {
                        self.track_cat(v);
                    }
                }
            }
            DataType::FixedSizeList(_, _) if self.is_embedding => {
                if let Some(fsl) = arr.as_any().downcast_ref::<FixedSizeListArray>() {
                    let dim = fsl.value_length() as usize;
                    let values = fsl.values();
                    for row in 0..fsl.len() {
                        if fsl.is_null(row) {
                            continue;
                        }
                        let start = row * dim;
                        let mut norm_sq = 0.0f64;
                        let mut has_nan = false;
                        let mut has_inf = false;
                        if let Some(fa) = values.as_any().downcast_ref::<Float32Array>() {
                            for j in start..start + dim {
                                if !fa.is_null(j) {
                                    let x = fa.value(j) as f64;
                                    if x.is_nan() {
                                        has_nan = true;
                                    } else if x.is_infinite() {
                                        has_inf = true;
                                    } else {
                                        norm_sq += x * x;
                                    }
                                }
                            }
                        } else if let Some(fa) = values.as_any().downcast_ref::<Float64Array>() {
                            for j in start..start + dim {
                                if !fa.is_null(j) {
                                    let x = fa.value(j);
                                    if x.is_nan() {
                                        has_nan = true;
                                    } else if x.is_infinite() {
                                        has_inf = true;
                                    } else {
                                        norm_sq += x * x;
                                    }
                                }
                            }
                        } else if let Some(fa) = values.as_any().downcast_ref::<Float16Array>() {
                            for j in start..start + dim {
                                if !fa.is_null(j) {
                                    let x = fa.value(j).to_f64();
                                    if x.is_nan() {
                                        has_nan = true;
                                    } else if x.is_infinite() {
                                        has_inf = true;
                                    } else {
                                        norm_sq += x * x;
                                    }
                                }
                            }
                        }
                        if has_nan {
                            self.stats.push(f64::NAN);
                        } else if has_inf {
                            self.stats.push(f64::INFINITY);
                        } else {
                            let norm = norm_sq.sqrt();
                            if norm == 0.0 {
                                self.zero_norm_rows += 1;
                            }
                            self.stats.push(norm);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn finish(self, with_stats: bool, anomalies: &mut Vec<Anomaly>) -> ColumnInfo {
        let stats = if with_stats && (self.is_numeric || self.is_embedding) {
            let s = self.stats.finish();
            detect_numeric_anomalies(&self.name, &s, anomalies);
            if self.zero_norm_rows > 0 {
                anomalies.push(Anomaly {
                    severity: Severity::Warn,
                    code: "zero_norm_embedding".to_string(),
                    target: self.name.clone(),
                    message: format!("{} zero-norm embedding rows", self.zero_norm_rows),
                });
            }
            Some(s)
        } else {
            None
        };

        let unique_sample =
            if with_stats && !self.is_numeric && !self.is_embedding && !self.counts_overflow {
                Some(self.counts.len() as u64)
            } else {
                None
            };

        let mut top_values: Vec<(String, u64)> =
            if with_stats && !self.is_numeric && !self.is_embedding && !self.counts_overflow {
                let mut pairs: Vec<(String, u64)> = self.counts.into_iter().collect();
                pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                pairs.truncate(3);
                pairs
            } else {
                Vec::new()
            };
        for (val, _) in &mut top_values {
            *val = truncate_head(val, 24);
        }

        ColumnInfo {
            name: self.name,
            dtype: self.dtype,
            null_count: self.nulls,
            unique_sample,
            stats,
            top_values,
        }
    }
}

fn select_columns(
    schema: &Schema,
    filter: Option<&str>,
    limit: usize,
) -> Result<Vec<usize>, String> {
    let matcher = match filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };
    let mut indices: Vec<usize> = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            matcher
                .as_ref()
                .map(|m| m.is_match(f.name()))
                .unwrap_or(true)
        })
        .map(|(i, _)| i)
        .collect();
    if limit > 0 && indices.len() > limit {
        indices.truncate(limit);
    }
    Ok(indices)
}

fn resolve_slice_columns(schema: &Schema, selector: Option<&str>) -> Result<Vec<usize>, String> {
    match selector {
        Some(sel) => {
            let wanted: Vec<&str> = sel.split(',').map(|s| s.trim()).collect();
            let mut idx = Vec::new();
            for w in wanted {
                let pos = schema
                    .fields()
                    .iter()
                    .position(|f| f.name() == w)
                    .ok_or_else(|| format!("column '{w}' not found"))?;
                idx.push(pos);
            }
            Ok(idx)
        }
        None => Ok((0..schema.fields().len().min(12)).collect()),
    }
}

fn format_batch_rows(batches: &[RecordBatch], head: usize) -> Result<String, String> {
    let Some(first) = batches.first() else {
        return Ok(String::new());
    };
    let schema = first.schema();
    let mut lines = Vec::new();
    let header: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
    lines.push(header.join("\t"));

    let mut remaining = head;
    for batch in batches {
        let take = batch.num_rows().min(remaining);
        for row in 0..take {
            let mut vals = Vec::with_capacity(batch.num_columns());
            for col in batch.columns() {
                if col.is_null(row) {
                    vals.push("null".to_string());
                } else {
                    let s = array_value_to_string(col.as_ref(), row)
                        .unwrap_or_else(|_| "<err>".to_string());
                    vals.push(truncate_head(&s, 48));
                }
            }
            lines.push(vals.join("\t"));
        }
        remaining = remaining.saturating_sub(take);
        if remaining == 0 {
            break;
        }
    }
    Ok(lines.join("\n"))
}

pub fn inspect_parquet_footer_bytes(
    footer_thrift_bytes: &[u8],
    display_path: &str,
    size_bytes: u64,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let meta = parquet::file::metadata::ParquetMetaDataReader::decode_metadata(footer_thrift_bytes)
        .map_err(|e| format!("invalid parquet footer in '{display_path}': {e}"))?;
    let file_meta = meta.file_metadata();
    let total_rows = file_meta.num_rows().max(0) as u64;
    let num_rgs = meta.num_row_groups();

    let schema = parquet_to_arrow_schema(file_meta.schema_descr(), file_meta.key_value_metadata())
        .map_err(|e| format!("failed to convert parquet schema: {e}"))?;

    let mut codecs: BTreeSet<String> = BTreeSet::new();
    let mut total_uncompressed = 0u64;
    let mut leaf_nulls: HashMap<String, (u64, usize)> = HashMap::new();

    for rg_idx in 0..num_rgs {
        let rg = meta.row_group(rg_idx);
        for c_idx in 0..rg.num_columns() {
            let col = rg.column(c_idx);
            let cname = match col.compression() {
                parquet::basic::Compression::UNCOMPRESSED => "uncompressed",
                parquet::basic::Compression::SNAPPY => "snappy",
                parquet::basic::Compression::GZIP(_) => "gzip",
                parquet::basic::Compression::LZO => "lzo",
                parquet::basic::Compression::BROTLI(_) => "brotli",
                parquet::basic::Compression::LZ4 | parquet::basic::Compression::LZ4_RAW => "lz4",
                parquet::basic::Compression::ZSTD(_) => "zstd",
            }
            .to_string();
            codecs.insert(cname);
            total_uncompressed =
                total_uncompressed.saturating_add(col.uncompressed_size().max(0) as u64);
            if let Some(root_name) = col.column_descr().path().parts().first() {
                if let Some(st) = col.statistics() {
                    if let Some(nc) = st.null_count_opt() {
                        let entry = leaf_nulls.entry(root_name.clone()).or_insert((0, 0));
                        entry.0 = entry.0.saturating_add(nc);
                        entry.1 += 1;
                    }
                }
            }
        }
    }

    let codec_list: Vec<String> = codecs.into_iter().collect();
    let codec_summary = if codec_list.is_empty() {
        "none".to_string()
    } else {
        codec_list.join("+")
    };
    let mut metadata = BTreeMap::new();
    metadata.insert("row_groups".to_string(), num_rgs.to_string());
    metadata.insert("compression".to_string(), codec_summary.clone());
    if total_uncompressed > 0 {
        metadata.insert("uncompressed".to_string(), human_bytes(total_uncompressed));
    }
    if let Some(cb) = file_meta.created_by() {
        if !cb.trim().is_empty() {
            metadata.insert("created_by".to_string(), truncate_head(cb.trim(), 60));
        }
    }

    let selected = select_columns(&schema, opts.filter.as_deref(), opts.limit)?;
    let columns: Vec<ColumnInfo> = selected
        .iter()
        .map(|&idx| {
            let f = schema.field(idx);
            let null_count = leaf_nulls
                .get(f.name())
                .filter(|(_, seen)| *seen == num_rgs)
                .map(|(nc, _)| *nc)
                .unwrap_or(0);
            ColumnInfo {
                name: f.name().clone(),
                dtype: fmt_arrow_type(f.data_type()),
                null_count,
                unique_sample: None,
                stats: None,
                top_values: Vec::new(),
            }
        })
        .collect();

    Ok(InspectReport {
        path: display_path.to_string(),
        format: format!("parquet ({codec_summary}, {num_rgs} rg)"),
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Table {
            rows: total_rows,
            rows_exact: true,
            cols: schema.fields().len(),
            metadata,
            columns,
            sample_rows: Vec::new(),
        },
        anomalies: Vec::new(),
        next_hints: Vec::new(),
    })
}

fn select_row_groups_for_rows(meta: &ParquetMetaData, max_rows: usize) -> Vec<usize> {
    let num_rgs = meta.num_row_groups();
    if num_rgs == 0 {
        return Vec::new();
    }
    if max_rows == usize::MAX {
        return (0..num_rgs).collect();
    }
    let mut rgs = Vec::new();
    let mut acc = 0usize;
    for rg_idx in 0..num_rgs {
        rgs.push(rg_idx);
        acc = acc.saturating_add(meta.row_group(rg_idx).num_rows().max(0) as usize);
        if acc >= max_rows {
            break;
        }
    }
    rgs
}

fn check_projected_budget(
    meta: &ParquetMetaData,
    schema: &Schema,
    selected_roots: &[usize],
    row_groups: &[usize],
    budget_bytes: Option<u64>,
) -> Result<(), String> {
    let Some(cap) = budget_bytes else {
        return Ok(());
    };
    let wanted_names: BTreeSet<&str> = selected_roots
        .iter()
        .map(|&idx| schema.field(idx).name().as_str())
        .collect();
    let mut est_bytes = 0u64;
    for &rg_idx in row_groups {
        let rg = meta.row_group(rg_idx);
        for c_idx in 0..rg.num_columns() {
            let col = rg.column(c_idx);
            if let Some(root) = col.column_descr().path().parts().first() {
                if wanted_names.contains(root.as_str()) {
                    est_bytes = est_bytes.saturating_add(col.compressed_size().max(0) as u64);
                }
            }
        }
    }
    if est_bytes > cap {
        return Err(format!(
            "projected remote parquet column chunks ({}) exceed remaining {} safety budget; narrow columns with --filter <glob>, lower --max-elements, or pass --remote-budget-mb <N>",
            human_bytes(est_bytes),
            human_bytes(cap)
        ));
    }
    Ok(())
}

pub fn stats_parquet_reader<R: ChunkReader + 'static>(
    reader: R,
    display_path: &str,
    size_bytes: u64,
    opts: &InspectOptions,
    budget_bytes: Option<u64>,
) -> Result<InspectReport, String> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(reader)
        .map_err(|e| format!("invalid parquet file '{display_path}': {e}"))?;
    let meta = builder.metadata().clone();
    let file_meta = meta.file_metadata();
    let total_rows = file_meta.num_rows().max(0) as u64;
    let num_rgs = meta.num_row_groups();
    let schema = builder.schema().clone();

    let mut codecs: BTreeSet<String> = BTreeSet::new();
    let mut total_uncompressed = 0u64;
    for rg_idx in 0..num_rgs {
        let rg = meta.row_group(rg_idx);
        for c_idx in 0..rg.num_columns() {
            let col = rg.column(c_idx);
            let cname = match col.compression() {
                parquet::basic::Compression::UNCOMPRESSED => "uncompressed",
                parquet::basic::Compression::SNAPPY => "snappy",
                parquet::basic::Compression::GZIP(_) => "gzip",
                parquet::basic::Compression::LZO => "lzo",
                parquet::basic::Compression::BROTLI(_) => "brotli",
                parquet::basic::Compression::LZ4 | parquet::basic::Compression::LZ4_RAW => "lz4",
                parquet::basic::Compression::ZSTD(_) => "zstd",
            }
            .to_string();
            codecs.insert(cname);
            total_uncompressed =
                total_uncompressed.saturating_add(col.uncompressed_size().max(0) as u64);
        }
    }
    let codec_list: Vec<String> = codecs.into_iter().collect();
    let codec_summary = if codec_list.is_empty() {
        "none".to_string()
    } else {
        codec_list.join("+")
    };
    let mut metadata = BTreeMap::new();
    metadata.insert("row_groups".to_string(), num_rgs.to_string());
    metadata.insert("compression".to_string(), codec_summary.clone());
    if total_uncompressed > 0 {
        metadata.insert("uncompressed".to_string(), human_bytes(total_uncompressed));
    }
    if let Some(cb) = file_meta.created_by() {
        if !cb.trim().is_empty() {
            metadata.insert("created_by".to_string(), truncate_head(cb.trim(), 60));
        }
    }

    let selected = select_columns(&schema, opts.filter.as_deref(), opts.limit)?;
    let max_rows = if opts.max_elements > 0 {
        opts.max_elements
    } else {
        usize::MAX
    };
    let rgs = select_row_groups_for_rows(&meta, max_rows);
    check_projected_budget(&meta, &schema, &selected, &rgs, budget_bytes)?;

    let mask = ProjectionMask::roots(builder.parquet_schema(), selected.iter().copied());
    let sampled = (total_rows as usize) > max_rows;
    let mut reader_builder = builder
        .with_row_groups(rgs)
        .with_projection(mask)
        .with_batch_size(8192);
    if opts.max_elements > 0 {
        reader_builder = reader_builder.with_limit(opts.max_elements);
    }
    let batch_reader = reader_builder
        .build()
        .map_err(|e| format!("failed to build parquet batch reader: {e}"))?;

    let mut trackers: Vec<ArrowColTracker> = selected
        .iter()
        .map(|&idx| {
            let f = schema.field(idx);
            ArrowColTracker::new(f.name().clone(), f.data_type(), sampled)
        })
        .collect();
    let mut anomalies = Vec::new();

    for batch_res in batch_reader {
        match batch_res {
            Ok(batch) => {
                for (tr, col) in trackers.iter_mut().zip(batch.columns()) {
                    tr.push_array(col.as_ref(), true);
                }
            }
            Err(e) => {
                if opts.verify_integrity {
                    anomalies.push(Anomaly {
                        severity: Severity::Error,
                        code: "corrupt_parquet_page".to_string(),
                        target: display_path.to_string(),
                        message: format!("failed to decode parquet data page: {e}"),
                    });
                    break;
                } else {
                    return Err(format!("parquet decode error: {e}"));
                }
            }
        }
    }

    let columns: Vec<ColumnInfo> = trackers
        .into_iter()
        .map(|tr| tr.finish(true, &mut anomalies))
        .collect();
    let format = format!("parquet ({codec_summary}, {num_rgs} rg)");
    let next_hints = vec![format!("xpeek slice {display_path} --head 5")];

    Ok(InspectReport {
        path: display_path.to_string(),
        format,
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Table {
            rows: total_rows,
            rows_exact: true,
            cols: schema.fields().len(),
            metadata,
            columns,
            sample_rows: Vec::new(),
        },
        anomalies,
        next_hints,
    })
}

pub fn slice_parquet_reader<R: ChunkReader + 'static>(
    reader: R,
    selector: Option<&str>,
    head: usize,
    budget_bytes: Option<u64>,
) -> Result<String, String> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(reader)
        .map_err(|e| format!("invalid parquet file: {e}"))?;
    let schema = builder.schema().clone();
    let col_indices = resolve_slice_columns(&schema, selector)?;
    let rgs = select_row_groups_for_rows(builder.metadata(), head.max(1));
    check_projected_budget(
        builder.metadata(),
        &schema,
        &col_indices,
        &rgs,
        budget_bytes,
    )?;

    let mask = ProjectionMask::roots(builder.parquet_schema(), col_indices.iter().copied());
    let reader = builder
        .with_row_groups(rgs)
        .with_projection(mask)
        .with_batch_size(head.clamp(1, 4096))
        .with_limit(head)
        .build()
        .map_err(|e| format!("failed to build parquet slice reader: {e}"))?;

    let mut batches = Vec::new();
    for b in reader {
        batches.push(b.map_err(|e| format!("parquet read error: {e}"))?);
    }
    format_batch_rows(&batches, head)
}

pub fn inspect_parquet(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 12 {
        return Err("invalid parquet file: smaller than 12-byte PAR1 header/footer".to_string());
    }

    if opts.with_stats || opts.verify_integrity {
        return stats_parquet_reader(file, &path.display().to_string(), size_bytes, opts, None);
    }

    // L1: Fast uncompressed Thrift footer read (zero row-group decompression).
    let pq_reader = SerializedFileReader::new(file)
        .map_err(|e| format!("invalid parquet footer in '{}': {e}", path.display()))?;
    let meta = pq_reader.metadata();
    let file_meta = meta.file_metadata();
    let total_rows = file_meta.num_rows().max(0) as u64;
    let num_rgs = meta.num_row_groups();

    let schema = parquet_to_arrow_schema(file_meta.schema_descr(), file_meta.key_value_metadata())
        .map_err(|e| format!("failed to convert parquet schema: {e}"))?;

    let mut codecs: BTreeSet<String> = BTreeSet::new();
    let mut total_uncompressed = 0u64;
    let mut leaf_nulls: HashMap<String, (u64, usize)> = HashMap::new();

    for rg_idx in 0..num_rgs {
        let rg = meta.row_group(rg_idx);
        for c_idx in 0..rg.num_columns() {
            let col = rg.column(c_idx);
            let cname = match col.compression() {
                parquet::basic::Compression::UNCOMPRESSED => "uncompressed",
                parquet::basic::Compression::SNAPPY => "snappy",
                parquet::basic::Compression::GZIP(_) => "gzip",
                parquet::basic::Compression::LZO => "lzo",
                parquet::basic::Compression::BROTLI(_) => "brotli",
                parquet::basic::Compression::LZ4 | parquet::basic::Compression::LZ4_RAW => "lz4",
                parquet::basic::Compression::ZSTD(_) => "zstd",
            }
            .to_string();
            codecs.insert(cname);
            total_uncompressed =
                total_uncompressed.saturating_add(col.uncompressed_size().max(0) as u64);
            if let Some(root_name) = col.column_descr().path().parts().first() {
                if let Some(st) = col.statistics() {
                    if let Some(nc) = st.null_count_opt() {
                        let entry = leaf_nulls.entry(root_name.clone()).or_insert((0, 0));
                        entry.0 = entry.0.saturating_add(nc);
                        entry.1 += 1;
                    }
                }
            }
        }
    }

    let codec_list: Vec<String> = codecs.into_iter().collect();
    let codec_summary = if codec_list.is_empty() {
        "none".to_string()
    } else {
        codec_list.join("+")
    };
    let mut metadata = BTreeMap::new();
    metadata.insert("row_groups".to_string(), num_rgs.to_string());
    metadata.insert("compression".to_string(), codec_summary.clone());
    if total_uncompressed > 0 {
        metadata.insert("uncompressed".to_string(), human_bytes(total_uncompressed));
    }
    if let Some(cb) = file_meta.created_by() {
        if !cb.trim().is_empty() {
            metadata.insert("created_by".to_string(), truncate_head(cb.trim(), 60));
        }
    }

    let selected = select_columns(&schema, opts.filter.as_deref(), opts.limit)?;
    let columns: Vec<ColumnInfo> = selected
        .iter()
        .map(|&idx| {
            let f = schema.field(idx);
            let null_count = leaf_nulls
                .get(f.name())
                .filter(|(_, seen)| *seen == num_rgs)
                .map(|(nc, _)| *nc)
                .unwrap_or(0);
            ColumnInfo {
                name: f.name().clone(),
                dtype: fmt_arrow_type(f.data_type()),
                null_count,
                unique_sample: None,
                stats: None,
                top_values: Vec::new(),
            }
        })
        .collect();

    let format = format!("parquet ({codec_summary}, {num_rgs} rg)");
    let next_hints = vec![
        format!("xpeek stats {}", path.display()),
        format!("xpeek slice {} --head 5", path.display()),
    ];

    Ok(InspectReport {
        path: path.display().to_string(),
        format,
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Table {
            rows: total_rows,
            rows_exact: true,
            cols: schema.fields().len(),
            metadata,
            columns,
            sample_rows: Vec::new(),
        },
        anomalies: Vec::new(),
        next_hints,
    })
}

pub fn slice_parquet(path: &Path, selector: Option<&str>, head: usize) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?
        .len();
    if size_bytes < 12 {
        return Err("invalid parquet file: smaller than 12-byte PAR1 header/footer".to_string());
    }
    slice_parquet_reader(file, selector, head, None)
}

fn is_arrow_file_magic(path: &Path) -> Result<bool, String> {
    let mut f =
        File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut magic = [0u8; 6];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    Ok(n == 6 && &magic == b"ARROW1")
}

pub fn inspect_arrow_ipc(path: &Path, opts: &InspectOptions) -> Result<InspectReport, String> {
    let meta =
        std::fs::metadata(path).map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
    let size_bytes = meta.len();
    if size_bytes < 8 {
        return Err("invalid arrow ipc file: too small".to_string());
    }

    let is_file = is_arrow_file_magic(path)?;
    let mut metadata = BTreeMap::new();
    let schema: Schema;
    let format: String;
    let selected: Vec<usize>;
    let mut trackers: Vec<ArrowColTracker>;
    let mut anomalies = Vec::new();
    let mut total_rows = 0u64;
    let mut rows_exact = true;

    let row_cap = if opts.with_stats || opts.verify_integrity {
        if opts.max_elements > 0 {
            opts.max_elements
        } else {
            usize::MAX
        }
    } else {
        MAX_ARROW_L1_ROWS
    };

    if is_file {
        let f =
            File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
        let probe = ArrowFileReader::try_new(f, None)
            .map_err(|e| format!("invalid arrow ipc file '{}': {e}", path.display()))?;
        let num_batches = probe.num_batches();
        schema = (*probe.schema()).clone();
        metadata.insert("ipc_kind".to_string(), "file".to_string());
        metadata.insert("batches".to_string(), num_batches.to_string());
        format = "arrow-ipc (file)".to_string();

        selected = select_columns(&schema, opts.filter.as_deref(), opts.limit)?;
        trackers = selected
            .iter()
            .map(|&idx| {
                let fld = schema.field(idx);
                ArrowColTracker::new(fld.name().clone(), fld.data_type(), false)
            })
            .collect();

        let f2 =
            File::open(path).map_err(|e| format!("failed to reopen '{}': {e}", path.display()))?;
        let reader = ArrowFileReader::try_new(f2, Some(selected.clone()))
            .map_err(|e| format!("failed to open projected arrow ipc file: {e}"))?;

        for batch_res in reader {
            match batch_res {
                Ok(batch) => {
                    let n = batch.num_rows();
                    let remaining = row_cap.saturating_sub(total_rows as usize);
                    if remaining == 0 {
                        rows_exact = false;
                        break;
                    }
                    let slice_batch = if n > remaining {
                        rows_exact = false;
                        batch.slice(0, remaining)
                    } else {
                        batch
                    };
                    total_rows += slice_batch.num_rows() as u64;
                    for (tr, col) in trackers.iter_mut().zip(slice_batch.columns()) {
                        tr.push_array(col.as_ref(), opts.with_stats);
                    }
                    if !rows_exact {
                        break;
                    }
                }
                Err(e) => {
                    if opts.verify_integrity {
                        anomalies.push(Anomaly {
                            severity: Severity::Error,
                            code: "corrupt_arrow_batch".to_string(),
                            target: path.display().to_string(),
                            message: format!("failed to decode arrow ipc batch: {e}"),
                        });
                        break;
                    } else {
                        return Err(format!("arrow ipc read error: {e}"));
                    }
                }
            }
        }
    } else {
        let f =
            File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
        let probe = ArrowStreamReader::try_new(BufReader::new(f), None)
            .map_err(|e| format!("invalid arrow ipc stream '{}': {e}", path.display()))?;
        schema = (*probe.schema()).clone();
        metadata.insert("ipc_kind".to_string(), "stream".to_string());
        format = "arrow-ipc (stream)".to_string();

        selected = select_columns(&schema, opts.filter.as_deref(), opts.limit)?;
        trackers = selected
            .iter()
            .map(|&idx| {
                let fld = schema.field(idx);
                ArrowColTracker::new(fld.name().clone(), fld.data_type(), false)
            })
            .collect();

        let f2 =
            File::open(path).map_err(|e| format!("failed to reopen '{}': {e}", path.display()))?;
        let reader = ArrowStreamReader::try_new(BufReader::new(f2), Some(selected.clone()))
            .map_err(|e| format!("failed to open projected arrow stream: {e}"))?;
        let mut batch_count = 0usize;

        for batch_res in reader {
            match batch_res {
                Ok(batch) => {
                    batch_count += 1;
                    let n = batch.num_rows();
                    let remaining = row_cap.saturating_sub(total_rows as usize);
                    if remaining == 0 {
                        rows_exact = false;
                        break;
                    }
                    let slice_batch = if n > remaining {
                        rows_exact = false;
                        batch.slice(0, remaining)
                    } else {
                        batch
                    };
                    total_rows += slice_batch.num_rows() as u64;
                    for (tr, col) in trackers.iter_mut().zip(slice_batch.columns()) {
                        tr.push_array(col.as_ref(), opts.with_stats);
                    }
                    if !rows_exact {
                        break;
                    }
                }
                Err(e) => {
                    if opts.verify_integrity {
                        anomalies.push(Anomaly {
                            severity: Severity::Error,
                            code: "corrupt_arrow_batch".to_string(),
                            target: path.display().to_string(),
                            message: format!("failed to decode arrow ipc stream batch: {e}"),
                        });
                        break;
                    } else {
                        return Err(format!("arrow ipc stream read error: {e}"));
                    }
                }
            }
        }
        metadata.insert("batches".to_string(), batch_count.to_string());
    }

    let columns: Vec<ColumnInfo> = trackers
        .into_iter()
        .map(|tr| tr.finish(opts.with_stats, &mut anomalies))
        .collect();

    Ok(InspectReport {
        path: path.display().to_string(),
        format,
        size_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Table {
            rows: total_rows,
            rows_exact,
            cols: schema.fields().len(),
            metadata,
            columns,
            sample_rows: Vec::new(),
        },
        anomalies,
        next_hints: vec![
            format!("xpeek stats {}", path.display()),
            format!("xpeek slice {} --head 5", path.display()),
        ],
    })
}

pub fn slice_arrow_ipc(path: &Path, selector: Option<&str>, head: usize) -> Result<String, String> {
    let is_file = is_arrow_file_magic(path)?;
    let mut batches = Vec::new();
    let mut collected = 0usize;

    if is_file {
        let f =
            File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
        let probe = ArrowFileReader::try_new(f, None)
            .map_err(|e| format!("invalid arrow ipc file '{}': {e}", path.display()))?;
        let col_indices = resolve_slice_columns(&probe.schema(), selector)?;
        let f2 =
            File::open(path).map_err(|e| format!("failed to reopen '{}': {e}", path.display()))?;
        let reader = ArrowFileReader::try_new(f2, Some(col_indices))
            .map_err(|e| format!("failed to read arrow ipc file: {e}"))?;
        for b in reader {
            let batch = b.map_err(|e| format!("arrow ipc read error: {e}"))?;
            collected += batch.num_rows();
            batches.push(batch);
            if collected >= head {
                break;
            }
        }
    } else {
        let f =
            File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
        let probe = ArrowStreamReader::try_new(BufReader::new(f), None)
            .map_err(|e| format!("invalid arrow ipc stream '{}': {e}", path.display()))?;
        let col_indices = resolve_slice_columns(&probe.schema(), selector)?;
        let f2 =
            File::open(path).map_err(|e| format!("failed to reopen '{}': {e}", path.display()))?;
        let reader = ArrowStreamReader::try_new(BufReader::new(f2), Some(col_indices))
            .map_err(|e| format!("failed to read arrow ipc stream: {e}"))?;
        for b in reader {
            let batch = b.map_err(|e| format!("arrow ipc stream read error: {e}"))?;
            collected += batch.num_rows();
            batches.push(batch);
            if collected >= head {
                break;
            }
        }
    }

    format_batch_rows(&batches, head)
}
