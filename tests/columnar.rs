use arrow_array::{
    FixedSizeListArray, Float32Array, Float64Array, Int64Array, RecordBatch, StringArray,
};
use arrow_ipc::writer::{FileWriter, StreamWriter};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use std::fs::File;
use std::sync::Arc;
use tempfile::tempdir;
use xpeek::diff::{diff_paths, DiffOptions};
use xpeek::formats::{inspect_path, slice_tensor_or_table, InspectOptions};
use xpeek::ir::ArtifactPayload;
use xpeek::render::{render_inspect, OutputMode};

fn build_sample_batch(with_anomalies: bool) -> (Arc<Schema>, RecordBatch) {
    let emb_field = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
        Field::new("split", DataType::Utf8, true),
        Field::new(
            "embedding",
            DataType::FixedSizeList(emb_field.clone(), 2),
            true,
        ),
    ]));

    let ids = Int64Array::from(vec![1, 2, 3, 4]);
    let scores = if with_anomalies {
        Float64Array::from(vec![Some(0.2), Some(f64::NAN), None, Some(0.8)])
    } else {
        Float64Array::from(vec![Some(0.2), Some(0.4), Some(0.6), Some(0.8)])
    };
    let splits = StringArray::from(vec![
        Some("train"),
        Some("train"),
        Some("val"),
        Some("train"),
    ]);

    let emb_vals = if with_anomalies {
        Float32Array::from(vec![1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 2.0])
    } else {
        Float32Array::from(vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 1.0, 2.0])
    };
    let embeddings = FixedSizeListArray::try_new(emb_field, 2, Arc::new(emb_vals), None).unwrap();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(ids),
            Arc::new(scores),
            Arc::new(splits),
            Arc::new(embeddings),
        ],
    )
    .unwrap();
    (schema, batch)
}

fn write_parquet_file(path: &std::path::Path, batch: &RecordBatch, compression: Compression) {
    let f = File::create(path).unwrap();
    let props = WriterProperties::builder()
        .set_compression(compression)
        .set_max_row_group_size(2)
        .build();
    let mut writer = ArrowWriter::try_new(f, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

#[test]
fn parquet_zstd_footer_inspect_stats_slice_and_embedding_zero_norm() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("train.parquet");
    let (_, batch) = build_sample_batch(true);
    write_parquet_file(&p, &batch, Compression::ZSTD(ZstdLevel::default()));

    // L1 footer-only inspect: exact rows, exact null count, zero decompression
    let l1 = inspect_path(&p, &InspectOptions::default()).unwrap();
    assert!(l1.format.contains("parquet"));
    assert!(l1.format.contains("zstd"));
    assert_eq!(l1.exit_code(), 0);
    if let ArtifactPayload::Table {
        rows,
        rows_exact,
        cols,
        metadata,
        columns,
        ..
    } = &l1.payload
    {
        assert_eq!(*rows, 4);
        assert!(*rows_exact);
        assert_eq!(*cols, 4);
        assert_eq!(metadata.get("row_groups").map(|s| s.as_str()), Some("2"));
        let score = columns.iter().find(|c| c.name == "score").unwrap();
        assert_eq!(score.dtype, "f64");
        assert_eq!(score.null_count, 1);
        let emb = columns.iter().find(|c| c.name == "embedding").unwrap();
        assert_eq!(emb.dtype, "f32[2]");
    } else {
        panic!("expected Table");
    }

    // L2 stats + check: detects NaN in score AND zero-norm row in embedding
    let l2 = inspect_path(
        &p,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(l2.exit_code(), 2);
    assert!(l2
        .anomalies
        .iter()
        .any(|a| a.target == "score" && a.code == "has_nan"));
    assert!(l2
        .anomalies
        .iter()
        .any(|a| a.target == "embedding" && a.code == "zero_norm_embedding"));

    // Projection slice on 2 columns
    let sliced = slice_tensor_or_table(&p, Some("id,split"), 2).unwrap();
    let lines: Vec<&str> = sliced.lines().collect();
    assert_eq!(lines[0], "id\tsplit");
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1], "1\ttrain");

    // Deterministic textconv has no timing
    let tc = render_inspect(&l1, OutputMode::Textconv);
    assert!(tc.contains("col score type=f64 nulls=1"));
    assert!(!tc.contains(" ms"));
}

#[test]
fn arrow_ipc_file_and_stream_plus_cross_format_diff() {
    let dir = tempdir().unwrap();
    let (schema, clean_batch) = build_sample_batch(false);

    // Arrow IPC File format (.feather / ARROW1 magic)
    let file_ipc = dir.path().join("clean.feather");
    {
        let f = File::create(&file_ipc).unwrap();
        let mut w = FileWriter::try_new(f, &schema).unwrap();
        w.write(&clean_batch).unwrap();
        w.finish().unwrap();
    }

    // Arrow IPC Stream format (.arrow, Hugging Face datasets style)
    let stream_ipc = dir.path().join("hf_shard.arrow");
    {
        let f = File::create(&stream_ipc).unwrap();
        let mut w = StreamWriter::try_new(f, &schema).unwrap();
        w.write(&clean_batch).unwrap();
        w.finish().unwrap();
    }

    // Parquet clean copy for cross-format diff
    let pq = dir.path().join("clean.parquet");
    write_parquet_file(&pq, &clean_batch, Compression::SNAPPY);

    let rf = inspect_path(
        &file_ipc,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rf.format, "arrow-ipc (file)");
    assert_eq!(rf.exit_code(), 0);

    let rs = inspect_path(
        &stream_ipc,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rs.format, "arrow-ipc (stream)");
    assert_eq!(rs.exit_code(), 0);
    if let ArtifactPayload::Table { rows, columns, .. } = &rs.payload {
        assert_eq!(*rows, 4);
        let split = columns.iter().find(|c| c.name == "split").unwrap();
        assert_eq!(split.top_values[0], ("train".to_string(), 3));
    } else {
        panic!("expected Table");
    }

    let sliced = slice_tensor_or_table(&stream_ipc, Some("id,score"), 2).unwrap();
    assert!(sliced.starts_with("id\tscore\n1\t0.2"));

    // Cross-format tabular diff: Arrow IPC Stream vs Snappy Parquet
    let diff = diff_paths(
        &stream_ipc,
        &pq,
        &DiffOptions {
            atol: Some(1e-6),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(diff.passed);
    assert!(diff.identical_schema);
}

#[test]
fn parquet_and_arrow_corrupt_file_guards() {
    let dir = tempdir().unwrap();

    let empty_pq = dir.path().join("empty.parquet");
    std::fs::write(&empty_pq, b"").unwrap();
    assert!(inspect_path(&empty_pq, &InspectOptions::default()).is_err());

    let bad_pq = dir.path().join("bad.parquet");
    std::fs::write(&bad_pq, b"PAR1garbage_not_parquetPAR1").unwrap();
    assert!(inspect_path(&bad_pq, &InspectOptions::default()).is_err());

    let bad_arrow = dir.path().join("bad.arrow");
    std::fs::write(&bad_arrow, b"ARROW1\x00\x00truncated").unwrap();
    assert!(inspect_path(&bad_arrow, &InspectOptions::default()).is_err());
}
