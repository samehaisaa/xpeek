use std::fs::File;
use std::io::Write;
use tempfile::tempdir;
use xpeek::diff::{diff_paths, DiffOptions};
use xpeek::formats::{inspect_path, slice_tensor_or_table, InspectOptions};
use xpeek::ir::ArtifactPayload;
use xpeek::render::{render_inspect, OutputMode};

fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn push_tag(buf: &mut Vec<u8>, field: u32, wire_type: u8) {
    push_varint(buf, ((field as u64) << 3) | (wire_type as u64));
}

fn push_bytes_field(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    push_tag(buf, field, 2);
    push_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn push_varint_field(buf: &mut Vec<u8>, field: u32, v: u64) {
    push_tag(buf, field, 0);
    push_varint(buf, v);
}

fn encode_kv(key: &str, val: &str) -> Vec<u8> {
    let mut b = Vec::new();
    push_bytes_field(&mut b, 1, key.as_bytes());
    push_bytes_field(&mut b, 2, val.as_bytes());
    b
}

fn encode_opset(domain: &str, version: u64) -> Vec<u8> {
    let mut b = Vec::new();
    if !domain.is_empty() {
        push_bytes_field(&mut b, 1, domain.as_bytes());
    }
    push_varint_field(&mut b, 2, version);
    b
}

fn encode_node(op_type: &str, name: &str) -> Vec<u8> {
    let mut b = Vec::new();
    push_bytes_field(&mut b, 3, name.as_bytes());
    push_bytes_field(&mut b, 4, op_type.as_bytes());
    b
}

fn encode_value_info(name: &str, elem_type: u64, dims: &[Result<u64, &str>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims {
        let mut dim = Vec::new();
        match d {
            Ok(v) => push_varint_field(&mut dim, 1, *v),
            Err(sym) => push_bytes_field(&mut dim, 2, sym.as_bytes()),
        }
        push_bytes_field(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    push_varint_field(&mut tensor_type, 1, elem_type);
    push_bytes_field(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    push_bytes_field(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    push_bytes_field(&mut vi, 1, name.as_bytes());
    push_bytes_field(&mut vi, 2, &type_proto);
    vi
}

fn encode_tensor_raw(
    name: &str,
    dtype: u64,
    dims: &[u64],
    raw: &[u8],
    packed_dims: bool,
) -> Vec<u8> {
    let mut t = Vec::new();
    if packed_dims {
        let mut pd = Vec::new();
        for &d in dims {
            push_varint(&mut pd, d);
        }
        push_bytes_field(&mut t, 1, &pd);
    } else {
        for &d in dims {
            push_varint_field(&mut t, 1, d);
        }
    }
    push_varint_field(&mut t, 2, dtype);
    push_bytes_field(&mut t, 8, name.as_bytes());
    push_bytes_field(&mut t, 9, raw);
    t
}

fn encode_tensor_float_data(name: &str, dims: &[u64], vals: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        push_varint_field(&mut t, 1, d);
    }
    push_varint_field(&mut t, 2, 1); // FLOAT
    let mut packed = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        packed.extend_from_slice(&v.to_le_bytes());
    }
    push_bytes_field(&mut t, 4, &packed);
    push_bytes_field(&mut t, 8, name.as_bytes());
    t
}

fn encode_tensor_external(
    name: &str,
    dtype: u64,
    dims: &[u64],
    location: &str,
    offset: u64,
    length: u64,
) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        push_varint_field(&mut t, 1, d);
    }
    push_varint_field(&mut t, 2, dtype);
    push_bytes_field(&mut t, 8, name.as_bytes());
    push_bytes_field(&mut t, 13, &encode_kv("location", location));
    push_bytes_field(&mut t, 13, &encode_kv("offset", &offset.to_string()));
    push_bytes_field(&mut t, 13, &encode_kv("length", &length.to_string()));
    push_varint_field(&mut t, 14, 1); // EXTERNAL
    t
}

fn encode_model(graph: &[u8]) -> Vec<u8> {
    let mut m = Vec::new();
    push_varint_field(&mut m, 1, 9); // ir_version = 9
    push_bytes_field(&mut m, 2, b"pytorch");
    push_bytes_field(&mut m, 3, b"2.4.0");
    push_bytes_field(&mut m, 7, graph);
    push_bytes_field(&mut m, 8, &encode_opset("", 17));
    m
}

fn write_safetensors_f32(path: &std::path::Path, tensors: &[(&str, Vec<u64>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, vals) in tensors {
        let start = payload.len();
        for v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    f.write_all(&payload).unwrap();
}

#[test]
fn inspect_stats_slice_and_cross_format_diff_onnx() {
    let dir = tempdir().unwrap();
    let onnx_path = dir.path().join("tiny.onnx");
    let st_path = dir.path().join("tiny.safetensors");

    let w_vals = [1.0f32, 2.0, 3.0, 4.0];
    let mut w_raw = Vec::new();
    for v in w_vals {
        w_raw.extend_from_slice(&v.to_le_bytes());
    }
    let b_vals = [0.25f32, -0.25];

    let mut graph = Vec::new();
    push_bytes_field(&mut graph, 2, b"mlp_block");
    push_bytes_field(&mut graph, 1, &encode_node("MatMul", "n0"));
    push_bytes_field(&mut graph, 1, &encode_node("Add", "n1"));
    push_bytes_field(&mut graph, 1, &encode_node("Relu", "n2"));
    push_bytes_field(&mut graph, 1, &encode_node("MatMul", "n3"));
    push_bytes_field(
        &mut graph,
        5,
        &encode_tensor_raw("fc.weight", 1, &[2, 2], &w_raw, true),
    );
    push_bytes_field(
        &mut graph,
        5,
        &encode_tensor_float_data("fc.bias", &[2], &b_vals),
    );
    // Real graph input + an initializer duplicated in graph.input (classic ONNX pattern)
    push_bytes_field(
        &mut graph,
        11,
        &encode_value_info("x", 1, &[Err("batch"), Ok(2)]),
    );
    push_bytes_field(
        &mut graph,
        11,
        &encode_value_info("fc.weight", 1, &[Ok(2), Ok(2)]),
    );
    push_bytes_field(
        &mut graph,
        12,
        &encode_value_info("logits", 1, &[Err("batch"), Ok(2)]),
    );

    std::fs::write(&onnx_path, encode_model(&graph)).unwrap();
    write_safetensors_f32(
        &st_path,
        &[
            ("fc.weight", vec![2, 2], vec![1.0, 2.0, 3.01, 4.0]),
            ("fc.bias", vec![2], vec![0.25, -0.25]),
        ],
    );

    let rep = inspect_path(
        &onnx_path,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.format, "onnx (ir v9)");
    assert_eq!(rep.exit_code(), 0);
    if let ArtifactPayload::TensorTree {
        tensor_count,
        total_params,
        metadata,
        tensors,
        ..
    } = &rep.payload
    {
        assert_eq!(*tensor_count, 2);
        assert_eq!(*total_params, 6);
        assert_eq!(metadata.get("opset").map(|s| s.as_str()), Some("17"));
        assert_eq!(
            metadata.get("producer").map(|s| s.as_str()),
            Some("pytorch 2.4.0")
        );
        assert_eq!(metadata.get("nodes").map(|s| s.as_str()), Some("4"));
        assert!(metadata["top_ops"].starts_with("MatMul:2"));
        // Initializer fc.weight must be filtered out of real graph inputs.
        assert_eq!(
            metadata.get("inputs").map(|s| s.as_str()),
            Some("x:f32[batch,2]")
        );
        assert_eq!(
            metadata.get("outputs").map(|s| s.as_str()),
            Some("logits:f32[batch,2]")
        );
        let bias = tensors.iter().find(|t| t.name == "fc.bias").unwrap();
        assert_eq!(bias.stats.as_ref().unwrap().min, Some(-0.25));
        assert_eq!(bias.stats.as_ref().unwrap().max, Some(0.25));
        let weight = tensors.iter().find(|t| t.name == "fc.weight").unwrap();
        assert_eq!(weight.stats.as_ref().unwrap().max, Some(4.0));
    } else {
        panic!("expected TensorTree");
    }

    let sliced = slice_tensor_or_table(&onnx_path, Some("fc.weight"), 3).unwrap();
    assert!(sliced.contains("fc.weight (f32, [2, 2]) first 3 values"));
    assert!(sliced.contains("3.000000"));

    // Cross-format diff: ONNX vs Safetensors
    let diff = diff_paths(
        &onnx_path,
        &st_path,
        &DiffOptions {
            atol: Some(0.05),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(diff.passed);
    let w_entry = diff.entries.iter().find(|e| e.name == "fc.weight").unwrap();
    assert!((w_entry.max_abs.unwrap() - 0.01).abs() < 1e-5);

    let tc = render_inspect(&rep, OutputMode::Textconv);
    assert!(tc.contains("tensor fc.weight shape=[2, 2] dtype=f32 bytes=16"));
    assert!(!tc.contains(" ms"));
}

#[test]
fn onnx_external_data_sidecar_and_integrity_checks() {
    let dir = tempdir().unwrap();
    let sidecar_path = dir.path().join("model.onnx_data");
    let mut raw = Vec::new();
    for v in [10.0f32, 20.0, f32::NAN, 40.0] {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&sidecar_path, &raw).unwrap();

    // Valid external data sidecar with a NaN value
    let mut graph = Vec::new();
    push_bytes_field(
        &mut graph,
        5,
        &encode_tensor_external("embed.weight", 1, &[4], "model.onnx_data", 0, 16),
    );
    let valid_path = dir.path().join("model.onnx");
    std::fs::write(&valid_path, encode_model(&graph)).unwrap();

    let rep = inspect_path(
        &valid_path,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.exit_code(), 2); // Warning due to NaN
    assert!(rep.anomalies.iter().any(|a| a.code == "has_nan"));
    let sliced = slice_tensor_or_table(&valid_path, Some("embed.weight"), 2).unwrap();
    assert!(sliced.contains("10.000000, 20.000000"));

    // Missing sidecar must fail check with exit 1
    let mut missing_graph = Vec::new();
    push_bytes_field(
        &mut missing_graph,
        5,
        &encode_tensor_external("w", 1, &[4], "does_not_exist.bin", 0, 16),
    );
    let missing_path = dir.path().join("missing.onnx");
    std::fs::write(&missing_path, encode_model(&missing_graph)).unwrap();
    let mrep = inspect_path(
        &missing_path,
        &InspectOptions {
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mrep.exit_code(), 1);
    assert!(mrep
        .anomalies
        .iter()
        .any(|a| a.code == "missing_external_data"));

    // Path traversal in external_data location must fail check with exit 1
    let mut evil_graph = Vec::new();
    push_bytes_field(
        &mut evil_graph,
        5,
        &encode_tensor_external("w", 1, &[4], "../secret.bin", 0, 16),
    );
    let evil_path = dir.path().join("evil.onnx");
    std::fs::write(&evil_path, encode_model(&evil_graph)).unwrap();
    let erep = inspect_path(
        &evil_path,
        &InspectOptions {
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(erep.exit_code(), 1);
    assert!(erep
        .anomalies
        .iter()
        .any(|a| a.code == "unsafe_external_path"));
}

#[test]
fn onnx_corrupt_and_size_mismatch_guards() {
    let dir = tempdir().unwrap();

    // 0-byte file
    let empty = dir.path().join("empty.onnx");
    std::fs::write(&empty, b"").unwrap();
    assert!(inspect_path(&empty, &InspectOptions::default()).is_err());

    // Truncated length-delimited field must error cleanly (no panic)
    let trunc = dir.path().join("trunc.onnx");
    std::fs::write(&trunc, [0x08, 0x09, 0x3A, 0x7F, 0x01]).unwrap();
    assert!(inspect_path(&trunc, &InspectOptions::default()).is_err());

    // raw_data length shorter than shape*dtype must flag size_mismatch in check
    let mut bad_graph = Vec::new();
    push_bytes_field(
        &mut bad_graph,
        5,
        &encode_tensor_raw("bad.w", 1, &[4, 4], &[0u8; 8], false),
    );
    let bad_path = dir.path().join("bad_size.onnx");
    std::fs::write(&bad_path, encode_model(&bad_graph)).unwrap();
    let rep = inspect_path(
        &bad_path,
        &InspectOptions {
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.exit_code(), 1);
    assert!(rep.anomalies.iter().any(|a| a.code == "size_mismatch"));
}
