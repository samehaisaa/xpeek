use std::fs::File;
use std::io::Write;
use tempfile::tempdir;
use xpeek::diff::{diff_paths, DiffOptions};
use xpeek::formats::{inspect_path, slice_tensor_or_table, InspectOptions};
use xpeek::ir::ArtifactPayload;
use xpeek::render::{render_inspect, OutputMode};

fn write_npy_f32(path: &std::path::Path, shape: &[u64], values: &[f32]) {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("({})", s.join(", "))
    };
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut f = File::create(path).unwrap();
    f.write_all(b"\x93NUMPY\x01\x00").unwrap();
    f.write_all(&(dict.len() as u16).to_le_bytes()).unwrap();
    f.write_all(dict.as_bytes()).unwrap();
    for v in values {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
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

fn write_minimal_gguf(path: &std::path::Path) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv

    // KV: general.architecture = "llama"
    let k = b"general.architecture";
    buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
    buf.extend_from_slice(k);
    buf.extend_from_slice(&8u32.to_le_bytes()); // string
    let v = b"llama";
    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
    buf.extend_from_slice(v);

    // Tensor: blk.0.attn_q.weight [4096, 4096] Q4_K (id=12)
    let tname = b"blk.0.attn_q.weight";
    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    buf.extend_from_slice(tname);
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&4096u64.to_le_bytes());
    buf.extend_from_slice(&4096u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    std::fs::write(path, buf).unwrap();
}

#[test]
fn inspect_and_diff_safetensors() {
    let dir = tempdir().unwrap();
    let a = dir.path().join("a.safetensors");
    let b = dir.path().join("b.safetensors");
    write_safetensors_f32(&a, &[("w", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])]);
    write_safetensors_f32(&b, &[("w", vec![2, 2], vec![1.0, 2.01, 3.0, 4.0])]);

    let rep = inspect_path(
        &a,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.format, "safetensors");
    assert_eq!(rep.exit_code(), 0);
    if let ArtifactPayload::TensorTree {
        total_params,
        tensors,
        ..
    } = &rep.payload
    {
        assert_eq!(*total_params, 4);
        assert_eq!(tensors[0].stats.as_ref().unwrap().max, Some(4.0));
    } else {
        panic!("expected TensorTree");
    }

    let diff = diff_paths(
        &a,
        &b,
        &DiffOptions {
            atol: Some(0.05),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(diff.passed);
    assert!((diff.entries[0].max_abs.unwrap() - 0.01).abs() < 1e-5);

    let strict = diff_paths(
        &a,
        &b,
        &DiffOptions {
            atol: Some(1e-4),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!strict.passed);
}

#[test]
fn inspect_npy_detects_nan_warning() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("vec.npy");
    write_npy_f32(&p, &[4], &[1.0, f32::NAN, 3.0, 4.0]);

    let rep = inspect_path(
        &p,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.exit_code(), 2);
    assert!(rep.anomalies.iter().any(|a| a.code == "has_nan"));

    let preview = slice_tensor_or_table(&p, None, 2).unwrap();
    assert!(preview.contains("first 2 values"));
}

#[test]
fn inspect_gguf_v3_header() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("tiny.gguf");
    write_minimal_gguf(&p);

    let rep = inspect_path(&p, &InspectOptions::default()).unwrap();
    assert_eq!(rep.format, "gguf v3");
    if let ArtifactPayload::TensorTree {
        total_params,
        metadata,
        tensors,
        ..
    } = &rep.payload
    {
        assert_eq!(*total_params, 4096 * 4096);
        assert_eq!(
            metadata.get("general.architecture").map(|s| s.as_str()),
            Some("llama")
        );
        assert_eq!(tensors[0].dtype, "q4_k");
    } else {
        panic!("expected TensorTree");
    }
    let agent_out = render_inspect(&rep, OutputMode::Agent);
    assert!(agent_out.contains("blk.0.attn_q.weight"));
}

#[test]
fn inspect_csv_stats_and_anomalies() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("data.csv");
    std::fs::write(&p, "id,score,label\n1,0.5,cat\n2,NaN,dog\n3,0.9,cat\n").unwrap();

    let rep = inspect_path(
        &p,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.format, "csv");
    assert_eq!(rep.exit_code(), 2);
    assert!(rep
        .anomalies
        .iter()
        .any(|a| a.target == "score" && a.code == "has_nan"));
}

#[test]
fn detect_unfetched_git_lfs_pointer() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("model.safetensors");
    std::fs::write(
        &p,
        "version https://git-lfs.github.com/spec/v1\noid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\nsize 12345\n",
    )
    .unwrap();

    let rep = inspect_path(&p, &InspectOptions::default()).unwrap();
    assert_eq!(rep.format, "git-lfs-pointer");
    assert_eq!(rep.size_bytes, 12345);
}
