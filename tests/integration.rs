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

fn make_npy_f32_bytes(shape: &[u64], values: &[f32]) -> Vec<u8> {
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
    let mut buf = Vec::new();
    buf.extend_from_slice(b"\x93NUMPY\x01\x00");
    buf.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    buf.extend_from_slice(dict.as_bytes());
    for v in values {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

#[test]
fn inspect_npz_stats_slice_and_diff() {
    let dir = tempdir().unwrap();
    let p1 = dir.path().join("a.npz");
    let p2 = dir.path().join("b.npz");

    for (path, b_vals) in [
        (&p1, vec![1.0f32, 2.0, 3.0]),
        (&p2, vec![1.0f32, 2.02, 3.0]),
    ] {
        let f = File::create(path).unwrap();
        let mut zip = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        zip.start_file("weights.npy", opts).unwrap();
        zip.write_all(&make_npy_f32_bytes(&[3], &b_vals)).unwrap();
        zip.start_file("bias.npy", opts).unwrap();
        zip.write_all(&make_npy_f32_bytes(&[2], &[0.5, -0.5]))
            .unwrap();
        zip.finish().unwrap();
    }

    let rep = inspect_path(
        &p1,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.format, "npz");
    assert_eq!(rep.exit_code(), 0);
    if let ArtifactPayload::TensorTree {
        tensor_count,
        total_params,
        ..
    } = &rep.payload
    {
        assert_eq!(*tensor_count, 2);
        assert_eq!(*total_params, 5);
    } else {
        panic!("expected TensorTree");
    }

    let preview = slice_tensor_or_table(&p1, Some("weights"), 2).unwrap();
    assert!(preview.contains("weights (f32, [3]) first 2 values"));

    let diff = diff_paths(
        &p1,
        &p2,
        &DiffOptions {
            atol: Some(0.05),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(diff.passed);
}

#[test]
fn inspect_jsonl_filter_and_utf8_truncation() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("rows.jsonl");
    let long_utf8 = "é".repeat(260);
    std::fs::write(
        &p,
        format!("{{\"score\": 1.5, \"note_text\": \"{long_utf8}\"}}\n{{\"score\": 2.5, \"note_text\": \"{long_utf8}\"}}\n"),
    )
    .unwrap();

    let rep = inspect_path(
        &p,
        &InspectOptions {
            with_stats: true,
            filter: Some("note_*".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    if let ArtifactPayload::Table { cols, columns, .. } = &rep.payload {
        assert_eq!(*cols, 2);
        assert_eq!(columns.len(), 1);
        assert_eq!(columns[0].name, "note_text");
    } else {
        panic!("expected Table");
    }
    let rendered = render_inspect(&rep, OutputMode::Human);
    assert!(rendered.contains("note_text"));
    let sliced = slice_tensor_or_table(&p, None, 1).unwrap();
    assert!(sliced.ends_with("..."));
}

#[test]
fn inspect_safetensors_index_filter_and_bounds_safety() {
    let dir = tempdir().unwrap();
    let idx = dir.path().join("model.safetensors.index.json");
    std::fs::write(
        &idx,
        r#"{"metadata":{"total_size":100},"weight_map":{"attn.q":"shard-1.safetensors","mlp.up":"shard-2.safetensors"}}"#,
    )
    .unwrap();

    let rep = inspect_path(
        &idx,
        &InspectOptions {
            filter: Some("attn.*".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    if let ArtifactPayload::TensorTree {
        tensor_count,
        tensors,
        ..
    } = &rep.payload
    {
        assert_eq!(*tensor_count, 1);
        assert_eq!(tensors[0].name, "attn.q");
    } else {
        panic!("expected TensorTree");
    }

    // Out-of-bounds data_offsets must return an error rather than panic.
    let bad = dir.path().join("bad.safetensors");
    let hdr = br#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,9999]}}"#;
    let mut f = File::create(&bad).unwrap();
    f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hdr).unwrap();
    assert!(slice_tensor_or_table(&bad, Some("w"), 2).is_err());

    // 0-byte files must fail cleanly without mmap OS errors.
    let empty = dir.path().join("empty.safetensors");
    std::fs::write(&empty, b"").unwrap();
    assert!(inspect_path(&empty, &InspectOptions::default()).is_err());
}

#[test]
fn decode_fp8_e4m3_and_e5m2_safetensors() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("fp8.safetensors");
    // E4M3FN: 0x00=0.0, 0x38=1.0, 0xC0=-2.0, 0x7F=NaN
    // E5M2:   0x3C=1.0, 0xC0=-2.0, 0x7C=+Inf
    let e4m3: [u8; 4] = [0x00, 0x38, 0xC0, 0x7F];
    let e5m2: [u8; 3] = [0x3C, 0xC0, 0x7C];
    let hdr = serde_json::json!({
        "e4m3": {"dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4]},
        "e5m2": {"dtype": "F8_E5M2", "shape": [3], "data_offsets": [4, 7]}
    });
    let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let mut f = File::create(&p).unwrap();
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&hdr_bytes).unwrap();
    f.write_all(&e4m3).unwrap();
    f.write_all(&e5m2).unwrap();

    let rep = inspect_path(
        &p,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.exit_code(), 2);
    assert!(rep
        .anomalies
        .iter()
        .any(|a| a.target == "e4m3" && a.code == "has_nan"));
    assert!(rep
        .anomalies
        .iter()
        .any(|a| a.target == "e5m2" && a.code == "has_inf"));
    if let ArtifactPayload::TensorTree { tensors, .. } = &rep.payload {
        let s4 = tensors[0].stats.as_ref().unwrap();
        assert_eq!(s4.min, Some(-2.0));
        assert_eq!(s4.max, Some(1.0));
        let s5 = tensors[1].stats.as_ref().unwrap();
        assert_eq!(s5.min, Some(-2.0));
        assert_eq!(s5.max, Some(1.0));
    } else {
        panic!("expected TensorTree");
    }
}

#[test]
fn resolve_local_git_lfs_blob_and_textconv() {
    let dir = tempdir().unwrap();
    let oid = "4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393";
    let obj_dir = dir
        .path()
        .join(".git")
        .join("lfs")
        .join("objects")
        .join(&oid[..2])
        .join(&oid[2..4]);
    std::fs::create_dir_all(&obj_dir).unwrap();
    let blob_path = obj_dir.join(oid);
    write_safetensors_f32(&blob_path, &[("layer.weight", vec![2, 3], vec![1.0; 6])]);

    let ptr = dir.path().join("model.safetensors");
    let blob_len = std::fs::metadata(&blob_path).unwrap().len();
    std::fs::write(
        &ptr,
        format!("version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {blob_len}\n"),
    )
    .unwrap();

    let rep = inspect_path(&ptr, &InspectOptions::default()).unwrap();
    assert!(rep.format.starts_with("safetensors (git-lfs:4d7a2146)"));
    let tc = render_inspect(&rep, OutputMode::Textconv);
    assert!(tc.contains("tensor layer.weight shape=[2, 3] dtype=f32 bytes=24"));
    assert!(!tc.contains(" ms"));
}

#[test]
fn inspect_local_sharded_safetensors_index_full_parity() {
    let dir = tempdir().unwrap();
    let shard1 = dir.path().join("model-00001-of-00002.safetensors");
    let shard2 = dir.path().join("model-00002-of-00002.safetensors");
    write_safetensors_f32(
        &shard1,
        &[
            ("model.embed_tokens.weight", vec![4, 4], vec![0.5; 16]),
            (
                "model.layers.0.block_sparse_moe.experts.0.w1.weight",
                vec![8, 4],
                vec![1.0; 32],
            ),
        ],
    );
    write_safetensors_f32(
        &shard2,
        &[
            (
                "model.layers.0.block_sparse_moe.experts.1.w1.weight",
                vec![8, 4],
                vec![2.0; 32],
            ),
            (
                "lm_head.weight",
                vec![4, 4],
                vec![
                    0.25, 0.5, 0.75, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0,
                ],
            ),
        ],
    );
    let idx = dir.path().join("model.safetensors.index.json");
    std::fs::write(
        &idx,
        serde_json::json!({
            "metadata": { "total_size": 384 },
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w1.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.block_sparse_moe.experts.1.w1.weight": "model-00002-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "mixtral",
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_local_experts": 2,
            "num_experts_per_tok": 1,
            "bos_token_id": 1,
            "eos_token_id": 2
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({
            "chat_template": "{% for m in messages[::-1] %}{{ m.content }}{% endfor %}"
        })
        .to_string(),
    )
    .unwrap();

    let rep = inspect_path(
        &idx,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.format, "safetensors (2 shards)");
    // Warning exit code 2 due to chat_template_pitfall ([::-1])
    assert_eq!(rep.exit_code(), 2);
    assert!(rep
        .anomalies
        .iter()
        .any(|a| a.code == "chat_template_pitfall"));

    if let ArtifactPayload::TensorTree {
        tensor_count,
        total_params,
        dtype_counts,
        dtype_bytes,
        tensors,
        ..
    } = &rep.payload
    {
        assert_eq!(*tensor_count, 4);
        assert_eq!(*total_params, 16 + 32 + 32 + 16);
        assert_eq!(dtype_counts.get("f32"), Some(&4));
        assert_eq!(dtype_bytes.get("f32"), Some(&(96 * 4)));
        let lm = tensors.iter().find(|t| t.name == "lm_head.weight").unwrap();
        assert_eq!(lm.shape, vec![4, 4]);
        assert_eq!(lm.dtype, "f32");
        assert_eq!(lm.stats.as_ref().unwrap().max, Some(1.0));
    } else {
        panic!("expected TensorTree");
    }

    let ms = rep.model_summary.as_ref().expect("sharded model_summary");
    // 32 shared + 64 routed * 1/2 = 64 active params
    assert_eq!(ms.active_params, Some(64));
    assert!(ms.moe_offload_line.is_some());
    let ct = ms.chat_template_summary.as_ref().expect("chat template");
    assert!(ct.contains("bos=1 eos=2"), "{ct}");
    assert!(ct.contains("warn: 1 pitfall(s)"), "{ct}");

    // Local sharded slice routes directly to shard 2
    let preview = slice_tensor_or_table(&idx, Some("lm_head.weight"), 3).unwrap();
    assert!(
        preview.contains("0.250000, 0.500000, 0.750000"),
        "{preview}"
    );

    // Path traversal guard: unsafe shard path must be rejected on slice and fall back safely on inspect
    let evil_idx = dir.path().join("evil.safetensors.index.json");
    std::fs::write(
        &evil_idx,
        r#"{"weight_map":{"w":"../outside.safetensors"}}"#,
    )
    .unwrap();
    assert!(slice_tensor_or_table(&evil_idx, Some("w"), 2).is_err());
    let fallback = inspect_path(&evil_idx, &InspectOptions::default()).unwrap();
    assert_eq!(fallback.format, "safetensors-index");
}
