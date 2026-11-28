use std::fs::File;
use std::io::Write;
use tempfile::tempdir;
use xpeek::formats::{inspect_path, inspect_stdin_bytes, slice_stdin_bytes, InspectOptions};
use xpeek::ir::{collapse_tensor_groups, ArtifactPayload, SecurityStatus, TensorInfo};
use xpeek::render::{render_inspect_with_opts, OutputMode, RenderOptions};

fn make_safetensors_bytes(tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, raw) in tensors {
        let start = payload.len();
        payload.extend_from_slice(raw);
        let end = payload.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&payload);
    out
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
fn group_collapses_transformer_layers_and_tracks_dtype_bytes() {
    let mut tensors = Vec::new();
    for i in 0..8 {
        tensors.push(TensorInfo {
            name: format!("model.layers.{i}.self_attn.q_proj.weight"),
            shape: vec![64, 64],
            dtype: "bf16".to_string(),
            nbytes: 64 * 64 * 2,
            numel: 64 * 64,
            compression: None,
            stats: None,
        });
    }
    tensors.push(TensorInfo {
        name: "lm_head.weight".to_string(),
        shape: vec![128, 64],
        dtype: "f32".to_string(),
        nbytes: 128 * 64 * 4,
        numel: 128 * 64,
        compression: None,
        stats: None,
    });

    let groups = collapse_tensor_groups(&tensors);
    assert_eq!(groups.len(), 2);
    assert_eq!(
        groups[0].pattern,
        "model.layers.[0..7].self_attn.q_proj.weight"
    );
    assert_eq!(groups[0].count, 8);
    assert_eq!(groups[0].nbytes, 8 * 64 * 64 * 2);
    assert_eq!(groups[1].pattern, "lm_head.weight");
    assert_eq!(groups[1].count, 1);

    // End-to-end safetensors file with dtype byte breakdown + grouped rendering + ANSI color
    let dir = tempdir().unwrap();
    let p = dir.path().join("llm.safetensors");
    let raw_bf16 = vec![0u8; 16];
    let raw_f32 = vec![0u8; 32];
    let bytes = make_safetensors_bytes(&[
        ("layers.0.q", "BF16", vec![2, 4], raw_bf16.clone()),
        ("layers.1.q", "BF16", vec![2, 4], raw_bf16.clone()),
        ("layers.2.q", "BF16", vec![2, 4], raw_bf16),
        ("lm_head", "F32", vec![2, 4], raw_f32),
    ]);
    std::fs::write(&p, bytes).unwrap();

    let rep = inspect_path(
        &p,
        &InspectOptions {
            limit: 0,
            ..Default::default()
        },
    )
    .unwrap();
    if let ArtifactPayload::TensorTree { dtype_bytes, .. } = &rep.payload {
        assert_eq!(dtype_bytes.get("bf16"), Some(&48));
        assert_eq!(dtype_bytes.get("f32"), Some(&32));
    } else {
        panic!("expected TensorTree");
    }

    let plain = render_inspect_with_opts(
        &rep,
        OutputMode::Human,
        RenderOptions {
            color: false,
            group: true,
            limit: 40,
        },
    );
    assert!(plain.contains("layers.[0..2].q"));
    assert!(plain.contains("x3"));
    assert!(plain.contains("bf16 (3, 48 B)"));
    assert!(!plain.contains("\x1b["));

    let colored = render_inspect_with_opts(
        &rep,
        OutputMode::Human,
        RenderOptions {
            color: true,
            group: true,
            limit: 40,
        },
    );
    assert!(colored.contains("\x1b["));
    assert!(colored.contains("layers.[0..2].q"));

    let agent = render_inspect_with_opts(
        &rep,
        OutputMode::Agent,
        RenderOptions {
            color: true, // Agent mode must still never emit ANSI codes
            group: true,
            limit: 40,
        },
    );
    assert!(!agent.contains("\x1b["));
    assert!(agent.contains("layers.[0..2].q"));
}

#[test]
fn directory_inspect_and_recursive_ci_security_check() {
    let dir = tempdir().unwrap();
    let sub = dir.path().join("nested");
    std::fs::create_dir_all(&sub).unwrap();

    // Clean safetensors in root
    let st = dir.path().join("weights.safetensors");
    std::fs::write(
        &st,
        make_safetensors_bytes(&[("w", "F32", vec![2], vec![0u8; 8])]),
    )
    .unwrap();

    // Malicious raw pickle in nested/ (os.system("id"))
    let bad_pkl = sub.join("poisoned.pkl");
    let mut pkl = Vec::new();
    pkl.extend_from_slice(&[0x80, 0x02]); // PROTO 2
    pkl.push(b'c');
    pkl.extend_from_slice(b"os\nsystem\n");
    pkl.push(b'U');
    pkl.push(2);
    pkl.extend_from_slice(b"id");
    pkl.push(0x85); // TUPLE1
    pkl.push(b'R'); // REDUCE
    pkl.push(b'.'); // STOP
    File::create(&bad_pkl).unwrap().write_all(&pkl).unwrap();

    // Non-recursive inspect sees only root weights.safetensors (exit 0)
    let top = inspect_path(dir.path(), &InspectOptions::default()).unwrap();
    assert_eq!(top.exit_code(), 0);
    if let ArtifactPayload::Directory { total_files, .. } = &top.payload {
        assert_eq!(*total_files, 1);
    } else {
        panic!("expected Directory");
    }

    // Recursive check catches nested poisoned.pkl with DANGER (exit 1)
    let rec = inspect_path(
        dir.path(),
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            recursive: true,
            limit: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rec.exit_code(), 1);
    assert!(matches!(
        rec.security.as_ref().map(|s| &s.status),
        Some(SecurityStatus::Danger)
    ));
}

#[test]
fn stdin_inspect_and_slice_across_formats() {
    let npy = make_npy_f32_bytes(&[3], &[1.5, 2.5, 3.5]);
    let rep_npy = inspect_stdin_bytes(
        &npy,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_npy.path, "<stdin>");
    assert_eq!(rep_npy.format, "npy");

    let st = make_safetensors_bytes(&[("emb", "F32", vec![2], vec![0u8; 8])]);
    let rep_st = inspect_stdin_bytes(&st, &InspectOptions::default()).unwrap();
    assert_eq!(rep_st.format, "safetensors");

    let csv_bytes = b"id,score\n1,0.5\n2,0.9\n";
    let rep_csv = inspect_stdin_bytes(csv_bytes, &InspectOptions::default()).unwrap();
    assert_eq!(rep_csv.format, "csv");
    let sliced = slice_stdin_bytes(csv_bytes, Some("score"), 1).unwrap();
    assert_eq!(sliced, "score\n0.5");

    let jsonl_bytes = b"{\"a\":1,\"b\":\"ok\"}\n{\"a\":2,\"b\":\"hi\"}\n";
    let rep_jsonl = inspect_stdin_bytes(jsonl_bytes, &InspectOptions::default()).unwrap();
    assert_eq!(rep_jsonl.format, "jsonl");
}
