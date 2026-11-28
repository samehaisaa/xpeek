use std::fs::File;
use std::io::Write;
use tempfile::tempdir;
use xpeek::diff::{diff_paths, DiffOptions};
use xpeek::formats::{inspect_path, slice_tensor_or_table, InspectOptions};
use xpeek::ir::{ArtifactPayload, SecurityStatus};
use xpeek::render::{render_inspect, OutputMode};

fn push_short_binunicode(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    assert!(b.len() < 256);
    buf.push(0x8c);
    buf.push(b.len() as u8);
    buf.extend_from_slice(b);
}

fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
    buf.push(b'c');
    buf.extend_from_slice(module.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(name.as_bytes());
    buf.push(b'\n');
}

fn push_rebuild_tensor_v2(buf: &mut Vec<u8>, storage_cls: &str, key: &str, shape: &[u8]) {
    let numel: u8 = shape.iter().copied().product();
    push_global(buf, "torch._utils", "_rebuild_tensor_v2");
    buf.push(b'(');
    // Persistent ID tuple: ('storage', torch.<Storage>, key, 'cpu', numel)
    buf.push(b'(');
    push_short_binunicode(buf, "storage");
    push_global(buf, "torch", storage_cls);
    push_short_binunicode(buf, key);
    push_short_binunicode(buf, "cpu");
    buf.push(b'K');
    buf.push(numel);
    buf.push(b't');
    buf.push(b'Q'); // BINPERSID
                    // storage_offset = 0
    buf.push(b'K');
    buf.push(0);
    // shape tuple
    buf.push(b'(');
    for &d in shape {
        buf.push(b'K');
        buf.push(d);
    }
    buf.push(b't');
    // row-major stride tuple
    let mut strides = vec![1u8; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    buf.push(b'(');
    for &st in &strides {
        buf.push(b'K');
        buf.push(st);
    }
    buf.push(b't');
    // requires_grad = False
    buf.push(0x89);
    // backward_hooks = OrderedDict()
    push_global(buf, "collections", "OrderedDict");
    buf.push(b')');
    buf.push(b'R');
    buf.push(b't'); // args tuple
    buf.push(b'R'); // REDUCE
}

fn build_safe_pytorch_data_pkl() -> Vec<u8> {
    let mut pkl = Vec::new();
    pkl.extend_from_slice(&[0x80, 0x02]); // PROTO 2
    push_global(&mut pkl, "collections", "OrderedDict");
    pkl.push(b')');
    pkl.push(b'R');
    pkl.extend_from_slice(&[b'q', 0]); // BINPUT 0 (memoized while empty!)
    pkl.push(b'(');
    push_short_binunicode(&mut pkl, "encoder.weight");
    push_rebuild_tensor_v2(&mut pkl, "FloatStorage", "0", &[2, 2]);
    push_short_binunicode(&mut pkl, "encoder.bias");
    push_rebuild_tensor_v2(&mut pkl, "FloatStorage", "1", &[2]);
    pkl.push(b'u'); // SETITEMS mutates memo[0] in place
    pkl.push(b'.'); // STOP
    pkl
}

fn write_pytorch_zip(
    path: &std::path::Path,
    prefix: &str,
    data_pkl: &[u8],
    blobs: &[(&str, Vec<u8>)],
) {
    let f = File::create(path).unwrap();
    let mut zip = zip::ZipWriter::new(f);
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zip.start_file(format!("{prefix}data.pkl"), opts).unwrap();
    zip.write_all(data_pkl).unwrap();
    for (key, data) in blobs {
        zip.start_file(format!("{prefix}data/{key}"), opts).unwrap();
        zip.write_all(data).unwrap();
    }
    zip.finish().unwrap();
}

fn floats_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_safetensors_f32(path: &std::path::Path, tensors: &[(&str, Vec<u64>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, vals) in tensors {
        let start = payload.len();
        payload.extend_from_slice(&floats_to_le(vals));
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
fn inspect_stats_slice_and_cross_format_diff_pytorch_zip() {
    let dir = tempdir().unwrap();
    let pt = dir.path().join("model.pt");
    let st = dir.path().join("model.safetensors");
    let pkl = build_safe_pytorch_data_pkl();

    // Non-default ZIP prefix ("custom_ckpt/") verifies prefix-agnostic discovery.
    write_pytorch_zip(
        &pt,
        "custom_ckpt/",
        &pkl,
        &[
            ("0", floats_to_le(&[1.0, 2.0, 3.0, 4.0])),
            ("1", floats_to_le(&[0.25, -0.5])),
        ],
    );
    write_safetensors_f32(
        &st,
        &[
            ("encoder.weight", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            ("encoder.bias", vec![2], vec![0.25, -0.5]),
        ],
    );

    let rep = inspect_path(
        &pt,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.format, "pytorch-zip (pickle v2)");
    assert_eq!(rep.exit_code(), 0);
    let sec = rep.security.as_ref().unwrap();
    assert!(matches!(sec.status, SecurityStatus::Safe));
    assert!(sec.findings.is_empty());

    if let ArtifactPayload::TensorTree {
        tensor_count,
        total_params,
        tensors,
        ..
    } = &rep.payload
    {
        assert_eq!(*tensor_count, 2);
        assert_eq!(*total_params, 6);
        let w = tensors.iter().find(|t| t.name == "encoder.weight").unwrap();
        assert_eq!(w.shape, vec![2, 2]);
        assert_eq!(w.dtype, "f32");
        assert_eq!(w.stats.as_ref().unwrap().max, Some(4.0));
    } else {
        panic!("expected TensorTree");
    }

    let sliced = slice_tensor_or_table(&pt, Some("encoder.weight"), 2).unwrap();
    assert!(sliced.contains("encoder.weight (f32, [2, 2]) first 2 values"));
    assert!(sliced.contains("1.000000, 2.000000"));

    // Cross-format diff: PyTorch ZIP vs Safetensors!
    let diff = diff_paths(
        &pt,
        &st,
        &DiffOptions {
            atol: Some(1e-6),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(diff.passed);
    assert!(diff.identical_schema);
    assert_eq!(diff.entries.len(), 2);
}

#[test]
fn detect_pickle_rce_os_system_and_stack_global() {
    let dir = tempdir().unwrap();

    // 1. Classic GLOBAL os.system("id") REDUCE
    let p_os = dir.path().join("evil_os.pkl");
    let mut buf = vec![0x80, 0x02];
    push_global(&mut buf, "os", "system");
    push_short_binunicode(&mut buf, "id");
    buf.push(0x85); // TUPLE1
    buf.push(b'R'); // REDUCE
    buf.push(b'.'); // STOP
    std::fs::write(&p_os, &buf).unwrap();

    let rep = inspect_path(&p_os, &InspectOptions::default()).unwrap();
    assert_eq!(rep.exit_code(), 1);
    let sec = rep.security.as_ref().unwrap();
    assert!(matches!(sec.status, SecurityStatus::Danger));
    assert!(sec.findings.iter().any(|f| f.contains("os.system")));

    let rendered = render_inspect(&rep, OutputMode::Human);
    assert!(rendered.contains("Security: DANGER"));
    assert!(rendered.contains("os.system"));

    // 2. Protocol 4 STACK_GLOBAL subprocess.Popen
    let p_sub = dir.path().join("evil_sub.pt");
    let mut sub = vec![0x80, 0x04];
    push_short_binunicode(&mut sub, "subprocess");
    push_short_binunicode(&mut sub, "Popen");
    sub.push(0x93); // STACK_GLOBAL
    push_short_binunicode(&mut sub, "whoami");
    sub.push(0x85);
    sub.push(b'R');
    sub.push(b'.');
    std::fs::write(&p_sub, &sub).unwrap();

    let rep_sub = inspect_path(&p_sub, &InspectOptions::default()).unwrap();
    assert_eq!(rep_sub.exit_code(), 1);
    assert!(matches!(
        rep_sub.security.as_ref().unwrap().status,
        SecurityStatus::Danger
    ));
    assert!(rep_sub
        .security
        .as_ref()
        .unwrap()
        .findings
        .iter()
        .any(|f| f.contains("subprocess.Popen")));
}

#[test]
fn detect_nested_load_from_bytes_rce_bypass() {
    let dir = tempdir().unwrap();
    let pt = dir.path().join("nested_bypass.pt");

    // Inner malicious pickle: subprocess.Popen("calc")
    let mut inner = vec![0x80, 0x04];
    push_short_binunicode(&mut inner, "subprocess");
    push_short_binunicode(&mut inner, "Popen");
    inner.push(0x93);
    push_short_binunicode(&mut inner, "calc");
    inner.push(0x85);
    inner.push(b'R');
    inner.push(b'.');

    // Outer pickle wraps inner payload inside torch.storage._load_from_bytes(inner_bytes)
    let mut outer = vec![0x80, 0x02];
    push_global(&mut outer, "torch.storage", "_load_from_bytes");
    outer.push(b'C'); // SHORT_BINBYTES
    outer.push(inner.len() as u8);
    outer.extend_from_slice(&inner);
    outer.push(0x85); // TUPLE1
    outer.push(b'R'); // REDUCE
    outer.push(b'.'); // STOP

    write_pytorch_zip(&pt, "archive/", &outer, &[]);

    let rep = inspect_path(&pt, &InspectOptions::default()).unwrap();
    assert_eq!(rep.exit_code(), 1);
    let sec = rep.security.as_ref().unwrap();
    assert!(matches!(sec.status, SecurityStatus::Danger));
    assert!(sec
        .findings
        .iter()
        .any(|f| f.contains("_load_from_bytes") && f.contains("subprocess.Popen")));

    let agent = render_inspect(&rep, OutputMode::Agent);
    assert!(agent.contains("security_findings:"));
    assert!(agent.contains("subprocess.Popen"));

    // Benign nested _load_from_bytes (empty dict) should WARN (exit 2), not DANGER.
    let benign_pt = dir.path().join("nested_benign.pt");
    let inner_ok = vec![0x80, 0x02, b'}', b'.'];
    let mut outer_ok = vec![0x80, 0x02];
    push_global(&mut outer_ok, "torch.storage", "_load_from_bytes");
    outer_ok.push(b'C');
    outer_ok.push(inner_ok.len() as u8);
    outer_ok.extend_from_slice(&inner_ok);
    outer_ok.push(0x85);
    outer_ok.push(b'R');
    outer_ok.push(b'.');
    write_pytorch_zip(&benign_pt, "archive/", &outer_ok, &[]);

    let rep_ok = inspect_path(&benign_pt, &InspectOptions::default()).unwrap();
    assert_eq!(rep_ok.exit_code(), 2);
    assert!(matches!(
        rep_ok.security.as_ref().unwrap().status,
        SecurityStatus::Warn
    ));
}

#[test]
fn warn_on_custom_class_and_danger_on_build_dunder_override() {
    let dir = tempdir().unwrap();

    // Non-allowlisted custom class -> WARN (exit 2)
    let p_warn = dir.path().join("custom.pkl");
    let mut w = vec![0x80, 0x04];
    push_short_binunicode(&mut w, "my_project.config");
    push_short_binunicode(&mut w, "TrainConfig");
    w.push(0x93);
    w.push(b')');
    w.push(b'R');
    w.push(b'.');
    std::fs::write(&p_warn, &w).unwrap();

    let rep_w = inspect_path(&p_warn, &InspectOptions::default()).unwrap();
    assert_eq!(rep_w.exit_code(), 2);
    let sec_w = rep_w.security.as_ref().unwrap();
    assert!(matches!(sec_w.status, SecurityStatus::Warn));
    assert!(sec_w
        .findings
        .iter()
        .any(|f| f.contains("my_project.config.TrainConfig")));

    // BUILD overriding __setstate__ -> DANGER (exit 1)
    let p_build = dir.path().join("build_attack.pkl");
    let mut b = vec![0x80, 0x02];
    push_global(&mut b, "collections", "OrderedDict");
    b.push(b')');
    b.push(b'R');
    b.push(b'}');
    push_short_binunicode(&mut b, "__setstate__");
    push_global(&mut b, "builtins", "eval");
    b.push(b's');
    b.push(b'b'); // BUILD
    b.push(b'.');
    std::fs::write(&p_build, &b).unwrap();

    let rep_b = inspect_path(&p_build, &InspectOptions::default()).unwrap();
    assert_eq!(rep_b.exit_code(), 1);
    assert!(matches!(
        rep_b.security.as_ref().unwrap().status,
        SecurityStatus::Danger
    ));
}

#[test]
fn check_catches_missing_and_truncated_storages() {
    let dir = tempdir().unwrap();
    let pt = dir.path().join("broken.pt");
    let pkl = build_safe_pytorch_data_pkl();
    // Only write blob "0" with 4 bytes (needs 16 bytes for [2, 2] f32), omit blob "1".
    write_pytorch_zip(&pt, "archive/", &pkl, &[("0", vec![0u8; 4])]);

    let rep = inspect_path(
        &pt,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.exit_code(), 1);
    assert!(rep.anomalies.iter().any(|a| a.code == "truncated_storage"));
    assert!(rep.anomalies.iter().any(|a| a.code == "missing_storage"));
}
