use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Cursor, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use tempfile::tempdir;
use xpeek::diff::{diff_paths, DiffOptions};
use xpeek::formats::{inspect_path, slice_tensor_or_table_with_opts, InspectOptions};
use xpeek::ir::{ArtifactPayload, SecurityStatus};
use xpeek::render::{render_inspect_with_opts, OutputMode, RenderOptions};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

type HeaderLog = Vec<(String, HashMap<String, String>)>;

struct MockHttpServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    bytes_served: Arc<AtomicU64>,
    requests_served: Arc<AtomicU64>,
    headers_log: Arc<Mutex<HeaderLog>>,
    handle: Option<JoinHandle<()>>,
}

impl MockHttpServer {
    fn start(routes: HashMap<String, Vec<u8>>, ignore_range_paths: HashSet<String>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback mock server");
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let bytes_served = Arc::new(AtomicU64::new(0));
        let requests_served = Arc::new(AtomicU64::new(0));
        let headers_log = Arc::new(Mutex::new(Vec::new()));

        let routes = Arc::new(routes);
        let ignore_range_paths = Arc::new(ignore_range_paths);
        let stop_c = stop.clone();
        let bytes_c = bytes_served.clone();
        let reqs_c = requests_served.clone();
        let hdrs_c = headers_log.clone();

        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(stream) = stream else {
                    continue;
                };
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                handle_conn(
                    stream,
                    &routes,
                    &ignore_range_paths,
                    &bytes_c,
                    &reqs_c,
                    &hdrs_c,
                );
            }
        });

        Self {
            addr,
            stop,
            bytes_served,
            requests_served,
            headers_log,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    fn bytes_served(&self) -> u64 {
        self.bytes_served.load(Ordering::Relaxed)
    }

    fn requests_served(&self) -> u64 {
        self.requests_served.load(Ordering::Relaxed)
    }

    fn recorded_headers(&self) -> HeaderLog {
        self.headers_log.lock().unwrap().clone()
    }

    fn reset_counters(&self) {
        self.bytes_served.store(0, Ordering::Relaxed);
        self.requests_served.store(0, Ordering::Relaxed);
        self.headers_log.lock().unwrap().clear();
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_conn(
    mut stream: TcpStream,
    routes: &HashMap<String, Vec<u8>>,
    ignore_range_paths: &HashSet<String>,
    bytes_served: &AtomicU64,
    requests_served: &AtomicU64,
    headers_log: &Mutex<HeaderLog>,
) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let raw_target = parts[1];
    let path_only = raw_target.split('?').next().unwrap_or(raw_target);

    let mut range_hdr: Option<String> = None;
    let mut req_headers: HashMap<String, String> = HashMap::new();
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    break;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    let key_low = k.trim().to_ascii_lowercase();
                    let val = v.trim().to_string();
                    if key_low == "range" {
                        range_hdr = Some(val.clone());
                    }
                    req_headers.insert(key_low, val);
                }
            }
        }
    }

    requests_served.fetch_add(1, Ordering::Relaxed);
    headers_log
        .lock()
        .unwrap()
        .push((path_only.to_string(), req_headers));

    let Some(body) = routes.get(raw_target).or_else(|| routes.get(path_only)) else {
        let _ = write!(
            stream,
            "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found"
        );
        return;
    };

    if ignore_range_paths.contains(path_only) {
        // Pretend we ignored Range and claim a huge 50 MB full body.
        let _ = write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: 50000000\r\nConnection: close\r\n\r\n"
        );
        return;
    }

    if let Some(rh) = range_hdr {
        if let Some(spec) = rh.strip_prefix("bytes=") {
            let total = body.len() as u64;
            if let Some(suf_str) = spec.strip_prefix('-') {
                if let Ok(suf) = suf_str.parse::<u64>() {
                    let take = suf.min(total);
                    let start = total.saturating_sub(take);
                    let end = total.saturating_sub(1);
                    let slice = &body[start as usize..];
                    bytes_served.fetch_add(slice.len() as u64, Ordering::Relaxed);
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(slice);
                    return;
                }
            } else if let Some((s_str, e_str)) = spec.split_once('-') {
                if let Ok(start) = s_str.parse::<u64>() {
                    let req_end = if e_str.is_empty() {
                        total.saturating_sub(1)
                    } else {
                        e_str.parse::<u64>().unwrap_or(total.saturating_sub(1))
                    };
                    if start >= total {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        return;
                    }
                    let end = req_end.min(total.saturating_sub(1));
                    let slice = &body[start as usize..=(end as usize)];
                    bytes_served.fetch_add(slice.len() as u64, Ordering::Relaxed);
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(slice);
                    return;
                }
            }
        }
    }

    bytes_served.fetch_add(body.len() as u64, Ordering::Relaxed);
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(body);
}

fn build_safetensors_bytes(tensors: &[(&str, Vec<u64>, Vec<f32>)]) -> Vec<u8> {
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
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_gguf_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_gguf_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(buf, v);
}

fn push_gguf_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_gguf_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn build_gguf_v3_with_padding(pad_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    buf.extend_from_slice(&5u64.to_le_bytes()); // 5 kv pairs

    push_gguf_kv_str(&mut buf, "general.architecture", "llama");
    push_gguf_kv_u32(&mut buf, "llama.block_count", 32);
    push_gguf_kv_u32(&mut buf, "llama.attention.head_count", 32);
    push_gguf_kv_u32(&mut buf, "llama.attention.head_count_kv", 8);
    push_gguf_kv_u32(&mut buf, "llama.embedding_length", 4096);

    // Tensor 0: blk.0.attn_q.weight [4096, 4096] Q4_K (id=12)
    push_gguf_str(&mut buf, "blk.0.attn_q.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&4096u64.to_le_bytes());
    buf.extend_from_slice(&4096u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    // Tensor 1: blk.0.attn_k.weight [4096, 1024] Q4_K (id=12)
    push_gguf_str(&mut buf, "blk.0.attn_k.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&4096u64.to_le_bytes());
    buf.extend_from_slice(&1024u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes());
    buf.extend_from_slice(&9_437_184u64.to_le_bytes());

    buf.resize(buf.len() + pad_bytes, 0u8);
    buf
}

fn build_safe_pytorch_pickle() -> Vec<u8> {
    let mut p = vec![0x80, 0x02, b'}', b'('];
    let push_short_str = |buf: &mut Vec<u8>, s: &str| {
        buf.push(0x8C);
        buf.push(s.len() as u8);
        buf.extend_from_slice(s.as_bytes());
    };
    push_short_str(&mut p, "w");
    p.push(b'c');
    p.extend_from_slice(b"torch._utils\n_rebuild_tensor_v2\n");
    p.push(b'(');
    p.push(b'(');
    push_short_str(&mut p, "storage");
    p.push(b'c');
    p.extend_from_slice(b"torch\nFloatStorage\n");
    push_short_str(&mut p, "0");
    push_short_str(&mut p, "cpu");
    p.push(b'K');
    p.push(4);
    p.push(b't');
    p.push(b'Q'); // BINPERSID
    p.push(b'K');
    p.push(0); // offset
    p.push(b'K');
    p.push(2);
    p.push(b'K');
    p.push(2);
    p.push(0x86); // TUPLE2 shape (2, 2)
    p.push(b'K');
    p.push(2);
    p.push(b'K');
    p.push(1);
    p.push(0x86); // TUPLE2 stride
    p.push(0x89); // NEWFALSE
    p.push(b'c');
    p.extend_from_slice(b"collections\nOrderedDict\n");
    p.push(b')');
    p.push(b'R');
    p.push(b't');
    p.push(b'R');
    p.push(b'u');
    p.push(b'.');
    p
}

fn build_poisoned_pytorch_pickle() -> Vec<u8> {
    let mut p = vec![0x80, 0x02];
    p.push(b'c');
    p.extend_from_slice(b"os\nsystem\n");
    p.push(0x8C);
    p.push(2);
    p.extend_from_slice(b"id");
    p.push(0x85); // TUPLE1
    p.push(b'R');
    p.push(b'.');
    p
}

fn build_pytorch_zip_bytes(
    pkl: &[u8],
    method: CompressionMethod,
    weight_blob_bytes: usize,
) -> Vec<u8> {
    let mut cur = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut cur);
        let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        zw.start_file("archive/data/0", stored).unwrap();
        let big = vec![0x42u8; weight_blob_bytes];
        zw.write_all(&big).unwrap();

        let pkl_opts = SimpleFileOptions::default().compression_method(method);
        zw.start_file("archive/data.pkl", pkl_opts).unwrap();
        zw.write_all(pkl).unwrap();
        zw.finish().unwrap();
    }
    cur.into_inner()
}

fn build_large_parquet_bytes() -> Vec<u8> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let n = 15_000usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let scores: Vec<Option<f64>> = (0..n)
        .map(|i| {
            if i % 100 == 0 {
                None
            } else {
                Some((i as f64) * 0.1234567)
            }
        })
        .collect();
    let tags: Vec<Option<String>> = (0..n)
        .map(|i| Some(format!("sample_{i:06}_payload")))
        .collect();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Float64Array::from(scores)),
            Arc::new(StringArray::from(tags)),
        ],
    )
    .unwrap();

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_size(5_000)
        .build();
    {
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    buf
}

fn build_npy_f32_bytes(shape: &[u64], values: &[f32]) -> Vec<u8> {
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
    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn remote_safetensors_peek_slice_and_sharded_index() {
    let mut big_vals_a = vec![0.0f32; 262_144]; // 1 MB
    big_vals_a[0] = 1.5;
    big_vals_a[1] = -2.25;
    big_vals_a[2] = 3.75;
    big_vals_a[3] = 4.0;
    let big_vals_b = vec![1.0f32; 262_144]; // 1 MB

    let shard1 =
        build_safetensors_bytes(&[("model.layers.0.q_proj.weight", vec![512, 512], big_vals_a)]);
    let shard2 =
        build_safetensors_bytes(&[("model.layers.1.q_proj.weight", vec![512, 512], big_vals_b)]);
    let index_json = serde_json::json!({
        "metadata": {"total_size": (shard1.len() + shard2.len()) as u64},
        "weight_map": {
            "model.layers.0.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.q_proj.weight": "model-00002-of-00002.safetensors"
        }
    })
    .to_string()
    .into_bytes();

    let mut routes = HashMap::new();
    routes.insert("/model-00001-of-00002.safetensors".into(), shard1.clone());
    routes.insert("/model-00002-of-00002.safetensors".into(), shard2.clone());
    routes.insert("/model.safetensors.index.json".into(), index_json);
    let srv = MockHttpServer::start(routes, HashSet::new());

    // 1. Single remote .safetensors inspect
    let u1 = srv.url("/model-00001-of-00002.safetensors");
    let rep = inspect_path(Path::new(&u1), &InspectOptions::default()).unwrap();
    assert_eq!(rep.format, "safetensors");
    assert_eq!(rep.size_bytes, shard1.len() as u64);
    assert!(
        srv.bytes_served() < 128 * 1024,
        "expected <128 KB served for 1 MB safetensors, got {}",
        srv.bytes_served()
    );
    if let ArtifactPayload::TensorTree {
        tensor_count,
        total_params,
        metadata,
        ..
    } = &rep.payload
    {
        assert_eq!(*tensor_count, 1);
        assert_eq!(*total_params, 262_144);
        assert!(metadata.contains_key("remote_fetched"));
    } else {
        panic!("expected TensorTree");
    }

    // 2. Remote tensor slice (fetches only header + 16 bytes for 4 f32 values)
    srv.reset_counters();
    let sliced = slice_tensor_or_table_with_opts(
        Path::new(&u1),
        Some("model.layers.0.q_proj.weight"),
        4,
        false,
    )
    .unwrap();
    assert!(sliced.contains("1.500000"));
    assert!(sliced.contains("-2.250000"));
    assert!(sliced.contains("3.750000"));
    assert!(sliced.contains("4.000000"));
    assert!(srv.bytes_served() < 128 * 1024);

    // 3. Sharded model.safetensors.index.json concurrent shard peek
    srv.reset_counters();
    let idx_url = srv.url("/model.safetensors.index.json");
    let sharded = inspect_path(Path::new(&idx_url), &InspectOptions::default()).unwrap();
    assert_eq!(sharded.format, "safetensors (2 shards)");
    assert_eq!(sharded.size_bytes, (shard1.len() + shard2.len()) as u64);
    assert!(
        srv.bytes_served() < 256 * 1024,
        "expected <256 KB served for 2 MB sharded safetensors, got {}",
        srv.bytes_served()
    );
    if let ArtifactPayload::TensorTree {
        tensor_count,
        total_params,
        ..
    } = &sharded.payload
    {
        assert_eq!(*tensor_count, 2);
        assert_eq!(*total_params, 524_288);
    } else {
        panic!("expected TensorTree");
    }
    let rendered_group = render_inspect_with_opts(
        &sharded,
        OutputMode::Human,
        RenderOptions {
            color: false,
            group: true,
            limit: 40,
        },
    );
    assert!(rendered_group.contains("Remote:"));
    assert!(rendered_group.contains("model.layers.[0..1].q_proj.weight"));
}

#[test]
fn remote_and_local_gguf_vram_kv_cache_math() {
    let gguf_bytes = build_gguf_v3_with_padding(4 * 1024 * 1024);
    let dir = tempdir().unwrap();
    let local_path = dir.path().join("llama-3-8b.Q4_K_M.gguf");
    std::fs::write(&local_path, &gguf_bytes).unwrap();

    // Local GGUF check
    let local_rep = inspect_path(&local_path, &InspectOptions::default()).unwrap();
    let ms = local_rep
        .model_summary
        .as_ref()
        .expect("expected model_summary in GGUF report");
    assert!(
        ms.vram_line.contains("+512.00 MB @4K"),
        "got: {}",
        ms.vram_line
    );
    assert!(
        ms.vram_line.contains("+1.00 GB @8K"),
        "got: {}",
        ms.vram_line
    );
    assert!(
        ms.vram_line.contains("+4.00 GB @32K"),
        "got: {}",
        ms.vram_line
    );
    assert!(ms.vram_line.contains("fp16 kv"), "got: {}", ms.vram_line);
    assert!(ms.vram_line.contains("q8_0 kv"), "got: {}", ms.vram_line);
    if let ArtifactPayload::TensorTree { metadata, .. } = &local_rep.payload {
        assert!(!metadata.contains_key("vram_est"));
    } else {
        panic!("expected TensorTree");
    }

    // Remote GGUF check
    let mut routes = HashMap::new();
    routes.insert("/llama-3-8b.Q4_K_M.gguf".into(), gguf_bytes.clone());
    let srv = MockHttpServer::start(routes, HashSet::new());

    let u = srv.url("/llama-3-8b.Q4_K_M.gguf");
    let remote_rep = inspect_path(Path::new(&u), &InspectOptions::default()).unwrap();
    assert_eq!(remote_rep.format, "gguf v3");
    assert_eq!(remote_rep.size_bytes, gguf_bytes.len() as u64);
    assert!(
        srv.bytes_served() <= 512 * 1024,
        "expected <=512 KB fetched for 4 MB GGUF, got {}",
        srv.bytes_served()
    );

    let human = render_inspect_with_opts(&remote_rep, OutputMode::Human, RenderOptions::default());
    assert!(human.contains("Remote:"), "human output:\n{human}");
    assert!(human.contains("VRAM:"), "human output:\n{human}");

    let agent = render_inspect_with_opts(&remote_rep, OutputMode::Agent, RenderOptions::default());
    assert!(agent.contains("remote_fetched:"), "agent output:\n{agent}");
    assert!(agent.contains("vram_est:"), "agent output:\n{agent}");
}

#[test]
fn remote_pytorch_zip_pickle_security_safe_and_danger() {
    let safe_zip = build_pytorch_zip_bytes(
        &build_safe_pytorch_pickle(),
        CompressionMethod::Deflated,
        2 * 1024 * 1024,
    );
    let danger_zip = build_pytorch_zip_bytes(
        &build_poisoned_pytorch_pickle(),
        CompressionMethod::Stored,
        2 * 1024 * 1024,
    );
    // Legacy pre-ZIP multi-pickle PyTorch .bin: pickle stream at byte 0 followed by 2 MB raw binary weights.
    let mut legacy_bad = build_poisoned_pytorch_pickle();
    legacy_bad.extend_from_slice(&vec![0x00u8; 2 * 1024 * 1024]);

    let mut routes = HashMap::new();
    routes.insert("/safe.pt".into(), safe_zip.clone());
    routes.insert("/poisoned.bin".into(), danger_zip.clone());
    routes.insert("/legacy_poisoned.bin".into(), legacy_bad);
    let srv = MockHttpServer::start(routes, HashSet::new());

    let check_opts = InspectOptions {
        with_stats: true,
        verify_integrity: true,
        ..Default::default()
    };

    // 1. Safe deflated ZIP checkpoint
    let safe_url = srv.url("/safe.pt");
    let safe_rep = inspect_path(Path::new(&safe_url), &check_opts).unwrap();
    assert_eq!(safe_rep.exit_code(), 0);
    assert!(matches!(
        safe_rep.security.as_ref().unwrap().status,
        SecurityStatus::Safe
    ));
    assert!(
        srv.bytes_served() < 128 * 1024,
        "expected <128 KB served for 2 MB safe.pt, got {}",
        srv.bytes_served()
    );

    // 2. Poisoned stored ZIP checkpoint (.bin extension supported for HF pytorch_model.bin)
    srv.reset_counters();
    let bad_url = srv.url("/poisoned.bin");
    let bad_rep = inspect_path(Path::new(&bad_url), &check_opts).unwrap();
    assert_eq!(bad_rep.exit_code(), 1);
    let sec = bad_rep.security.as_ref().unwrap();
    assert!(matches!(sec.status, SecurityStatus::Danger));
    assert!(sec.findings.iter().any(|f| f.contains("os.system")));
    assert!(
        srv.bytes_served() < 128 * 1024,
        "expected <128 KB served for 2 MB poisoned.bin, got {}",
        srv.bytes_served()
    );

    // 3. Legacy pre-ZIP multi-pickle PyTorch .bin (pickle at offset 0 + 2 MB trailing weights)
    srv.reset_counters();
    let legacy_url = srv.url("/legacy_poisoned.bin");
    let legacy_rep = inspect_path(Path::new(&legacy_url), &check_opts).unwrap();
    assert_eq!(legacy_rep.exit_code(), 1);
    let leg_sec = legacy_rep.security.as_ref().unwrap();
    assert!(matches!(leg_sec.status, SecurityStatus::Danger));
    assert!(leg_sec.findings.iter().any(|f| f.contains("os.system")));
    assert!(
        srv.bytes_served() < 400 * 1024,
        "expected <400 KB served for 2 MB legacy_poisoned.bin, got {}",
        srv.bytes_served()
    );
}

#[test]
fn remote_parquet_zstd_footer_peek_and_diff() {
    let pq_bytes = build_large_parquet_bytes();
    assert!(
        pq_bytes.len() > 150_000,
        "parquet fixture size={}",
        pq_bytes.len()
    );

    let dir = tempdir().unwrap();
    let local_pq = dir.path().join("local.parquet");
    std::fs::write(&local_pq, &pq_bytes).unwrap();

    let mut routes = HashMap::new();
    routes.insert("/train-00000.parquet".into(), pq_bytes.clone());
    let srv = MockHttpServer::start(routes, HashSet::new());

    let url = srv.url("/train-00000.parquet");
    let rep = inspect_path(Path::new(&url), &InspectOptions::default()).unwrap();
    assert!(rep.format.contains("parquet"));
    assert!(rep.format.contains("zstd"));
    assert_eq!(rep.size_bytes, pq_bytes.len() as u64);
    assert!(
        srv.bytes_served() < pq_bytes.len() as u64 / 2,
        "expected tail range < half of parquet ({} vs {})",
        srv.bytes_served(),
        pq_bytes.len()
    );
    if let ArtifactPayload::Table {
        rows,
        rows_exact,
        cols,
        metadata,
        columns,
        ..
    } = &rep.payload
    {
        assert_eq!(*rows, 15_000);
        assert!(*rows_exact);
        assert_eq!(*cols, 3);
        assert_eq!(metadata.get("row_groups").map(String::as_str), Some("3"));
        assert!(metadata.contains_key("remote_fetched"));
        let score = columns.iter().find(|c| c.name == "score").unwrap();
        assert_eq!(score.null_count, 150);
    } else {
        panic!("expected Table");
    }

    // Remote vs local Parquet schema diff
    let diff = diff_paths(Path::new(&url), &local_pq, &DiffOptions::default()).unwrap();
    assert!(diff.passed);
    assert!(diff.identical_schema);
    assert!(diff.notes.iter().any(|n| n.contains("fetched")));
}

#[test]
fn remote_npy_peek_slice_and_safetensors_remote_vs_local_diff() {
    let mut vals = vec![0.0f32; 262_144]; // 1 MB
    vals[0] = 10.0;
    vals[1] = 20.5;
    vals[2] = -3.25;
    let npy_bytes = build_npy_f32_bytes(&[512, 512], &vals);

    let st_remote = build_safetensors_bytes(&[("w", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])]);
    let st_local_mismatch =
        build_safetensors_bytes(&[("w", vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);

    let dir = tempdir().unwrap();
    let local_match = dir.path().join("match.safetensors");
    let local_bad = dir.path().join("mismatch.safetensors");
    std::fs::write(&local_match, &st_remote).unwrap();
    std::fs::write(&local_bad, &st_local_mismatch).unwrap();

    let mut routes = HashMap::new();
    routes.insert("/emb.npy".into(), npy_bytes.clone());
    routes.insert("/model.safetensors".into(), st_remote);
    let srv = MockHttpServer::start(routes, HashSet::new());

    let npy_url = srv.url("/emb.npy");
    let rep = inspect_path(Path::new(&npy_url), &InspectOptions::default()).unwrap();
    assert_eq!(rep.format, "npy");
    assert_eq!(rep.size_bytes, npy_bytes.len() as u64);
    assert!(srv.bytes_served() < 16 * 1024);

    let sliced = slice_tensor_or_table_with_opts(Path::new(&npy_url), None, 3, false).unwrap();
    assert!(sliced.contains("10.000000"));
    assert!(sliced.contains("20.500000"));
    assert!(sliced.contains("-3.250000"));

    // Remote vs local tensor schema diff
    let st_url = srv.url("/model.safetensors");
    let ok_diff = diff_paths(Path::new(&st_url), &local_match, &DiffOptions::default()).unwrap();
    assert!(ok_diff.passed);
    assert!(ok_diff.identical_schema);
    assert!(ok_diff
        .notes
        .iter()
        .any(|n| n.contains("remote schema diff")));

    let bad_diff = diff_paths(Path::new(&st_url), &local_bad, &DiffOptions::default()).unwrap();
    assert!(!bad_diff.passed);
    assert!(!bad_diff.identical_schema);
}

#[test]
fn hf_uri_discovery_offline_guard_and_non_range_refusal() {
    let _guard = ENV_LOCK.lock().unwrap();

    let st_bytes = build_safetensors_bytes(&[("embed.weight", vec![4, 4], vec![0.5; 16])]);
    let tree_single = serde_json::json!([
        {"type": "file", "path": "README.md", "size": 100},
        {"type": "file", "path": "model.safetensors", "size": st_bytes.len()}
    ])
    .to_string()
    .into_bytes();
    let tree_multi_gguf = serde_json::json!([
        {"type": "file", "path": "model-Q4_K_M.gguf", "lfs": {"size": 4_500_000_000u64}},
        {"type": "file", "path": "model-Q8_0.gguf", "lfs": {"size": 8_500_000_000u64}}
    ])
    .to_string()
    .into_bytes();

    let mut routes = HashMap::new();
    routes.insert("/api/models/acme/tiny/tree/main".into(), tree_single);
    routes.insert(
        "/acme/tiny/resolve/main/model.safetensors".into(),
        st_bytes.clone(),
    );
    routes.insert(
        "/acme/tiny/resolve/main/config.json".into(),
        serde_json::json!({
            "model_type": "llama",
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "max_position_embeddings": 8192
        })
        .to_string()
        .into_bytes(),
    );
    routes.insert("/acme/tiny/resolve/v2/model.safetensors".into(), st_bytes);
    routes.insert("/api/models/acme/quants/tree/main".into(), tree_multi_gguf);
    routes.insert("/no-range.safetensors".into(), vec![0u8; 64]);

    let mut ignore_range = HashSet::new();
    ignore_range.insert("/no-range.safetensors".to_string());

    let srv = MockHttpServer::start(routes, ignore_range);
    let prev_endpoint = std::env::var("HF_ENDPOINT").ok();
    std::env::set_var("HF_ENDPOINT", srv.base_url());

    // 1. hf://acme/tiny auto-inspects single model.safetensors + sibling config.json
    let rep = inspect_path(Path::new("hf://acme/tiny"), &InspectOptions::default()).unwrap();
    assert_eq!(rep.format, "safetensors");
    let ms = rep
        .model_summary
        .as_ref()
        .expect("expected remote config.json model_summary");
    assert_eq!(ms.arch, "llama");
    assert_eq!(ms.attention, "GQA 4:1");
    let rendered = render_inspect_with_opts(&rep, OutputMode::Human, RenderOptions::default());
    assert!(rendered.contains("Arch:"), "rendered:\n{rendered}");
    assert!(rendered.contains("VRAM:"), "rendered:\n{rendered}");
    if let ArtifactPayload::TensorTree { tensor_count, .. } = &rep.payload {
        assert_eq!(*tensor_count, 1);
    } else {
        panic!("expected TensorTree");
    }

    // 2. hf://acme/tiny@v2/model.safetensors pins revision
    let rev_rep = inspect_path(
        Path::new("hf://acme/tiny@v2/model.safetensors"),
        &InspectOptions::default(),
    )
    .unwrap();
    assert_eq!(rev_rep.format, "safetensors");

    // 3. hf://acme/quants lists multi-GGUF repo cleanly
    let list_rep = inspect_path(Path::new("hf://acme/quants"), &InspectOptions::default()).unwrap();
    assert_eq!(list_rep.format, "hf-repo");
    if let ArtifactPayload::Directory {
        total_files,
        entries,
        ..
    } = &list_rep.payload
    {
        assert_eq!(*total_files, 2);
        assert_eq!(entries[0].name, "model-Q4_K_M.gguf");
        assert!(
            entries[0].summary.contains("Q4_K_M") && entries[0].summary.contains("fit ~1x8GB"),
            "summary: {}",
            entries[0].summary
        );
        assert_eq!(entries[1].name, "model-Q8_0.gguf");
        assert!(
            entries[1].summary.contains("Q8_0") && entries[1].summary.contains("fit ~1x16GB"),
            "summary: {}",
            entries[1].summary
        );
    } else {
        panic!("expected Directory");
    }

    // 4. --offline strictly blocks remote URLs with zero requests
    srv.reset_counters();
    let offline_opts = InspectOptions {
        offline: true,
        ..Default::default()
    };
    let err = inspect_path(Path::new("hf://acme/tiny"), &offline_opts).unwrap_err();
    assert!(err.contains("offline mode"));
    let slice_err = slice_tensor_or_table_with_opts(
        Path::new("hf://acme/tiny/model.safetensors"),
        None,
        4,
        true,
    )
    .unwrap_err();
    assert!(slice_err.contains("offline mode"));
    assert_eq!(srv.requests_served(), 0);

    // 5. Server ignoring Range and returning huge 200 OK is refused without downloading
    let no_range_url = srv.url("/no-range.safetensors");
    let no_range_err =
        inspect_path(Path::new(&no_range_url), &InspectOptions::default()).unwrap_err();
    assert!(
        no_range_err.contains("refusing full download"),
        "got: {no_range_err}"
    );

    // Restore HF_ENDPOINT
    if let Some(prev) = prev_endpoint {
        std::env::set_var("HF_ENDPOINT", prev);
    } else {
        std::env::remove_var("HF_ENDPOINT");
    }
}

fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn pb_tag(out: &mut Vec<u8>, field: u32, wire_type: u8) {
    pb_varint(out, ((field as u64) << 3) | (wire_type as u64));
}

fn pb_bytes_field(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
    pb_tag(out, field, 2);
    pb_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn build_large_onnx_bytes(weight_bytes_each: usize) -> Vec<u8> {
    let make_tensor = |name: &str, elems: usize| -> Vec<u8> {
        let mut t = Vec::new();
        pb_tag(&mut t, 1, 0);
        pb_varint(&mut t, elems as u64);
        pb_tag(&mut t, 2, 0);
        pb_varint(&mut t, 1); // FLOAT (f32)
        pb_bytes_field(&mut t, 8, name.as_bytes());
        let raw = vec![0u8; elems * 4];
        pb_bytes_field(&mut t, 9, &raw);
        t
    };
    let elems = weight_bytes_each / 4;
    let t1 = make_tensor("layer0.weight", elems);
    let t2 = make_tensor("layer1.weight", elems);

    let mut node = Vec::new();
    pb_bytes_field(&mut node, 4, b"MatMul");

    let mut graph = Vec::new();
    pb_bytes_field(&mut graph, 1, &node);
    pb_bytes_field(&mut graph, 2, b"test_graph");
    pb_bytes_field(&mut graph, 5, &t1);
    pb_bytes_field(&mut graph, 5, &t2);

    let mut opset = Vec::new();
    pb_tag(&mut opset, 2, 0);
    pb_varint(&mut opset, 17);

    let mut model = Vec::new();
    pb_tag(&mut model, 1, 0);
    pb_varint(&mut model, 9); // ir_version
    pb_bytes_field(&mut model, 2, b"xpeek-test");
    pb_bytes_field(&mut model, 7, &graph);
    pb_bytes_field(&mut model, 8, &opset);
    model
}

#[test]
fn aws_sigv4_official_test_vector() {
    use xpeek::sigv4::{sign_request_headers_with_timestamp, AwsCreds};

    let creds = AwsCreds {
        access_key_id: "AKIAIOSFODNN7EXAMPLE".to_string(),
        secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string(),
        session_token: None,
        region: "us-east-1".to_string(),
        endpoint_url: None,
    };
    let hdrs = sign_request_headers_with_timestamp(
        "GET",
        "examplebucket.s3.amazonaws.com",
        "/test.txt",
        "",
        Some("bytes=0-9"),
        &creds,
        "20130524T000000Z",
    );
    let auth = hdrs
        .iter()
        .find(|(k, _)| k == "Authorization")
        .map(|(_, v)| v.as_str())
        .unwrap();
    assert_eq!(
        auth,
        "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    );
}

#[test]
fn remote_s3_gs_and_onnx_range_peek() {
    let _guard = ENV_LOCK.lock().unwrap();

    // 4 MB ONNX model (two 2 MB f32 raw_data tensors)
    let onnx_bytes = build_large_onnx_bytes(2 * 1024 * 1024);
    assert!(onnx_bytes.len() > 4 * 1024 * 1024);
    let st_bytes = build_safetensors_bytes(&[("gcs.weight", vec![4, 4], vec![1.0; 16])]);

    let mut routes = HashMap::new();
    routes.insert("/mybucket/models/net.onnx".into(), onnx_bytes.clone());
    routes.insert("/ml-bucket/weights.safetensors".into(), st_bytes.clone());
    let srv = MockHttpServer::start(routes, HashSet::new());

    let save_env = |k: &str| std::env::var(k).ok();
    let restore_env = |k: &str, v: Option<String>| {
        if let Some(val) = v {
            std::env::set_var(k, val);
        } else {
            std::env::remove_var(k);
        }
    };
    let prev_ep = save_env("AWS_ENDPOINT_URL");
    let prev_ak = save_env("AWS_ACCESS_KEY_ID");
    let prev_sk = save_env("AWS_SECRET_ACCESS_KEY");
    let prev_reg = save_env("AWS_REGION");
    let prev_gcs_ep = save_env("GCS_ENDPOINT");
    let prev_gcs_tok = save_env("GOOGLE_OAUTH_ACCESS_TOKEN");

    std::env::set_var("AWS_ENDPOINT_URL", srv.base_url());
    std::env::set_var("AWS_ACCESS_KEY_ID", "AKIAIOSFODNN7EXAMPLE");
    std::env::set_var(
        "AWS_SECRET_ACCESS_KEY",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    );
    std::env::set_var("AWS_REGION", "us-east-1");
    std::env::set_var("GCS_ENDPOINT", srv.base_url());
    std::env::set_var("GOOGLE_OAUTH_ACCESS_TOKEN", "ya29.test-gcs-token");

    // 1. Remote ONNX over s3:// with SigV4: fetches < 256 KB out of > 4 MB!
    let rep = inspect_path(
        Path::new("s3://mybucket/models/net.onnx"),
        &InspectOptions::default(),
    )
    .unwrap();
    assert_eq!(rep.format, "onnx (ir v9)");
    assert_eq!(rep.size_bytes, onnx_bytes.len() as u64);
    assert!(
        srv.bytes_served() < 256 * 1024,
        "expected <256 KB fetched for 4 MB remote ONNX, got {}",
        srv.bytes_served()
    );
    if let ArtifactPayload::TensorTree {
        tensor_count,
        metadata,
        ..
    } = &rep.payload
    {
        assert_eq!(*tensor_count, 2);
        assert_eq!(metadata.get("nodes").map(String::as_str), Some("1"));
        assert!(metadata.contains_key("remote_fetched"));
    } else {
        panic!("expected TensorTree for remote ONNX");
    }
    let s3_hdrs = srv.recorded_headers();
    assert!(!s3_hdrs.is_empty());
    for (p, h) in &s3_hdrs {
        assert_eq!(p, "/mybucket/models/net.onnx");
        let auth = h
            .get("authorization")
            .expect("expected SigV4 Authorization");
        assert!(auth.starts_with("AWS4-HMAC-SHA256 "));
        assert!(h.contains_key("x-amz-date"));
        assert!(h.contains_key("x-amz-content-sha256"));
    }

    // 2. Remote SafeTensors over gs:// with GCS Bearer auth
    srv.reset_counters();
    let gcs_rep = inspect_path(
        Path::new("gs://ml-bucket/weights.safetensors"),
        &InspectOptions::default(),
    )
    .unwrap();
    assert_eq!(gcs_rep.format, "safetensors");
    let gcs_hdrs = srv.recorded_headers();
    assert_eq!(gcs_hdrs.len(), 1);
    assert_eq!(
        gcs_hdrs[0].1.get("authorization").map(String::as_str),
        Some("Bearer ya29.test-gcs-token")
    );

    // 3. --offline strictly blocks s3:// and gs:// with zero HTTP requests
    srv.reset_counters();
    let off = InspectOptions {
        offline: true,
        ..Default::default()
    };
    assert!(
        inspect_path(Path::new("s3://mybucket/models/net.onnx"), &off)
            .unwrap_err()
            .contains("offline mode")
    );
    assert!(
        inspect_path(Path::new("gs://ml-bucket/weights.safetensors"), &off)
            .unwrap_err()
            .contains("offline mode")
    );
    assert_eq!(srv.requests_served(), 0);

    restore_env("AWS_ENDPOINT_URL", prev_ep);
    restore_env("AWS_ACCESS_KEY_ID", prev_ak);
    restore_env("AWS_SECRET_ACCESS_KEY", prev_sk);
    restore_env("AWS_REGION", prev_reg);
    restore_env("GCS_ENDPOINT", prev_gcs_ep);
    restore_env("GOOGLE_OAUTH_ACCESS_TOKEN", prev_gcs_tok);
}

fn build_multi_rg_wide_parquet_bytes() -> Vec<u8> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
        Field::new("heavy_text", DataType::Utf8, false),
    ]));
    let n = 20_000usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let scores: Vec<Option<f64>> = (0..n)
        .map(|i| {
            if i % 50 == 0 {
                None
            } else {
                Some((i % 100) as f64 * 0.5)
            }
        })
        .collect();
    // High-entropy unique strings so heavy_text takes most of the file bytes across row groups.
    let texts: Vec<String> = (0..n)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            format!(
                "doc_{i:06}_{h:016x}_{:016x}_{:016x}",
                h.rotate_left(17),
                h.rotate_right(11)
            )
        })
        .collect();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Float64Array::from(scores)),
            Arc::new(StringArray::from(texts)),
        ],
    )
    .unwrap();

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_size(2_000)
        .build();
    {
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    buf
}

#[test]
fn remote_parquet_slice_and_projected_stats() {
    let pq_bytes = build_multi_rg_wide_parquet_bytes();
    assert!(
        pq_bytes.len() > 250_000,
        "expected wide parquet >250 KB, got {}",
        pq_bytes.len()
    );

    let dir = tempdir().unwrap();
    let local_pq = dir.path().join("wide.parquet");
    std::fs::write(&local_pq, &pq_bytes).unwrap();

    let mut routes = HashMap::new();
    routes.insert("/wide.parquet".into(), pq_bytes.clone());
    let srv = MockHttpServer::start(routes, HashSet::new());
    let url = srv.url("/wide.parquet");

    // 1. Remote Parquet slice matches local slice exactly and fetches < half the file
    let local_slice =
        slice_tensor_or_table_with_opts(&local_pq, Some("id,score"), 5, false).unwrap();
    let remote_slice =
        slice_tensor_or_table_with_opts(Path::new(&url), Some("id,score"), 5, false).unwrap();
    assert_eq!(remote_slice, local_slice);
    assert!(
        srv.bytes_served() < (pq_bytes.len() as u64) / 2,
        "expected remote parquet slice < half file ({} vs {})",
        srv.bytes_served(),
        pq_bytes.len()
    );

    // 2. Remote projected Parquet stats matches local stats and fetches < half the file
    srv.reset_counters();
    let stats_opts = InspectOptions {
        with_stats: true,
        filter: Some("score".to_string()),
        max_elements: 2_000,
        ..Default::default()
    };
    let local_rep = inspect_path(&local_pq, &stats_opts).unwrap();
    let remote_rep = inspect_path(Path::new(&url), &stats_opts).unwrap();
    assert!(
        srv.bytes_served() < (pq_bytes.len() as u64) / 2,
        "expected remote parquet projected stats < half file ({} vs {})",
        srv.bytes_served(),
        pq_bytes.len()
    );
    match (&local_rep.payload, &remote_rep.payload) {
        (
            ArtifactPayload::Table { columns: lcols, .. },
            ArtifactPayload::Table {
                columns: rcols,
                metadata,
                ..
            },
        ) => {
            assert_eq!(rcols.len(), 1);
            assert_eq!(rcols[0].name, "score");
            assert_eq!(rcols[0].null_count, lcols[0].null_count);
            assert_eq!(
                rcols[0].stats.as_ref().unwrap().max,
                lcols[0].stats.as_ref().unwrap().max
            );
            assert_eq!(
                rcols[0].stats.as_ref().unwrap().min,
                lcols[0].stats.as_ref().unwrap().min
            );
            assert!(metadata.contains_key("remote_fetched"));
        }
        _ => panic!("expected Table payloads"),
    }
}

#[test]
fn remote_sharded_safetensors_single_tensor_slice_and_stats() {
    let vals_s1 = vec![1.0f32; 262_144]; // 1 MB
    let mut vals_s2 = vec![2.0f32; 262_144]; // 1 MB
    vals_s2[0] = 42.5;
    vals_s2[1] = -7.25;
    vals_s2[2] = 3.5;
    vals_s2[3] = 9.0;

    let shard1 = build_safetensors_bytes(&[("model.layer0.weight", vec![512, 512], vals_s1)]);
    let shard2 = build_safetensors_bytes(&[("model.layer1.weight", vec![512, 512], vals_s2)]);
    let index_json = serde_json::json!({
        "metadata": {"total_size": (shard1.len() + shard2.len()) as u64},
        "weight_map": {
            "model.layer0.weight": "model-00001-of-00002.safetensors",
            "model.layer1.weight": "model-00002-of-00002.safetensors"
        }
    })
    .to_string()
    .into_bytes();

    let mut routes = HashMap::new();
    routes.insert("/model-00001-of-00002.safetensors".into(), shard1);
    routes.insert("/model-00002-of-00002.safetensors".into(), shard2);
    routes.insert("/model.safetensors.index.json".into(), index_json);
    let srv = MockHttpServer::start(routes, HashSet::new());

    let idx_url = srv.url("/model.safetensors.index.json");

    // 1. Slice single tensor in shard 2: must NEVER fetch shard 1!
    let sliced =
        slice_tensor_or_table_with_opts(Path::new(&idx_url), Some("model.layer1.weight"), 4, false)
            .unwrap();
    assert!(sliced.contains("42.500000"), "got: {sliced}");
    assert!(sliced.contains("-7.250000"), "got: {sliced}");
    assert!(sliced.contains("3.500000"), "got: {sliced}");
    assert!(sliced.contains("9.000000"), "got: {sliced}");
    let paths_hit: Vec<String> = srv.recorded_headers().into_iter().map(|(p, _)| p).collect();
    assert!(
        !paths_hit.iter().any(|p| p.contains("00001")),
        "shard 1 should not have been fetched: {paths_hit:?}"
    );
    assert!(srv.bytes_served() < 128 * 1024);

    // 2. Remote sharded stats with --filter touches ONLY shard 2
    srv.reset_counters();
    let rep = inspect_path(
        Path::new(&idx_url),
        &InspectOptions {
            with_stats: true,
            filter: Some("*layer1*".to_string()),
            max_elements: 1024,
            ..Default::default()
        },
    )
    .unwrap();
    let paths_hit2: Vec<String> = srv.recorded_headers().into_iter().map(|(p, _)| p).collect();
    assert!(
        !paths_hit2.iter().any(|p| p.contains("00001")),
        "shard 1 should not have been fetched for layer1 stats: {paths_hit2:?}"
    );
    if let ArtifactPayload::TensorTree {
        tensors, metadata, ..
    } = &rep.payload
    {
        assert_eq!(tensors.len(), 1);
        let st = tensors[0].stats.as_ref().unwrap();
        assert_eq!(st.max, Some(42.5));
        assert_eq!(st.min, Some(-7.25));
        assert!(metadata.contains_key("remote_fetched"));
    } else {
        panic!("expected TensorTree");
    }
}

#[test]
fn remote_diff_values_and_filtered_auto_values() {
    let vals_a: Vec<f32> = (0..256).map(|i| (i as f32) * 0.05 - 6.0).collect();
    let vals_b: Vec<f32> = vals_a.iter().map(|&v| v + 0.01).collect();
    let st_a = build_safetensors_bytes(&[("w.weight", vec![16, 16], vals_a)]);
    let st_b = build_safetensors_bytes(&[("w.weight", vec![16, 16], vals_b)]);

    let dir = tempdir().unwrap();
    let local_b = dir.path().join("b.safetensors");
    std::fs::write(&local_b, &st_b).unwrap();

    let mut routes = HashMap::new();
    routes.insert("/a.safetensors".into(), st_a);
    let srv = MockHttpServer::start(routes, HashSet::new());
    let url_a = srv.url("/a.safetensors");

    // 1. Default remote diff without --values or --filter stays schema-only
    let schema_only = diff_paths(Path::new(&url_a), &local_b, &DiffOptions::default()).unwrap();
    assert!(schema_only.passed);
    assert!(schema_only.entries[0].max_abs.is_none());
    assert!(schema_only
        .notes
        .iter()
        .any(|n| n.contains("remote schema diff")));

    // 2. Explicit --values fetches bounded tensor values and computes MaxAbs, CosSim, SQNR, NormRatio
    let with_vals = diff_paths(
        Path::new(&url_a),
        &local_b,
        &DiffOptions {
            values: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(with_vals
        .notes
        .iter()
        .any(|n| n.contains("remote value diff")));
    let e = &with_vals.entries[0];
    assert!((e.max_abs.unwrap() - 0.01).abs() < 1e-5);
    assert!(e.cosine_sim.unwrap() > 0.9999);
    assert!(e.snr_db.unwrap() > 40.0);
    assert!((e.norm_ratio.unwrap() - 1.0).abs() < 0.01);

    // 3. --filter narrowing to <= 8 tensors auto-fetches values within budget
    let filtered_vals = diff_paths(
        Path::new(&url_a),
        &local_b,
        &DiffOptions {
            filter: Some("w.*".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(filtered_vals.entries[0].max_abs.is_some());
}
