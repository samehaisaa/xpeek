use half::f16;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use tempfile::tempdir;
use xpeek::diff::{diff_paths, DiffOptions, DiffSort};
use xpeek::formats::gguf_dequant::{
    decode_gguf_values, dequant_block_iq4_nl, dequant_block_iq4_xs, dequant_block_mxfp4,
    dequant_block_q2_k, dequant_block_q3_k, dequant_block_q4_0, dequant_block_q4_1,
    dequant_block_q4_k, dequant_block_q5_0, dequant_block_q5_1, dequant_block_q5_k,
    dequant_block_q6_k, dequant_block_q8_0, dequant_block_q8_k, e8m0_to_fp32_half,
    stats_gguf_tensor, supports_dequant, KVALUES_IQ4NL, KVALUES_MXFP4,
};
use xpeek::formats::{inspect_path, slice_tensor_or_table_with_opts, InspectOptions};
use xpeek::ir::ArtifactPayload;
use xpeek::render::{render_diff_with_opts, OutputMode, RenderOptions};

fn put_f16(dst: &mut [u8], v: f32) {
    dst[..2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
}

fn pack_k4_scales(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        out[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
        out[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
    }
    out
}

#[test]
fn gguf_legacy_blocks_bit_exact() {
    for dt in ["q4_0", "q4_1", "q5_0", "q5_1", "q8_0"] {
        assert!(supports_dequant(dt));
    }

    // 1. q4_0 (18 B): d = 0.5, qs[j] = low=(j%16), high=((15-j)%16)
    let mut b_q4_0 = [0u8; 18];
    put_f16(&mut b_q4_0[0..2], 0.5);
    for j in 0..16 {
        let lo = (j as u8) & 0x0F;
        let hi = (15 - j as u8) & 0x0F;
        b_q4_0[2 + j] = lo | (hi << 4);
    }
    let mut out32 = [0.0f32; 32];
    dequant_block_q4_0(&b_q4_0, &mut out32);
    for j in 0..16 {
        assert_eq!(out32[j], (j as i32 - 8) as f32 * 0.5);
        assert_eq!(out32[j + 16], ((15 - j as i32) - 8) as f32 * 0.5);
    }

    // 2. q4_1 (20 B): d = 0.25, m = -1.0
    let mut b_q4_1 = [0u8; 20];
    put_f16(&mut b_q4_1[0..2], 0.25);
    put_f16(&mut b_q4_1[2..4], -1.0);
    for j in 0..16 {
        b_q4_1[4 + j] = (j as u8) | (((j as u8 + 1) & 0x0F) << 4);
    }
    dequant_block_q4_1(&b_q4_1, &mut out32);
    for j in 0..16 {
        assert_eq!(out32[j], (j as f32) * 0.25 - 1.0);
        assert_eq!(out32[j + 16], (((j + 1) & 0x0F) as f32) * 0.25 - 1.0);
    }

    // 3. q5_0 (22 B): d = 0.5, qh has alternating bits (0xAAAAAAAA)
    let mut b_q5_0 = [0u8; 22];
    put_f16(&mut b_q5_0[0..2], 0.5);
    let qh: u32 = 0xAAAA_AAAA;
    b_q5_0[2..6].copy_from_slice(&qh.to_le_bytes());
    for j in 0..16 {
        b_q5_0[6 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    dequant_block_q5_0(&b_q5_0, &mut out32);
    for j in 0..16 {
        let hi0 = if ((qh >> j) & 1) != 0 { 16 } else { 0 };
        let hi1 = if ((qh >> (j + 16)) & 1) != 0 { 16 } else { 0 };
        assert_eq!(out32[j], ((j as i32 + hi0) - 16) as f32 * 0.5);
        assert_eq!(out32[j + 16], (((15 - j) as i32 + hi1) - 16) as f32 * 0.5);
    }

    // 4. q5_1 (24 B): d = 0.125, m = 2.0, qh = 0x5555_5555
    let mut b_q5_1 = [0u8; 24];
    put_f16(&mut b_q5_1[0..2], 0.125);
    put_f16(&mut b_q5_1[2..4], 2.0);
    let qh1: u32 = 0x5555_5555;
    b_q5_1[4..8].copy_from_slice(&qh1.to_le_bytes());
    for j in 0..16 {
        b_q5_1[8 + j] = ((j * 3) as u8 & 0x0F) | ((((j * 5) as u8) & 0x0F) << 4);
    }
    dequant_block_q5_1(&b_q5_1, &mut out32);
    for j in 0..16 {
        let hi0 = if ((qh1 >> j) & 1) != 0 { 16 } else { 0 };
        let hi1 = if ((qh1 >> (j + 16)) & 1) != 0 { 16 } else { 0 };
        let lo0 = (j * 3) & 0x0F;
        let lo1 = (j * 5) & 0x0F;
        assert_eq!(out32[j], ((lo0 + hi0) as f32) * 0.125 + 2.0);
        assert_eq!(out32[j + 16], ((lo1 + hi1) as f32) * 0.125 + 2.0);
    }

    // 5. q8_0 (34 B): d = 0.25, qs[j] = j as i8 - 16
    let mut b_q8_0 = [0u8; 34];
    put_f16(&mut b_q8_0[0..2], 0.25);
    for j in 0..32 {
        b_q8_0[2 + j] = (j as i8 - 16) as u8;
    }
    dequant_block_q8_0(&b_q8_0, &mut out32);
    for (j, &val) in out32.iter().enumerate() {
        assert_eq!(val, (j as i32 - 16) as f32 * 0.25);
    }
}

#[test]
fn gguf_k_quant_blocks_bit_exact() {
    for dt in ["q2_k", "q3_k", "q4_k", "q5_k", "q6_k"] {
        assert!(supports_dequant(dt));
    }
    let mut out = [0.0f32; 256];

    // 1. q2_k (84 B)
    let mut b_q2_k = [0u8; 84];
    for (is, slot) in b_q2_k.iter_mut().enumerate().take(16) {
        let sc = ((is % 7) + 1) as u8;
        let mn = (is % 5) as u8;
        *slot = sc | (mn << 4);
    }
    for i in 0..64 {
        // 4 two-bit values packed: shift 0->0, 2->1, 4->2, 6->3 (0b11_10_01_00 = 0xE4)
        b_q2_k[16 + i] = 0xE4;
    }
    put_f16(&mut b_q2_k[80..82], 0.5);
    put_f16(&mut b_q2_k[82..84], 0.25);
    dequant_block_q2_k(&b_q2_k, &mut out);
    // Check sub-block 0 (is=0, shift=0, q=0): dl=0.5*1, ml=0.25*0 -> 0.0
    assert_eq!(out[0], 0.0);
    // Check sub-block 2 (is=2, shift=2, q=1): sc=3, mn=2 -> 0.5*3*1 - 0.25*2 = 1.0
    assert_eq!(out[32], 1.0);
    // Check sub-block 7 (is=7, shift=6, q=3): sc=1, mn=2 -> 0.5*1*3 - 0.25*2 = 1.0
    assert_eq!(out[112], 1.0);
    // Check sub-block 15 (is=15, second chunk shift=6, q=3): sc=2, mn=0 -> 0.5*2*3 - 0 = 3.0
    assert_eq!(out[240], 3.0);

    // 2. q3_k (110 B)
    let mut b_q3_k = [0u8; 110];
    // Set hmask all bits = 0 for l < 16 (negative -4..-1) and all bits = 0xFF for l >= 16 (0..3)
    for slot in &mut b_q3_k[16..32] {
        *slot = 0xFF;
    }
    // Low 2 bits: 0b11_10_01_00 = 0xE4
    for i in 0..64 {
        b_q3_k[32 + i] = 0xE4;
    }
    // Pack 16 6-bit scales: s[is] = 32 + (is as i32 - 8) -> range 24..39
    let mut target_sc = [0u8; 16];
    for (is, slot) in target_sc.iter_mut().enumerate() {
        *slot = (32 + is as i32 - 8) as u8;
    }
    let mut raw_sc = [0u8; 12];
    for i in 0..4 {
        raw_sc[i] = (target_sc[i] & 0x0F) | ((target_sc[i + 8] & 0x0F) << 4);
        raw_sc[i + 4] = (target_sc[i + 4] & 0x0F) | ((target_sc[i + 12] & 0x0F) << 4);
        raw_sc[i + 8] = ((target_sc[i] >> 4) & 3)
            | (((target_sc[i + 4] >> 4) & 3) << 2)
            | (((target_sc[i + 8] >> 4) & 3) << 4)
            | (((target_sc[i + 12] >> 4) & 3) << 6);
    }
    b_q3_k[96..108].copy_from_slice(&raw_sc);
    put_f16(&mut b_q3_k[108..110], 0.25);
    dequant_block_q3_k(&b_q3_k, &mut out);
    // is=0: dl = 0.25 * (24 - 32) = -2.0; l=0 has hm=0, q2=0 -> qv = -4 -> -2.0 * -4 = 8.0
    assert_eq!(out[0], 8.0);
    // is=1: dl = 0.25 * (25 - 32) = -1.75; l=16 has hm=1, q2=0 -> qv = 0 -> 0.0
    assert_eq!(out[16], 0.0);
    // is=3: dl = 0.25 * (27 - 32) = -1.25; shift=2, q2=1, hm=1 -> qv=1 -> -1.25
    assert_eq!(out[48], -1.25);
    // is=15: dl = 0.25 * (39 - 32) = 1.75; shift=6, q2=3, hm=1 -> qv=3 -> 5.25
    assert_eq!(out[240], 5.25);

    // 3. q4_k (144 B)
    let mut b_q4_k = [0u8; 144];
    put_f16(&mut b_q4_k[0..2], 0.5);
    put_f16(&mut b_q4_k[2..4], 0.25);
    let sc4 = [1u8, 2, 3, 4, 20, 35, 50, 63]; // exercise j >= 4 high-2-bit packing (>15!)
    let mn4 = [0u8, 1, 2, 3, 18, 33, 48, 60];
    b_q4_k[4..16].copy_from_slice(&pack_k4_scales(&sc4, &mn4));
    for i in 0..128 {
        let lo = (i % 16) as u8;
        let hi = ((i + 3) % 16) as u8;
        b_q4_k[16 + i] = lo | (hi << 4);
    }
    dequant_block_q4_k(&b_q4_k, &mut out);
    // chunk 0 low (is=0, sc=1, mn=0): out[5] = (0.5*1)*5 - 0 = 2.5
    assert_eq!(out[5], 2.5);
    // chunk 0 high (is=1, sc=2, mn=1): out[32+5] = (0.5*2)*8 - (0.25*1) = 7.75
    assert_eq!(out[37], 7.75);
    // chunk 2 low (is=4, sc=20, mn=18): out[128+0] = (0.5*20)*0 - (0.25*18) = -4.5
    assert_eq!(out[128], -4.5);
    // chunk 3 high (is=7, sc=63, mn=60): i=96+2 -> lo=2, hi=5 -> out[224+2] = (0.5*63)*5 - (0.25*60) = 157.5 - 15.0 = 142.5
    assert_eq!(out[226], 142.5);

    // 4. q5_k (176 B)
    let mut b_q5_k = [0u8; 176];
    put_f16(&mut b_q5_k[0..2], 0.5);
    put_f16(&mut b_q5_k[2..4], 0.25);
    b_q5_k[4..16].copy_from_slice(&pack_k4_scales(&sc4, &mn4));
    // Set qh[0] = 0b1001_0001 (bit 0 -> chunk 0 low, bit 4 -> chunk 2 low, bit 7 -> chunk 3 high)
    b_q5_k[16] = 0b1001_0001;
    // Set qs[0] = 0x21 (lo=1, hi=2), qs[64] = 0x03 (lo=3), qs[96] = 0x40 (hi=4)
    b_q5_k[48] = 0x21;
    b_q5_k[48 + 64] = 0x03;
    b_q5_k[48 + 96] = 0x40;
    dequant_block_q5_k(&b_q5_k, &mut out);
    // chunk 0 low l=0 (is=0, sc=1, mn=0, q=1+16=17): 0.5*1*17 - 0 = 8.5
    assert_eq!(out[0], 8.5);
    // chunk 0 high l=0 (is=1, sc=2, mn=1, q=2+0=2): 0.5*2*2 - 0.25*1 = 1.75
    assert_eq!(out[32], 1.75);
    // chunk 2 low l=0 (is=4, sc=20, mn=18, q=3+16=19): 0.5*20*19 - 0.25*18 = 190 - 4.5 = 185.5
    assert_eq!(out[128], 185.5);
    // chunk 3 high l=0 (is=7, sc=63, mn=60, q=4+16=20): 0.5*63*20 - 0.25*60 = 630 - 15 = 615.0
    assert_eq!(out[224], 615.0);

    // 5. q6_k (210 B)
    let mut b_q6_k = [0u8; 210];
    // ql[0] = 0x35 (q1 low=5, q3 low=3), ql[32] = 0x42 (q2 low=2, q4 low=4)
    b_q6_k[0] = 0x35;
    b_q6_k[32] = 0x42;
    // qh[0] = 0b11_10_01_00 -> q1 hi=0, q2 hi=1 (16), q3 hi=2 (32), q4 hi=3 (48)
    b_q6_k[128] = 0b11_10_01_00;
    // scales[0..8]: [2, 1, -3, 1, 4, 1, -5, 1]
    b_q6_k[192] = 2u8;
    b_q6_k[194] = (-3i8) as u8;
    b_q6_k[196] = 4u8;
    b_q6_k[198] = (-5i8) as u8;
    put_f16(&mut b_q6_k[208..210], 0.5);
    dequant_block_q6_k(&b_q6_k, &mut out);
    // q1 = 5 - 32 = -27 -> 0.5 * 2 * -27 = -27.0
    assert_eq!(out[0], -27.0);
    // q2 = (2 + 16) - 32 = -14 -> 0.5 * -3 * -14 = 21.0
    assert_eq!(out[32], 21.0);
    // q3 = (3 + 32) - 32 = 3 -> 0.5 * 4 * 3 = 6.0
    assert_eq!(out[64], 6.0);
    // q4 = (4 + 48) - 32 = 20 -> 0.5 * -5 * 20 = -50.0
    assert_eq!(out[96], -50.0);

    // Verify decode_gguf_values and stats_gguf_tensor on multi-block q4_k
    let mut multi = Vec::new();
    for _ in 0..8 {
        multi.extend_from_slice(&b_q4_k);
    }
    let decoded = decode_gguf_values(&multi, "q4_k", 256 * 8, 6).unwrap();
    assert_eq!(decoded.len(), 6);
    assert_eq!(decoded[5], 2.5);
    let st = stats_gguf_tensor(&multi, "q4_k", 256 * 8, 512).unwrap();
    assert!(st.sampled);
    assert!(st.valid >= 512);
    assert_eq!(st.nan_count, 0);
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

struct RangeMockServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    bytes_served: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl RangeMockServer {
    fn start(routes: HashMap<String, Vec<u8>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let bytes_served = Arc::new(AtomicU64::new(0));
        let routes = Arc::new(routes);
        let stop_c = stop.clone();
        let bytes_c = bytes_served.clone();
        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("/");
                let mut range_hdr = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("range") {
                            range_hdr = Some(v.trim().to_string());
                        }
                    }
                }
                let Some(body) = routes.get(path) else {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    continue;
                };
                if let Some(spec) = range_hdr.as_deref().and_then(|s| s.strip_prefix("bytes=")) {
                    if let Some((s, e)) = spec.split_once('-') {
                        let start: u64 = s.parse().unwrap_or(0);
                        let total = body.len() as u64;
                        let end = e
                            .parse::<u64>()
                            .unwrap_or(total - 1)
                            .min(total.saturating_sub(1));
                        let slice = &body[start as usize..=end as usize];
                        bytes_c.fetch_add(slice.len() as u64, Ordering::Relaxed);
                        let _ = write!(
                            stream,
                            "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = stream.write_all(slice);
                        continue;
                    }
                }
                bytes_c.fetch_add(body.len() as u64, Ordering::Relaxed);
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(body);
            }
        });
        Self {
            addr,
            stop,
            bytes_served,
            handle: Some(handle),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    fn bytes_served(&self) -> u64 {
        self.bytes_served.load(Ordering::Relaxed)
    }
}

impl Drop for RangeMockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn gguf_local_stats_slice_and_remote_block_slice() {
    // Build a GGUF v3 file with two tensors:
    // 1. big_pad.weight [4096, 512] q8_0 at offset 0 (~2.2 MB)
    // 2. blk.0.attn_q.weight [256] q4_k at offset after big_pad (2.2 MB in, past initial 512 KB header fetch!)
    let pad_elems = 65_536u64; // 2048 q8_0 blocks * 34 B = 69_632 B -> let's make it 1.5 MB!
    let pad_blocks = 45_000usize; // 45_000 * 34 = 1_530_000 B (~1.53 MB)
    let pad_total_elems = (pad_blocks as u64) * 32;
    let pad_bytes = pad_blocks * 34;
    // Align second tensor offset to 32 bytes
    let t2_offset = (pad_bytes.div_ceil(32) * 32) as u64;

    let mut q4k_block = [0u8; 144];
    put_f16(&mut q4k_block[0..2], 0.5);
    put_f16(&mut q4k_block[2..4], 0.0);
    let sc = [2u8, 1, 1, 1, 1, 1, 1, 1];
    let mn = [0u8; 8];
    q4k_block[4..16].copy_from_slice(&pack_k4_scales(&sc, &mn));
    // First 4 low nibbles = 1, 2, 3, 4 -> with d=0.5, sc=2 -> d1=1.0 -> values 1.0, 2.0, 3.0, 4.0
    q4k_block[16] = 1;
    q4k_block[17] = 2;
    q4k_block[18] = 3;
    q4k_block[19] = 4;

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 kv pairs
    push_gguf_kv_str(&mut buf, "general.architecture", "llama");
    push_gguf_kv_u32(&mut buf, "general.alignment", 32);

    // Tensor 0: big_pad.weight [pad_total_elems] q8_0 (id=8)
    push_gguf_str(&mut buf, "big_pad.weight");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&pad_total_elems.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    // Tensor 1: blk.0.attn_q.weight [256] q4_k (id=12)
    push_gguf_str(&mut buf, "blk.0.attn_q.weight");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&256u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes());
    buf.extend_from_slice(&t2_offset.to_le_bytes());

    // Align header to 32 bytes
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    let data_offset = buf.len();
    // Write pad_blocks of q8_0 (scale = 0.25, qs = 1 -> all 0.25)
    let mut q8_blk = [1u8; 34];
    put_f16(&mut q8_blk[0..2], 0.25);
    for _ in 0..pad_blocks {
        buf.extend_from_slice(&q8_blk);
    }
    // Pad to t2_offset
    buf.resize(data_offset + t2_offset as usize, 0);
    buf.extend_from_slice(&q4k_block);
    assert!(buf.len() > 1_500_000);
    let _ = pad_elems;

    let dir = tempdir().unwrap();
    let local_gguf = dir.path().join("model.gguf");
    std::fs::write(&local_gguf, &buf).unwrap();

    // 1. Local stats + integrity check
    let rep = inspect_path(
        &local_gguf,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !rep.anomalies.iter().any(|a| a.code == "bad_offsets"),
        "anomalies: {:?}",
        rep.anomalies
    );
    if let ArtifactPayload::TensorTree { tensors, .. } = &rep.payload {
        let q = tensors
            .iter()
            .find(|t| t.name == "blk.0.attn_q.weight")
            .unwrap();
        let st = q.stats.as_ref().expect("expected dequantized GGUF stats");
        assert_eq!(st.min, Some(0.0));
        assert_eq!(st.max, Some(4.0));
    } else {
        panic!("expected TensorTree");
    }

    // 2. Local slice of q4_k tensor
    let local_slice =
        slice_tensor_or_table_with_opts(&local_gguf, Some("blk.0.attn_q.weight"), 4, false)
            .unwrap();
    assert!(local_slice.contains("1.000000"), "{local_slice}");
    assert!(local_slice.contains("2.000000"), "{local_slice}");
    assert!(local_slice.contains("3.000000"), "{local_slice}");
    assert!(local_slice.contains("4.000000"), "{local_slice}");

    // 3. Remote slice of q4_k tensor at offset >1.5 MB fetches only header + 144-byte block!
    let mut routes = HashMap::new();
    routes.insert("/model.gguf".to_string(), buf.clone());
    let srv = RangeMockServer::start(routes);
    let remote_url = srv.url("/model.gguf");
    let remote_slice = slice_tensor_or_table_with_opts(
        Path::new(&remote_url),
        Some("blk.0.attn_q.weight"),
        4,
        false,
    )
    .unwrap();
    assert!(remote_slice.contains("1.000000"), "{remote_slice}");
    assert!(remote_slice.contains("4.000000"), "{remote_slice}");
    assert!(
        srv.bytes_served() < 600_000,
        "expected remote GGUF slice to avoid full 1.53 MB download, got {}",
        srv.bytes_served()
    );
}

fn build_safetensors_f32(tensors: &[(&str, Vec<u64>, Vec<f32>)]) -> Vec<u8> {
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

/// Simple exact/near-exact single-block Q4_K encoder for 256 values (8 sub-blocks of 32).
fn encode_block_q4_k(vals: &[f32; 256]) -> [u8; 144] {
    let mut out = [0u8; 144];
    let mut sub_mins = [0.0f32; 8];
    let mut sub_scales = [0.0f32; 8];
    for sb in 0..8 {
        let slice = &vals[sb * 32..(sb + 1) * 32];
        let lo = slice.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let m = (-lo).max(0.0);
        let range = (hi + m).max(1e-6);
        sub_mins[sb] = m;
        sub_scales[sb] = range / 15.0;
    }
    let max_sc = sub_scales.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    let max_mn = sub_mins.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    let d = f16::from_f32(max_sc / 63.0).to_f32().max(1e-6);
    let dmin = f16::from_f32(max_mn / 63.0).to_f32().max(1e-6);
    put_f16(&mut out[0..2], d);
    put_f16(&mut out[2..4], dmin);

    let mut q_sc = [0u8; 8];
    let mut q_mn = [0u8; 8];
    for sb in 0..8 {
        q_sc[sb] = ((sub_scales[sb] / d).round().clamp(0.0, 63.0)) as u8;
        q_mn[sb] = ((sub_mins[sb] / dmin).round().clamp(0.0, 63.0)) as u8;
    }
    out[4..16].copy_from_slice(&pack_k4_scales(&q_sc, &q_mn));

    for chunk in 0..4 {
        let sb0 = chunk * 2;
        let sb1 = sb0 + 1;
        let d0 = d * (q_sc[sb0] as f32);
        let m0 = dmin * (q_mn[sb0] as f32);
        let d1 = d * (q_sc[sb1] as f32);
        let m1 = dmin * (q_mn[sb1] as f32);
        for l in 0..32 {
            let v0 = vals[sb0 * 32 + l];
            let v1 = vals[sb1 * 32 + l];
            let q0 = if d0 > 0.0 {
                ((v0 + m0) / d0).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let q1 = if d1 > 0.0 {
                ((v1 + m1) / d1).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            out[16 + chunk * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    out
}

/// Simple single-block Q6_K encoder for 256 values (16 sub-blocks of 16).
fn encode_block_q6_k(vals: &[f32; 256]) -> [u8; 210] {
    let mut out = [0u8; 210];
    let max_abs = vals
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let d = f16::from_f32(max_abs / (31.0 * 32.0)).to_f32().max(1e-6);
    put_f16(&mut out[208..210], d);

    let mut q_vals = [32u8; 256];
    let mut sc = [1i8; 16];
    for sb in 0..16 {
        let slice = &vals[sb * 16..(sb + 1) * 16];
        let sb_max = slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let s = ((sb_max / (31.0 * d)).ceil().clamp(1.0, 127.0)) as i8;
        sc[sb] = s;
        let step = d * (s as f32);
        for k in 0..16 {
            let q = ((slice[k] / step).round().clamp(-32.0, 31.0) as i32 + 32) as u8;
            q_vals[sb * 16 + k] = q;
        }
    }
    for i in 0..16 {
        out[192 + i] = sc[i] as u8;
    }

    for half_idx in 0..2 {
        let y_off = half_idx * 128;
        let ql_off = half_idx * 64;
        let qh_off = 128 + half_idx * 32;
        for l in 0..32 {
            let q1 = q_vals[y_off + l];
            let q2 = q_vals[y_off + l + 32];
            let q3 = q_vals[y_off + l + 64];
            let q4 = q_vals[y_off + l + 96];
            out[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
            out[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
            out[qh_off + l] = ((q1 >> 4) & 3)
                | (((q2 >> 4) & 3) << 2)
                | (((q3 >> 4) & 3) << 4)
                | (((q4 >> 4) & 3) << 6);
        }
    }
    out
}

/// Apply llama.cpp HF -> GGUF RoPE permutation: [n_heads, 2, head_dim/2, hidden] -> [n_heads, head_dim/2, 2, hidden].
fn permute_hf_to_gguf_rope(
    vals: &[f32],
    n_heads: usize,
    head_dim: usize,
    hidden: usize,
) -> Vec<f32> {
    let half_dim = head_dim / 2;
    let mut out = vec![0.0f32; vals.len()];
    for h in 0..n_heads {
        let base_row = h * head_dim;
        for k in 0..half_dim {
            let hf_first = (base_row + k) * hidden;
            let hf_second = (base_row + half_dim + k) * hidden;
            let gguf_even = (base_row + 2 * k) * hidden;
            let gguf_odd = (base_row + 2 * k + 1) * hidden;
            out[gguf_even..gguf_even + hidden].copy_from_slice(&vals[hf_first..hf_first + hidden]);
            out[gguf_odd..gguf_odd + hidden].copy_from_slice(&vals[hf_second..hf_second + hidden]);
        }
    }
    out
}

#[test]
fn safetensors_vs_gguf_aligned_diff_rope_sqnr_sort_and_group() {
    // 2 heads, head_dim = 4, hidden = 32 -> HF shape [8, 32] = 256 elems, GGUF shape [32, 8]
    let n_heads = 2usize;
    let head_dim = 4usize;
    let hidden = 32usize;

    // Distinct row patterns so RoPE unpermutation is strictly verified (wrong row order destroys cosine!).
    let mut q0_hf = [0.0f32; 256];
    let mut q1_hf = [0.0f32; 256];
    let mut down0_hf = [0.0f32; 256];
    let mut down1_hf = [0.0f32; 256];
    for row in 0..8 {
        let sign = if row % 4 < 2 { 1.0 } else { -1.0 };
        for col in 0..32 {
            let idx = row * 32 + col;
            q0_hf[idx] = sign * (0.2 + (row as f32) * 0.15 + ((col as f32) * 0.37).sin() * 0.5);
            q1_hf[idx] = q0_hf[idx] * 0.9;
            down0_hf[idx] = ((idx as f32) * 0.21).cos() * 0.8;
            down1_hf[idx] = ((idx as f32) * 0.31).sin() * 0.7;
        }
    }

    // GGUF side:
    // - blk.0.attn_q.weight: exact RoPE-permuted + Q4_K quantized q0_hf
    // - blk.1.attn_q.weight: RoPE-permuted + deliberately degraded q1_hf so it ranks worst under --sort cos!
    // - blk.0.ffn_down.weight / blk.1.ffn_down.weight: Q6_K quantized
    let q0_perm: [f32; 256] = permute_hf_to_gguf_rope(&q0_hf, n_heads, head_dim, hidden)
        .try_into()
        .unwrap();
    let mut q1_noisy = q1_hf;
    for (i, v) in q1_noisy.iter_mut().enumerate() {
        if i % 3 == 0 {
            *v = -(*v) * 0.8;
        }
    }
    let q1_perm: [f32; 256] = permute_hf_to_gguf_rope(&q1_noisy, n_heads, head_dim, hidden)
        .try_into()
        .unwrap();

    let blk_q0 = encode_block_q4_k(&q0_perm);
    let blk_q1 = encode_block_q4_k(&q1_perm);
    let blk_d0 = encode_block_q6_k(&down0_hf);
    let blk_d1 = encode_block_q6_k(&down1_hf);

    let st_bytes = build_safetensors_f32(&[
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![8, 32],
            q0_hf.to_vec(),
        ),
        (
            "model.layers.1.self_attn.q_proj.weight",
            vec![8, 32],
            q1_hf.to_vec(),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            vec![8, 32],
            down0_hf.to_vec(),
        ),
        (
            "model.layers.1.mlp.down_proj.weight",
            vec![8, 32],
            down1_hf.to_vec(),
        ),
    ]);

    // Build GGUF v3 file with llama architecture + head_count = 2
    let mut gguf = Vec::new();
    gguf.extend_from_slice(b"GGUF");
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&4u64.to_le_bytes()); // 4 tensors
    gguf.extend_from_slice(&3u64.to_le_bytes()); // 3 kv pairs
    push_gguf_kv_str(&mut gguf, "general.architecture", "llama");
    push_gguf_kv_u32(&mut gguf, "llama.attention.head_count", 2);
    push_gguf_kv_u32(&mut gguf, "general.alignment", 32);

    let off0 = 0u64;
    let off1 = (144usize.div_ceil(32) * 32) as u64;
    let off2 = off1 + (144usize.div_ceil(32) * 32) as u64;
    let off3 = off2 + (210usize.div_ceil(32) * 32) as u64;

    for (name, tid, off) in [
        ("blk.0.attn_q.weight", 12u32, off0),
        ("blk.1.attn_q.weight", 12u32, off1),
        ("blk.0.ffn_down.weight", 14u32, off2),
        ("blk.1.ffn_down.weight", 14u32, off3),
    ] {
        push_gguf_str(&mut gguf, name);
        gguf.extend_from_slice(&2u32.to_le_bytes());
        gguf.extend_from_slice(&32u64.to_le_bytes()); // ne[0] = hidden (innermost)
        gguf.extend_from_slice(&8u64.to_le_bytes()); // ne[1] = out_dim
        gguf.extend_from_slice(&tid.to_le_bytes());
        gguf.extend_from_slice(&off.to_le_bytes());
    }
    while gguf.len() % 32 != 0 {
        gguf.push(0);
    }
    let data_offset = gguf.len();
    gguf.extend_from_slice(&blk_q0);
    gguf.resize(data_offset + off1 as usize, 0);
    gguf.extend_from_slice(&blk_q1);
    gguf.resize(data_offset + off2 as usize, 0);
    gguf.extend_from_slice(&blk_d0);
    gguf.resize(data_offset + off3 as usize, 0);
    gguf.extend_from_slice(&blk_d1);

    let dir = tempdir().unwrap();
    let st_path = dir.path().join("model.safetensors");
    let gguf_path = dir.path().join("model-Q4_K_M.gguf");
    std::fs::write(&st_path, &st_bytes).unwrap();
    std::fs::write(&gguf_path, &gguf).unwrap();

    // 1. Diff SafeTensors vs GGUF sorted by cosine (worst first)
    let rep = diff_paths(
        &st_path,
        &gguf_path,
        &DiffOptions {
            sort: DiffSort::Cos,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep.added.is_empty(), "added: {:?}", rep.added);
    assert!(rep.removed.is_empty(), "removed: {:?}", rep.removed);
    assert_eq!(rep.entries.len(), 4);
    assert!(
        rep.notes
            .iter()
            .any(|n| n.contains("unpermuted GGUF RoPE Q/K layout")),
        "notes: {:?}",
        rep.notes
    );
    // Degraded layer 1 q_proj must rank #1 under --sort cos!
    assert_eq!(
        rep.entries[0].name,
        "model.layers.1.self_attn.q_proj.weight"
    );

    // Clean layer 0 q_proj must have cos > 0.99 and strong positive SQNR dB after RoPE unpermutation!
    let q0_entry = rep
        .entries
        .iter()
        .find(|e| e.name == "model.layers.0.self_attn.q_proj.weight")
        .unwrap();
    assert_eq!(q0_entry.shape_a, Some(vec![8, 32]));
    assert_eq!(q0_entry.shape_b, Some(vec![8, 32]));
    assert!(
        q0_entry.cosine_sim.unwrap() > 0.99,
        "expected cos > 0.99 after RoPE unpermutation, got {:?}",
        q0_entry.cosine_sim
    );
    assert!(
        q0_entry.snr_db.unwrap() > 15.0,
        "expected SQNR > 15 dB for Q4_K, got {:?}",
        q0_entry.snr_db
    );
    assert!(q0_entry.norm_ratio.unwrap() > 0.9 && q0_entry.norm_ratio.unwrap() < 1.1);

    // Q6_K down_proj should have even higher SQNR (> 25 dB) and cos > 0.999
    let d0_entry = rep
        .entries
        .iter()
        .find(|e| e.name == "model.layers.0.mlp.down_proj.weight")
        .unwrap();
    assert!(
        d0_entry.cosine_sim.unwrap() > 0.999,
        "got {:?}",
        d0_entry.cosine_sim
    );
    assert!(d0_entry.snr_db.unwrap() > 25.0, "got {:?}", d0_entry.snr_db);

    // 2. Render grouped diff in Human, Agent, and JSON modes
    let grouped_human = render_diff_with_opts(
        &rep,
        OutputMode::Human,
        RenderOptions {
            color: false,
            group: true,
            limit: 40,
        },
    );
    assert!(
        grouped_human.contains("model.layers.[0..1].self_attn.q_proj.weight"),
        "{grouped_human}"
    );
    assert!(
        grouped_human.contains("model.layers.[0..1].mlp.down_proj.weight"),
        "{grouped_human}"
    );
    assert!(grouped_human.contains("WorstSNR"), "{grouped_human}");

    let grouped_agent = render_diff_with_opts(
        &rep,
        OutputMode::Agent,
        RenderOptions {
            color: false,
            group: true,
            limit: 40,
        },
    );
    assert!(grouped_agent.contains("diff_groups:"), "{grouped_agent}");
    assert!(grouped_agent.contains("worst_snr_db:"), "{grouped_agent}");

    let grouped_json = render_diff_with_opts(
        &rep,
        OutputMode::Json,
        RenderOptions {
            color: false,
            group: true,
            limit: 40,
        },
    );
    let parsed_json: serde_json::Value = serde_json::from_str(&grouped_json).unwrap();
    assert_eq!(parsed_json["groups"].as_array().unwrap().len(), 2);

    // Verify RoPE permutation architecture table: Llama/Mistral permute (NORM), Qwen2/3/Gemma/Phi3 do not (NEOX).
    assert!(xpeek::formats::name_align::arch_uses_rope_qk_permute(Some(
        "llama"
    )));
    assert!(xpeek::formats::name_align::arch_uses_rope_qk_permute(Some(
        "mistral"
    )));
    assert!(!xpeek::formats::name_align::arch_uses_rope_qk_permute(
        Some("qwen2")
    ));
    assert!(!xpeek::formats::name_align::arch_uses_rope_qk_permute(
        Some("qwen3")
    ));
    assert!(!xpeek::formats::name_align::arch_uses_rope_qk_permute(
        Some("gemma2")
    ));
    assert!(!xpeek::formats::name_align::arch_uses_rope_qk_permute(
        Some("phi3")
    ));
}

#[test]
fn gguf_q8_k_iq4_nl_iq4_xs_bit_exact_and_chat_template_diff_plus_sharded_dir_and_drift_curve() {
    for dt in ["q8_k", "iq4_nl", "iq4_xs"] {
        assert!(supports_dequant(dt));
    }

    // 1. q8_k (292 B): f32 d = 0.25, qs[j] = (j % 64) as i8 - 32
    let mut b_q8_k = [0u8; 292];
    b_q8_k[0..4].copy_from_slice(&0.25f32.to_le_bytes());
    for (j, slot) in b_q8_k[4..260].iter_mut().enumerate() {
        *slot = ((j % 64) as i8 - 32) as u8;
    }
    let mut out256 = [0.0f32; 256];
    dequant_block_q8_k(&b_q8_k, &mut out256);
    assert_eq!(out256[0], -8.0);
    assert_eq!(out256[32], 0.0);
    assert_eq!(out256[63], 7.75);

    // 2. iq4_nl (18 B): f16 d = 0.5, qs[j] = lo=j, hi=15-j
    let mut b_iq4_nl = [0u8; 18];
    put_f16(&mut b_iq4_nl[0..2], 0.5);
    for j in 0..16 {
        b_iq4_nl[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let mut out32 = [0.0f32; 32];
    dequant_block_iq4_nl(&b_iq4_nl, &mut out32);
    for j in 0..16 {
        assert_eq!(out32[j], 0.5 * (KVALUES_IQ4NL[j] as f32));
        assert_eq!(out32[j + 16], 0.5 * (KVALUES_IQ4NL[15 - j] as f32));
    }

    // 3. iq4_xs (136 B): f16 d = 0.25, 8 6-bit scales exercising both scales_l nibbles and scales_h bits
    let mut b_iq4_xs = [0u8; 136];
    put_f16(&mut b_iq4_xs[0..2], 0.25);
    let ls: [u8; 8] = [34, 30, 40, 20, 48, 16, 60, 4]; // ls - 32 = [2, -2, 8, -12, 16, -16, 28, -28]
    let mut sh = 0u16;
    let mut sl = [0u8; 4];
    for (ib, &sc_val) in ls.iter().enumerate() {
        sl[ib / 2] |= (sc_val & 0x0F) << (4 * (ib % 2));
        sh |= (((sc_val >> 4) & 3) as u16) << (2 * ib);
    }
    b_iq4_xs[2..4].copy_from_slice(&sh.to_le_bytes());
    b_iq4_xs[4..8].copy_from_slice(&sl);
    b_iq4_xs[8] = 0xF0;
    b_iq4_xs[8 + 7 * 16] = 0x81;
    dequant_block_iq4_xs(&b_iq4_xs, &mut out256);
    assert_eq!(out256[0], 0.5 * (KVALUES_IQ4NL[0] as f32));
    assert_eq!(out256[16], 0.5 * (KVALUES_IQ4NL[15] as f32));
    assert_eq!(out256[7 * 32], -7.0 * (KVALUES_IQ4NL[1] as f32));
    assert_eq!(out256[7 * 32 + 16], -7.0 * (KVALUES_IQ4NL[8] as f32));

    // 4. Local sharded SafeTensors directory diff against GGUF (4 layers -> Depth drift curve)
    //    + GGUF vs GGUF chat_template & special token ID diff notes!
    let dir = tempdir().unwrap();
    let hf_dir = dir.path().join("hf_sharded");
    std::fs::create_dir_all(&hf_dir).unwrap();

    let mut shard1_tensors = Vec::new();
    let mut shard2_tensors = Vec::new();
    let mut weight_map = serde_json::Map::new();
    let mut layer_vals = Vec::new();
    for l in 0..4usize {
        let vals: Vec<f32> = (0..32)
            .map(|i| ((l * 32 + i) as f32 * 0.13).sin() * 0.8 + 0.1)
            .collect();
        let name = format!("model.layers.{l}.mlp.down_proj.weight");
        if l < 2 {
            shard1_tensors.push((name.clone(), vec![4u64, 8u64], vals.clone()));
            weight_map.insert(name, serde_json::json!("model-00001-of-00002.safetensors"));
        } else {
            shard2_tensors.push((name.clone(), vec![4u64, 8u64], vals.clone()));
            weight_map.insert(name, serde_json::json!("model-00002-of-00002.safetensors"));
        }
        layer_vals.push(vals);
    }
    let s1_refs: Vec<(&str, Vec<u64>, Vec<f32>)> = shard1_tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
        .collect();
    let s2_refs: Vec<(&str, Vec<u64>, Vec<f32>)> = shard2_tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
        .collect();
    std::fs::write(
        hf_dir.join("model-00001-of-00002.safetensors"),
        build_safetensors_f32(&s1_refs),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("model-00002-of-00002.safetensors"),
        build_safetensors_f32(&s2_refs),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();

    let build_mini_gguf = |tpl: &str, eos: u32, extra_noise: f32| -> Vec<u8> {
        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.extend_from_slice(&3u32.to_le_bytes());
        g.extend_from_slice(&4u64.to_le_bytes());
        g.extend_from_slice(&7u64.to_le_bytes());
        push_gguf_kv_str(&mut g, "general.architecture", "llama");
        push_gguf_kv_u32(&mut g, "llama.block_count", 4);
        push_gguf_kv_u32(&mut g, "llama.embedding_length", 8);
        push_gguf_kv_u32(&mut g, "llama.attention.head_count", 2);
        push_gguf_kv_str(&mut g, "tokenizer.chat_template", tpl);
        push_gguf_kv_u32(&mut g, "tokenizer.ggml.bos_token_id", 1);
        push_gguf_kv_u32(&mut g, "tokenizer.ggml.eos_token_id", eos);
        for l in 0..4u64 {
            push_gguf_str(&mut g, &format!("blk.{l}.ffn_down.weight"));
            g.extend_from_slice(&2u32.to_le_bytes());
            g.extend_from_slice(&8u64.to_le_bytes());
            g.extend_from_slice(&4u64.to_le_bytes());
            g.extend_from_slice(&0u32.to_le_bytes()); // f32
            g.extend_from_slice(&(l * 128).to_le_bytes());
        }
        while g.len() % 32 != 0 {
            g.push(0);
        }
        for (l, vals) in layer_vals.iter().enumerate() {
            for (i, &v) in vals.iter().enumerate() {
                let delta = if l == 3 && i % 2 == 0 {
                    0.25 + extra_noise
                } else {
                    0.01 * (l as f32 + 1.0)
                };
                g.extend_from_slice(&(v + delta).to_le_bytes());
            }
        }
        g
    };

    let gguf_a = dir.path().join("v1.gguf");
    let gguf_b = dir.path().join("v2.gguf");
    std::fs::write(
        &gguf_a,
        build_mini_gguf(
            "{% for m in messages %}<think>{{ m.content }}</think>{% endfor %}",
            2,
            0.0,
        ),
    )
    .unwrap();
    std::fs::write(
        &gguf_b,
        build_mini_gguf(
            "{% for m in messages %}{{ tools }}{{ m.content }}{% endfor %}",
            9,
            0.05,
        ),
    )
    .unwrap();

    let rep_g = inspect_path(&gguf_a, &InspectOptions::default()).unwrap();
    let ms = rep_g.model_summary.as_ref().unwrap();
    assert!((ms.effective_bpw.unwrap() - 32.0).abs() < 1e-6);
    let ct = ms.chat_template_summary.as_ref().unwrap();
    assert!(ct.contains("jinja"), "{ct}");
    assert!(ct.contains("think"), "{ct}");
    assert!(ct.contains("bos=1 eos=2"), "{ct}");

    let sharded_diff = diff_paths(
        &hf_dir,
        &gguf_a,
        &DiffOptions {
            limit: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sharded_diff.entries.len(), 4);
    assert!(sharded_diff.added.is_empty());
    assert!(sharded_diff.removed.is_empty());
    let grouped = render_diff_with_opts(
        &sharded_diff,
        OutputMode::Human,
        RenderOptions {
            color: false,
            group: true,
            limit: 40,
        },
    );
    assert!(grouped.contains("Depth"), "{grouped}");
    assert!(
        grouped.contains("model.layers.[0..3].mlp.down_proj.weight"),
        "{grouped}"
    );
    let grouped_agent = render_diff_with_opts(
        &sharded_diff,
        OutputMode::Agent,
        RenderOptions {
            color: false,
            group: true,
            limit: 40,
        },
    );
    assert!(grouped_agent.contains("depth:"), "{grouped_agent}");
    assert!(
        grouped_agent.contains("worst_layer: model.layers.3.mlp.down_proj.weight"),
        "{grouped_agent}"
    );

    let gguf_diff = diff_paths(&gguf_a, &gguf_b, &DiffOptions::default()).unwrap();
    assert!(
        gguf_diff
            .notes
            .iter()
            .any(|n| n.contains("chat_template changed")),
        "notes: {:?}",
        gguf_diff.notes
    );
    assert!(
        gguf_diff
            .notes
            .iter()
            .any(|n| n.contains("special token IDs changed")),
        "notes: {:?}",
        gguf_diff.notes
    );
}

#[test]
fn gguf_mxfp4_and_f8_e4m3_bit_exact_plus_hf_vs_gguf_chat_template_diff() {
    assert!(supports_dequant("mxfp4"));
    assert!(supports_dequant("f8_e4m3"));

    // 1. E8M0 scale helper matches llama.cpp ggml_e8m0_to_fp32_half across subnormals & normals.
    assert_eq!(e8m0_to_fp32_half(0).to_bits(), 0x0020_0000);
    assert_eq!(e8m0_to_fp32_half(1).to_bits(), 0x0040_0000);
    assert_eq!(e8m0_to_fp32_half(2), f32::MIN_POSITIVE);
    assert_eq!(e8m0_to_fp32_half(127), 0.5);
    assert_eq!(e8m0_to_fp32_half(128), 1.0);
    assert_eq!(e8m0_to_fp32_half(129), 2.0);
    assert!(e8m0_to_fp32_half(255).is_finite());

    // 2. MXFP4 17-byte block: e=127 (d=0.5), packed low/high split-half nibbles covering all 16 codes.
    let mut b_mx = [0u8; 17];
    b_mx[0] = 127;
    for j in 0..16 {
        b_mx[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let mut out32 = [0.0f32; 32];
    dequant_block_mxfp4(&b_mx, &mut out32);
    for j in 0..16 {
        assert_eq!(out32[j], (KVALUES_MXFP4[j] as f32) * 0.5);
        assert_eq!(out32[j + 16], (KVALUES_MXFP4[15 - j] as f32) * 0.5);
    }
    // Check explicit OCP E2M1 grid values at e=127 (scale = 1.0): 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, ..., -6
    assert_eq!(out32[1], 0.5);
    assert_eq!(out32[7], 6.0);
    assert_eq!(out32[15], -6.0);
    assert_eq!(out32[16], -6.0);

    // 3. Build a real GGUF v3 file with MXFP4 (id=39), NVFP4 (id=40), and F8_E4M3 (id=43) tensors.
    let dir = tempdir().unwrap();
    let gguf_path = dir.path().join("frontier.gguf");
    let mut g = Vec::new();
    g.extend_from_slice(b"GGUF");
    g.extend_from_slice(&3u32.to_le_bytes());
    g.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
    g.extend_from_slice(&6u64.to_le_bytes()); // 6 kv
    push_gguf_kv_str(&mut g, "general.architecture", "llama");
    push_gguf_kv_u32(&mut g, "llama.block_count", 2);
    push_gguf_kv_u32(&mut g, "llama.embedding_length", 32);
    push_gguf_kv_u32(&mut g, "llama.attention.head_count", 2);
    push_gguf_kv_u32(&mut g, "tokenizer.ggml.bos_token_id", 128000);
    push_gguf_kv_u32(&mut g, "tokenizer.ggml.eos_token_id", 128009);

    // Tensor 0: mxfp4 [32] at offset 0 (17 bytes, padded to 32)
    push_gguf_str(&mut g, "blk.0.ffn_down.weight");
    g.extend_from_slice(&1u32.to_le_bytes());
    g.extend_from_slice(&32u64.to_le_bytes());
    g.extend_from_slice(&39u32.to_le_bytes());
    g.extend_from_slice(&0u64.to_le_bytes());

    // Tensor 1: nvfp4 [64] at offset 32 (36 bytes, padded to 64)
    push_gguf_str(&mut g, "blk.0.ffn_up.weight");
    g.extend_from_slice(&1u32.to_le_bytes());
    g.extend_from_slice(&64u64.to_le_bytes());
    g.extend_from_slice(&40u32.to_le_bytes());
    g.extend_from_slice(&32u64.to_le_bytes());

    // Tensor 2: f8_e4m3 [4] at offset 96 (4 bytes)
    push_gguf_str(&mut g, "blk.0.attn_norm.weight");
    g.extend_from_slice(&1u32.to_le_bytes());
    g.extend_from_slice(&4u64.to_le_bytes());
    g.extend_from_slice(&43u32.to_le_bytes());
    g.extend_from_slice(&96u64.to_le_bytes());

    while g.len() % 32 != 0 {
        g.push(0);
    }
    let data_start = g.len();
    g.resize(data_start + 128, 0);
    g[data_start..data_start + 17].copy_from_slice(&b_mx);
    // f8_e4m3: 0x00=0.0, 0x38=1.0, 0x40=2.0, 0xC0=-2.0
    g[data_start + 96..data_start + 100].copy_from_slice(&[0x00, 0x38, 0x40, 0xC0]);
    std::fs::write(&gguf_path, &g).unwrap();

    let rep = inspect_path(
        &gguf_path,
        &InspectOptions {
            with_stats: true,
            verify_integrity: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.exit_code(), 0);
    if let ArtifactPayload::TensorTree { tensors, .. } = &rep.payload {
        let t_mx = tensors
            .iter()
            .find(|t| t.name == "blk.0.ffn_down.weight")
            .unwrap();
        assert_eq!(t_mx.dtype, "mxfp4");
        assert_eq!(t_mx.nbytes, 17);
        let st_mx = t_mx.stats.as_ref().expect("mxfp4 stats");
        assert_eq!(st_mx.min, Some(-6.0));
        assert_eq!(st_mx.max, Some(6.0));

        let t_nv = tensors
            .iter()
            .find(|t| t.name == "blk.0.ffn_up.weight")
            .unwrap();
        assert_eq!(t_nv.dtype, "nvfp4");
        assert_eq!(t_nv.nbytes, 36);

        let t_fp8 = tensors
            .iter()
            .find(|t| t.name == "blk.0.attn_norm.weight")
            .unwrap();
        assert_eq!(t_fp8.dtype, "f8_e4m3");
        assert_eq!(t_fp8.nbytes, 4);
        let st_fp8 = t_fp8.stats.as_ref().expect("f8_e4m3 stats");
        assert_eq!(st_fp8.min, Some(-2.0));
        assert_eq!(st_fp8.max, Some(2.0));
    } else {
        panic!("expected TensorTree");
    }

    let sliced_mx =
        slice_tensor_or_table_with_opts(&gguf_path, Some("blk.0.ffn_down.weight"), 8, true)
            .unwrap();
    assert!(sliced_mx.contains("mxfp4"), "{sliced_mx}");
    assert!(sliced_mx.contains("6.000000"), "{sliced_mx}");

    let sliced_fp8 =
        slice_tensor_or_table_with_opts(&gguf_path, Some("blk.0.attn_norm.weight"), 4, true)
            .unwrap();
    assert!(sliced_fp8.contains("-2.000000"), "{sliced_fp8}");

    // 4. HF SafeTensors (tokenizer_config.json + config.json) vs GGUF chat-template & multi-EOS diff!
    let hf_dir = dir.path().join("hf_model");
    std::fs::create_dir_all(&hf_dir).unwrap();
    let tpl_same = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let hf_vals: Vec<f32> = out32.to_vec();
    std::fs::write(
        hf_dir.join("model.safetensors"),
        build_safetensors_f32(&[("model.layers.0.mlp.down_proj.weight", vec![32], hf_vals)]),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("config.json"),
        serde_json::json!({
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "bos_token_id": 128000,
            "eos_token_id": [128001, 128008, 128009]
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("tokenizer_config.json"),
        serde_json::json!({ "chat_template": tpl_same }).to_string(),
    )
    .unwrap();

    // Build a matching GGUF with identical template and scalar EOS 128009 (contained in HF array).
    let gguf_match = dir.path().join("match.gguf");
    let mut gm = Vec::new();
    gm.extend_from_slice(b"GGUF");
    gm.extend_from_slice(&3u32.to_le_bytes());
    gm.extend_from_slice(&1u64.to_le_bytes());
    gm.extend_from_slice(&7u64.to_le_bytes());
    push_gguf_kv_str(&mut gm, "general.architecture", "llama");
    push_gguf_kv_u32(&mut gm, "llama.block_count", 2);
    push_gguf_kv_u32(&mut gm, "llama.embedding_length", 32);
    push_gguf_kv_u32(&mut gm, "llama.attention.head_count", 2);
    push_gguf_kv_str(&mut gm, "tokenizer.chat_template", tpl_same);
    push_gguf_kv_u32(&mut gm, "tokenizer.ggml.bos_token_id", 128000);
    push_gguf_kv_u32(&mut gm, "tokenizer.ggml.eos_token_id", 128009);
    push_gguf_str(&mut gm, "blk.0.ffn_down.weight");
    gm.extend_from_slice(&1u32.to_le_bytes());
    gm.extend_from_slice(&32u64.to_le_bytes());
    gm.extend_from_slice(&39u32.to_le_bytes());
    gm.extend_from_slice(&0u64.to_le_bytes());
    while gm.len() % 32 != 0 {
        gm.push(0);
    }
    gm.extend_from_slice(&b_mx);
    std::fs::write(&gguf_match, &gm).unwrap();

    let diff_same = diff_paths(&hf_dir, &gguf_match, &DiffOptions::default()).unwrap();
    assert!(
        diff_same
            .notes
            .iter()
            .any(|n| n.contains("chat_template identical")),
        "notes: {:?}",
        diff_same.notes
    );
    assert!(
        !diff_same
            .notes
            .iter()
            .any(|n| n.contains("special token IDs changed")),
        "multi-EOS match should not false-alarm: {:?}",
        diff_same.notes
    );
    // MXFP4 values match F32 reference bit-for-bit!
    let entry = &diff_same.entries[0];
    assert_eq!(entry.max_abs, Some(0.0));
    assert!(entry.cosine_sim.unwrap() > 0.999999);

    // Override HF template via sibling `chat_template.jinja` -> must now flag template changed!
    std::fs::write(
        hf_dir.join("chat_template.jinja"),
        "{% for m in messages %}<think>{{ m.content }}</think>{% endfor %}",
    )
    .unwrap();
    let diff_changed = diff_paths(&hf_dir, &gguf_match, &DiffOptions::default()).unwrap();
    assert!(
        diff_changed
            .notes
            .iter()
            .any(|n| n.contains("chat_template changed")),
        "notes: {:?}",
        diff_changed.notes
    );
}
