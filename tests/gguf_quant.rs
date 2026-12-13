use half::f16;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use tempfile::tempdir;
use xpeek::formats::gguf_dequant::{
    decode_gguf_values, dequant_block_q2_k, dequant_block_q3_k, dequant_block_q4_0,
    dequant_block_q4_1, dequant_block_q4_k, dequant_block_q5_0, dequant_block_q5_1,
    dequant_block_q5_k, dequant_block_q6_k, dequant_block_q8_0, stats_gguf_tensor,
    supports_dequant,
};
use xpeek::formats::{inspect_path, slice_tensor_or_table_with_opts, InspectOptions};
use xpeek::ir::ArtifactPayload;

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
