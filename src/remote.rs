use crate::formats::columnar::{
    inspect_parquet_footer_bytes, slice_parquet_reader, stats_parquet_reader,
};
use crate::formats::gguf::{
    extract_gguf_arch_meta_with_arrays, inspect_bytes as inspect_gguf_bytes,
    load_for_diff_bytes as load_gguf_diff_bytes, parse_gguf_header, GgufArchMeta,
};
use crate::formats::gguf_dequant::{decode_gguf_values, supports_dequant as supports_gguf_dequant};
use crate::formats::name_align::canonical_tensor_name;
use crate::formats::numpy::{inspect_npy_header_bytes, load_npy_header_for_diff, parse_npy_header};
use crate::formats::onnx::{
    inspect_stream as inspect_onnx_stream, load_for_diff_stream as load_onnx_diff_stream,
};
use crate::formats::pickle::is_complete_pickle_prefix;
use crate::formats::pytorch::{inspect_pickle_bytes, load_pickle_bytes_for_diff};
use crate::formats::safetensors::{
    build_report_from_header, inspect_index_str, parse_header, ParsedHeader, RawTensorMeta,
};
use crate::formats::{InspectOptions, NamedTensorData};
use crate::ir::{
    human_bytes, Anomaly, ArtifactPayload, DirEntrySummary, InspectReport, TensorInfo,
};
use crate::sigv4::{self, AwsCreds};
use crate::stats::{
    decode_values_from_raw_bytes, detect_numeric_anomalies, dtype_byte_size, stats_from_raw_bytes,
};
use bytes::Bytes;
use flate2::read::DeflateDecoder;
use globset::Glob;
use parquet::errors::ParquetError;
use parquet::file::reader::{ChunkReader, Length};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

const DEFAULT_REMOTE_BUDGET_MB: u64 = 24;
const MAX_SINGLE_HEADER_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SHARDS_CONCURRENT_PEEK: usize = 64;
const SHARD_BATCH_SIZE: usize = 16;
const RANGE_READER_PAGE_SIZE: u64 = 65_536;
const RANGE_READER_CACHE_PAGES: usize = 16;

pub fn is_remote_str(s: &str) -> bool {
    s.starts_with("hf://")
        || s.starts_with("https://")
        || s.starts_with("http://")
        || s.starts_with("s3://")
        || s.starts_with("gs://")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteKind {
    Safetensors,
    SafetensorsIndex,
    Gguf,
    PyTorch,
    Parquet,
    Npy,
    Onnx,
}

#[derive(Debug, Clone)]
enum RemoteAuth {
    None,
    BearerHf,
    BearerGcs,
    AwsSigV4(AwsCreds),
}

#[derive(Debug, Clone)]
enum ResolvedTarget {
    File {
        url: String,
        display: String,
        kind: Option<RemoteKind>,
        auth: RemoteAuth,
    },
    HfRepo {
        repo_id: String,
        revision: String,
        is_dataset: bool,
        subpath: Option<String>,
        display: String,
    },
}

fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn gcs_endpoint() -> String {
    std::env::var("GCS_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://storage.googleapis.com".to_string())
}

fn gcs_token() -> Option<String> {
    std::env::var("GOOGLE_OAUTH_ACCESS_TOKEN")
        .ok()
        .or_else(|| std::env::var("CLOUDSDK_AUTH_ACCESS_TOKEN").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn parse_gs_uri(uri: &str) -> Result<(String, String), String> {
    let Some(rest) = uri.strip_prefix("gs://") else {
        return Err(format!("not a gs:// URI: '{uri}'"));
    };
    let rest = rest.trim_start_matches('/');
    let Some((bucket, key)) = rest.split_once('/') else {
        return Err(format!(
            "incomplete gs:// URI '{uri}' (expected gs://bucket/key)"
        ));
    };
    if bucket.is_empty() || key.is_empty() {
        return Err(format!(
            "incomplete gs:// URI '{uri}' (expected gs://bucket/key)"
        ));
    }
    Ok((bucket.to_string(), key.to_string()))
}

fn looks_like_remote_file(name: &str) -> bool {
    infer_kind_from_url(name).is_some()
}

pub fn infer_kind_from_url(url_or_path: &str) -> Option<RemoteKind> {
    let clean = url_or_path
        .split(['?', '#'])
        .next()
        .unwrap_or(url_or_path)
        .to_ascii_lowercase();
    if clean.ends_with(".safetensors.index.json") {
        return Some(RemoteKind::SafetensorsIndex);
    }
    if clean.ends_with(".safetensors") {
        return Some(RemoteKind::Safetensors);
    }
    if clean.ends_with(".gguf") {
        return Some(RemoteKind::Gguf);
    }
    if clean.ends_with(".onnx") {
        return Some(RemoteKind::Onnx);
    }
    if clean.ends_with(".pt")
        || clean.ends_with(".pth")
        || clean.ends_with(".ckpt")
        || clean.ends_with(".pkl")
        || clean.ends_with(".pickle")
        || clean.ends_with(".bin")
    {
        return Some(RemoteKind::PyTorch);
    }
    if clean.ends_with(".parquet") || clean.ends_with(".pq") {
        return Some(RemoteKind::Parquet);
    }
    if clean.ends_with(".npy") {
        return Some(RemoteKind::Npy);
    }
    None
}

fn hf_resolve_url(
    endpoint: &str,
    is_dataset: bool,
    repo_id: &str,
    rev: &str,
    path: &str,
) -> String {
    let trimmed = path.trim_start_matches('/');
    if is_dataset {
        format!("{endpoint}/datasets/{repo_id}/resolve/{rev}/{trimmed}")
    } else {
        format!("{endpoint}/{repo_id}/resolve/{rev}/{trimmed}")
    }
}

fn split_repo_rev(seg: &str) -> (&str, String) {
    match seg.split_once('@') {
        Some((repo, rev)) if !rev.is_empty() => (repo, rev.to_string()),
        _ => (seg, "main".to_string()),
    }
}

fn parse_target(raw: &str) -> Result<ResolvedTarget, String> {
    if raw.starts_with("s3://") {
        let (bucket, key) = sigv4::parse_s3_uri(raw)?;
        let (region, endpoint) = sigv4::endpoint_and_region_from_env();
        let (url, _, _) = sigv4::resolve_s3_url(&bucket, &key, &region, endpoint.as_deref());
        let auth = match AwsCreds::from_env() {
            Some(creds) => RemoteAuth::AwsSigV4(creds),
            None => RemoteAuth::None,
        };
        let kind = infer_kind_from_url(&key);
        return Ok(ResolvedTarget::File {
            url,
            display: raw.to_string(),
            kind,
            auth,
        });
    }
    if raw.starts_with("gs://") {
        let (bucket, key) = parse_gs_uri(raw)?;
        let encoded_key = sigv4::uri_encode_path(key.trim_start_matches('/'));
        let url = format!("{}/{bucket}/{encoded_key}", gcs_endpoint());
        let kind = infer_kind_from_url(&key);
        return Ok(ResolvedTarget::File {
            url,
            display: raw.to_string(),
            kind,
            auth: RemoteAuth::BearerGcs,
        });
    }
    if raw.starts_with("https://") || raw.starts_with("http://") {
        let hf_base = hf_endpoint();
        // Rewrite pasted Hugging Face web URLs (/blob/<rev>/...) to /resolve/<rev>/...
        let rewritten = if raw.starts_with(&hf_base) && raw.contains("/blob/") {
            raw.replacen("/blob/", "/resolve/", 1)
        } else {
            raw.to_string()
        };
        let auth = if rewritten.starts_with(&hf_base) {
            RemoteAuth::BearerHf
        } else {
            RemoteAuth::None
        };
        let kind = infer_kind_from_url(&rewritten);
        return Ok(ResolvedTarget::File {
            url: rewritten,
            display: raw.to_string(),
            kind,
            auth,
        });
    }
    let Some(rest) = raw.strip_prefix("hf://") else {
        return Err(format!("not a remote URI: '{raw}'"));
    };
    let rest = rest.trim_matches('/');
    if rest.is_empty() {
        return Err(
            "empty hf:// URI (example: hf://org/repo or hf://org/repo/model.safetensors)"
                .to_string(),
        );
    }

    let endpoint = hf_endpoint();
    let parts: Vec<&str> = rest.split('/').collect();
    let (is_dataset, start_idx) = if parts[0] == "datasets" {
        (true, 1usize)
    } else {
        (false, 0usize)
    };
    let segs = &parts[start_idx..];
    if segs.is_empty() {
        return Err(format!("incomplete Hugging Face URI '{raw}'"));
    }

    if segs.len() == 1 {
        let (repo, rev) = split_repo_rev(segs[0]);
        return Ok(ResolvedTarget::HfRepo {
            repo_id: repo.to_string(),
            revision: rev,
            is_dataset,
            subpath: None,
            display: raw.to_string(),
        });
    }

    // Handle single-ownerless HF models like `hf://gpt2/model.safetensors` vs `hf://org/repo`.
    if !is_dataset && segs.len() == 2 && looks_like_remote_file(segs[1]) {
        let (repo, rev) = split_repo_rev(segs[0]);
        let url = hf_resolve_url(&endpoint, false, repo, &rev, segs[1]);
        return Ok(ResolvedTarget::File {
            kind: infer_kind_from_url(segs[1]),
            url,
            display: raw.to_string(),
            auth: RemoteAuth::BearerHf,
        });
    }

    let org = segs[0];
    let (repo_name, rev) = split_repo_rev(segs[1]);
    let repo_id = format!("{org}/{repo_name}");

    if segs.len() == 2 {
        return Ok(ResolvedTarget::HfRepo {
            repo_id,
            revision: rev,
            is_dataset,
            subpath: None,
            display: raw.to_string(),
        });
    }

    let file_path = segs[2..].join("/");
    if let Some(kind) = infer_kind_from_url(&file_path) {
        let url = hf_resolve_url(&endpoint, is_dataset, &repo_id, &rev, &file_path);
        Ok(ResolvedTarget::File {
            url,
            display: raw.to_string(),
            kind: Some(kind),
            auth: RemoteAuth::BearerHf,
        })
    } else {
        Ok(ResolvedTarget::HfRepo {
            repo_id,
            revision: rev,
            is_dataset,
            subpath: Some(file_path),
            display: raw.to_string(),
        })
    }
}

fn split_url_host_uri_query(url: &str) -> (String, String, String) {
    let after_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let (host, path_q) = match after_scheme.split_once('/') {
        Some((h, p)) => (h.to_string(), p),
        None => (after_scheme.to_string(), ""),
    };
    let (path, query) = match path_q.split_once('?') {
        Some((p, q)) => (p, q),
        None => (path_q, ""),
    };
    (host, format!("/{path}"), query.to_string())
}

struct RangeChunk {
    bytes: Vec<u8>,
    start: u64,
    total_size: Option<u64>,
}

struct RemoteClient {
    agent: ureq::Agent,
    hf_base: String,
    hf_token: Option<String>,
    gcs_base: String,
    gcs_token: Option<String>,
    auth: RemoteAuth,
    budget_bytes: u64,
    bytes_fetched: AtomicU64,
    requests: AtomicU64,
}

impl RemoteClient {
    fn new(budget_mb: u64, auth: RemoteAuth) -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(20)))
            .http_status_as_error(false)
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
            .user_agent(concat!("xpeek/", env!("CARGO_PKG_VERSION")))
            .build();
        let eff_mb = if budget_mb == 0 {
            DEFAULT_REMOTE_BUDGET_MB
        } else {
            budget_mb
        };
        Self {
            agent: config.into(),
            hf_base: hf_endpoint(),
            hf_token: hf_token(),
            gcs_base: gcs_endpoint(),
            gcs_token: gcs_token(),
            auth,
            budget_bytes: eff_mb.saturating_mul(1024 * 1024),
            bytes_fetched: AtomicU64::new(0),
            requests: AtomicU64::new(0),
        }
    }

    fn fetched(&self) -> u64 {
        self.bytes_fetched.load(Ordering::Relaxed)
    }

    fn req_count(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    fn remaining_budget(&self) -> Result<u64, String> {
        let used = self.fetched();
        if used >= self.budget_bytes {
            return Err(format!(
                "remote inspection exceeded {} safety budget (pass --remote-budget-mb <N> to raise it)",
                human_bytes(self.budget_bytes)
            ));
        }
        Ok(self.budget_bytes - used)
    }

    fn add_auth(
        &self,
        url: &str,
        range: Option<&str>,
        mut req: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    ) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        match &self.auth {
            RemoteAuth::None => req,
            RemoteAuth::BearerHf => {
                if let Some(tok) = &self.hf_token {
                    if url.starts_with(&self.hf_base) {
                        req = req.header("Authorization", &format!("Bearer {tok}"));
                    }
                }
                req
            }
            RemoteAuth::BearerGcs => {
                if let Some(tok) = &self.gcs_token {
                    if url.starts_with(&self.gcs_base) {
                        req = req.header("Authorization", &format!("Bearer {tok}"));
                    }
                }
                req
            }
            RemoteAuth::AwsSigV4(creds) => {
                let (host, canonical_uri, canonical_query) = split_url_host_uri_query(url);
                let signed = sigv4::sign_get_headers(
                    &host,
                    &canonical_uri,
                    &canonical_query,
                    range,
                    creds,
                    SystemTime::now(),
                );
                for (k, v) in signed {
                    req = req.header(&k, &v);
                }
                req
            }
        }
    }

    fn check_status(&self, status: u16, url: &str) -> Result<(), String> {
        match status {
            200 | 206 => Ok(()),
            401 | 403 => {
                let hint = match &self.auth {
                    RemoteAuth::AwsSigV4(_) => {
                        "check AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_REGION"
                    }
                    RemoteAuth::BearerGcs => {
                        "set GOOGLE_OAUTH_ACCESS_TOKEN for private GCS buckets"
                    }
                    _ => "set HF_TOKEN for private or gated Hugging Face repos",
                };
                Err(format!(
                    "remote access denied (HTTP {status}) for '{url}'; {hint}"
                ))
            }
            404 => Err(format!("remote resource not found (HTTP 404): '{url}'")),
            other => Err(format!("remote request failed (HTTP {other}) for '{url}'")),
        }
    }

    fn get_small_bytes(&self, url: &str, max_bytes: u64) -> Result<Vec<u8>, String> {
        let cap = max_bytes.min(self.remaining_budget()?);
        self.requests.fetch_add(1, Ordering::Relaxed);
        let req = self.add_auth(url, None, self.agent.get(url));
        let mut resp = req
            .call()
            .map_err(|e| format!("remote GET failed for '{url}': {e}"))?;
        let status = resp.status().as_u16();
        self.check_status(status, url)?;
        if let Some(cl) = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
        {
            if cl > cap {
                return Err(format!(
                    "remote payload ({}) exceeds {} safety cap",
                    human_bytes(cl),
                    human_bytes(cap)
                ));
            }
        }
        let body = resp
            .body_mut()
            .with_config()
            .limit(cap)
            .read_to_vec()
            .map_err(|e| format!("failed reading remote response from '{url}': {e}"))?;
        self.bytes_fetched
            .fetch_add(body.len() as u64, Ordering::Relaxed);
        Ok(body)
    }

    fn get_range_exact(
        &self,
        url: &str,
        start: u64,
        end_inclusive: u64,
    ) -> Result<RangeChunk, String> {
        let want = end_inclusive
            .checked_sub(start)
            .and_then(|d| d.checked_add(1))
            .ok_or_else(|| "invalid byte range".to_string())?;
        let cap = want.min(self.remaining_budget()?);
        if want > cap {
            return Err(format!(
                "remote range request ({}) exceeds remaining {} safety budget (pass --remote-budget-mb <N>)",
                human_bytes(want),
                human_bytes(cap)
            ));
        }

        self.requests.fetch_add(1, Ordering::Relaxed);
        let range_val = format!("bytes={start}-{end_inclusive}");
        let req = self
            .add_auth(url, Some(&range_val), self.agent.get(url))
            .header("Range", &range_val);
        let mut resp = req
            .call()
            .map_err(|e| format!("remote range request failed for '{url}': {e}"))?;
        let status = resp.status().as_u16();
        if status == 416 {
            let total = parse_content_range_total(
                resp.headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok()),
            );
            return Err(format!(
                "range {range_val} unsatisfiable (remote size: {})",
                total
                    .map(human_bytes)
                    .unwrap_or_else(|| "unknown".to_string())
            ));
        }
        self.check_status(status, url)?;

        if status == 200 {
            let cl = resp
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            if cl.is_none() || cl.unwrap() > cap {
                return Err(format!(
                    "remote server ignored HTTP Range header for '{url}' (refusing full download)"
                ));
            }
            let full = resp
                .body_mut()
                .with_config()
                .limit(cap)
                .read_to_vec()
                .map_err(|e| format!("failed reading remote response: {e}"))?;
            self.bytes_fetched
                .fetch_add(full.len() as u64, Ordering::Relaxed);
            let total = full.len() as u64;
            let s = (start as usize).min(full.len());
            let e = ((end_inclusive as usize).saturating_add(1)).min(full.len());
            return Ok(RangeChunk {
                bytes: full[s..e].to_vec(),
                start,
                total_size: Some(total),
            });
        }

        let cr = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let (parsed_start, total_size) = parse_content_range(cr.as_deref());
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(cap + 1024)
            .read_to_vec()
            .map_err(|e| format!("failed reading partial content from '{url}': {e}"))?;
        self.bytes_fetched
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(RangeChunk {
            bytes,
            start: parsed_start.unwrap_or(start),
            total_size,
        })
    }

    fn get_suffix(&self, url: &str, suffix_len: u64) -> Result<RangeChunk, String> {
        let cap = suffix_len.min(self.remaining_budget()?);
        self.requests.fetch_add(1, Ordering::Relaxed);
        let range_val = format!("bytes=-{suffix_len}");
        let req = self
            .add_auth(url, Some(&range_val), self.agent.get(url))
            .header("Range", &range_val);
        let mut resp = req
            .call()
            .map_err(|e| format!("remote suffix range failed for '{url}': {e}"))?;
        let status = resp.status().as_u16();
        if status == 416 {
            // File may be smaller than suffix_len on strict servers; fall back to bounded prefix.
            return self.get_range_exact(url, 0, suffix_len.saturating_sub(1));
        }
        self.check_status(status, url)?;
        if status == 200 {
            let cl = resp
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            if cl.is_none() || cl.unwrap() > cap {
                return Err(format!(
                    "remote server ignored HTTP Range header for '{url}' (refusing full download)"
                ));
            }
            let bytes = resp
                .body_mut()
                .with_config()
                .limit(cap)
                .read_to_vec()
                .map_err(|e| format!("failed reading remote response: {e}"))?;
            let total = bytes.len() as u64;
            self.bytes_fetched.fetch_add(total, Ordering::Relaxed);
            return Ok(RangeChunk {
                bytes,
                start: 0,
                total_size: Some(total),
            });
        }
        let cr = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let (parsed_start, total_size) = parse_content_range(cr.as_deref());
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(cap + 1024)
            .read_to_vec()
            .map_err(|e| format!("failed reading remote suffix from '{url}': {e}"))?;
        self.bytes_fetched
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let start = parsed_start.unwrap_or_else(|| {
            total_size
                .map(|t| t.saturating_sub(bytes.len() as u64))
                .unwrap_or(0)
        });
        Ok(RangeChunk {
            bytes,
            start,
            total_size,
        })
    }
}

fn parse_content_range_total(header: Option<&str>) -> Option<u64> {
    let h = header?;
    let (_, total_str) = h.split_once('/')?;
    total_str.trim().parse::<u64>().ok()
}

fn parse_content_range(header: Option<&str>) -> (Option<u64>, Option<u64>) {
    let Some(h) = header else {
        return (None, None);
    };
    let rest = h.trim().strip_prefix("bytes ").unwrap_or(h.trim());
    let (range_part, total_part) = match rest.split_once('/') {
        Some((a, b)) => (a, Some(b)),
        None => (rest, None),
    };
    let total = total_part.and_then(|s| s.trim().parse::<u64>().ok());
    let start = range_part
        .split_once('-')
        .and_then(|(s, _)| s.trim().parse::<u64>().ok());
    (start, total)
}

fn attach_remote_meta(report: &mut InspectReport, fetched: u64, total: u64, reqs: u64) {
    let summary = if total > 0 {
        format!(
            "{} / {} ({reqs} req{})",
            human_bytes(fetched),
            human_bytes(total),
            if reqs == 1 { "" } else { "s" }
        )
    } else {
        format!(
            "{} ({reqs} req{})",
            human_bytes(fetched),
            if reqs == 1 { "" } else { "s" }
        )
    };
    match &mut report.payload {
        ArtifactPayload::TensorTree { metadata, .. } | ArtifactPayload::Table { metadata, .. } => {
            metadata.insert("remote_fetched".to_string(), summary);
        }
        ArtifactPayload::Directory { .. } | ArtifactPayload::LfsPointer { .. } => {}
    }
    let fmt = report.format.clone();
    report.next_hints.retain(|h| {
        let stats_supported = fmt.contains("parquet") || fmt.contains("safetensors");
        (!h.starts_with("xpeek stats ") || stats_supported)
            && !(fmt.contains("pytorch") && h.starts_with("xpeek slice "))
            && !(fmt.contains("pickle") && h.starts_with("xpeek slice "))
    });
}

// --- SafeTensors Remote Peek & Slice ---

fn fetch_safetensors_header(
    client: &RemoteClient,
    url: &str,
    initial_probe: u64,
) -> Result<(ParsedHeader, u64), String> {
    let initial = client.get_range_exact(url, 0, initial_probe.saturating_sub(1))?;
    let total_size = initial.total_size.unwrap_or(initial.bytes.len() as u64);
    if initial.bytes.len() < 8 {
        return Err("remote safetensors file smaller than 8-byte header".to_string());
    }
    let header_len = u64::from_le_bytes(initial.bytes[..8].try_into().unwrap());
    if header_len > MAX_SINGLE_HEADER_BYTES {
        return Err(format!(
            "remote safetensors header ({}) exceeds safety cap",
            human_bytes(header_len)
        ));
    }
    let need = 8u64.saturating_add(header_len);
    let mut buf = initial.bytes;
    if (buf.len() as u64) < need {
        let rest = client.get_range_exact(url, buf.len() as u64, need - 1)?;
        buf.extend_from_slice(&rest.bytes);
    }
    let parsed = parse_header(&buf)?;
    Ok((parsed, total_size))
}

fn try_fetch_sibling_json(client: &RemoteClient, base_url: &str, filename: &str) -> Option<String> {
    let url = sibling_url(base_url, filename);
    let bytes = client.get_small_bytes(&url, 512 * 1024).ok()?;
    String::from_utf8(bytes).ok()
}

fn try_fetch_remote_hf_chat_template(
    client: &RemoteClient,
    url: &str,
    config_json: Option<&str>,
) -> Option<crate::model_meta::ChatTemplateInfo> {
    if client.remaining_budget().unwrap_or(0) < 256 * 1024 {
        return None;
    }
    let tok_cfg = try_fetch_sibling_json(client, url, "tokenizer_config.json");
    let has_inline_tpl = tok_cfg
        .as_deref()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("chat_template").cloned())
        .map(|v| !v.is_null())
        .unwrap_or(false);
    let jinja = if has_inline_tpl {
        None
    } else {
        try_fetch_sibling_json(client, url, "chat_template.jinja")
    };
    crate::model_meta::parse_hf_chat_template(tok_cfg.as_deref(), jinja.as_deref(), config_json)
}

fn enrich_remote_model_and_lora(
    client: &RemoteClient,
    url: &str,
    rep: &mut InspectReport,
    total_params: u64,
    tensor_numels: &[(String, u64)],
    tensor_shapes: &[(String, Vec<u64>)],
    verify_integrity: bool,
) {
    // Only probe sibling config.json / tokenizer_config.json / adapter_config.json on Hugging Face URLs
    // (avoids extra requests or invalid signatures on pre-signed S3/GCS/HTTP URLs).
    let is_hf = matches!(client.auth, RemoteAuth::BearerHf) || url.starts_with(&client.hf_base);
    if !is_hf {
        return;
    }
    let weights_bytes = rep.size_bytes;
    let mut fetched_cfg: Option<String> = None;
    if rep.model_summary.is_none() {
        if let Some(cfg) = try_fetch_sibling_json(client, url, "config.json") {
            rep.model_summary = crate::model_meta::analyze_model_config(
                &cfg,
                weights_bytes,
                total_params,
                tensor_numels,
            );
            fetched_cfg = Some(cfg);
        }
    }
    if let Some(ref mut ms) = rep.model_summary {
        if ms.chat_template_summary.is_none() {
            if let Some(info) =
                try_fetch_remote_hf_chat_template(client, url, fetched_cfg.as_deref())
            {
                if verify_integrity {
                    if let Some(ref tpl) = info.raw_template {
                        let target = info.source.as_deref().unwrap_or("tokenizer_config.json");
                        crate::model_meta::audit_chat_template(target, tpl, &mut rep.anomalies);
                    }
                }
                ms.chat_template_summary = crate::model_meta::summarize_chat_template_info(&info);
            }
        }
    }
    let looks_like_lora = rep.lora_summary.is_some()
        || url.to_ascii_lowercase().contains("adapter_model")
        || !crate::model_meta::find_lora_pairs(tensor_shapes).is_empty();
    if looks_like_lora {
        if let Some(acfg) = try_fetch_sibling_json(client, url, "adapter_config.json") {
            rep.lora_summary = crate::model_meta::build_lora_summary(
                Some(&acfg),
                tensor_shapes,
                Vec::new(),
                &mut rep.anomalies,
            );
        }
    }
}

fn inspect_remote_safetensors(
    client: &RemoteClient,
    url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let (parsed, total_size) = fetch_safetensors_header(client, url, 65_536)?;
    if opts.with_stats && !opts.verify_integrity {
        return stats_remote_safetensors(client, url, display, total_size, parsed, opts);
    }
    let tensor_numels: Vec<(String, u64)> = parsed
        .tensors
        .iter()
        .map(|t| {
            let n = t
                .shape
                .iter()
                .copied()
                .fold(1u64, |acc, d| acc.saturating_mul(d));
            (t.name.clone(), n)
        })
        .collect();
    let tensor_shapes: Vec<(String, Vec<u64>)> = parsed
        .tensors
        .iter()
        .map(|t| (t.name.clone(), t.shape.clone()))
        .collect();
    let total_params: u64 = tensor_numels
        .iter()
        .fold(0u64, |acc, (_, n)| acc.saturating_add(*n));
    let mut rep = build_report_from_header(display, total_size, parsed, opts)?;
    enrich_remote_model_and_lora(
        client,
        url,
        &mut rep,
        total_params,
        &tensor_numels,
        &tensor_shapes,
        opts.verify_integrity,
    );
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

fn stats_remote_safetensors(
    client: &RemoteClient,
    url: &str,
    display: &str,
    total_size: u64,
    parsed: ParsedHeader,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut total_params = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut matched = Vec::new();
    for t in parsed.tensors {
        let numel = t
            .shape
            .iter()
            .copied()
            .fold(1u64, |acc, d| acc.saturating_mul(d));
        let nbytes = t.end.saturating_sub(t.start) as u64;
        total_params = total_params.saturating_add(numel);
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += nbytes;
        if let Some(m) = &matcher {
            if !m.is_match(&t.name) {
                continue;
            }
        }
        matched.push((t, numel, nbytes));
    }

    let total_matched = matched.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);
    let selected: Vec<_> = matched.into_iter().take(show).collect();

    // Pre-flight remote byte budget check before fetching tensor data ranges.
    let mut est_bytes = 0u64;
    for (t, _, nbytes) in &selected {
        let want = if opts.max_elements > 0 {
            dtype_byte_size(&t.dtype)
                .map(|es| (opts.max_elements as u64).saturating_mul(es as u64))
                .unwrap_or(*nbytes)
                .min(*nbytes)
        } else {
            *nbytes
        };
        est_bytes = est_bytes.saturating_add(want);
    }
    let rem = client.remaining_budget()?;
    if est_bytes > rem {
        return Err(format!(
            "remote stats for {} tensor(s) requires {} exceeding remaining {} budget; narrow with --filter <glob>, lower --max-elements, or pass --remote-budget-mb <N>",
            selected.len(),
            human_bytes(est_bytes),
            human_bytes(rem)
        ));
    }

    let mut anomalies: Vec<Anomaly> = Vec::new();
    let mut tensors = Vec::with_capacity(selected.len());
    for (t, numel, nbytes) in selected {
        let want = if opts.max_elements > 0 {
            dtype_byte_size(&t.dtype)
                .map(|es| (opts.max_elements as u64).saturating_mul(es as u64))
                .unwrap_or(nbytes)
                .min(nbytes)
        } else {
            nbytes
        };
        let stats = if want > 0 {
            let abs_start = (parsed.data_offset as u64).saturating_add(t.start as u64);
            let abs_end = abs_start.saturating_add(want - 1);
            if total_size == 0 || abs_end < total_size {
                let chunk = client.get_range_exact(url, abs_start, abs_end)?;
                let st = stats_from_raw_bytes(&chunk.bytes, &t.dtype, false, opts.max_elements);
                if let Some(ref s) = st {
                    detect_numeric_anomalies(&t.name, s, &mut anomalies);
                }
                st
            } else {
                None
            }
        } else {
            None
        };
        tensors.push(TensorInfo {
            name: t.name,
            shape: t.shape,
            dtype: t.dtype,
            nbytes,
            numel,
            compression: None,
            stats,
        });
    }

    let mut rep = InspectReport {
        path: display.to_string(),
        format: "safetensors".to_string(),
        size_bytes: total_size,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::TensorTree {
            tensor_count: total_matched,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata: parsed.metadata,
            tensors,
            truncated,
        },
        anomalies,
        next_hints: vec![format!("xpeek {display} --group")],
    };
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

struct ParsedRemoteIndex {
    weight_map: BTreeMap<String, String>,
    total_size: Option<u64>,
}

fn parse_safetensors_index_json(
    client: &RemoteClient,
    url: &str,
) -> Result<ParsedRemoteIndex, String> {
    let raw_bytes = client.get_small_bytes(url, 8 * 1024 * 1024)?;
    let raw = std::str::from_utf8(&raw_bytes)
        .map_err(|e| format!("invalid UTF-8 in remote safetensors index: {e}"))?;
    let val: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid remote index JSON: {e}"))?;
    let Some(wm_obj) = val.get("weight_map").and_then(|v| v.as_object()) else {
        return Err("missing weight_map in remote safetensors index".to_string());
    };
    let mut weight_map = BTreeMap::new();
    for (k, v) in wm_obj {
        if let Some(shard) = v.as_str() {
            weight_map.insert(k.clone(), shard.to_string());
        }
    }
    let total_size = val
        .get("metadata")
        .and_then(|m| m.get("total_size"))
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
        });
    Ok(ParsedRemoteIndex {
        weight_map,
        total_size,
    })
}

fn stats_remote_safetensors_index(
    client: &RemoteClient,
    index_url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let ParsedRemoteIndex {
        weight_map,
        total_size: index_total_size,
    } = parse_safetensors_index_json(client, index_url)?;
    if opts.filter.is_none() && weight_map.len() > 8 {
        return Err(format!(
            "remote stats on sharded safetensors ({} tensors) requires --filter <glob> to stay within the remote budget (example: xpeek stats {display} --filter \"*embed*\")",
            weight_map.len()
        ));
    }
    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };

    let mut matched: Vec<(String, String)> = weight_map
        .iter()
        .filter(|(name, _)| matcher.as_ref().map(|m| m.is_match(name)).unwrap_or(true))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if matched.is_empty() {
        return Err(format!(
            "no tensors matched filter {:?} in '{display}'",
            opts.filter
        ));
    }
    let total_matched = matched.len();
    let show = if opts.limit == 0 {
        total_matched
    } else {
        total_matched.min(opts.limit)
    };
    let truncated = total_matched.saturating_sub(show);
    matched.truncate(show);

    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tname, shard) in &matched {
        by_shard
            .entry(shard.clone())
            .or_default()
            .push(tname.clone());
    }

    let mut shard_headers: BTreeMap<String, (ParsedHeader, u64)> = BTreeMap::new();
    let mut est_bytes = 0u64;
    for (shard, names) in &by_shard {
        let shard_url = sibling_url(index_url, shard);
        let (parsed, sz) = fetch_safetensors_header(client, &shard_url, 16_384)?;
        for name in names {
            if let Some(t) = parsed.tensors.iter().find(|t| &t.name == name) {
                let nbytes = t.end.saturating_sub(t.start) as u64;
                let want = if opts.max_elements > 0 {
                    dtype_byte_size(&t.dtype)
                        .map(|es| (opts.max_elements as u64).saturating_mul(es as u64))
                        .unwrap_or(nbytes)
                        .min(nbytes)
                } else {
                    nbytes
                };
                est_bytes = est_bytes.saturating_add(want);
            }
        }
        shard_headers.insert(shard.clone(), (parsed, sz));
    }

    let rem = client.remaining_budget()?;
    if est_bytes > rem {
        return Err(format!(
            "remote stats for {} matched sharded tensor(s) requires {} exceeding remaining {} budget; narrow --filter, lower --max-elements, or pass --remote-budget-mb <N>",
            matched.len(),
            human_bytes(est_bytes),
            human_bytes(rem)
        ));
    }

    let mut total_params = 0u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut anomalies: Vec<Anomaly> = Vec::new();
    let mut tensors = Vec::with_capacity(matched.len());

    for (tname, shard) in matched {
        let Some((parsed, shard_size)) = shard_headers.get(&shard) else {
            continue;
        };
        let Some(t) = parsed.tensors.iter().find(|x| x.name == tname) else {
            continue;
        };
        let numel = t
            .shape
            .iter()
            .copied()
            .fold(1u64, |acc, d| acc.saturating_mul(d));
        let nbytes = t.end.saturating_sub(t.start) as u64;
        total_params = total_params.saturating_add(numel);
        *dtype_counts.entry(t.dtype.clone()).or_insert(0) += 1;
        *dtype_bytes.entry(t.dtype.clone()).or_insert(0) += nbytes;

        let want = if opts.max_elements > 0 {
            dtype_byte_size(&t.dtype)
                .map(|es| (opts.max_elements as u64).saturating_mul(es as u64))
                .unwrap_or(nbytes)
                .min(nbytes)
        } else {
            nbytes
        };
        let stats = if want > 0 {
            let shard_url = sibling_url(index_url, &shard);
            let abs_start = (parsed.data_offset as u64).saturating_add(t.start as u64);
            let abs_end = abs_start.saturating_add(want - 1);
            if *shard_size == 0 || abs_end < *shard_size {
                let chunk = client.get_range_exact(&shard_url, abs_start, abs_end)?;
                let st = stats_from_raw_bytes(&chunk.bytes, &t.dtype, false, opts.max_elements);
                if let Some(ref s) = st {
                    detect_numeric_anomalies(&t.name, s, &mut anomalies);
                }
                st
            } else {
                None
            }
        } else {
            None
        };
        tensors.push(TensorInfo {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype.clone(),
            nbytes,
            numel,
            compression: None,
            stats,
        });
    }

    let total_size =
        index_total_size.unwrap_or_else(|| shard_headers.values().map(|(_, s)| *s).sum());
    let mut metadata = BTreeMap::new();
    metadata.insert("shards_touched".to_string(), by_shard.len().to_string());
    let mut rep = InspectReport {
        path: display.to_string(),
        format: format!("safetensors ({} shards touched)", by_shard.len()),
        size_bytes: total_size,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::TensorTree {
            tensor_count: total_matched,
            total_params,
            dtype_counts,
            dtype_bytes,
            metadata,
            tensors,
            truncated,
        },
        anomalies,
        next_hints: vec![format!("xpeek {display} --group")],
    };
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

fn sibling_url(index_url: &str, shard_filename: &str) -> String {
    let clean = index_url.split('?').next().unwrap_or(index_url);
    match clean.rsplit_once('/') {
        Some((base, _)) => format!("{base}/{shard_filename}"),
        None => shard_filename.to_string(),
    }
}

fn inspect_remote_safetensors_index(
    client: &RemoteClient,
    url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    if opts.with_stats && !opts.verify_integrity {
        return stats_remote_safetensors_index(client, url, display, opts);
    }
    let raw_bytes = client.get_small_bytes(url, 8 * 1024 * 1024)?;
    let raw = std::str::from_utf8(&raw_bytes)
        .map_err(|e| format!("invalid UTF-8 in remote safetensors index: {e}"))?;
    let val: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid remote index JSON: {e}"))?;
    let Some(weight_map) = val.get("weight_map").and_then(|v| v.as_object()) else {
        return Err("missing weight_map in remote safetensors index".to_string());
    };

    let mut unique_shards: BTreeSet<String> = BTreeSet::new();
    for v in weight_map.values() {
        if let Some(s) = v.as_str() {
            unique_shards.insert(s.to_string());
        }
    }
    let shard_list: Vec<String> = unique_shards.into_iter().collect();

    if shard_list.is_empty() || shard_list.len() > MAX_SHARDS_CONCURRENT_PEEK {
        let mut rep = inspect_index_str(raw, display, opts)?;
        let sz = rep.size_bytes;
        attach_remote_meta(&mut rep, client.fetched(), sz, client.req_count());
        return Ok(rep);
    }

    let mut all_tensors: Vec<RawTensorMeta> = Vec::new();
    let mut combined_meta: BTreeMap<String, String> = BTreeMap::new();
    let mut total_model_bytes = 0u64;
    let mut failed_any = false;

    for chunk in shard_list.chunks(SHARD_BATCH_SIZE) {
        let batch_res: Vec<Result<(ParsedHeader, u64), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|shard| {
                    let shard_url = sibling_url(url, shard);
                    s.spawn(move || fetch_safetensors_header(client, &shard_url, 16_384))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("shard peek thread panicked".to_string()))
                })
                .collect()
        });

        for res in batch_res {
            match res {
                Ok((parsed, sz)) => {
                    total_model_bytes = total_model_bytes.saturating_add(sz);
                    for (k, v) in parsed.metadata {
                        combined_meta.entry(k).or_insert(v);
                    }
                    all_tensors.extend(parsed.tensors);
                }
                Err(_) => {
                    failed_any = true;
                    break;
                }
            }
        }
        if failed_any {
            break;
        }
    }

    if failed_any || all_tensors.is_empty() {
        let mut rep = inspect_index_str(raw, display, opts)?;
        let sz = rep.size_bytes;
        attach_remote_meta(&mut rep, client.fetched(), sz, client.req_count());
        return Ok(rep);
    }

    all_tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let tensor_numels: Vec<(String, u64)> = all_tensors
        .iter()
        .map(|t| {
            let n = t
                .shape
                .iter()
                .copied()
                .fold(1u64, |acc, d| acc.saturating_mul(d));
            (t.name.clone(), n)
        })
        .collect();
    let tensor_shapes: Vec<(String, Vec<u64>)> = all_tensors
        .iter()
        .map(|t| (t.name.clone(), t.shape.clone()))
        .collect();
    let total_params: u64 = tensor_numels
        .iter()
        .fold(0u64, |acc, (_, n)| acc.saturating_add(*n));
    combined_meta.insert("shards".to_string(), shard_list.len().to_string());
    let merged = ParsedHeader {
        data_offset: 0,
        metadata: combined_meta,
        tensors: all_tensors,
    };
    let mut rep = build_report_from_header(
        display,
        total_model_bytes,
        merged,
        &InspectOptions {
            verify_integrity: false,
            ..opts.clone()
        },
    )?;
    rep.format = format!("safetensors ({} shards)", shard_list.len());
    rep.next_hints = vec![format!("xpeek {display} --group")];
    enrich_remote_model_and_lora(
        client,
        url,
        &mut rep,
        total_params,
        &tensor_numels,
        &tensor_shapes,
        opts.verify_integrity,
    );
    attach_remote_meta(
        &mut rep,
        client.fetched(),
        total_model_bytes,
        client.req_count(),
    );
    Ok(rep)
}

fn slice_remote_safetensors(
    client: &RemoteClient,
    url: &str,
    display: &str,
    selector: Option<&str>,
    head: usize,
    display_total_override: Option<u64>,
) -> Result<String, String> {
    let (parsed, total_size) = fetch_safetensors_header(client, url, 65_536)?;
    let target = match selector {
        Some(sel) => parsed
            .tensors
            .iter()
            .find(|t| t.name == sel)
            .ok_or_else(|| format!("tensor '{sel}' not found in '{display}'"))?,
        None => parsed
            .tensors
            .first()
            .ok_or_else(|| "no tensors in remote safetensors file".to_string())?,
    };
    let elem_size = dtype_byte_size(&target.dtype)
        .ok_or_else(|| format!("unsupported dtype '{}' for slicing", target.dtype))?;
    let tensor_len = target.end.saturating_sub(target.start);
    let want_bytes = head.saturating_mul(elem_size).min(tensor_len);
    if want_bytes == 0 {
        return Ok(format!(
            "{} ({}, {:?}) first 0 values:\n[]",
            target.name, target.dtype, target.shape
        ));
    }
    let abs_start = (parsed.data_offset as u64)
        .checked_add(target.start as u64)
        .ok_or_else(|| "tensor offset overflow".to_string())?;
    let abs_end = abs_start
        .checked_add(want_bytes as u64 - 1)
        .ok_or_else(|| "tensor end offset overflow".to_string())?;
    if total_size > 0 && abs_end >= total_size {
        return Err(format!(
            "tensor '{}' data_offsets out of bounds for remote file ({})",
            target.name,
            human_bytes(total_size)
        ));
    }
    let chunk = client.get_range_exact(url, abs_start, abs_end)?;
    let vals = decode_values_from_raw_bytes(&chunk.bytes, &target.dtype, false, head)
        .ok_or_else(|| format!("unsupported dtype '{}' for slicing", target.dtype))?;
    let formatted: Vec<String> = vals.iter().map(|v| format!("{v:.6}")).collect();
    let shown_total = display_total_override.unwrap_or(total_size);
    Ok(format!(
        "{} ({}, {:?}) first {} values ({} fetched / {}):\n[{}]",
        target.name,
        target.dtype,
        target.shape,
        vals.len(),
        human_bytes(client.fetched()),
        human_bytes(shown_total),
        formatted.join(", ")
    ))
}

fn slice_remote_safetensors_index(
    client: &RemoteClient,
    index_url: &str,
    display: &str,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    let ParsedRemoteIndex {
        weight_map,
        total_size: total_model_size,
    } = parse_safetensors_index_json(client, index_url)?;
    let (tensor_name, shard_name) = match selector {
        Some(sel) => {
            let shard = weight_map
                .get(sel)
                .ok_or_else(|| format!("tensor '{sel}' not found in '{display}' weight_map"))?;
            (sel.to_string(), shard.clone())
        }
        None => weight_map
            .iter()
            .next()
            .map(|(k, v)| (k.clone(), v.clone()))
            .ok_or_else(|| format!("weight_map is empty in '{display}'"))?,
    };
    let shard_url = sibling_url(index_url, &shard_name);
    slice_remote_safetensors(
        client,
        &shard_url,
        display,
        Some(&tensor_name),
        head,
        total_model_size,
    )
}

// --- GGUF Remote Peek ---

const REMOTE_VALUE_BATCH_SIZE: usize = 8;

fn fetch_gguf_header_prefix(client: &RemoteClient, url: &str) -> Result<(Vec<u8>, u64), String> {
    let mut buf = Vec::new();
    let mut total_size = 0u64;
    let windows: &[u64] = &[
        512 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
        8 * 1024 * 1024,
        MAX_SINGLE_HEADER_BYTES,
    ];
    for &target_end in windows {
        let start = buf.len() as u64;
        if total_size > 0 && start >= total_size {
            break;
        }
        let budget_left = client.remaining_budget()?;
        let capped_target = target_end.min(start.saturating_add(budget_left));
        let end = if total_size > 0 {
            capped_target.min(total_size).saturating_sub(1)
        } else {
            capped_target.saturating_sub(1)
        };
        if end < start {
            break;
        }
        let chunk = client.get_range_exact(url, start, end)?;
        if let Some(t) = chunk.total_size {
            total_size = t;
        }
        if chunk.bytes.is_empty() {
            break;
        }
        buf.extend_from_slice(&chunk.bytes);
        if total_size == 0 {
            total_size = buf.len() as u64;
        }
        // Probe if header is complete now.
        match parse_gguf_header(&buf) {
            Ok(_) => return Ok((buf, total_size)),
            Err(e) if e.contains("unexpected EOF") => continue,
            Err(e) => return Err(e),
        }
    }
    Ok((buf, total_size))
}

fn inspect_remote_gguf(
    client: &RemoteClient,
    url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let (buf, total_size) = fetch_gguf_header_prefix(client, url)?;
    let mut rep = inspect_gguf_bytes(&buf, display, total_size, opts)?;
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

fn slice_remote_gguf(
    client: &RemoteClient,
    url: &str,
    display: &str,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    let (buf, total_size) = fetch_gguf_header_prefix(client, url)?;
    let parsed = parse_gguf_header(&buf)?;
    let target = match selector {
        Some(sel) => parsed
            .tensors
            .iter()
            .find(|t| t.name == sel)
            .ok_or_else(|| format!("tensor '{sel}' not found in '{display}'"))?,
        None => parsed
            .tensors
            .first()
            .ok_or_else(|| "no tensors in remote GGUF file".to_string())?,
    };
    if !supports_gguf_dequant(&target.dtype) {
        return Err(format!(
            "GGUF dtype '{}' is not yet supported for dequantization/slicing",
            target.dtype
        ));
    }
    let want_elems = (head as u64).min(target.numel);
    if want_elems == 0 || target.block_elems == 0 || target.bytes_per_block == 0 {
        return Ok(format!(
            "{} ({}, {:?}) first 0 values:\n[]",
            target.name, target.dtype, target.shape
        ));
    }
    let blocks_needed = want_elems.div_ceil(target.block_elems);
    let want_bytes = blocks_needed
        .saturating_mul(target.bytes_per_block)
        .min(target.nbytes);
    let abs_start = parsed
        .data_offset
        .checked_add(target.offset)
        .ok_or_else(|| "GGUF tensor offset overflow".to_string())?;
    let abs_end = abs_start
        .checked_add(want_bytes - 1)
        .ok_or_else(|| "GGUF tensor end offset overflow".to_string())?;
    if total_size > 0 && abs_end >= total_size {
        return Err(format!(
            "tensor '{}' payload out of bounds for remote GGUF file ({})",
            target.name,
            human_bytes(total_size)
        ));
    }
    let raw_bytes: Vec<u8> = if (abs_end + 1) <= buf.len() as u64 {
        buf[abs_start as usize..=(abs_end as usize)].to_vec()
    } else {
        client.get_range_exact(url, abs_start, abs_end)?.bytes
    };
    let vals =
        decode_gguf_values(&raw_bytes, &target.dtype, target.numel, head).ok_or_else(|| {
            format!(
                "failed to decode remote GGUF tensor '{}' ({})",
                target.name, target.dtype
            )
        })?;
    let formatted: Vec<String> = vals.iter().map(|v| format!("{v:.6}")).collect();
    Ok(format!(
        "{} ({}, {:?}) first {} values ({} fetched / {}):\n[{}]",
        target.name,
        target.dtype,
        target.shape,
        vals.len(),
        human_bytes(client.fetched()),
        human_bytes(total_size),
        formatted.join(", ")
    ))
}

// --- Parquet Remote Footer Peek, ChunkReader Slice & Projected Stats ---

struct RemoteChunkReader {
    client: Arc<RemoteClient>,
    url: String,
    total_size: u64,
    tail_start: u64,
    tail_bytes: Arc<Vec<u8>>,
}

impl RemoteChunkReader {
    fn open(client: Arc<RemoteClient>, url: String) -> Result<Self, String> {
        let tail = client.get_suffix(&url, 65_536)?;
        let total_size = tail.total_size.unwrap_or(tail.bytes.len() as u64);
        if tail.bytes.len() < 12 {
            return Err("remote parquet file smaller than 12-byte PAR1 header/footer".to_string());
        }
        let n = tail.bytes.len();
        if &tail.bytes[n - 4..] != b"PAR1" {
            return Err("invalid remote parquet file: missing trailing PAR1 magic".to_string());
        }
        let footer_len = u32::from_le_bytes(tail.bytes[n - 8..n - 4].try_into().unwrap()) as u64;
        if footer_len == 0 || footer_len > MAX_SINGLE_HEADER_BYTES {
            return Err(format!(
                "invalid remote parquet footer length ({})",
                human_bytes(footer_len)
            ));
        }
        let needed = footer_len + 8;
        let (tail_start, tail_bytes) = if (n as u64) >= needed {
            (tail.start, tail.bytes)
        } else {
            if total_size < needed {
                return Err("remote parquet footer length exceeds file size".to_string());
            }
            let start = total_size - needed;
            let extra_end = tail.start.saturating_sub(1);
            let mut full_tail = client.get_range_exact(&url, start, extra_end)?.bytes;
            full_tail.extend_from_slice(&tail.bytes);
            (start, full_tail)
        };
        Ok(Self {
            client,
            url,
            total_size,
            tail_start,
            tail_bytes: Arc::new(tail_bytes),
        })
    }
}

impl Length for RemoteChunkReader {
    fn len(&self) -> u64 {
        self.total_size
    }
}

struct RemoteChunkStream {
    client: Arc<RemoteClient>,
    url: String,
    total_size: u64,
    tail_start: u64,
    tail_bytes: Arc<Vec<u8>>,
    pos: u64,
    buf: Vec<u8>,
    buf_pos: usize,
}

impl Read for RemoteChunkStream {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.pos >= self.total_size {
            return Ok(0);
        }
        // Serve directly from pre-fetched footer tail when in range.
        let tail_end = self.tail_start.saturating_add(self.tail_bytes.len() as u64);
        if self.pos >= self.tail_start && self.pos < tail_end {
            let rel = (self.pos - self.tail_start) as usize;
            let avail = &self.tail_bytes[rel..];
            let n = avail.len().min(out.len());
            out[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            return Ok(n);
        }
        if self.buf_pos >= self.buf.len() {
            let remaining = self.total_size - self.pos;
            let fetch_len = (out.len() as u64).max(16_384).min(remaining);
            let end = self.pos + fetch_len - 1;
            let chunk = self
                .client
                .get_range_exact(&self.url, self.pos, end)
                .map_err(io::Error::other)?;
            self.buf = chunk.bytes;
            self.buf_pos = 0;
            if self.buf.is_empty() {
                return Ok(0);
            }
        }
        let avail = &self.buf[self.buf_pos..];
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.buf_pos += n;
        self.pos += n as u64;
        Ok(n)
    }
}

impl ChunkReader for RemoteChunkReader {
    type T = RemoteChunkStream;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(RemoteChunkStream {
            client: Arc::clone(&self.client),
            url: self.url.clone(),
            total_size: self.total_size,
            tail_start: self.tail_start,
            tail_bytes: Arc::clone(&self.tail_bytes),
            pos: start.min(self.total_size),
            buf: Vec::new(),
            buf_pos: 0,
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        if length == 0 {
            return Ok(Bytes::new());
        }
        let end = start
            .checked_add(length as u64)
            .ok_or_else(|| ParquetError::General("parquet range overflow".to_string()))?;
        if end > self.total_size {
            return Err(ParquetError::EOF(format!(
                "requested remote parquet range [{start}..{end}] exceeds {}",
                self.total_size
            )));
        }
        let tail_end = self.tail_start.saturating_add(self.tail_bytes.len() as u64);
        if start >= self.tail_start && end <= tail_end {
            let rel_s = (start - self.tail_start) as usize;
            let rel_e = (end - self.tail_start) as usize;
            return Ok(Bytes::copy_from_slice(&self.tail_bytes[rel_s..rel_e]));
        }
        let chunk = self
            .client
            .get_range_exact(&self.url, start, end - 1)
            .map_err(ParquetError::General)?;
        Ok(Bytes::from(chunk.bytes))
    }
}

fn inspect_remote_parquet(
    client: &Arc<RemoteClient>,
    url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    if opts.with_stats || opts.verify_integrity {
        let reader = RemoteChunkReader::open(Arc::clone(client), url.to_string())?;
        let total_size = reader.total_size;
        let rem_budget = client.remaining_budget()?;
        let mut rep = stats_parquet_reader(reader, display, total_size, opts, Some(rem_budget))?;
        attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
        return Ok(rep);
    }

    let tail = client.get_suffix(url, 65_536)?;
    let total_size = tail.total_size.unwrap_or(tail.bytes.len() as u64);
    if tail.bytes.len() < 12 {
        return Err("remote parquet file smaller than 12-byte PAR1 header/footer".to_string());
    }
    let n = tail.bytes.len();
    if &tail.bytes[n - 4..] != b"PAR1" {
        return Err("invalid remote parquet file: missing trailing PAR1 magic".to_string());
    }
    let footer_len = u32::from_le_bytes(tail.bytes[n - 8..n - 4].try_into().unwrap()) as u64;
    if footer_len == 0 || footer_len > MAX_SINGLE_HEADER_BYTES {
        return Err(format!(
            "invalid remote parquet footer length ({})",
            human_bytes(footer_len)
        ));
    }
    let needed = footer_len + 8;
    let footer_buf: Vec<u8> = if (n as u64) >= needed {
        let start = n - (needed as usize);
        tail.bytes[start..n - 8].to_vec()
    } else {
        if total_size < needed {
            return Err("remote parquet footer length exceeds file size".to_string());
        }
        let start = total_size - needed;
        let end = total_size - 9;
        client.get_range_exact(url, start, end)?.bytes
    };
    let mut rep = inspect_parquet_footer_bytes(&footer_buf, display, total_size, opts)?;
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

fn slice_remote_parquet(
    client: &Arc<RemoteClient>,
    url: &str,
    selector: Option<&str>,
    head: usize,
) -> Result<String, String> {
    let reader = RemoteChunkReader::open(Arc::clone(client), url.to_string())?;
    let rem_budget = client.remaining_budget()?;
    slice_parquet_reader(reader, selector, head, Some(rem_budget))
}

// --- NumPy Remote Peek & Slice ---

fn inspect_remote_npy(
    client: &RemoteClient,
    url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let initial = client.get_range_exact(url, 0, 4095)?;
    let total_size = initial.total_size.unwrap_or(initial.bytes.len() as u64);
    let mut buf = initial.bytes;
    if parse_npy_header(&buf).is_err() && total_size > buf.len() as u64 {
        let extra_end = (65_535u64).min(total_size - 1);
        if extra_end >= buf.len() as u64 {
            let rest = client.get_range_exact(url, buf.len() as u64, extra_end)?;
            buf.extend_from_slice(&rest.bytes);
        }
    }
    let mut rep = inspect_npy_header_bytes(&buf, display, total_size, opts)?;
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

fn slice_remote_npy(
    client: &RemoteClient,
    url: &str,
    display: &str,
    head: usize,
) -> Result<String, String> {
    let initial = client.get_range_exact(url, 0, 4095)?;
    let total_size = initial.total_size.unwrap_or(initial.bytes.len() as u64);
    let hdr = parse_npy_header(&initial.bytes)?;
    let elem_size = dtype_byte_size(&hdr.dtype)
        .ok_or_else(|| format!("unsupported dtype '{}' for slicing", hdr.dtype))?;
    let want_bytes = head.saturating_mul(elem_size) as u64;
    let data_start = hdr.data_offset as u64;
    let payload_end = data_start.saturating_add(want_bytes).min(total_size);
    let slice_bytes = if payload_end <= initial.bytes.len() as u64 {
        initial.bytes[hdr.data_offset..payload_end as usize].to_vec()
    } else if payload_end > data_start {
        client
            .get_range_exact(url, data_start, payload_end - 1)?
            .bytes
    } else {
        Vec::new()
    };
    let vals = decode_values_from_raw_bytes(&slice_bytes, &hdr.dtype, hdr.big_endian, head)
        .ok_or_else(|| format!("unsupported dtype '{}' for slicing", hdr.dtype))?;
    let formatted: Vec<String> = vals.iter().map(|v| format!("{v:.6}")).collect();
    Ok(format!(
        "{display} ({}, {:?}) first {} values ({} fetched / {}):\n[{}]",
        hdr.dtype,
        hdr.shape,
        vals.len(),
        human_bytes(client.fetched()),
        human_bytes(total_size),
        formatted.join(", ")
    ))
}

// --- Remote PyTorch ZIP / ZIP64 Pickle Security Audit & Inspect ---

struct ZipCdEntry {
    name: String,
    compression_method: u16,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
}

fn read_u16_le(b: &[u8], off: usize) -> Result<u16, String> {
    let slice = b
        .get(off..off + 2)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u16::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32, String> {
    let slice = b
        .get(off..off + 4)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u64_le(b: &[u8], off: usize) -> Result<u64, String> {
    let slice = b
        .get(off..off + 8)
        .ok_or_else(|| "truncated ZIP64 header".to_string())?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

fn find_zip_eocd(tail: &[u8]) -> Option<usize> {
    if tail.len() < 22 {
        return None;
    }
    let max_start = tail.len() - 22;
    for i in (0..=max_start).rev() {
        if &tail[i..i + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([tail[i + 20], tail[i + 21]]) as usize;
            if i + 22 + comment_len == tail.len() {
                return Some(i);
            }
        }
    }
    None
}

fn parse_zip_central_directory(cd: &[u8]) -> Result<Vec<ZipCdEntry>, String> {
    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos + 46 <= cd.len() {
        if &cd[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let compression_method = read_u16_le(cd, pos + 10)?;
        let mut compressed_size = read_u32_le(cd, pos + 20)? as u64;
        let mut uncompressed_size = read_u32_le(cd, pos + 24)? as u64;
        let name_len = read_u16_le(cd, pos + 28)? as usize;
        let extra_len = read_u16_le(cd, pos + 30)? as usize;
        let comment_len = read_u16_le(cd, pos + 32)? as usize;
        let mut local_header_offset = read_u32_le(cd, pos + 42)? as u64;

        let name_start = pos + 46;
        let name_end = name_start + name_len;
        let extra_end = name_end + extra_len;
        let next_pos = extra_end + comment_len;
        if next_pos > cd.len() {
            return Err("truncated ZIP central directory entry".to_string());
        }
        let name = String::from_utf8_lossy(&cd[name_start..name_end]).into_owned();

        // Parse ZIP64 extended information extra field (header ID 0x0001) when needed.
        if compressed_size == 0xFFFF_FFFF
            || uncompressed_size == 0xFFFF_FFFF
            || local_header_offset == 0xFFFF_FFFF
        {
            let mut ep = name_end;
            while ep + 4 <= extra_end {
                let tag = read_u16_le(cd, ep)?;
                let sz = read_u16_le(cd, ep + 2)? as usize;
                let data_start = ep + 4;
                let data_end = data_start.saturating_add(sz).min(extra_end);
                if tag == 0x0001 {
                    let mut p = data_start;
                    if uncompressed_size == 0xFFFF_FFFF && p + 8 <= data_end {
                        uncompressed_size = read_u64_le(cd, p)?;
                        p += 8;
                    }
                    if compressed_size == 0xFFFF_FFFF && p + 8 <= data_end {
                        compressed_size = read_u64_le(cd, p)?;
                        p += 8;
                    }
                    if local_header_offset == 0xFFFF_FFFF && p + 8 <= data_end {
                        local_header_offset = read_u64_le(cd, p)?;
                    }
                    break;
                }
                ep = data_end;
            }
        }

        entries.push(ZipCdEntry {
            name,
            compression_method,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });
        pos = next_pos;
        if entries.len() >= 100_000 {
            break;
        }
    }
    Ok(entries)
}

fn fetch_legacy_pytorch_pickle_prefix(
    client: &RemoteClient,
    url: &str,
    known_total: u64,
) -> Result<(Vec<u8>, &'static str, u64), String> {
    let mut buf = Vec::new();
    let mut total_size = known_total;
    let windows: &[u64] = &[
        256 * 1024,
        1024 * 1024,
        4 * 1024 * 1024,
        MAX_SINGLE_HEADER_BYTES,
    ];
    for &target_end in windows {
        let start = buf.len() as u64;
        if total_size > 0 && start >= total_size {
            break;
        }
        let budget_left = client.remaining_budget()?;
        let capped_target = target_end.min(start.saturating_add(budget_left));
        let end = if total_size > 0 {
            capped_target.min(total_size).saturating_sub(1)
        } else {
            capped_target.saturating_sub(1)
        };
        if end < start {
            break;
        }
        let chunk = client.get_range_exact(url, start, end)?;
        if let Some(t) = chunk.total_size {
            total_size = t;
        }
        if chunk.bytes.is_empty() {
            break;
        }
        buf.extend_from_slice(&chunk.bytes);
        if buf.len() < 2 || buf[0] != 0x80 || !(2..=5).contains(&buf[1]) {
            return Err(
                "remote PyTorch file is neither a ZIP archive nor a recognized pickle stream"
                    .to_string(),
            );
        }
        let at_eof = total_size > 0 && (buf.len() as u64) >= total_size;
        if is_complete_pickle_prefix(&buf, at_eof) {
            return Ok((buf, "pickle", total_size));
        }
    }
    Err(format!(
        "remote legacy pickle stream exceeds {} safety cap; download locally to inspect",
        human_bytes(MAX_SINGLE_HEADER_BYTES)
    ))
}

fn fetch_remote_pytorch_pickle(
    client: &RemoteClient,
    url: &str,
) -> Result<(Vec<u8>, &'static str, u64), String> {
    let tail = client.get_suffix(url, 65_557)?;
    let total_size = tail.total_size.unwrap_or(tail.bytes.len() as u64);

    let Some(eocd_pos) = find_zip_eocd(&tail.bytes) else {
        // Small raw pickle fetched completely in the suffix request.
        if tail.start == 0
            && tail.bytes.len() >= 2
            && tail.bytes[0] == 0x80
            && (2..=5).contains(&tail.bytes[1])
        {
            return Ok((tail.bytes, "pickle", total_size));
        }
        // Legacy pre-ZIP PyTorch checkpoints store pickle streams at byte 0 before raw tensor data.
        return fetch_legacy_pytorch_pickle_prefix(client, url, total_size);
    };

    let mut cd_size = read_u32_le(&tail.bytes, eocd_pos + 12)? as u64;
    let mut cd_offset = read_u32_le(&tail.bytes, eocd_pos + 16)? as u64;

    // Support ZIP64 checkpoints (>4 GB) via ZIP64 EOCD locator immediately preceding EOCD.
    if (cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF) && eocd_pos >= 20 {
        let loc_pos = eocd_pos - 20;
        if &tail.bytes[loc_pos..loc_pos + 4] == b"PK\x06\x07" {
            let z64_off = read_u64_le(&tail.bytes, loc_pos + 8)?;
            let z64_bytes = if z64_off >= tail.start
                && ((z64_off - tail.start) as usize) + 56 <= tail.bytes.len()
            {
                let rel = (z64_off - tail.start) as usize;
                tail.bytes[rel..rel + 56].to_vec()
            } else {
                client.get_range_exact(url, z64_off, z64_off + 55)?.bytes
            };
            if z64_bytes.len() >= 56 && &z64_bytes[..4] == b"PK\x06\x06" {
                cd_size = read_u64_le(&z64_bytes, 40)?;
                cd_offset = read_u64_le(&z64_bytes, 48)?;
            }
        }
    }

    if cd_size == 0 || cd_size > MAX_SINGLE_HEADER_BYTES {
        return Err(format!(
            "remote PyTorch ZIP central directory ({}) exceeds safety cap",
            human_bytes(cd_size)
        ));
    }

    let cd_bytes: Vec<u8> = if cd_offset >= tail.start
        && cd_offset
            .checked_add(cd_size)
            .map(|end| end <= tail.start + tail.bytes.len() as u64)
            .unwrap_or(false)
    {
        let rel = (cd_offset - tail.start) as usize;
        tail.bytes[rel..rel + cd_size as usize].to_vec()
    } else {
        client
            .get_range_exact(url, cd_offset, cd_offset + cd_size - 1)?
            .bytes
    };

    let entries = parse_zip_central_directory(&cd_bytes)?;
    let pkl_entry = entries
        .iter()
        .find(|e| e.name == "data.pkl" || e.name.ends_with("/data.pkl"))
        .or_else(|| {
            entries
                .iter()
                .find(|e| e.name.to_ascii_lowercase().ends_with(".pkl"))
        })
        .ok_or_else(|| {
            "remote ZIP archive does not contain a PyTorch data.pkl entry".to_string()
        })?;

    if pkl_entry.compressed_size > MAX_SINGLE_HEADER_BYTES
        || pkl_entry.uncompressed_size > MAX_SINGLE_HEADER_BYTES
    {
        return Err(format!(
            "remote {} ({}) exceeds safety cap",
            pkl_entry.name,
            human_bytes(pkl_entry.uncompressed_size)
        ));
    }

    // Fetch local file header (30 bytes + name + extra) plus exact compressed payload.
    let local_off = pkl_entry.local_header_offset;
    let probe_end = local_off
        .saturating_add(30)
        .saturating_add(pkl_entry.name.len() as u64)
        .saturating_add(512)
        .saturating_add(pkl_entry.compressed_size)
        .min(total_size.saturating_sub(1));
    let mut local_chunk = client.get_range_exact(url, local_off, probe_end)?.bytes;
    if local_chunk.len() < 30 || &local_chunk[..4] != b"PK\x03\x04" {
        return Err("invalid ZIP local file header for remote data.pkl".to_string());
    }
    let lf_name_len = read_u16_le(&local_chunk, 26)? as usize;
    let lf_extra_len = read_u16_le(&local_chunk, 28)? as usize;
    let payload_rel_start = 30 + lf_name_len + lf_extra_len;
    let payload_rel_end = payload_rel_start + pkl_entry.compressed_size as usize;

    if payload_rel_end > local_chunk.len() {
        let missing_start = local_off + local_chunk.len() as u64;
        let missing_end = local_off + payload_rel_end as u64 - 1;
        let more = client.get_range_exact(url, missing_start, missing_end)?;
        local_chunk.extend_from_slice(&more.bytes);
    }
    if payload_rel_end > local_chunk.len() {
        return Err("truncated remote data.pkl payload".to_string());
    }
    let raw_payload = &local_chunk[payload_rel_start..payload_rel_end];

    let pkl_bytes = match pkl_entry.compression_method {
        0 => raw_payload.to_vec(),
        8 => {
            let dec = DeflateDecoder::new(raw_payload);
            let mut out =
                Vec::with_capacity(pkl_entry.uncompressed_size.min(4 * 1024 * 1024) as usize);
            dec.take(MAX_SINGLE_HEADER_BYTES + 1)
                .read_to_end(&mut out)
                .map_err(|e| format!("failed to decompress remote data.pkl: {e}"))?;
            if out.len() as u64 > MAX_SINGLE_HEADER_BYTES {
                return Err("decompressed remote data.pkl exceeds safety cap".to_string());
            }
            out
        }
        other => {
            return Err(format!(
                "unsupported ZIP compression method {other} for remote data.pkl"
            ));
        }
    };

    Ok((pkl_bytes, "pytorch-zip", total_size))
}

fn inspect_remote_pytorch(
    client: &RemoteClient,
    url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let (pkl_bytes, prefix, total_size) = fetch_remote_pytorch_pickle(client, url)?;
    let mut rep = inspect_pickle_bytes(&pkl_bytes, display, prefix, total_size, opts)?;
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

// --- Page-Cached RemoteRangeReader & Remote ONNX ---

struct RemoteRangeReader<'a> {
    client: &'a RemoteClient,
    url: String,
    total_size: u64,
    pos: u64,
    page_size: u64,
    cache: Vec<(u64, Vec<u8>)>,
}

impl<'a> RemoteRangeReader<'a> {
    fn open(client: &'a RemoteClient, url: String) -> Result<Self, String> {
        let initial = client.get_range_exact(&url, 0, RANGE_READER_PAGE_SIZE - 1)?;
        let total_size = initial.total_size.unwrap_or(initial.bytes.len() as u64);
        let mut cache = Vec::with_capacity(RANGE_READER_CACHE_PAGES);
        if !initial.bytes.is_empty() {
            cache.push((0, initial.bytes));
        }
        Ok(Self {
            client,
            url,
            total_size,
            pos: 0,
            page_size: RANGE_READER_PAGE_SIZE,
            cache,
        })
    }

    fn total_size(&self) -> u64 {
        self.total_size
    }

    fn load_page(&mut self, page_idx: u64) -> io::Result<&[u8]> {
        if let Some(pos) = self.cache.iter().position(|(idx, _)| *idx == page_idx) {
            let entry = self.cache.remove(pos);
            self.cache.push(entry);
            return Ok(&self.cache.last().unwrap().1);
        }
        let start = page_idx.saturating_mul(self.page_size);
        if start >= self.total_size {
            return Ok(&[]);
        }
        let end = start
            .saturating_add(self.page_size - 1)
            .min(self.total_size.saturating_sub(1));
        let chunk = self
            .client
            .get_range_exact(&self.url, start, end)
            .map_err(io::Error::other)?;
        if self.cache.len() >= RANGE_READER_CACHE_PAGES {
            self.cache.remove(0);
        }
        self.cache.push((page_idx, chunk.bytes));
        Ok(&self.cache.last().unwrap().1)
    }
}

impl<'a> Read for RemoteRangeReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.total_size {
            return Ok(0);
        }
        let page_idx = self.pos / self.page_size;
        let offset_in_page = (self.pos % self.page_size) as usize;
        let page = self.load_page(page_idx)?;
        if offset_in_page >= page.len() {
            return Ok(0);
        }
        let avail = &page[offset_in_page..];
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.pos = self.pos.saturating_add(n as u64);
        Ok(n)
    }
}

impl<'a> Seek for RemoteRangeReader<'a> {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let base: i128 = match style {
            SeekFrom::Start(off) => off as i128,
            SeekFrom::End(off) => self.total_size as i128 + off as i128,
            SeekFrom::Current(off) => self.pos as i128 + off as i128,
        };
        if base < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek to negative offset",
            ));
        }
        self.pos = base as u64;
        Ok(self.pos)
    }
}

fn inspect_remote_onnx(
    client: &RemoteClient,
    url: &str,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let reader = RemoteRangeReader::open(client, url.to_string())?;
    let total_size = reader.total_size();
    let mut rep = inspect_onnx_stream(reader, total_size, display, opts)?;
    attach_remote_meta(&mut rep, client.fetched(), total_size, client.req_count());
    Ok(rep)
}

// --- Hugging Face Repo Smart Discovery ---

struct HfTreeFile {
    path: String,
    size: u64,
    kind: RemoteKind,
}

fn list_hf_tree(
    client: &RemoteClient,
    repo_id: &str,
    revision: &str,
    is_dataset: bool,
    subpath: Option<&str>,
) -> Result<Vec<HfTreeFile>, String> {
    let endpoint = hf_endpoint();
    let kind_seg = if is_dataset { "datasets" } else { "models" };
    let api_url = match subpath {
        Some(sub) => format!(
            "{endpoint}/api/{kind_seg}/{repo_id}/tree/{revision}/{}?recursive=true",
            sub.trim_matches('/')
        ),
        None if is_dataset => {
            format!("{endpoint}/api/{kind_seg}/{repo_id}/tree/{revision}?recursive=true")
        }
        None => format!("{endpoint}/api/{kind_seg}/{repo_id}/tree/{revision}"),
    };

    let bytes = client.get_small_bytes(&api_url, 4 * 1024 * 1024)?;
    let items: Vec<Value> = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed parsing Hugging Face tree API response: {e}"))?;

    let mut files = Vec::new();
    for item in items {
        if item.get("type").and_then(|v| v.as_str()) != Some("file") {
            continue;
        }
        let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(kind) = infer_kind_from_url(path) else {
            continue;
        };
        let size = item
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(|v| v.as_u64())
            .or_else(|| item.get("size").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        files.push(HfTreeFile {
            path: path.to_string(),
            size,
            kind,
        });
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

fn kind_label(k: RemoteKind) -> &'static str {
    match k {
        RemoteKind::Safetensors => "safetensors",
        RemoteKind::SafetensorsIndex => "safetensors-index",
        RemoteKind::Gguf => "gguf",
        RemoteKind::PyTorch => "pytorch",
        RemoteKind::Parquet => "parquet",
        RemoteKind::Npy => "npy",
        RemoteKind::Onnx => "onnx",
    }
}

fn inspect_hf_repo(
    client: &Arc<RemoteClient>,
    repo_id: &str,
    revision: &str,
    is_dataset: bool,
    subpath: Option<&str>,
    display: &str,
    opts: &InspectOptions,
) -> Result<InspectReport, String> {
    let files = list_hf_tree(client, repo_id, revision, is_dataset, subpath)?;
    if files.is_empty() {
        return Err(format!(
            "no supported model or dataset files found in '{display}'"
        ));
    }

    let endpoint = hf_endpoint();
    // Auto-inspect when the repo clearly has a primary model index or single artifact.
    if let Some(idx) = files
        .iter()
        .find(|f| f.kind == RemoteKind::SafetensorsIndex)
    {
        let url = hf_resolve_url(&endpoint, is_dataset, repo_id, revision, &idx.path);
        return inspect_remote_safetensors_index(client, &url, display, opts);
    }

    let st_files: Vec<&HfTreeFile> = files
        .iter()
        .filter(|f| f.kind == RemoteKind::Safetensors)
        .collect();
    if st_files.len() == 1 {
        let url = hf_resolve_url(&endpoint, is_dataset, repo_id, revision, &st_files[0].path);
        return inspect_remote_safetensors(client, &url, display, opts);
    }

    let gguf_files: Vec<&HfTreeFile> = files
        .iter()
        .filter(|f| f.kind == RemoteKind::Gguf)
        .collect();
    if gguf_files.len() == 1 {
        let url = hf_resolve_url(
            &endpoint,
            is_dataset,
            repo_id,
            revision,
            &gguf_files[0].path,
        );
        return inspect_remote_gguf(client, &url, display, opts);
    }

    let pt_files: Vec<&HfTreeFile> = files
        .iter()
        .filter(|f| f.kind == RemoteKind::PyTorch)
        .collect();
    if pt_files.len() == 1 && files.len() == 1 {
        let url = hf_resolve_url(&endpoint, is_dataset, repo_id, revision, &pt_files[0].path);
        return inspect_remote_pytorch(client, &url, display, opts);
    }

    let pq_files: Vec<&HfTreeFile> = files
        .iter()
        .filter(|f| f.kind == RemoteKind::Parquet)
        .collect();
    if pq_files.len() == 1 && files.len() == 1 {
        let url = hf_resolve_url(&endpoint, is_dataset, repo_id, revision, &pq_files[0].path);
        return inspect_remote_parquet(client, &url, display, opts);
    }

    let onnx_files: Vec<&HfTreeFile> = files
        .iter()
        .filter(|f| f.kind == RemoteKind::Onnx)
        .collect();
    if onnx_files.len() == 1 && files.len() == 1 {
        let url = hf_resolve_url(
            &endpoint,
            is_dataset,
            repo_id,
            revision,
            &onnx_files[0].path,
        );
        return inspect_remote_onnx(client, &url, display, opts);
    }

    fn extract_gguf_quant_tag(path: &str) -> Option<String> {
        let fname = path.rsplit('/').next().unwrap_or(path);
        let stem = fname
            .strip_suffix(".gguf")
            .or_else(|| fname.strip_suffix(".GGUF"))
            .unwrap_or(fname);
        // Strip split suffix like -00001-of-00003 if present.
        let cleaned = if let Some((left, _)) = stem.split_once("-000") {
            left
        } else {
            stem
        };
        let upper = cleaned.to_ascii_uppercase();
        // Look for known quant tokens from the tail (handling Unsloth `UD-Q4_K_XL` too).
        for prefix in [
            "UD-IQ", "UD-Q", "IQ", "TQ", "MXFP", "Q", "BF16", "F16", "FP16", "F32",
        ] {
            if let Some(pos) = upper
                .rfind(&format!("-{prefix}"))
                .or_else(|| upper.rfind(&format!(".{prefix}")))
            {
                let tag = &cleaned[pos + 1..];
                if tag.len() <= 14
                    && tag
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                {
                    return Some(tag.to_string());
                }
            }
        }
        None
    }

    fn rough_gpu_fit_from_size(size_bytes: u64) -> &'static str {
        if size_bytes == 0 {
            return "";
        }
        // Weights + ~25% headroom for KV cache & runtime activations.
        let need = ((size_bytes as f64) * 1.25) as u64;
        const GB: u64 = 1024 * 1024 * 1024;
        if need <= 8 * GB {
            "1x8GB"
        } else if need <= 16 * GB {
            "1x16GB"
        } else if need <= 24 * GB {
            "1x24GB"
        } else if need <= 48 * GB {
            "1x48GB"
        } else if need <= 80 * GB {
            "1x80GB"
        } else if need <= 160 * GB {
            "2x80GB"
        } else if need <= 320 * GB {
            "4x80GB"
        } else {
            "8x80GB+"
        }
    }

    fn summarize_hf_tree_entry(f: &HfTreeFile) -> String {
        if f.kind == RemoteKind::Gguf {
            let fit = rough_gpu_fit_from_size(f.size);
            match (extract_gguf_quant_tag(&f.path), !fit.is_empty()) {
                (Some(tag), true) => format!("{tag} | fit ~{fit}"),
                (Some(tag), false) => tag,
                (None, true) => format!("remote gguf | fit ~{fit}"),
                (None, false) => "remote gguf".to_string(),
            }
        } else {
            format!("remote {}", kind_label(f.kind))
        }
    }

    // Multiple artifacts (e.g. GGUF quantizations or multi-shard Parquet dataset): list cleanly.
    let total_files = files.len();
    let total_bytes: u64 = files.iter().map(|f| f.size).sum();
    let show = if opts.limit == 0 {
        total_files
    } else {
        total_files.min(opts.limit)
    };
    let truncated = total_files.saturating_sub(show);
    let entries: Vec<DirEntrySummary> = files
        .iter()
        .take(show)
        .map(|f| DirEntrySummary {
            name: f.path.clone(),
            format: kind_label(f.kind).to_string(),
            size_bytes: f.size,
            summary: summarize_hf_tree_entry(f),
            status: "OK".to_string(),
            security: None,
        })
        .collect();

    let base_prefix = display.trim_end_matches('/');
    let hint = files
        .first()
        .map(|f| format!("xpeek {base_prefix}/{}", f.path))
        .unwrap_or_default();

    Ok(InspectReport {
        path: display.to_string(),
        format: if is_dataset {
            "hf-dataset".to_string()
        } else {
            "hf-repo".to_string()
        },
        size_bytes: total_bytes,
        elapsed_ms: 0.0,
        security: None,
        model_summary: None,
        lora_summary: None,
        payload: ArtifactPayload::Directory {
            total_files,
            total_bytes,
            entries,
            truncated,
        },
        anomalies: Vec::new(),
        next_hints: if hint.is_empty() {
            Vec::new()
        } else {
            vec![hint]
        },
    })
}

// --- Public Entrypoints ---

pub fn inspect_remote(target: &str, opts: &InspectOptions) -> Result<InspectReport, String> {
    if opts.offline {
        return Err(format!(
            "offline mode enabled; refusing remote target '{target}'"
        ));
    }

    let start = Instant::now();
    let resolved = parse_target(target)?;
    let auth = match &resolved {
        ResolvedTarget::File { auth, .. } => auth.clone(),
        ResolvedTarget::HfRepo { .. } => RemoteAuth::BearerHf,
    };
    let client = Arc::new(RemoteClient::new(opts.remote_budget_mb, auth));

    let mut report = match resolved {
        ResolvedTarget::HfRepo {
            repo_id,
            revision,
            is_dataset,
            subpath,
            display,
        } => inspect_hf_repo(
            &client,
            &repo_id,
            &revision,
            is_dataset,
            subpath.as_deref(),
            &display,
            opts,
        )?,
        ResolvedTarget::File {
            url, display, kind, ..
        } => match kind {
            Some(RemoteKind::Safetensors) => {
                inspect_remote_safetensors(&client, &url, &display, opts)?
            }
            Some(RemoteKind::SafetensorsIndex) => {
                inspect_remote_safetensors_index(&client, &url, &display, opts)?
            }
            Some(RemoteKind::Gguf) => {
                if opts.with_stats && !opts.verify_integrity {
                    return Err(
                        "remote stats on GGUF requires local download or bounded slice (`xpeek slice <url> <tensor>`)"
                            .to_string(),
                    );
                }
                inspect_remote_gguf(&client, &url, &display, opts)?
            }
            Some(RemoteKind::PyTorch) => {
                if opts.with_stats && !opts.verify_integrity {
                    return Err(
                        "remote stats on PyTorch checkpoints is not supported; use `xpeek check <url>` for remote pickle security scanning"
                            .to_string(),
                    );
                }
                inspect_remote_pytorch(&client, &url, &display, opts)?
            }
            Some(RemoteKind::Parquet) => inspect_remote_parquet(&client, &url, &display, opts)?,
            Some(RemoteKind::Npy) => {
                if opts.with_stats && !opts.verify_integrity {
                    return Err(
                        "remote stats on .npy is not supported; use `xpeek slice <url> --head 16` or inspect locally"
                            .to_string(),
                    );
                }
                inspect_remote_npy(&client, &url, &display, opts)?
            }
            Some(RemoteKind::Onnx) => {
                if opts.with_stats && !opts.verify_integrity {
                    return Err(
                        "remote stats on ONNX is not supported; use `xpeek <url>` for metadata or inspect locally"
                            .to_string(),
                    );
                }
                inspect_remote_onnx(&client, &url, &display, opts)?
            }
            None => {
                return Err(format!(
                    "unsupported remote file extension for '{display}' (supported for remote range peek: .safetensors, .safetensors.index.json, .gguf, .onnx, .pt, .pth, .ckpt, .bin, .pkl, .parquet, .npy)"
                ));
            }
        },
    };

    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(report)
}

pub fn slice_remote(
    target: &str,
    selector: Option<&str>,
    head: usize,
    offline: bool,
) -> Result<String, String> {
    slice_remote_with_budget(target, selector, head, offline, DEFAULT_REMOTE_BUDGET_MB)
}

pub fn slice_remote_with_budget(
    target: &str,
    selector: Option<&str>,
    head: usize,
    offline: bool,
    remote_budget_mb: u64,
) -> Result<String, String> {
    if offline {
        return Err(format!(
            "offline mode enabled; refusing remote target '{target}'"
        ));
    }
    let resolved = parse_target(target)?;
    let auth = match &resolved {
        ResolvedTarget::File { auth, .. } => auth.clone(),
        ResolvedTarget::HfRepo { .. } => RemoteAuth::BearerHf,
    };
    let client = Arc::new(RemoteClient::new(remote_budget_mb, auth));
    match resolved {
        ResolvedTarget::File {
            url,
            display,
            kind: Some(RemoteKind::Safetensors),
            ..
        } => slice_remote_safetensors(&client, &url, &display, selector, head, None),
        ResolvedTarget::File {
            url,
            display,
            kind: Some(RemoteKind::SafetensorsIndex),
            ..
        } => slice_remote_safetensors_index(&client, &url, &display, selector, head),
        ResolvedTarget::File {
            url,
            kind: Some(RemoteKind::Parquet),
            ..
        } => slice_remote_parquet(&client, &url, selector, head),
        ResolvedTarget::File {
            url,
            display,
            kind: Some(RemoteKind::Gguf),
            ..
        } => slice_remote_gguf(&client, &url, &display, selector, head),
        ResolvedTarget::File {
            url,
            display,
            kind: Some(RemoteKind::Npy),
            ..
        } => slice_remote_npy(&client, &url, &display, head),
        ResolvedTarget::File { display, .. } => Err(format!(
            "remote slice is supported for .safetensors, .safetensors.index.json, .gguf, .parquet, and .npy files (got '{display}')"
        )),
        ResolvedTarget::HfRepo {
            repo_id,
            revision,
            is_dataset,
            subpath,
            display,
        } => {
            let files = list_hf_tree(&client, &repo_id, &revision, is_dataset, subpath.as_deref())?;
            let endpoint = hf_endpoint();
            if let Some(idx) = files
                .iter()
                .find(|f| f.kind == RemoteKind::SafetensorsIndex)
            {
                let url = hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &idx.path);
                return slice_remote_safetensors_index(&client, &url, &display, selector, head);
            }
            let st_files: Vec<_> = files
                .iter()
                .filter(|f| f.kind == RemoteKind::Safetensors)
                .collect();
            if st_files.len() == 1 {
                let url =
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &st_files[0].path);
                return slice_remote_safetensors(&client, &url, &display, selector, head, None);
            }
            let gguf_files: Vec<_> = files
                .iter()
                .filter(|f| f.kind == RemoteKind::Gguf)
                .collect();
            if gguf_files.len() == 1 {
                let url =
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &gguf_files[0].path);
                return slice_remote_gguf(&client, &url, &display, selector, head);
            }
            let pq_files: Vec<_> = files
                .iter()
                .filter(|f| f.kind == RemoteKind::Parquet)
                .collect();
            if pq_files.len() == 1 {
                let url =
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &pq_files[0].path);
                return slice_remote_parquet(&client, &url, selector, head);
            }
            Err(format!(
                "specify a concrete file to slice in '{display}' (e.g. {display}/model.safetensors)"
            ))
        }
    }
}

#[derive(Debug, Clone)]
pub struct RemoteDiffLoadOpts {
    pub offline: bool,
    pub remote_budget_mb: u64,
    pub filter: Option<String>,
    pub fetch_values: bool,
    pub max_elements: usize,
}

impl Default for RemoteDiffLoadOpts {
    fn default() -> Self {
        Self {
            offline: false,
            remote_budget_mb: DEFAULT_REMOTE_BUDGET_MB,
            filter: None,
            fetch_values: false,
            max_elements: 250_000,
        }
    }
}

pub fn load_remote_named_tensors(
    target: &str,
    offline: bool,
) -> Result<(String, Vec<NamedTensorData>, String), String> {
    load_remote_named_tensors_with_budget(target, offline, DEFAULT_REMOTE_BUDGET_MB)
}

pub fn load_remote_named_tensors_with_budget(
    target: &str,
    offline: bool,
    remote_budget_mb: u64,
) -> Result<(String, Vec<NamedTensorData>, String), String> {
    let (fmt, tensors, note, _) = load_remote_named_tensors_opts(
        target,
        &RemoteDiffLoadOpts {
            offline,
            remote_budget_mb,
            ..Default::default()
        },
    )?;
    Ok((fmt, tensors, note))
}

pub fn load_remote_named_tensors_opts(
    target: &str,
    opts: &RemoteDiffLoadOpts,
) -> Result<(String, Vec<NamedTensorData>, String, Option<GgufArchMeta>), String> {
    if opts.offline {
        return Err(format!(
            "offline mode enabled; refusing remote target '{target}'"
        ));
    }
    let matcher = match &opts.filter {
        Some(pat) => Some(
            Glob::new(pat)
                .map_err(|e| format!("invalid filter glob '{pat}': {e}"))?
                .compile_matcher(),
        ),
        None => None,
    };
    let name_matches = |name: &str| -> bool {
        match &matcher {
            Some(m) => m.is_match(name) || m.is_match(canonical_tensor_name(name)),
            None => true,
        }
    };

    let resolved = parse_target(target)?;
    let auth = match &resolved {
        ResolvedTarget::File { auth, .. } => auth.clone(),
        ResolvedTarget::HfRepo { .. } => RemoteAuth::BearerHf,
    };
    let client = RemoteClient::new(opts.remote_budget_mb, auth);

    let (url, kind) = match resolved {
        ResolvedTarget::File {
            url, kind: Some(k), ..
        } => (url, k),
        ResolvedTarget::File { display, .. } => {
            return Err(format!("unsupported remote file for diff: '{display}'"));
        }
        ResolvedTarget::HfRepo {
            repo_id,
            revision,
            is_dataset,
            subpath,
            display,
        } => {
            let files = list_hf_tree(&client, &repo_id, &revision, is_dataset, subpath.as_deref())?;
            let endpoint = hf_endpoint();
            if let Some(idx) = files
                .iter()
                .find(|f| f.kind == RemoteKind::SafetensorsIndex)
            {
                (
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &idx.path),
                    RemoteKind::SafetensorsIndex,
                )
            } else if let Some(st) = files.iter().find(|f| f.kind == RemoteKind::Safetensors) {
                (
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &st.path),
                    RemoteKind::Safetensors,
                )
            } else if let Some(gg) = files.iter().find(|f| f.kind == RemoteKind::Gguf) {
                (
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &gg.path),
                    RemoteKind::Gguf,
                )
            } else if let Some(pt) = files.iter().find(|f| f.kind == RemoteKind::PyTorch) {
                (
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &pt.path),
                    RemoteKind::PyTorch,
                )
            } else if let Some(ox) = files.iter().find(|f| f.kind == RemoteKind::Onnx) {
                (
                    hf_resolve_url(&endpoint, is_dataset, &repo_id, &revision, &ox.path),
                    RemoteKind::Onnx,
                )
            } else {
                return Err(format!(
                    "could not pick a single tensor artifact in '{display}'; pass the full file path"
                ));
            }
        }
    };

    let is_hf_url = matches!(client.auth, RemoteAuth::BearerHf) || url.starts_with(&client.hf_base);
    let mut gguf_meta: Option<GgufArchMeta> = None;
    let mut fetched_values = false;
    let mut extra_note: Option<String> = None;

    if is_hf_url && matches!(kind, RemoteKind::Safetensors | RemoteKind::SafetensorsIndex) {
        let cfg = try_fetch_sibling_json(&client, &url, "config.json");
        if let Some(info) = try_fetch_remote_hf_chat_template(&client, &url, cfg.as_deref()) {
            let meta = GgufArchMeta {
                arch: None,
                head_count: None,
                head_count_kv: None,
                chat_template_sha256: info
                    .raw_template
                    .as_deref()
                    .map(crate::model_meta::hash_chat_template),
                bos_token_id: info.bos_token_id,
                eos_token_id: info.eos_token_id,
            };
            if meta.chat_template_sha256.is_some()
                || meta.bos_token_id.is_some()
                || meta.eos_token_id.is_some()
            {
                gguf_meta = Some(meta);
            }
        }
    }

    let (fmt, tensors) = match kind {
        RemoteKind::Safetensors => {
            let (parsed, total_size) = fetch_safetensors_header(&client, &url, 65_536)?;
            let matched: Vec<_> = parsed
                .tensors
                .into_iter()
                .filter(|t| name_matches(&t.name))
                .collect();
            let want_vals = opts.fetch_values || (matcher.is_some() && matched.len() <= 8);
            let mut est_bytes = 0u64;
            if want_vals {
                for t in &matched {
                    let nbytes = t.end.saturating_sub(t.start) as u64;
                    let want = if opts.max_elements > 0 {
                        dtype_byte_size(&t.dtype)
                            .map(|es| (opts.max_elements as u64).saturating_mul(es as u64))
                            .unwrap_or(nbytes)
                            .min(nbytes)
                    } else {
                        nbytes
                    };
                    est_bytes = est_bytes.saturating_add(want);
                }
            }
            let do_fetch = if want_vals && !matched.is_empty() {
                let rem = client.remaining_budget()?;
                if est_bytes > rem {
                    if opts.fetch_values {
                        return Err(format!(
                            "remote --values diff requires {} exceeding remaining {} budget; narrow --filter, lower --max-elements, or pass --remote-budget-mb <N>",
                            human_bytes(est_bytes),
                            human_bytes(rem)
                        ));
                    }
                    extra_note = Some(format!(
                        "schema-only ({} needed > {} budget)",
                        human_bytes(est_bytes),
                        human_bytes(rem)
                    ));
                    false
                } else {
                    true
                }
            } else {
                false
            };

            let mut out = Vec::with_capacity(matched.len());
            if do_fetch {
                let data_off = parsed.data_offset as u64;
                let max_el = opts.max_elements;
                for batch in matched.chunks(REMOTE_VALUE_BATCH_SIZE) {
                    let res: Vec<Result<NamedTensorData, String>> = std::thread::scope(|s| {
                        let handles: Vec<_> = batch
                            .iter()
                            .map(|t| {
                                let client_r = &client;
                                let url_r = &url;
                                s.spawn(move || {
                                    let nbytes = t.end.saturating_sub(t.start) as u64;
                                    let want = if max_el > 0 {
                                        dtype_byte_size(&t.dtype)
                                            .map(|es| (max_el as u64).saturating_mul(es as u64))
                                            .unwrap_or(nbytes)
                                            .min(nbytes)
                                    } else {
                                        nbytes
                                    };
                                    let values = if want > 0 {
                                        let abs_start = data_off.saturating_add(t.start as u64);
                                        let abs_end = abs_start.saturating_add(want - 1);
                                        if total_size == 0 || abs_end < total_size {
                                            let chunk = client_r
                                                .get_range_exact(url_r, abs_start, abs_end)?;
                                            decode_values_from_raw_bytes(
                                                &chunk.bytes,
                                                &t.dtype,
                                                false,
                                                max_el,
                                            )
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    Ok(NamedTensorData {
                                        name: t.name.clone(),
                                        shape: t.shape.clone(),
                                        dtype: t.dtype.clone(),
                                        values,
                                    })
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err("remote safetensors value fetch thread panicked"
                                        .to_string())
                                })
                            })
                            .collect()
                    });
                    for item in res {
                        let td = item?;
                        if td.values.is_some() {
                            fetched_values = true;
                        }
                        out.push(td);
                    }
                }
            } else {
                for t in matched {
                    out.push(NamedTensorData {
                        name: t.name,
                        shape: t.shape,
                        dtype: t.dtype,
                        values: None,
                    });
                }
            }
            ("safetensors (remote)".to_string(), out)
        }
        RemoteKind::SafetensorsIndex => {
            let ParsedRemoteIndex { weight_map, .. } = parse_safetensors_index_json(&client, &url)?;
            let matched_pairs: Vec<(String, String)> = weight_map
                .iter()
                .filter(|(name, _)| name_matches(name))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let want_vals = opts.fetch_values || (matcher.is_some() && matched_pairs.len() <= 8);
            if want_vals && !matched_pairs.is_empty() {
                let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
                for (tname, shard) in &matched_pairs {
                    by_shard
                        .entry(shard.clone())
                        .or_default()
                        .push(tname.clone());
                }
                let mut shard_headers: BTreeMap<String, (ParsedHeader, u64)> = BTreeMap::new();
                let mut est_bytes = 0u64;
                for (shard, names) in &by_shard {
                    let shard_url = sibling_url(&url, shard);
                    let (parsed, sz) = fetch_safetensors_header(&client, &shard_url, 16_384)?;
                    for name in names {
                        if let Some(t) = parsed.tensors.iter().find(|x| &x.name == name) {
                            let nbytes = t.end.saturating_sub(t.start) as u64;
                            let want = if opts.max_elements > 0 {
                                dtype_byte_size(&t.dtype)
                                    .map(|es| (opts.max_elements as u64).saturating_mul(es as u64))
                                    .unwrap_or(nbytes)
                                    .min(nbytes)
                            } else {
                                nbytes
                            };
                            est_bytes = est_bytes.saturating_add(want);
                        }
                    }
                    shard_headers.insert(shard.clone(), (parsed, sz));
                }
                let rem = client.remaining_budget()?;
                let do_fetch = if est_bytes > rem {
                    if opts.fetch_values {
                        return Err(format!(
                            "remote sharded --values diff requires {} exceeding remaining {} budget; narrow --filter, lower --max-elements, or pass --remote-budget-mb <N>",
                            human_bytes(est_bytes),
                            human_bytes(rem)
                        ));
                    }
                    extra_note = Some(format!(
                        "schema-only ({} needed > {} budget)",
                        human_bytes(est_bytes),
                        human_bytes(rem)
                    ));
                    false
                } else {
                    true
                };
                let mut out = Vec::with_capacity(matched_pairs.len());
                if do_fetch {
                    let max_el = opts.max_elements;
                    for batch in matched_pairs.chunks(REMOTE_VALUE_BATCH_SIZE) {
                        let res: Vec<Result<Option<NamedTensorData>, String>> =
                            std::thread::scope(|s| {
                                let handles: Vec<_> = batch
                                    .iter()
                                    .map(|(tname, shard)| {
                                        let client_r = &client;
                                        let url_r = &url;
                                        let headers_r = &shard_headers;
                                        s.spawn(move || {
                                            let Some((parsed, sz)) = headers_r.get(shard) else {
                                                return Ok(None);
                                            };
                                            let Some(t) =
                                                parsed.tensors.iter().find(|x| x.name == *tname)
                                            else {
                                                return Ok(None);
                                            };
                                            let nbytes = t.end.saturating_sub(t.start) as u64;
                                            let want = if max_el > 0 {
                                                dtype_byte_size(&t.dtype)
                                                    .map(|es| {
                                                        (max_el as u64).saturating_mul(es as u64)
                                                    })
                                                    .unwrap_or(nbytes)
                                                    .min(nbytes)
                                            } else {
                                                nbytes
                                            };
                                            let values = if want > 0 {
                                                let shard_url = sibling_url(url_r, shard);
                                                let abs_start = (parsed.data_offset as u64)
                                                    .saturating_add(t.start as u64);
                                                let abs_end = abs_start.saturating_add(want - 1);
                                                if *sz == 0 || abs_end < *sz {
                                                    let chunk = client_r.get_range_exact(
                                                        &shard_url, abs_start, abs_end,
                                                    )?;
                                                    decode_values_from_raw_bytes(
                                                        &chunk.bytes,
                                                        &t.dtype,
                                                        false,
                                                        max_el,
                                                    )
                                                } else {
                                                    None
                                                }
                                            } else {
                                                None
                                            };
                                            Ok(Some(NamedTensorData {
                                                name: t.name.clone(),
                                                shape: t.shape.clone(),
                                                dtype: t.dtype.clone(),
                                                values,
                                            }))
                                        })
                                    })
                                    .collect();
                                handles
                                    .into_iter()
                                    .map(|h| {
                                        h.join().unwrap_or_else(|_| {
                                            Err("remote sharded value fetch thread panicked"
                                                .to_string())
                                        })
                                    })
                                    .collect()
                            });
                        for item in res {
                            if let Some(td) = item? {
                                if td.values.is_some() {
                                    fetched_values = true;
                                }
                                out.push(td);
                            }
                        }
                    }
                } else {
                    for (tname, shard) in matched_pairs {
                        let Some((parsed, _)) = shard_headers.get(&shard) else {
                            continue;
                        };
                        let Some(t) = parsed.tensors.iter().find(|x| x.name == tname) else {
                            continue;
                        };
                        out.push(NamedTensorData {
                            name: t.name.clone(),
                            shape: t.shape.clone(),
                            dtype: t.dtype.clone(),
                            values: None,
                        });
                    }
                }
                (
                    format!("safetensors ({} shards touched, remote)", by_shard.len()),
                    out,
                )
            } else {
                let rep = inspect_remote_safetensors_index(
                    &client,
                    &url,
                    target,
                    &InspectOptions {
                        limit: 0,
                        remote_budget_mb: opts.remote_budget_mb,
                        ..Default::default()
                    },
                )?;
                let out = match rep.payload {
                    ArtifactPayload::TensorTree { tensors, .. } => tensors
                        .into_iter()
                        .filter(|t| name_matches(&t.name))
                        .map(|t| NamedTensorData {
                            name: t.name,
                            shape: t.shape,
                            dtype: t.dtype,
                            values: None,
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                (format!("{} (remote)", rep.format), out)
            }
        }
        RemoteKind::Gguf => {
            let (buf, total_size) = fetch_gguf_header_prefix(&client, &url)?;
            let parsed = parse_gguf_header(&buf)?;
            gguf_meta = Some(extract_gguf_arch_meta_with_arrays(
                &parsed.metadata,
                &parsed.layer_arrays,
                parsed.chat_template_raw.as_deref(),
            ));
            let matched: Vec<_> = parsed
                .tensors
                .into_iter()
                .filter(|t| name_matches(&t.name))
                .collect();
            let want_vals = opts.fetch_values || (matcher.is_some() && matched.len() <= 8);
            let mut est_bytes = 0u64;
            if want_vals {
                for t in &matched {
                    if supports_gguf_dequant(&t.dtype) && t.block_elems > 0 && t.bytes_per_block > 0
                    {
                        let want_elems = if opts.max_elements > 0 {
                            (opts.max_elements as u64).min(t.numel)
                        } else {
                            t.numel
                        };
                        let blks = want_elems.div_ceil(t.block_elems);
                        let wb = blks.saturating_mul(t.bytes_per_block).min(t.nbytes);
                        est_bytes = est_bytes.saturating_add(wb);
                    }
                }
            }
            let do_fetch = if want_vals && !matched.is_empty() {
                let rem = client.remaining_budget()?;
                if est_bytes > rem {
                    if opts.fetch_values {
                        return Err(format!(
                            "remote GGUF --values diff requires {} exceeding remaining {} budget; narrow --filter, lower --max-elements, or pass --remote-budget-mb <N>",
                            human_bytes(est_bytes),
                            human_bytes(rem)
                        ));
                    }
                    extra_note = Some(format!(
                        "schema-only ({} needed > {} budget)",
                        human_bytes(est_bytes),
                        human_bytes(rem)
                    ));
                    false
                } else {
                    true
                }
            } else {
                false
            };

            let mut out = Vec::with_capacity(matched.len());
            if do_fetch {
                let data_off = parsed.data_offset;
                let max_el = opts.max_elements;
                let buf_ref = &buf;
                for batch in matched.chunks(REMOTE_VALUE_BATCH_SIZE) {
                    let res: Vec<Result<NamedTensorData, String>> = std::thread::scope(|s| {
                        let handles: Vec<_> = batch
                            .iter()
                            .map(|t| {
                                let client_r = &client;
                                let url_r = &url;
                                s.spawn(move || {
                                    let values = if supports_gguf_dequant(&t.dtype)
                                        && t.block_elems > 0
                                        && t.bytes_per_block > 0
                                    {
                                        let want_elems = if max_el > 0 {
                                            (max_el as u64).min(t.numel)
                                        } else {
                                            t.numel
                                        };
                                        let blks = want_elems.div_ceil(t.block_elems);
                                        let wb =
                                            blks.saturating_mul(t.bytes_per_block).min(t.nbytes);
                                        if wb > 0 {
                                            let abs_start = data_off.saturating_add(t.offset);
                                            let abs_end = abs_start.saturating_add(wb - 1);
                                            if total_size == 0 || abs_end < total_size {
                                                let raw_bytes: Vec<u8> = if (abs_end + 1)
                                                    <= buf_ref.len() as u64
                                                {
                                                    buf_ref[abs_start as usize..=(abs_end as usize)]
                                                        .to_vec()
                                                } else {
                                                    client_r
                                                        .get_range_exact(url_r, abs_start, abs_end)?
                                                        .bytes
                                                };
                                                decode_gguf_values(
                                                    &raw_bytes, &t.dtype, t.numel, max_el,
                                                )
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    Ok(NamedTensorData {
                                        name: t.name.clone(),
                                        shape: t.shape.clone(),
                                        dtype: t.dtype.clone(),
                                        values,
                                    })
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err("remote gguf value fetch thread panicked".to_string())
                                })
                            })
                            .collect()
                    });
                    for item in res {
                        let td = item?;
                        if td.values.is_some() {
                            fetched_values = true;
                        }
                        out.push(td);
                    }
                }
            } else {
                for t in matched {
                    out.push(NamedTensorData {
                        name: t.name,
                        shape: t.shape,
                        dtype: t.dtype,
                        values: None,
                    });
                }
            }
            let _ = load_gguf_diff_bytes;
            (format!("gguf v{} (remote)", parsed.version), out)
        }
        RemoteKind::PyTorch => {
            let (pkl_bytes, prefix, _) = fetch_remote_pytorch_pickle(&client, &url)?;
            let (fmt, out) = load_pickle_bytes_for_diff(&pkl_bytes, prefix)?;
            let filtered = out.into_iter().filter(|t| name_matches(&t.name)).collect();
            (format!("{fmt} (remote)"), filtered)
        }
        RemoteKind::Npy => {
            let initial = client.get_range_exact(&url, 0, 4095)?;
            let (fmt, mut out) = load_npy_header_for_diff(&initial.bytes)?;
            if opts.fetch_values {
                if let Ok(hdr) = parse_npy_header(&initial.bytes) {
                    if let Some(es) = dtype_byte_size(&hdr.dtype) {
                        let numel = hdr
                            .shape
                            .iter()
                            .copied()
                            .fold(1u64, |a, d| a.saturating_mul(d));
                        let want_elems = if opts.max_elements > 0 {
                            (opts.max_elements as u64).min(numel)
                        } else {
                            numel
                        };
                        let wb = want_elems.saturating_mul(es as u64);
                        let rem = client.remaining_budget()?;
                        if wb > rem {
                            return Err(format!(
                                "remote .npy --values diff requires {} exceeding remaining {} budget",
                                human_bytes(wb),
                                human_bytes(rem)
                            ));
                        }
                        if wb > 0 {
                            let abs_start = hdr.data_offset as u64;
                            let abs_end = abs_start.saturating_add(wb - 1);
                            let raw = if (abs_end + 1) <= initial.bytes.len() as u64 {
                                initial.bytes[abs_start as usize..=(abs_end as usize)].to_vec()
                            } else {
                                client.get_range_exact(&url, abs_start, abs_end)?.bytes
                            };
                            if let Some(t) = out.first_mut() {
                                t.values = decode_values_from_raw_bytes(
                                    &raw,
                                    &hdr.dtype,
                                    hdr.big_endian,
                                    opts.max_elements,
                                );
                                fetched_values = t.values.is_some();
                            }
                        }
                    }
                }
            }
            (format!("{fmt} (remote)"), out)
        }
        RemoteKind::Onnx => {
            let reader = RemoteRangeReader::open(&client, url)?;
            let total_size = reader.total_size();
            let (fmt, out) = load_onnx_diff_stream(reader, total_size)?;
            let filtered = out.into_iter().filter(|t| name_matches(&t.name)).collect();
            (format!("{fmt} (remote)"), filtered)
        }
        RemoteKind::Parquet => {
            return Err("remote Parquet diff uses table schema comparison".to_string());
        }
    };

    let mode_lbl = if fetched_values {
        "remote value diff"
    } else {
        "remote schema diff"
    };
    let mut note = format!(
        "{mode_lbl} fetched {} ({} req{})",
        human_bytes(client.fetched()),
        client.req_count(),
        if client.req_count() == 1 { "" } else { "s" }
    );
    if let Some(ex) = extra_note {
        note.push_str(&format!(" [{ex}]"));
    }
    Ok((fmt, tensors, note, gguf_meta))
}

pub fn is_remote_parquet(target: &str) -> bool {
    matches!(infer_kind_from_url(target), Some(RemoteKind::Parquet))
}
