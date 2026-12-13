use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

pub const EMPTY_PAYLOAD_SHA256: &str =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

#[derive(Debug, Clone)]
pub struct AwsCreds {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
    pub region: String,
    pub endpoint_url: Option<String>,
}

impl AwsCreds {
    pub fn from_env() -> Option<Self> {
        let access_key_id = std::env::var("AWS_ACCESS_KEY_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        let secret_access_key = std::env::var("AWS_SECRET_ACCESS_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        let session_token = std::env::var("AWS_SESSION_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let (region, endpoint_url) = endpoint_and_region_from_env();
        Some(Self {
            access_key_id,
            secret_access_key,
            session_token,
            region,
            endpoint_url,
        })
    }
}

pub fn endpoint_and_region_from_env() -> (String, Option<String>) {
    let region = std::env::var("AWS_REGION")
        .ok()
        .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "us-east-1".to_string());
    let endpoint_url = std::env::var("AWS_ENDPOINT_URL")
        .ok()
        .or_else(|| std::env::var("AWS_ENDPOINT_URL_S3").ok())
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty());
    (region, endpoint_url)
}

pub fn parse_s3_uri(uri: &str) -> Result<(String, String), String> {
    let Some(rest) = uri.strip_prefix("s3://") else {
        return Err(format!("not an s3:// URI: '{uri}'"));
    };
    let rest = rest.trim_start_matches('/');
    let Some((bucket, key)) = rest.split_once('/') else {
        return Err(format!(
            "incomplete s3:// URI '{uri}' (expected s3://bucket/key)"
        ));
    };
    if bucket.is_empty() || key.is_empty() {
        return Err(format!(
            "incomplete s3:// URI '{uri}' (expected s3://bucket/key)"
        ));
    }
    Ok((bucket.to_string(), key.to_string()))
}

pub fn uri_encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(b as char);
            }
            _ => {
                out.push('%');
                out.push(hex_upper((b >> 4) & 0x0F));
                out.push(hex_upper(b & 0x0F));
            }
        }
    }
    out
}

fn hex_upper(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'A' + (n - 10)) as char,
        _ => '0',
    }
}

fn hex_lower_bytes(bytes: &[u8]) -> String {
    const TABLE: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(TABLE[(b >> 4) as usize] as char);
        out.push(TABLE[(b & 0x0F) as usize] as char);
    }
    out
}

/// Resolve an S3 bucket/key into `(full_url, host_header, canonical_uri)`.
pub fn resolve_s3_url(
    bucket: &str,
    key: &str,
    region: &str,
    endpoint_url: Option<&str>,
) -> (String, String, String) {
    let encoded_key = uri_encode_path(key.trim_start_matches('/'));
    if let Some(ep) = endpoint_url {
        let ep_clean = ep.trim_end_matches('/');
        let after_scheme = ep_clean
            .split_once("://")
            .map(|(_, rest)| rest)
            .unwrap_or(ep_clean);
        let (host, base_path) = match after_scheme.split_once('/') {
            Some((h, p)) => (h.to_string(), format!("/{}", p.trim_matches('/'))),
            None => (after_scheme.to_string(), String::new()),
        };
        let canonical_uri = format!("{base_path}/{bucket}/{encoded_key}");
        let full_url = format!("{ep_clean}/{bucket}/{encoded_key}");
        return (full_url, host, canonical_uri);
    }

    if bucket.contains('.') {
        let host = format!("s3.{region}.amazonaws.com");
        let canonical_uri = format!("/{bucket}/{encoded_key}");
        let full_url = format!("https://{host}{canonical_uri}");
        (full_url, host, canonical_uri)
    } else {
        let host = format!("{bucket}.s3.{region}.amazonaws.com");
        let canonical_uri = format!("/{encoded_key}");
        let full_url = format!("https://{host}{canonical_uri}");
        (full_url, host, canonical_uri)
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex_lower_bytes(&h.finalize())
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts keys of any length");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

/// Howard Hinnant's civil-from-days algorithm converting Unix epoch seconds to `(YYYYMMDDTHHMMSSZ, YYYYMMDD)`.
pub fn format_amz_timestamps(now_utc: SystemTime) -> (String, String) {
    let secs = now_utc
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    let date_stamp = format!("{year:04}{m:02}{d:02}");
    let amz_date = format!("{date_stamp}T{hour:02}{min:02}{sec:02}Z");
    (amz_date, date_stamp)
}

pub fn sign_request_headers_with_timestamp(
    method: &str,
    host: &str,
    canonical_uri: &str,
    canonical_query: &str,
    range: Option<&str>,
    creds: &AwsCreds,
    amz_date: &str,
) -> Vec<(String, String)> {
    let date_stamp = &amz_date[..8.min(amz_date.len())];
    let mut canon_headers: Vec<(&str, String)> = vec![
        ("host", host.trim().to_string()),
        ("x-amz-content-sha256", EMPTY_PAYLOAD_SHA256.to_string()),
        ("x-amz-date", amz_date.to_string()),
    ];
    if let Some(r) = range {
        canon_headers.push(("range", r.trim().to_string()));
    }
    if let Some(tok) = &creds.session_token {
        canon_headers.push(("x-amz-security-token", tok.trim().to_string()));
    }
    canon_headers.sort_by(|a, b| a.0.cmp(b.0));

    let mut canonical_headers_str = String::new();
    let mut signed_names = Vec::with_capacity(canon_headers.len());
    for (k, v) in &canon_headers {
        canonical_headers_str.push_str(k);
        canonical_headers_str.push(':');
        canonical_headers_str.push_str(v);
        canonical_headers_str.push('\n');
        signed_names.push(*k);
    }
    let signed_headers = signed_names.join(";");

    let canonical_request = format!(
        "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers_str}\n{signed_headers}\n{EMPTY_PAYLOAD_SHA256}"
    );
    let scope = format!("{date_stamp}/{}/s3/aws4_request", creds.region);
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    );

    let k_secret = format!("AWS4{}", creds.secret_access_key);
    let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, creds.region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex_lower_bytes(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
        creds.access_key_id
    );

    let mut out = vec![
        ("x-amz-date".to_string(), amz_date.to_string()),
        (
            "x-amz-content-sha256".to_string(),
            EMPTY_PAYLOAD_SHA256.to_string(),
        ),
        ("Authorization".to_string(), authorization),
    ];
    if let Some(tok) = &creds.session_token {
        out.push(("x-amz-security-token".to_string(), tok.clone()));
    }
    out
}

pub fn sign_get_headers(
    host: &str,
    canonical_uri: &str,
    canonical_query: &str,
    range: Option<&str>,
    creds: &AwsCreds,
    now_utc: SystemTime,
) -> Vec<(String, String)> {
    let (amz_date, _) = format_amz_timestamps(now_utc);
    sign_request_headers_with_timestamp(
        "GET",
        host,
        canonical_uri,
        canonical_query,
        range,
        creds,
        &amz_date,
    )
}
