use crate::ir::{human_bytes, Anomaly, LoraLayerMetric, LoraSummary, ModelSummary, Severity};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const LORA_EIGENSOLVER_MAX_RANK: usize = 128;

// --- GPU Fit & VRAM Formatting ---

#[derive(Debug, Clone, Copy, Default)]
struct KvCacheSpec {
    /// Bytes/token in FP16 for full global attention layers (grows linearly with ctx).
    full_bpt_fp16: u64,
    /// Bytes/token in FP16 for sliding-window layers (capped at `min(ctx, sliding_window)`).
    sliding_bpt_fp16: u64,
    /// Sliding window token cap (0 when there are no sliding-window layers).
    sliding_window: u64,
    /// Fixed per-sequence recurrent state bytes (FP32) for linear-attention / SSM / DeltaNet layers.
    fixed_state_bytes: u64,
}

impl KvCacheSpec {
    fn linear(bpt_fp16: u64) -> Self {
        Self {
            full_bpt_fp16: bpt_fp16,
            sliding_bpt_fp16: 0,
            sliding_window: 0,
            fixed_state_bytes: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.full_bpt_fp16 == 0 && self.sliding_bpt_fp16 == 0 && self.fixed_state_bytes == 0
    }

    fn fp16_bytes_at(&self, ctx: u64) -> u64 {
        let full = self.full_bpt_fp16.saturating_mul(ctx);
        let swa_ctx = if self.sliding_window > 0 {
            ctx.min(self.sliding_window)
        } else {
            0
        };
        let swa = self.sliding_bpt_fp16.saturating_mul(swa_ctx);
        full.saturating_add(swa)
            .saturating_add(self.fixed_state_bytes)
    }

    fn q8_0_bytes_at(&self, ctx: u64) -> u64 {
        let full = self.full_bpt_fp16.saturating_mul(ctx);
        let swa_ctx = if self.sliding_window > 0 {
            ctx.min(self.sliding_window)
        } else {
            0
        };
        let swa = self.sliding_bpt_fp16.saturating_mul(swa_ctx);
        // Q8_0 KV cache uses 17/16 bytes per scalar (34 bytes per 32-element block) vs 2 bytes for FP16.
        // Recurrent SSM/DeltaNet states stay in FP32.
        let attn_q8 = full.saturating_add(swa).saturating_mul(17) / 32;
        attn_q8.saturating_add(self.fixed_state_bytes)
    }

    fn reported_bpt_fp16(&self) -> Option<u64> {
        if self.full_bpt_fp16 > 0 {
            Some(self.full_bpt_fp16)
        } else if self.sliding_bpt_fp16 > 0 {
            Some(self.sliding_bpt_fp16)
        } else {
            None
        }
    }
}

fn estimate_gpu_fit_spec(
    weights_bytes: u64,
    kv_spec: Option<KvCacheSpec>,
    max_ctx: Option<u64>,
) -> String {
    let ctx_tier = max_ctx.map(|m| m.min(8192)).unwrap_or(8192);
    let kv_8k = kv_spec.map(|s| s.fp16_bytes_at(ctx_tier)).unwrap_or(0);
    let need = ((weights_bytes.saturating_add(kv_8k)) as f64 * 1.10) as u64;
    const GB: u64 = 1024 * 1024 * 1024;
    if need <= 8 * GB {
        "1x8GB".to_string()
    } else if need <= 16 * GB {
        "1x16GB".to_string()
    } else if need <= 24 * GB {
        "1x24GB".to_string()
    } else if need <= 48 * GB {
        "1x48GB (or Mac 64GB)".to_string()
    } else if need <= 80 * GB {
        "1x80GB (or Mac 128GB)".to_string()
    } else if need <= 160 * GB {
        "2x80GB".to_string()
    } else if need <= 320 * GB {
        "4x80GB".to_string()
    } else if need <= 640 * GB {
        "8x80GB".to_string()
    } else {
        let gpus = need.div_ceil(80 * GB);
        format!("{gpus}x80GB")
    }
}

fn estimate_gpu_fit(
    weights_bytes: u64,
    kv_bytes_per_tok_fp16: Option<u64>,
    max_ctx: Option<u64>,
) -> String {
    estimate_gpu_fit_spec(
        weights_bytes,
        kv_bytes_per_tok_fp16.map(KvCacheSpec::linear),
        max_ctx,
    )
}

fn format_vram_tiers_spec(
    weights_bytes: u64,
    kv_spec: Option<KvCacheSpec>,
    max_ctx: Option<u64>,
) -> String {
    let Some(spec) = kv_spec.filter(|s| !s.is_empty()) else {
        return format!("{} weights", human_bytes(weights_bytes));
    };
    let cap_ctx = max_ctx.unwrap_or(32_768);
    let mut tiers: Vec<(u64, String)> = Vec::new();
    for &(ctx, label) in &[
        (4096u64, "4K"),
        (8192u64, "8K"),
        (32_768u64, "32K"),
        (131_072u64, "128K"),
    ] {
        if ctx <= cap_ctx {
            tiers.push((ctx, label.to_string()));
        }
    }
    if tiers.is_empty() && cap_ctx > 0 {
        tiers.push((cap_ctx, format!("{cap_ctx}")));
    }
    // Keep at most 3 tiers for crisp display (4K, 8K, 32K).
    let shown: &[(u64, String)] = if tiers.len() > 3 {
        &tiers[..3]
    } else {
        &tiers[..]
    };
    let fp16_parts: Vec<String> = shown
        .iter()
        .map(|(ctx, lbl)| format!("+{} @{lbl}", human_bytes(spec.fp16_bytes_at(*ctx))))
        .collect();
    let q8_8k = shown
        .iter()
        .find(|(ctx, _)| *ctx == 8192)
        .or_else(|| shown.first())
        .map(|(ctx, lbl)| {
            format!(
                " | +{} @{lbl} q8_0 kv",
                human_bytes(spec.q8_0_bytes_at(*ctx))
            )
        })
        .unwrap_or_default();

    format!(
        "{} weights ({} fp16 kv){q8_8k}",
        human_bytes(weights_bytes),
        fp16_parts.join(", ")
    )
}

pub fn is_routed_expert_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("shared_expert")
        || lower.contains("shared_experts")
        || lower.contains("_shexp")
    {
        return false;
    }
    lower.contains(".experts.")
        || lower.contains(".block_sparse_moe.experts.")
        || (lower.contains("ffn_") && lower.contains("_exps"))
        || is_numbered_gguf_expert(&lower)
}

fn is_numbered_gguf_expert(lower: &str) -> bool {
    // Matches GGUF per-expert names like `blk.0.ffn_gate.3.weight` (numeric segment after ffn_{gate,up,down}.)
    for stem in [".ffn_gate.", ".ffn_up.", ".ffn_down."] {
        if let Some((_, rest)) = lower.split_once(stem) {
            if let Some((seg, _)) = rest.split_once('.') {
                if !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()) {
                    return true;
                }
            }
        }
    }
    false
}

pub fn compute_effective_bpw(weights_bytes: u64, total_params: u64) -> Option<f64> {
    if weights_bytes > 0 && total_params > 0 {
        Some((weights_bytes as f64 * 8.0) / total_params as f64)
    } else {
        None
    }
}

/// Format an MoE CPU-offload split line (`shared/attn` resident on GPU + `routed experts` offloaded).
pub fn attach_moe_offload_line(summary: &mut ModelSummary, routed_bytes: u64, is_gguf: bool) {
    if summary.num_experts.unwrap_or(0) <= 1 || routed_bytes == 0 {
        return;
    }
    let shared_bytes = summary.weights_bytes.saturating_sub(routed_bytes);
    if shared_bytes == 0 {
        return;
    }
    let gpu_fit_offload =
        estimate_gpu_fit(shared_bytes, summary.kv_bytes_per_tok_fp16, summary.max_ctx);
    let hint = if is_gguf {
        format!("fits {gpu_fit_offload} GPU w/ -ot \".ffn_.*_exps.=CPU\"")
    } else {
        format!("shared/attn fits {gpu_fit_offload} GPU")
    };
    summary.moe_offload_line = Some(format!(
        "{} shared/attn + {} routed experts ({hint})",
        human_bytes(shared_bytes),
        human_bytes(routed_bytes),
    ));
}

/// Extracted chat template and special-token metadata from Hugging Face sibling files.
#[derive(Debug, Clone, Default)]
pub struct ChatTemplateInfo {
    pub raw_template: Option<String>,
    pub bos_token_id: Option<String>,
    pub eos_token_id: Option<String>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub source: Option<String>,
}

/// Compute SHA-256 short digest (12 hex chars) of a raw chat template string.
pub fn hash_chat_template(template: &str) -> String {
    let digest = Sha256::digest(template.as_bytes());
    let mut out = String::with_capacity(12);
    for b in &digest[..6] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// High-precision linter for common Jinja chat-template syntax and runtime pitfalls.
pub fn lint_chat_template(template: &str) -> Vec<String> {
    let mut issues = Vec::new();
    if template.trim().is_empty() {
        issues.push("empty chat_template string".to_string());
        return issues;
    }
    if template.contains("[::-1]") {
        issues.push(
            "uses Python reverse slice [::-1] (breaks llama.cpp/minja Jinja runtimes)".to_string(),
        );
    }

    let bytes = template.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_raw = false;
    let mut if_depth: i32 = 0;
    let mut for_depth: i32 = 0;
    let mut macro_depth: i32 = 0;
    let mut bad_close: Option<&'static str> = None;
    let mut unbalanced = false;

    while i + 1 < len {
        if bytes[i] == b'{' && bytes[i + 1] == b'#' {
            // Jinja comment `{# ... #}`
            let mut j = i + 2;
            let mut closed = false;
            while j + 1 < len {
                if bytes[j] == b'#' && bytes[j + 1] == b'}' {
                    i = j + 2;
                    closed = true;
                    break;
                }
                j += 1;
            }
            if !closed {
                unbalanced = true;
                break;
            }
            continue;
        }
        if bytes[i] == b'{' && bytes[i + 1] == b'%' {
            let mut j = i + 2;
            let mut quote: u8 = 0;
            let mut closed = false;
            while j + 1 < len {
                let b = bytes[j];
                if quote != 0 {
                    if b == b'\\' && j + 1 < len {
                        j += 2;
                        continue;
                    }
                    if b == quote {
                        quote = 0;
                    }
                    j += 1;
                    continue;
                }
                if b == b'\'' || b == b'"' {
                    quote = b;
                    j += 1;
                    continue;
                }
                if b == b'%' && bytes[j + 1] == b'}' {
                    let inner = &template[i + 2..j];
                    let trimmed = inner
                        .trim_start_matches(['-', '+'])
                        .trim_start_matches(|c: char| c.is_ascii_whitespace());
                    let kw_end = trimmed
                        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .unwrap_or(trimmed.len());
                    let kw = &trimmed[..kw_end];
                    if in_raw {
                        if kw == "endraw" {
                            in_raw = false;
                        }
                    } else {
                        match kw {
                            "raw" => in_raw = true,
                            "if" => if_depth += 1,
                            "endif" => {
                                if if_depth == 0 {
                                    bad_close.get_or_insert("unexpected {% endif %}");
                                } else {
                                    if_depth -= 1;
                                }
                            }
                            "for" => for_depth += 1,
                            "endfor" => {
                                if for_depth == 0 {
                                    bad_close.get_or_insert("unexpected {% endfor %}");
                                } else {
                                    for_depth -= 1;
                                }
                            }
                            "macro" => macro_depth += 1,
                            "endmacro" => {
                                if macro_depth == 0 {
                                    bad_close.get_or_insert("unexpected {% endmacro %}");
                                } else {
                                    macro_depth -= 1;
                                }
                            }
                            _ => {}
                        }
                    }
                    i = j + 2;
                    closed = true;
                    break;
                }
                j += 1;
            }
            if !closed {
                unbalanced = true;
                break;
            }
            continue;
        }
        if !in_raw && bytes[i] == b'{' && bytes[i + 1] == b'{' {
            let mut j = i + 2;
            let mut quote: u8 = 0;
            let mut closed = false;
            while j + 1 < len {
                let b = bytes[j];
                if quote != 0 {
                    if b == b'\\' && j + 1 < len {
                        j += 2;
                        continue;
                    }
                    if b == quote {
                        quote = 0;
                    }
                    j += 1;
                    continue;
                }
                if b == b'\'' || b == b'"' {
                    quote = b;
                    j += 1;
                    continue;
                }
                if b == b'}' && bytes[j + 1] == b'}' {
                    i = j + 2;
                    closed = true;
                    break;
                }
                j += 1;
            }
            if !closed {
                unbalanced = true;
                break;
            }
            continue;
        }
        i += 1;
    }

    if unbalanced {
        issues.push("unbalanced Jinja delimiters ({%, {{, or {# not closed)".to_string());
    }
    if let Some(msg) = bad_close {
        issues.push(msg.to_string());
    }
    if if_depth > 0 {
        issues.push(format!("unclosed {{% if %}} block ({if_depth} remaining)"));
    }
    if for_depth > 0 {
        issues.push(format!(
            "unclosed {{% for %}} block ({for_depth} remaining)"
        ));
    }
    if macro_depth > 0 {
        issues.push(format!(
            "unclosed {{% macro %}} block ({macro_depth} remaining)"
        ));
    }
    issues
}

/// Emit `Warn` anomalies when a chat template contains known syntax or runtime pitfalls.
pub fn audit_chat_template(target: &str, template: &str, anomalies: &mut Vec<Anomaly>) {
    for msg in lint_chat_template(template) {
        anomalies.push(Anomaly {
            severity: Severity::Warn,
            code: "chat_template_pitfall".to_string(),
            target: target.to_string(),
            message: msg,
        });
    }
}

/// Summarize `tokenizer.chat_template` / HF chat template capabilities and BOS/EOS tokens.
pub fn summarize_chat_template(
    raw_template: Option<&str>,
    bos_id: Option<&str>,
    eos_id: Option<&str>,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(tpl) = raw_template {
        let lower = tpl.to_ascii_lowercase();
        let is_jinja = tpl.contains("{%") || tpl.contains("{{");
        let mut caps = Vec::new();
        if lower.contains("tools") || lower.contains("tool_call") {
            caps.push("tools");
        }
        if lower.contains("<think>")
            || lower.contains("reasoning_content")
            || lower.contains("enable_thinking")
        {
            caps.push("think");
        }
        let kind = if is_jinja { "jinja" } else { "text" };
        let hash = hash_chat_template(tpl);
        if caps.is_empty() {
            parts.push(format!("{kind} | sha256:{hash}"));
        } else {
            parts.push(format!("{kind} ({}) | sha256:{hash}", caps.join(", ")));
        }
        let pitfalls = lint_chat_template(tpl);
        if !pitfalls.is_empty() {
            parts.push(format!("warn: {} pitfall(s)", pitfalls.len()));
        }
    }
    let mut tok_parts = Vec::new();
    if let Some(b) = bos_id {
        tok_parts.push(format!("bos={b}"));
    }
    if let Some(e) = eos_id {
        tok_parts.push(format!("eos={e}"));
    }
    if !tok_parts.is_empty() {
        parts.push(tok_parts.join(" "));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" | "))
    }
}

pub fn summarize_chat_template_info(info: &ChatTemplateInfo) -> Option<String> {
    let bos = info.bos_token_id.as_deref().or(info.bos_token.as_deref());
    let eos = info.eos_token_id.as_deref().or(info.eos_token.as_deref());
    summarize_chat_template(info.raw_template.as_deref(), bos, eos)
}

fn json_token_id_str(val: &Value, key: &str) -> Option<String> {
    match val.get(key)? {
        Value::Number(n) => n.as_u64().map(|v| v.to_string()),
        Value::Array(arr) => {
            let ids: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|v| v.to_string()))
                .collect();
            if ids.is_empty() {
                None
            } else {
                Some(ids.join(","))
            }
        }
        _ => None,
    }
}

fn json_token_text(val: &Value, key: &str) -> Option<String> {
    match val.get(key)? {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Object(obj) => obj
            .get("content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        _ => None,
    }
}

/// Parse HF `tokenizer_config.json`, sibling `chat_template.jinja`, and `config.json`
/// into normalized chat-template & BOS/EOS metadata.
pub fn parse_hf_chat_template(
    tokenizer_cfg_json: Option<&str>,
    jinja_file: Option<&str>,
    config_json: Option<&str>,
) -> Option<ChatTemplateInfo> {
    let mut info = ChatTemplateInfo::default();

    if let Some(j) = jinja_file.filter(|s| !s.is_empty()) {
        info.raw_template = Some(j.to_string());
        info.source = Some("chat_template.jinja".to_string());
    }

    if let Some(raw_tok) = tokenizer_cfg_json {
        if let Ok(tok_val) = serde_json::from_str::<Value>(raw_tok) {
            if info.raw_template.is_none() {
                match tok_val.get("chat_template") {
                    Some(Value::String(s)) => {
                        info.raw_template = Some(s.clone());
                        info.source = Some("tokenizer_config.json".to_string());
                    }
                    Some(Value::Array(arr)) => {
                        let picked = arr
                            .iter()
                            .find(|item| {
                                item.get("name").and_then(|n| n.as_str()) == Some("default")
                            })
                            .or_else(|| arr.first());
                        if let Some(tpl) = picked
                            .and_then(|item| item.get("template"))
                            .and_then(|t| t.as_str())
                        {
                            info.raw_template = Some(tpl.to_string());
                            info.source = Some("tokenizer_config.json".to_string());
                        }
                    }
                    _ => {}
                }
            }
            info.bos_token = json_token_text(&tok_val, "bos_token");
            info.eos_token = json_token_text(&tok_val, "eos_token");
            info.bos_token_id = json_token_id_str(&tok_val, "bos_token_id");
            info.eos_token_id = json_token_id_str(&tok_val, "eos_token_id");
        }
    }

    if let Some(raw_cfg) = config_json {
        if let Ok(root) = serde_json::from_str::<Value>(raw_cfg) {
            let cfg = root.get("text_config").unwrap_or(&root);
            if info.bos_token_id.is_none() {
                info.bos_token_id = json_token_id_str(cfg, "bos_token_id")
                    .or_else(|| json_token_id_str(&root, "bos_token_id"));
            }
            if info.eos_token_id.is_none() {
                info.eos_token_id = json_token_id_str(cfg, "eos_token_id")
                    .or_else(|| json_token_id_str(&root, "eos_token_id"));
            }
        }
    }

    if info.raw_template.is_some()
        || info.bos_token_id.is_some()
        || info.eos_token_id.is_some()
        || info.bos_token.is_some()
        || info.eos_token.is_some()
    {
        Some(info)
    } else {
        None
    }
}

fn read_sibling_small_text(dir: &Path, filename: &str, max_bytes: u64) -> Option<String> {
    let p = dir.join(filename);
    let meta = fs::metadata(&p).ok()?;
    if !meta.is_file() || meta.len() > max_bytes {
        return None;
    }
    fs::read_to_string(p).ok()
}

pub fn load_sibling_chat_template(artifact_path: &Path) -> Option<ChatTemplateInfo> {
    let dir = artifact_path.parent()?;
    let tok_cfg = read_sibling_small_text(dir, "tokenizer_config.json", 2 * 1024 * 1024);
    let jinja = read_sibling_small_text(dir, "chat_template.jinja", 512 * 1024);
    let cfg = read_sibling_small_text(dir, "config.json", 2 * 1024 * 1024);
    parse_hf_chat_template(tok_cfg.as_deref(), jinja.as_deref(), cfg.as_deref())
}

fn is_sub_4bit_quant(dtype: &str) -> bool {
    matches!(
        dtype,
        "q2_k"
            | "q3_k"
            | "iq1_s"
            | "iq1_m"
            | "iq2_xxs"
            | "iq2_xs"
            | "iq2_s"
            | "iq3_xxs"
            | "iq3_s"
            | "tq1_0"
            | "tq2_0"
    )
}

fn is_sensitive_quant_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "token_embd.weight"
        || lower == "output.weight"
        || lower.contains("shared_expert")
        || lower.contains("_shexp")
        || lower.contains("ssm_")
        || lower.contains("mamba")
        || lower.contains("deltanet")
        || lower.contains("shortconv")
        || lower.ends_with("_norm.weight")
        || lower.ends_with("layernorm.weight")
}

/// Emit `Warn` anomalies when quantization-sensitive tensors (embeddings, lm_head, shared experts,
/// norms, or SSM/Mamba state projections) are compressed below 4-bit.
pub fn audit_gguf_quant_sensitivity(tensors: &[(String, String)], anomalies: &mut Vec<Anomaly>) {
    let mut flagged = 0usize;
    let mut overflow = 0usize;
    for (name, dtype) in tensors {
        if is_sensitive_quant_tensor(name) && is_sub_4bit_quant(dtype) {
            if flagged < 4 {
                anomalies.push(Anomaly {
                    severity: Severity::Warn,
                    code: "low_bit_sensitive_tensor".to_string(),
                    target: name.clone(),
                    message: format!(
                        "sensitive tensor quantized below 4-bit ({dtype}); may degrade accuracy or cause loops"
                    ),
                });
                flagged += 1;
            } else {
                overflow += 1;
            }
        }
    }
    if overflow > 0 {
        anomalies.push(Anomaly {
            severity: Severity::Warn,
            code: "low_bit_sensitive_tensor".to_string(),
            target: "<gguf>".to_string(),
            message: format!("{overflow} additional sensitive tensor(s) quantized below 4-bit"),
        });
    }
}

fn compute_moe_active_params(
    total_params: u64,
    tensors: &[(String, u64)],
    num_experts: u64,
    active_experts: u64,
) -> Option<u64> {
    if num_experts <= 1 || active_experts == 0 || active_experts >= num_experts {
        return None;
    }
    let mut routed_params = 0u64;
    let mut counted_total = 0u64;
    for (name, numel) in tensors {
        counted_total = counted_total.saturating_add(*numel);
        if is_routed_expert_tensor(name) {
            routed_params = routed_params.saturating_add(*numel);
        }
    }
    if routed_params == 0 {
        return None;
    }
    let effective_total = total_params.max(counted_total);
    let shared_params = effective_total.saturating_sub(routed_params);
    let active_routed =
        (routed_params as u128 * active_experts as u128 / num_experts as u128) as u64;
    Some(shared_params.saturating_add(active_routed))
}

fn attention_label(n_heads: u64, n_kv_heads: u64) -> String {
    if n_kv_heads == 1 && n_heads > 1 {
        "MQA".to_string()
    } else if n_kv_heads < n_heads && n_kv_heads > 0 {
        if n_heads.is_multiple_of(n_kv_heads) {
            format!("GQA {}:1", n_heads / n_kv_heads)
        } else {
            format!("GQA {n_heads}:{n_kv_heads}")
        }
    } else {
        "MHA".to_string()
    }
}

fn json_u64(val: &Value, keys: &[&str]) -> Option<u64> {
    for k in keys {
        if let Some(v) = val.get(*k).and_then(|x| x.as_u64()) {
            return Some(v);
        }
    }
    None
}

fn format_hybrid_attention_label(
    base: &str,
    full_layers: u64,
    sliding_layers: u64,
    sliding_window: u64,
    linear_layers: u64,
) -> String {
    if sliding_layers == 0 && linear_layers == 0 {
        return base.to_string();
    }
    if full_layers == 0 && linear_layers == 0 && sliding_layers > 0 && sliding_window > 0 {
        return format!("{base} (swa {sliding_window})");
    }
    let mut parts = Vec::new();
    if full_layers > 0 {
        parts.push(format!("{full_layers} full"));
    }
    if sliding_layers > 0 && sliding_window > 0 {
        parts.push(format!("{sliding_layers} swa {sliding_window}"));
    }
    if linear_layers > 0 {
        parts.push(format!("{linear_layers} linear"));
    }
    if parts.is_empty() {
        base.to_string()
    } else {
        format!("{base} ({})", parts.join(" + "))
    }
}

fn resolve_hf_layer_breakdown(
    cfg: &Value,
    arch: &str,
    n_layers: u64,
    max_ctx: Option<u64>,
) -> (u64, u64, u64, u64) {
    let sliding_window = json_u64(cfg, &["sliding_window"]).filter(|&w| w > 0);
    let use_swa = cfg.get("use_sliding_window").and_then(|v| v.as_bool());

    // 1. Explicit `layer_types` array (Transformers >= 4.50: Gemma 3, Qwen3.5, Ministral, etc.)
    if let Some(arr) = cfg.get("layer_types").and_then(|v| v.as_array()) {
        if !arr.is_empty() {
            let mut full_l = 0u64;
            let mut swa_l = 0u64;
            let mut linear_l = 0u64;
            for item in arr {
                let s = item.as_str().unwrap_or("").to_ascii_lowercase();
                if s.contains("linear")
                    || s.contains("mamba")
                    || s.contains("deltanet")
                    || s.contains("recurrent")
                    || s == "ssm"
                {
                    linear_l += 1;
                } else if s.contains("sliding") || s.contains("local") || s.contains("chunked") {
                    if sliding_window.is_some() {
                        swa_l += 1;
                    } else {
                        full_l += 1;
                    }
                } else if !s.is_empty() {
                    full_l += 1;
                }
            }
            if full_l + swa_l + linear_l > 0 {
                return (full_l, swa_l, sliding_window.unwrap_or(0), linear_l);
            }
        }
    }

    // 2. Explicit `full_attention_interval` (Qwen3.5 / Qwen3-Next / hybrid models)
    if let Some(interval) = json_u64(cfg, &["full_attention_interval"]).filter(|&p| p > 1) {
        let lower_arch = arch.to_ascii_lowercase();
        let has_linear_cfg = json_u64(
            cfg,
            &[
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_key_head_dim",
            ],
        )
        .is_some()
            || lower_arch.contains("qwen3_5")
            || lower_arch.contains("qwen35")
            || lower_arch.contains("qwen3_next")
            || lower_arch.contains("qwen3next")
            || lower_arch.contains("mamba")
            || lower_arch.contains("jamba");
        let full_l = n_layers / interval;
        let rest_l = n_layers.saturating_sub(full_l);
        if has_linear_cfg {
            return (full_l, 0, 0, rest_l);
        }
        if let Some(sw) = sliding_window {
            if use_swa != Some(false) {
                return (full_l, rest_l, sw, 0);
            }
        }
    }

    // 3. Explicit `sliding_window_pattern` / `_sliding_window_pattern` (Gemma 3 classic config)
    if let Some(sw) = sliding_window {
        if use_swa != Some(false) {
            let pat_val = cfg
                .get("sliding_window_pattern")
                .or_else(|| cfg.get("_sliding_window_pattern"));
            if let Some(Value::Array(arr)) = pat_val {
                let mut swa_l = 0u64;
                let mut full_l = 0u64;
                for v in arr {
                    if v.as_bool() == Some(true) || v.as_u64() == Some(1) {
                        swa_l += 1;
                    } else {
                        full_l += 1;
                    }
                }
                if swa_l + full_l > 0 {
                    return (full_l, swa_l, sw, 0);
                }
            } else if let Some(p) = pat_val.and_then(|v| v.as_u64()).filter(|&p| p > 1) {
                let full_l = n_layers / p;
                let swa_l = n_layers.saturating_sub(full_l);
                return (full_l, swa_l, sw, 0);
            }

            let lower_arch = arch.to_ascii_lowercase();
            if lower_arch == "gemma2" || lower_arch == "gpt_oss" || lower_arch == "gpt-oss" {
                let full_l = n_layers / 2;
                let swa_l = n_layers.saturating_sub(full_l);
                return (full_l, swa_l, sw, 0);
            }
            if lower_arch == "gemma3" || lower_arch == "gemma3_text" || lower_arch == "gemma3n" {
                let full_l = n_layers / 6;
                let swa_l = n_layers.saturating_sub(full_l);
                return (full_l, swa_l, sw, 0);
            }

            // 4. Pure sliding window across all layers (e.g. Mistral-7B-v0.1), avoiding Qwen2 false positives
            //    where `use_sliding_window` is false or `max_window_layers` is set.
            if cfg.get("max_window_layers").is_none() && max_ctx.map(|mc| sw < mc).unwrap_or(true) {
                return (0, n_layers, sw, 0);
            }
        }
    }

    (n_layers, 0, 0, 0)
}

fn hf_linear_state_bytes(cfg: &Value, linear_layers: u64) -> u64 {
    if linear_layers == 0 {
        return 0;
    }
    let v_heads = json_u64(cfg, &["linear_num_value_heads", "linear_num_key_heads"]).unwrap_or(0);
    let k_heads = json_u64(cfg, &["linear_num_key_heads"]).unwrap_or(v_heads);
    let k_dim = json_u64(cfg, &["linear_key_head_dim"]).unwrap_or(0);
    let v_dim = json_u64(cfg, &["linear_value_head_dim"]).unwrap_or(k_dim);
    let conv_k = json_u64(cfg, &["linear_conv_kernel_dim"]).unwrap_or(4);
    if v_heads == 0 || k_dim == 0 || v_dim == 0 {
        return 0;
    }
    // FP32 recurrent DeltaNet/linear-attention state [v_heads, k_dim, v_dim] + short conv buffer.
    let recurrent = v_heads
        .saturating_mul(k_dim)
        .saturating_mul(v_dim)
        .saturating_mul(4);
    let conv_channels = k_heads
        .saturating_mul(k_dim)
        .saturating_mul(2)
        .saturating_add(v_heads.saturating_mul(v_dim));
    let conv = conv_k
        .saturating_sub(1)
        .saturating_mul(conv_channels)
        .saturating_mul(4);
    linear_layers.saturating_mul(recurrent.saturating_add(conv))
}

/// Analyze Hugging Face `config.json` alongside model tensors to produce architecture,
/// MoE active/total params, GQA/MLA/hybrid KV-cache VRAM estimates, and GPU fit hints.
pub fn analyze_model_config(
    config_json: &str,
    weights_bytes: u64,
    total_params: u64,
    tensors: &[(String, u64)],
) -> Option<ModelSummary> {
    let root: Value = serde_json::from_str(config_json).ok()?;
    // Support multimodal configs that nest LLM fields under `text_config`.
    let cfg = root.get("text_config").unwrap_or(&root);

    let arch = cfg
        .get("model_type")
        .and_then(|v| v.as_str())
        .or_else(|| root.get("model_type").and_then(|v| v.as_str()))
        .or_else(|| {
            root.get("architectures")
                .and_then(|a| a.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
        })?
        .to_string();

    let n_layers = json_u64(
        cfg,
        &["num_hidden_layers", "n_layer", "num_layers", "n_layers"],
    );
    let hidden_size = json_u64(cfg, &["hidden_size", "n_embd", "d_model"]);
    let n_heads = json_u64(cfg, &["num_attention_heads", "n_head", "num_heads"]);
    let n_kv_heads = json_u64(cfg, &["num_key_value_heads", "num_kv_heads"]).or(n_heads);
    let max_ctx = json_u64(
        cfg,
        &[
            "max_position_embeddings",
            "n_positions",
            "seq_length",
            "max_seq_len",
        ],
    );

    // Attention mode & exact FP16 KV-cache spec (including sliding-window and hybrid linear-attention layers).
    let kv_lora_rank = json_u64(cfg, &["kv_lora_rank"]);
    let qk_rope_head_dim = json_u64(cfg, &["qk_rope_head_dim"]);

    let (attention, kv_spec) = match (n_layers, kv_lora_rank, qk_rope_head_dim) {
        (Some(l), Some(lora_r), Some(rope_d)) if l > 0 && lora_r > 0 => {
            // DeepSeek MLA caches compressed latent c_KV + decoupled k_R in FP16 (2 B/scalar).
            let bpt = l
                .saturating_mul(lora_r.saturating_add(rope_d))
                .saturating_mul(2);
            ("MLA".to_string(), Some(KvCacheSpec::linear(bpt)))
        }
        (Some(l), _, _) if l > 0 => {
            if let (Some(h), Some(kvh)) =
                (n_heads.filter(|&x| x > 0), n_kv_heads.filter(|&x| x > 0))
            {
                let head_dim = json_u64(cfg, &["head_dim"])
                    .or_else(|| hidden_size.map(|hs| hs / h))
                    .unwrap_or(0);
                let base_label = attention_label(h, kvh);
                let (full_l, swa_l, sw_win, linear_l) =
                    resolve_hf_layer_breakdown(cfg, &arch, l, max_ctx);
                let label =
                    format_hybrid_attention_label(&base_label, full_l, swa_l, sw_win, linear_l);
                let spec = if head_dim > 0 {
                    let per_layer_bpt = kvh
                        .saturating_mul(2)
                        .saturating_mul(head_dim)
                        .saturating_mul(2);
                    let fixed_state_bytes = hf_linear_state_bytes(cfg, linear_l);
                    Some(KvCacheSpec {
                        full_bpt_fp16: full_l.saturating_mul(per_layer_bpt),
                        sliding_bpt_fp16: swa_l.saturating_mul(per_layer_bpt),
                        sliding_window: sw_win,
                        fixed_state_bytes,
                    })
                } else {
                    None
                };
                (label, spec)
            } else {
                ("unknown".to_string(), None)
            }
        }
        _ => ("unknown".to_string(), None),
    };

    let num_experts = json_u64(
        cfg,
        &["num_local_experts", "n_routed_experts", "num_experts"],
    )
    .filter(|&e| e > 1);
    let active_experts = num_experts.and_then(|_| {
        json_u64(
            cfg,
            &[
                "num_experts_per_tok",
                "num_selected_experts",
                "moe_top_k",
                "top_k",
            ],
        )
        .or(Some(2))
    });

    let active_params = match (num_experts, active_experts) {
        (Some(ne), Some(ae)) => compute_moe_active_params(total_params, tensors, ne, ae),
        _ => None,
    };

    let kv_bytes_per_tok_fp16 = kv_spec.and_then(|s| s.reported_bpt_fp16());
    let vram_line = format_vram_tiers_spec(weights_bytes, kv_spec, max_ctx);
    let gpu_fit = estimate_gpu_fit_spec(weights_bytes, kv_spec, max_ctx);
    let effective_bpw = compute_effective_bpw(weights_bytes, total_params);

    Some(ModelSummary {
        arch,
        attention,
        layers: n_layers,
        hidden_size,
        max_ctx,
        total_params,
        active_params,
        num_experts,
        active_experts,
        weights_bytes,
        effective_bpw,
        kv_bytes_per_tok_fp16,
        vram_line,
        gpu_fit,
        moe_offload_line: None,
        chat_template_summary: None,
    })
}

/// Build the same structured `ModelSummary` from GGUF header key/value metadata.
pub fn summarize_gguf_metadata(
    metadata: &BTreeMap<String, String>,
    weights_bytes: u64,
    total_params: u64,
    tensors: &[(String, u64)],
) -> Option<ModelSummary> {
    summarize_gguf_metadata_with_arrays(
        metadata,
        &BTreeMap::new(),
        weights_bytes,
        total_params,
        tensors,
    )
}

/// Build `ModelSummary` from GGUF metadata plus full per-layer numeric/bool arrays
/// (e.g. `{arch}.attention.head_count_kv` with zeros on linear/SSM layers, or
/// `{arch}.attention.sliding_window_pattern` bool arrays on Gemma 3).
pub fn summarize_gguf_metadata_with_arrays(
    metadata: &BTreeMap<String, String>,
    layer_arrays: &BTreeMap<String, Vec<u64>>,
    weights_bytes: u64,
    total_params: u64,
    tensors: &[(String, u64)],
) -> Option<ModelSummary> {
    if weights_bytes == 0 {
        return None;
    }
    let arch = metadata.get("general.architecture")?.clone();
    let get_u64 = |suffix: &str| -> Option<u64> {
        metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(|v| v.parse::<u64>().ok())
    };
    let n_layers = get_u64("block_count")?;
    let hidden_size = get_u64("embedding_length");
    let head_count_key = format!("{arch}.attention.head_count");
    let n_heads = get_u64("attention.head_count").or_else(|| {
        layer_arrays
            .get(&head_count_key)
            .and_then(|arr| arr.iter().copied().find(|&v| v > 0))
    })?;
    if n_layers == 0 || n_heads == 0 {
        return None;
    }

    let kv_lora_rank = get_u64("attention.kv_lora_rank");
    let key_len = get_u64("attention.key_length");
    let val_len = get_u64("attention.value_length");
    let max_ctx = get_u64("context_length");

    let (attention, kv_spec) = if let Some(lora_r) = kv_lora_rank.filter(|&v| v > 0) {
        let rope_d = get_u64("rope.dimension_count").unwrap_or(64);
        let bpt = n_layers
            .saturating_mul(lora_r.saturating_add(rope_d))
            .saturating_mul(2);
        ("MLA".to_string(), Some(KvCacheSpec::linear(bpt)))
    } else {
        let kv_key = format!("{arch}.attention.head_count_kv");
        let head_dim_k = key_len.or_else(|| hidden_size.map(|hs| hs / n_heads))?;
        let head_dim_v = val_len.unwrap_or(head_dim_k);
        if head_dim_k == 0 {
            return None;
        }
        let bpt_per_kv_head = head_dim_k.saturating_add(head_dim_v).saturating_mul(2);

        // Per-layer KV head count array (e.g. Qwen3.5 / hybrid models with 0 on SSM/DeltaNet layers)
        let (per_layer_kvh, rep_kvh, linear_layers) = if let Some(arr) = layer_arrays.get(&kv_key) {
            if arr.is_empty() {
                return None;
            }
            let lin = arr.iter().filter(|&&v| v == 0).count() as u64;
            let rep = arr.iter().copied().find(|&v| v > 0)?;
            (Some(arr.clone()), rep, lin)
        } else {
            let n_kv_heads = match metadata.get(&kv_key) {
                Some(raw) => raw.parse::<u64>().ok()?,
                None => n_heads,
            };
            if n_kv_heads == 0 {
                return None;
            }
            let lower_arch = arch.to_ascii_lowercase();
            let has_ssm = get_u64("ssm.state_size").is_some()
                || get_u64("ssm.inner_size").is_some()
                || lower_arch.contains("qwen35")
                || lower_arch.contains("qwen3next")
                || lower_arch.contains("mamba")
                || lower_arch.contains("jamba");
            if let Some(interval) = get_u64("full_attention_interval").filter(|&p| p > 1 && has_ssm)
            {
                let full_l = n_layers / interval;
                let lin = n_layers.saturating_sub(full_l);
                let mut vec_kvh = Vec::with_capacity(n_layers as usize);
                for idx in 0..n_layers {
                    if (idx + 1) % interval == 0 {
                        vec_kvh.push(n_kv_heads);
                    } else {
                        vec_kvh.push(0);
                    }
                }
                (Some(vec_kvh), n_kv_heads, lin)
            } else {
                (None, n_kv_heads, 0)
            }
        };

        let sliding_window = get_u64("attention.sliding_window").filter(|&w| w > 0);
        let swa_pat_key = format!("{arch}.attention.sliding_window_pattern");
        let lower_arch = arch.to_ascii_lowercase();

        let (full_layers, sliding_layers, full_kvh_sum, sliding_kvh_sum) = if let Some(ref arr) =
            per_layer_kvh
        {
            if let (Some(_sw), Some(pat_arr)) = (sliding_window, layer_arrays.get(&swa_pat_key)) {
                let mut fl = 0u64;
                let mut sl = 0u64;
                let mut fk = 0u64;
                let mut sk = 0u64;
                for (idx, &kvh) in arr.iter().enumerate() {
                    if kvh == 0 {
                        continue;
                    }
                    if pat_arr.get(idx).copied().unwrap_or(0) != 0 {
                        sl += 1;
                        sk = sk.saturating_add(kvh);
                    } else {
                        fl += 1;
                        fk = fk.saturating_add(kvh);
                    }
                }
                (fl, sl, fk, sk)
            } else {
                let fl = arr.iter().filter(|&&v| v > 0).count() as u64;
                let fk: u64 = arr.iter().copied().sum();
                (fl, 0, fk, 0)
            }
        } else if let Some(sw) = sliding_window {
            if let Some(pat_arr) = layer_arrays.get(&swa_pat_key) {
                let sl = pat_arr.iter().filter(|&&v| v != 0).count() as u64;
                let fl = (pat_arr.len() as u64).saturating_sub(sl);
                (
                    fl,
                    sl,
                    fl.saturating_mul(rep_kvh),
                    sl.saturating_mul(rep_kvh),
                )
            } else if let Some(p) = get_u64("attention.sliding_window_pattern").filter(|&p| p > 1) {
                let fl = n_layers / p;
                let sl = n_layers.saturating_sub(fl);
                (
                    fl,
                    sl,
                    fl.saturating_mul(rep_kvh),
                    sl.saturating_mul(rep_kvh),
                )
            } else if lower_arch == "gemma3" || lower_arch == "gemma3n" {
                let fl = n_layers / 6;
                let sl = n_layers.saturating_sub(fl);
                (
                    fl,
                    sl,
                    fl.saturating_mul(rep_kvh),
                    sl.saturating_mul(rep_kvh),
                )
            } else if lower_arch == "gemma2" || lower_arch == "gpt-oss" || lower_arch == "gpt_oss" {
                let fl = n_layers / 2;
                let sl = n_layers.saturating_sub(fl);
                (
                    fl,
                    sl,
                    fl.saturating_mul(rep_kvh),
                    sl.saturating_mul(rep_kvh),
                )
            } else if max_ctx.map(|mc| sw < mc).unwrap_or(true) {
                (0, n_layers, 0, n_layers.saturating_mul(rep_kvh))
            } else {
                (n_layers, 0, n_layers.saturating_mul(rep_kvh), 0)
            }
        } else {
            (n_layers, 0, n_layers.saturating_mul(rep_kvh), 0)
        };

        let fixed_state_bytes = if linear_layers > 0 {
            let state_size = get_u64("ssm.state_size").unwrap_or(0);
            let inner_size = get_u64("ssm.inner_size").unwrap_or(0);
            let conv_k = get_u64("ssm.conv_kernel").unwrap_or(4);
            let group_count = get_u64("ssm.group_count").unwrap_or(1);
            if state_size > 0 && inner_size > 0 {
                let recurrent = inner_size.saturating_mul(state_size).saturating_mul(4);
                let conv_ch = inner_size
                    .saturating_add(group_count.saturating_mul(state_size).saturating_mul(2));
                let conv = conv_k
                    .saturating_sub(1)
                    .saturating_mul(conv_ch)
                    .saturating_mul(4);
                linear_layers.saturating_mul(recurrent.saturating_add(conv))
            } else {
                0
            }
        } else {
            0
        };

        let base_label = attention_label(n_heads, rep_kvh);
        let label = format_hybrid_attention_label(
            &base_label,
            full_layers,
            sliding_layers,
            sliding_window.unwrap_or(0),
            linear_layers,
        );
        let spec = KvCacheSpec {
            full_bpt_fp16: full_kvh_sum.saturating_mul(bpt_per_kv_head),
            sliding_bpt_fp16: sliding_kvh_sum.saturating_mul(bpt_per_kv_head),
            sliding_window: sliding_window.unwrap_or(0),
            fixed_state_bytes,
        };
        (label, Some(spec))
    };

    let num_experts = get_u64("expert_count").filter(|&e| e > 1);
    let active_experts = num_experts.and_then(|_| get_u64("expert_used_count").or(Some(2)));
    let active_params = match (num_experts, active_experts) {
        (Some(ne), Some(ae)) => compute_moe_active_params(total_params, tensors, ne, ae),
        _ => None,
    };

    let kv_bytes_per_tok_fp16 = kv_spec.and_then(|s| s.reported_bpt_fp16());
    let vram_line = format_vram_tiers_spec(weights_bytes, kv_spec, max_ctx);
    let gpu_fit = estimate_gpu_fit_spec(weights_bytes, kv_spec, max_ctx);
    let effective_bpw = compute_effective_bpw(weights_bytes, total_params);

    Some(ModelSummary {
        arch,
        attention,
        layers: Some(n_layers),
        hidden_size,
        max_ctx,
        total_params,
        active_params,
        num_experts,
        active_experts,
        weights_bytes,
        effective_bpw,
        kv_bytes_per_tok_fp16,
        vram_line,
        gpu_fit,
        moe_offload_line: None,
        chat_template_summary: None,
    })
}

pub fn load_sibling_config(artifact_path: &Path) -> Option<String> {
    let dir = artifact_path.parent()?;
    let cfg = dir.join("config.json");
    let meta = fs::metadata(&cfg).ok()?;
    if meta.len() > 2 * 1024 * 1024 {
        return None;
    }
    fs::read_to_string(cfg).ok()
}

pub fn load_sibling_adapter_config(artifact_path: &Path) -> Option<String> {
    let dir = artifact_path.parent()?;
    let cfg = dir.join("adapter_config.json");
    let meta = fs::metadata(&cfg).ok()?;
    if meta.len() > 2 * 1024 * 1024 {
        return None;
    }
    fs::read_to_string(cfg).ok()
}

// --- LoRA / PEFT Adapter X-Ray (Exact O(r^2 (d_in + d_out)) Gram Matrix + Cyclic Jacobi) ---

#[derive(Debug, Clone)]
pub struct ParsedAdapterConfig {
    pub peft_type: String,
    pub r: Option<usize>,
    pub lora_alpha: Option<f64>,
    pub use_rslora: bool,
    pub base_model: Option<String>,
    pub target_modules: Vec<String>,
}

pub fn parse_adapter_config(json_str: &str) -> Option<ParsedAdapterConfig> {
    let val: Value = serde_json::from_str(json_str).ok()?;
    let peft_type = val
        .get("peft_type")
        .and_then(|v| v.as_str())
        .unwrap_or("LORA")
        .to_string();
    let r = val.get("r").and_then(|v| v.as_u64()).map(|v| v as usize);
    let lora_alpha = val.get("lora_alpha").and_then(|v| v.as_f64());
    let use_rslora = val
        .get("use_rslora")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let base_model = val
        .get("base_model_name_or_path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let target_modules = match val.get("target_modules") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect(),
        Some(Value::String(s)) if !s.trim().is_empty() => vec![s.clone()],
        _ => Vec::new(),
    };
    Some(ParsedAdapterConfig {
        peft_type,
        r,
        lora_alpha,
        use_rslora,
        base_model,
        target_modules,
    })
}

/// Extract `(module_stem, is_a)` if `name` is a LoRA A or B weight tensor.
pub fn parse_lora_tensor_name(name: &str) -> Option<(String, bool)> {
    for (marker, is_a) in [
        (".lora_A.default.weight", true),
        (".lora_B.default.weight", false),
        (".lora_A.weight", true),
        (".lora_B.weight", false),
        (".lora_a.weight", true),
        (".lora_b.weight", false),
        (".lora_down.weight", true),
        (".lora_up.weight", false),
    ] {
        if let Some(stem) = name.strip_suffix(marker) {
            return Some((stem.to_string(), is_a));
        }
    }
    // Generic PEFT adapter name pattern: `<stem>.lora_A.<adapter_name>.weight`
    for (needle, is_a) in [(".lora_A.", true), (".lora_B.", false)] {
        if let Some((stem, rest)) = name.split_once(needle) {
            if rest.ends_with(".weight") {
                return Some((stem.to_string(), is_a));
            }
        }
    }
    None
}

#[derive(Default)]
struct LoraPairSlot {
    a: Option<(String, Vec<u64>)>,
    b: Option<(String, Vec<u64>)>,
}

/// Collect paired `(module_stem, a_tensor_name, b_tensor_name, rank)` from tensor metadata.
pub fn find_lora_pairs(tensors: &[(String, Vec<u64>)]) -> Vec<(String, String, String, usize)> {
    let mut map: BTreeMap<String, LoraPairSlot> = BTreeMap::new();
    for (name, shape) in tensors {
        if let Some((stem, is_a)) = parse_lora_tensor_name(name) {
            let entry = map.entry(stem).or_default();
            if is_a {
                entry.a = Some((name.clone(), shape.clone()));
            } else {
                entry.b = Some((name.clone(), shape.clone()));
            }
        }
    }
    let mut pairs = Vec::new();
    for (stem, slot) in map {
        if let (Some((a_name, a_shape)), Some((b_name, b_shape))) = (slot.a, slot.b) {
            if a_shape.len() == 2
                && b_shape.len() == 2
                && a_shape[0] == b_shape[1]
                && a_shape[0] > 0
            {
                pairs.push((stem, a_name, b_name, a_shape[0] as usize));
            }
        }
    }
    pairs
}

pub fn lora_scaling(rank: usize, alpha: Option<f64>, use_rslora: bool) -> f64 {
    if rank == 0 {
        return 1.0;
    }
    let a = alpha.unwrap_or(rank as f64);
    if use_rslora {
        a / (rank as f64).sqrt()
    } else {
        a / (rank as f64)
    }
}

/// Cyclic Jacobi symmetric eigensolver returning `(eigenvalues, V)` where columns of `V`
/// (stored row-major `n x n`) are orthonormal eigenvectors (`A ≈ V diag(eigs) V^T`).
fn jacobi_eigen_sym(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let eigs = if n == 1 { vec![a[0]] } else { Vec::new() };
        return (eigs, v);
    }

    let max_abs = a.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return (vec![0.0; n], v);
    }
    let eps = 1e-14 * max_abs;

    for _ in 0..100 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off <= eps {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= eps {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp;
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let eigs: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    (eigs, v)
}

/// Compute exact effective update metrics of `DeltaW = scale * B * A` in `O(r^2 (d_in + d_out))`
/// time via `r x r` Gram matrices without materializing `B * A`.
///
/// `a` is row-major `[r, d_in]` and `b` is row-major `[d_out, r]`.
pub fn compute_lora_pair_metrics(
    module: String,
    r: usize,
    d_in: usize,
    d_out: usize,
    a: &[f64],
    b: &[f64],
    scale: f64,
) -> Option<LoraLayerMetric> {
    if r == 0 || d_in == 0 || d_out == 0 || a.len() < r * d_in || b.len() < d_out * r {
        return None;
    }

    // G_A = A A^T (r x r symmetric)
    let mut ga = vec![0.0f64; r * r];
    for i in 0..r {
        let row_i = &a[i * d_in..(i + 1) * d_in];
        for j in i..r {
            let row_j = &a[j * d_in..(j + 1) * d_in];
            let mut sum = 0.0f64;
            for k in 0..d_in {
                sum += row_i[k] * row_j[k];
            }
            ga[i * r + j] = sum;
            ga[j * r + i] = sum;
        }
    }

    // G_B = B^T B (r x r symmetric)
    let mut gb = vec![0.0f64; r * r];
    for k in 0..d_out {
        let row = &b[k * r..(k + 1) * r];
        for i in 0..r {
            let bi = row[i];
            for j in i..r {
                gb[i * r + j] += bi * row[j];
            }
        }
    }
    for i in 0..r {
        for j in (i + 1)..r {
            gb[j * r + i] = gb[i * r + j];
        }
    }

    // ||DeltaW||_F = |s| * sqrt(max(0, tr(G_B G_A)))
    let mut tr = 0.0f64;
    for idx in 0..(r * r) {
        tr += gb[idx] * ga[idx];
    }
    let abs_s = scale.abs();
    let frob_norm = if tr.is_finite() {
        abs_s * tr.max(0.0).sqrt()
    } else {
        f64::NAN
    };

    if r > LORA_EIGENSOLVER_MAX_RANK || !frob_norm.is_finite() {
        return Some(LoraLayerMetric {
            module,
            rank: r,
            frob_norm,
            spectral_norm: None,
            stable_rank: None,
            effective_rank: None,
        });
    }

    if frob_norm == 0.0 {
        return Some(LoraLayerMetric {
            module,
            rank: r,
            frob_norm: 0.0,
            spectral_norm: Some(0.0),
            stable_rank: Some(0.0),
            effective_rank: Some(0.0),
        });
    }

    // G_A = U Lambda U^T
    let (lam, u) = jacobi_eigen_sym(&ga, r);
    let lam_max = lam.iter().copied().fold(0.0f64, f64::max);
    let lam_tol = lam_max * 1e-13;
    let sqrt_lam: Vec<f64> = lam
        .iter()
        .map(|&v| if v > lam_tol { v.sqrt() } else { 0.0 })
        .collect();

    // W = G_B * U (r x r)
    let mut w = vec![0.0f64; r * r];
    for i in 0..r {
        for k in 0..r {
            let mut sum = 0.0f64;
            for l in 0..r {
                sum += gb[i * r + l] * u[l * r + k];
            }
            w[i * r + k] = sum;
        }
    }

    // M = Lambda^{1/2} * (U^T * W) * Lambda^{1/2} (r x r symmetric)
    let mut m = vec![0.0f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut tij = 0.0f64;
            for l in 0..r {
                tij += u[l * r + i] * w[l * r + j];
            }
            let val = sqrt_lam[i] * tij * sqrt_lam[j];
            m[i * r + j] = val;
            m[j * r + i] = val;
        }
    }

    let (mu, _) = jacobi_eigen_sym(&m, r);
    let mu_max = mu.iter().copied().fold(0.0f64, f64::max);
    let mu_tol = mu_max * 1e-13;
    let mut sigmas: Vec<f64> = mu
        .into_iter()
        .map(|v| if v > mu_tol { abs_s * v.sqrt() } else { 0.0 })
        .collect();
    sigmas.sort_by(|x, y| y.total_cmp(x));

    let spectral_norm = sigmas.first().copied().unwrap_or(0.0);
    let stable_rank = if spectral_norm > 0.0 {
        (frob_norm * frob_norm) / (spectral_norm * spectral_norm)
    } else {
        0.0
    };

    let sum_s: f64 = sigmas.iter().sum();
    let effective_rank = if sum_s > 0.0 {
        let mut h = 0.0f64;
        for &s in &sigmas {
            let p = s / sum_s;
            if p > 1e-15 {
                h -= p * p.ln();
            }
        }
        h.exp()
    } else {
        0.0
    };

    Some(LoraLayerMetric {
        module,
        rank: r,
        frob_norm,
        spectral_norm: Some(spectral_norm),
        stable_rank: Some(stable_rank),
        effective_rank: Some(effective_rank),
    })
}

/// Build an L1 (or L2 with precomputed `layers`) `LoraSummary` and emit dead/collapsed anomalies.
pub fn build_lora_summary(
    adapter_config_json: Option<&str>,
    tensors: &[(String, Vec<u64>)],
    layers: Vec<LoraLayerMetric>,
    anomalies: &mut Vec<Anomaly>,
) -> Option<LoraSummary> {
    let cfg = adapter_config_json.and_then(parse_adapter_config);
    let pairs = find_lora_pairs(tensors);
    if cfg.is_none() && pairs.is_empty() {
        return None;
    }

    let inferred_rank = pairs.first().map(|p| p.3).unwrap_or(0);
    let rank = cfg.as_ref().and_then(|c| c.r).unwrap_or(inferred_rank);
    let alpha = cfg.as_ref().and_then(|c| c.lora_alpha);
    let use_rslora = cfg.as_ref().map(|c| c.use_rslora).unwrap_or(false);
    let scaling = lora_scaling(rank, alpha, use_rslora);

    let mut target_modules = cfg
        .as_ref()
        .map(|c| c.target_modules.clone())
        .unwrap_or_default();
    if target_modules.is_empty() && !pairs.is_empty() {
        let inferred: BTreeSet<String> = pairs
            .iter()
            .filter_map(|(stem, _, _, _)| stem.rsplit('.').next().map(str::to_string))
            .collect();
        target_modules = inferred.into_iter().collect();
    }

    let mut dead_layers = 0usize;
    let mut collapsed_layers = 0usize;
    let mut eff_sum = 0.0f64;
    let mut eff_cnt = 0usize;
    let mut max_frob: Option<f64> = None;

    for m in &layers {
        if m.frob_norm == 0.0 {
            dead_layers += 1;
            anomalies.push(Anomaly {
                severity: Severity::Warn,
                code: "dead_lora_adapter".to_string(),
                target: m.module.clone(),
                message: "LoRA update norm ||DeltaW||_F is zero (dead adapter)".to_string(),
            });
        } else if let Some(reff) = m.effective_rank {
            eff_sum += reff;
            eff_cnt += 1;
            if m.rank >= 4 && reff < 1.25 {
                collapsed_layers += 1;
                anomalies.push(Anomaly {
                    severity: Severity::Warn,
                    code: "collapsed_lora_rank".to_string(),
                    target: m.module.clone(),
                    message: format!(
                        "LoRA rank collapsed (effective rank {reff:.2} / {})",
                        m.rank
                    ),
                });
            }
        }
        if m.frob_norm.is_finite() {
            max_frob = Some(
                max_frob
                    .map(|cur| cur.max(m.frob_norm))
                    .unwrap_or(m.frob_norm),
            );
        }
    }

    let mean_effective_rank = if eff_cnt > 0 {
        Some(eff_sum / eff_cnt as f64)
    } else {
        None
    };

    Some(LoraSummary {
        peft_type: cfg
            .as_ref()
            .map(|c| c.peft_type.clone())
            .unwrap_or_else(|| "LORA".to_string()),
        rank,
        alpha,
        scaling,
        use_rslora,
        base_model: cfg.and_then(|c| c.base_model),
        target_modules,
        pair_count: pairs.len(),
        dead_layers,
        collapsed_layers,
        mean_effective_rank,
        max_frob_norm: max_frob,
        layers,
    })
}
