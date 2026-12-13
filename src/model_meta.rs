use crate::ir::{human_bytes, Anomaly, LoraLayerMetric, LoraSummary, ModelSummary, Severity};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const LORA_EIGENSOLVER_MAX_RANK: usize = 128;

// --- GPU Fit & VRAM Formatting ---

fn estimate_gpu_fit(
    weights_bytes: u64,
    kv_bytes_per_tok_fp16: Option<u64>,
    max_ctx: Option<u64>,
) -> String {
    let ctx_tier = max_ctx.map(|m| m.min(8192)).unwrap_or(8192);
    let kv_8k = kv_bytes_per_tok_fp16
        .map(|bpt| bpt.saturating_mul(ctx_tier))
        .unwrap_or(0);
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

fn format_vram_tiers(
    weights_bytes: u64,
    kv_bytes_per_tok_fp16: Option<u64>,
    max_ctx: Option<u64>,
) -> String {
    let Some(bpt) = kv_bytes_per_tok_fp16.filter(|&v| v > 0) else {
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
    // Keep at most 3 tiers for crisp display (4K, 8K, 32K, or 8K, 32K, 128K when 128K supported).
    let shown: &[(u64, String)] = if tiers.len() > 3 {
        &tiers[..3]
    } else {
        &tiers[..]
    };
    let fp16_parts: Vec<String> = shown
        .iter()
        .map(|(ctx, lbl)| format!("+{} @{lbl}", human_bytes(bpt.saturating_mul(*ctx))))
        .collect();
    // Q8_0 KV cache uses 17/16 bytes per scalar (34 bytes per 32-element block) vs 2 bytes for FP16.
    let q8_8k = shown
        .iter()
        .find(|(ctx, _)| *ctx == 8192)
        .or_else(|| shown.first())
        .map(|(ctx, lbl)| {
            let q8_bytes = bpt.saturating_mul(*ctx).saturating_mul(17) / 32;
            format!(" | +{} @{lbl} q8_0 kv", human_bytes(q8_bytes))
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

/// Compute SHA-256 short digest (12 hex chars) of a raw GGUF `tokenizer.chat_template`.
pub fn hash_chat_template(template: &str) -> String {
    let digest = Sha256::digest(template.as_bytes());
    let mut out = String::with_capacity(12);
    for b in &digest[..6] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Summarize GGUF `tokenizer.chat_template` capabilities and BOS/EOS token IDs.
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

/// Analyze Hugging Face `config.json` alongside model tensors to produce architecture,
/// MoE active/total params, GQA/MLA KV-cache VRAM estimates, and GPU fit hints.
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

    // Attention mode & exact FP16 KV-cache bytes/token.
    let kv_lora_rank = json_u64(cfg, &["kv_lora_rank"]);
    let qk_rope_head_dim = json_u64(cfg, &["qk_rope_head_dim"]);

    let (attention, kv_bytes_per_tok_fp16) = match (n_layers, kv_lora_rank, qk_rope_head_dim) {
        (Some(l), Some(lora_r), Some(rope_d)) if l > 0 && lora_r > 0 => {
            // DeepSeek MLA caches compressed latent c_KV + decoupled k_R in FP16 (2 B/scalar).
            let bpt = l
                .saturating_mul(lora_r.saturating_add(rope_d))
                .saturating_mul(2);
            ("MLA".to_string(), Some(bpt))
        }
        (Some(l), _, _) if l > 0 => {
            if let (Some(h), Some(kvh)) =
                (n_heads.filter(|&x| x > 0), n_kv_heads.filter(|&x| x > 0))
            {
                let head_dim = json_u64(cfg, &["head_dim"])
                    .or_else(|| hidden_size.map(|hs| hs / h))
                    .unwrap_or(0);
                let bpt = if head_dim > 0 {
                    Some(
                        l.saturating_mul(kvh)
                            .saturating_mul(2)
                            .saturating_mul(head_dim)
                            .saturating_mul(2),
                    )
                } else {
                    None
                };
                (attention_label(h, kvh), bpt)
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

    let vram_line = format_vram_tiers(weights_bytes, kv_bytes_per_tok_fp16, max_ctx);
    let gpu_fit = estimate_gpu_fit(weights_bytes, kv_bytes_per_tok_fp16, max_ctx);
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
    let n_heads = get_u64("attention.head_count")?;
    if n_layers == 0 || n_heads == 0 {
        return None;
    }

    let kv_lora_rank = get_u64("attention.kv_lora_rank");
    let key_len = get_u64("attention.key_length");
    let val_len = get_u64("attention.value_length");
    let max_ctx = get_u64("context_length");

    let (attention, kv_bytes_per_tok_fp16) = if let Some(lora_r) = kv_lora_rank.filter(|&v| v > 0) {
        let rope_d = get_u64("rope.dimension_count").unwrap_or(64);
        let bpt = n_layers
            .saturating_mul(lora_r.saturating_add(rope_d))
            .saturating_mul(2);
        ("MLA".to_string(), Some(bpt))
    } else {
        let kv_key = format!("{arch}.attention.head_count_kv");
        let n_kv_heads = match metadata.get(&kv_key) {
            Some(raw) => raw.parse::<u64>().ok()?,
            None => n_heads,
        };
        let head_dim_k = key_len.or_else(|| hidden_size.map(|hs| hs / n_heads))?;
        let head_dim_v = val_len.unwrap_or(head_dim_k);
        if n_kv_heads == 0 || head_dim_k == 0 {
            return None;
        }
        let bpt = n_layers
            .saturating_mul(n_kv_heads)
            .saturating_mul(head_dim_k.saturating_add(head_dim_v))
            .saturating_mul(2);
        (attention_label(n_heads, n_kv_heads), Some(bpt))
    };

    let num_experts = get_u64("expert_count").filter(|&e| e > 1);
    let active_experts = num_experts.and_then(|_| get_u64("expert_used_count").or(Some(2)));
    let active_params = match (num_experts, active_experts) {
        (Some(ne), Some(ae)) => compute_moe_active_params(total_params, tensors, ne, ae),
        _ => None,
    };

    let vram_line = format_vram_tiers(weights_bytes, kv_bytes_per_tok_fp16, max_ctx);
    let gpu_fit = estimate_gpu_fit(weights_bytes, kv_bytes_per_tok_fp16, max_ctx);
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
