//! Bidirectional Hugging Face <-> GGUF tensor name, shape, and RoPE layout alignment.

use crate::formats::gguf::GgufArchMeta;

/// Returns true if a format label corresponds to a GGUF file (local or remote).
pub fn is_gguf_format(fmt: &str) -> bool {
    fmt.to_ascii_lowercase().starts_with("gguf")
}

/// Convert a GGML innermost-first shape `[d_in, d_out, ...]` to HF row-major `[..., d_out, d_in]`.
pub fn gguf_shape_to_hf(shape: &[u64]) -> Vec<u64> {
    if shape.len() <= 1 {
        shape.to_vec()
    } else {
        shape.iter().rev().copied().collect()
    }
}

/// Map either Hugging Face or GGUF tensor names onto a common HF-style canonical name.
///
/// Covers Llama, Qwen2/3, Mistral, Mixtral, Gemma2/3, Phi3/4, DeepSeek-V2/V3, and standard GPT/decoder blocks.
pub fn canonical_tensor_name(raw: &str) -> String {
    let name = raw.strip_prefix("base_model.model.").unwrap_or(raw);

    // Top-level embeddings, final norm, output head.
    match name {
        "token_embd.weight" | "embed_tokens.weight" | "transformer.wte.weight" => {
            return "model.embed_tokens.weight".to_string();
        }
        "output_norm.weight" | "norm.weight" | "transformer.ln_f.weight" => {
            return "model.norm.weight".to_string();
        }
        "output_norm.bias" | "norm.bias" | "transformer.ln_f.bias" => {
            return "model.norm.bias".to_string();
        }
        "output.weight" => return "lm_head.weight".to_string(),
        "output.bias" => return "lm_head.bias".to_string(),
        _ => {}
    }

    // GGUF block names: `blk.{i}.{sub}`
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((idx, sub)) = rest.split_once('.') {
            if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) {
                if let Some(mapped) = map_gguf_block_sub(sub) {
                    return format!("model.layers.{idx}.{mapped}");
                }
            }
        }
    }

    // Normalize `layers.{i}.*` (without `model.` prefix) -> `model.layers.{i}.*`
    if let Some(rest) = name.strip_prefix("layers.") {
        if let Some((idx, _)) = rest.split_once('.') {
            if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) {
                return format!("model.{name}");
            }
        }
    }

    // Normalize Mixtral `block_sparse_moe.experts.{e}.w{1,2,3}` to canonical `mlp.experts.{e}.{gate,down,up}_proj`
    if let Some(mapped) = normalize_hf_moe_name(name) {
        return mapped;
    }

    name.to_string()
}

fn map_gguf_block_sub(sub: &str) -> Option<String> {
    let (stem, leaf) = sub.rsplit_once('.')?;
    // Handle per-expert GGUF naming `ffn_{gate,up,down}.{e}.weight`
    if let Some((kind, expert_idx)) = stem.rsplit_once('.') {
        if !expert_idx.is_empty() && expert_idx.bytes().all(|b| b.is_ascii_digit()) {
            let hf_proj = match kind {
                "ffn_gate" => Some("gate_proj"),
                "ffn_up" => Some("up_proj"),
                "ffn_down" => Some("down_proj"),
                _ => None,
            };
            if let Some(proj) = hf_proj {
                return Some(format!("mlp.experts.{expert_idx}.{proj}.{leaf}"));
            }
        }
    }

    let mapped_stem = match stem {
        "attn_norm" => "input_layernorm",
        "ffn_norm" => "post_attention_layernorm",
        "post_attention_norm" => "post_attention_layernorm",
        "post_ffw_norm" => "post_feedforward_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "attn_qkv" => "self_attn.qkv_proj",
        // DeepSeek MLA
        "attn_q_a" => "self_attn.q_a_proj",
        "attn_q_b" => "self_attn.q_b_proj",
        "attn_q_a_norm" => "self_attn.q_a_layernorm",
        "attn_kv_a_mqa" => "self_attn.kv_a_proj_with_mqa",
        "attn_kv_a_norm" => "self_attn.kv_a_layernorm",
        "attn_kv_b" => "self_attn.kv_b_proj",
        // Dense MLP
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        "ffn_gate_up" => "mlp.gate_up_proj",
        // MoE router & shared experts
        "ffn_gate_inp" => "mlp.gate",
        "ffn_gate_shexp" => "mlp.shared_experts.gate_proj",
        "ffn_up_shexp" => "mlp.shared_experts.up_proj",
        "ffn_down_shexp" => "mlp.shared_experts.down_proj",
        _ => return None,
    };
    Some(format!("{mapped_stem}.{leaf}"))
}

fn normalize_hf_moe_name(name: &str) -> Option<String> {
    if let Some((prefix, rest)) = name.split_once(".block_sparse_moe.") {
        if let Some(leaf) = rest.strip_prefix("gate.") {
            return Some(format!("{prefix}.mlp.gate.{leaf}"));
        }
        if let Some(exp_rest) = rest.strip_prefix("experts.") {
            let mut parts = exp_rest.splitn(3, '.');
            let idx = parts.next()?;
            let proj = parts.next()?;
            let leaf = parts.next()?;
            let canon_proj = match proj {
                "w1" => "gate_proj",
                "w2" => "down_proj",
                "w3" => "up_proj",
                other => other,
            };
            return Some(format!("{prefix}.mlp.experts.{idx}.{canon_proj}.{leaf}"));
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeRole {
    Query,
    Key,
}

/// Identifies whether a canonical tensor name is an attention Q or K projection that GGUF RoPE-permutes.
pub fn rope_qk_role(canonical_name: &str) -> Option<RopeRole> {
    if canonical_name.ends_with(".self_attn.q_proj.weight")
        || canonical_name.ends_with(".self_attn.q_proj.bias")
    {
        Some(RopeRole::Query)
    } else if canonical_name.ends_with(".self_attn.k_proj.weight")
        || canonical_name.ends_with(".self_attn.k_proj.bias")
    {
        Some(RopeRole::Key)
    } else {
        None
    }
}

/// Returns true if the GGUF architecture uses Llama-style interleaved RoPE Q/K row permutation
/// (`GGML_ROPE_TYPE_NORM` in `llama.cpp` `convert_hf_to_gguf.py`).
///
/// Architectures using split-half NeoX RoPE (`GGML_ROPE_TYPE_NEOX`: Qwen2/3, Gemma2/3, Phi3,
/// StarCoder2, OLMo, GPT-NeoX, Falcon) store Q/K rows in HF order without permutation.
pub fn arch_uses_rope_qk_permute(arch: Option<&str>) -> bool {
    match arch.map(|a| a.to_ascii_lowercase()).as_deref() {
        Some(
            "llama" | "mistral" | "mixtral" | "deepseek" | "deepseek2" | "internlm2" | "yi"
            | "baichuan" | "openelm" | "arctic" | "cohere" | "command-r",
        ) => true,
        Some(
            "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe" | "qwen2vl" | "gemma" | "gemma2" | "gemma3"
            | "phi2" | "phi3" | "gptneox" | "falcon" | "gpt2" | "starcoder2" | "olmo" | "olmo2"
            | "stablelm" | "bloom" | "mpt",
        ) => false,
        // Conservative default for unknown architectures: do not blindly permute unless known NORM RoPE.
        _ => false,
    }
}

pub enum RopeUnpermuteResult {
    /// Successfully unpermuted `vals` (truncated to complete heads if partial) from GGUF -> HF order.
    Unpermuted(Vec<f64>),
    /// Architecture does not permute Q/K rows.
    NotNeeded,
    /// Skipped with a human-readable diagnostic reason.
    Skipped(String),
}

/// Unpermute GGUF RoPE-interleaved `attn_q` / `attn_k` rows back to HF split-half order.
///
/// In `llama.cpp` `convert_hf_to_gguf.py`, Q/K tensors with HF shape `[out_dim, in_dim]`
/// (`out_dim = n_heads * head_dim`) are permuted from `[n_heads, 2, head_dim/2, in_dim]`
/// to `[n_heads, head_dim/2, 2, in_dim]`.
///
/// This function reverses that mapping for every complete head present in `vals`.
pub fn unpermute_gguf_rope_qk(
    canonical_name: &str,
    hf_shape: &[u64],
    vals: &[f64],
    meta: Option<&GgufArchMeta>,
) -> RopeUnpermuteResult {
    let Some(role) = rope_qk_role(canonical_name) else {
        return RopeUnpermuteResult::NotNeeded;
    };
    let Some(meta) = meta else {
        return RopeUnpermuteResult::Skipped(format!(
            "RoPE Q/K unpermutation skipped for {canonical_name}: GGUF head_count metadata unavailable"
        ));
    };
    if !arch_uses_rope_qk_permute(meta.arch.as_deref()) {
        return RopeUnpermuteResult::NotNeeded;
    }

    let n_heads = match role {
        RopeRole::Query => meta.head_count,
        RopeRole::Key => meta.head_count_kv.or(meta.head_count),
    };
    let Some(n_heads) = n_heads.filter(|&h| h > 0) else {
        return RopeUnpermuteResult::Skipped(format!(
            "RoPE Q/K unpermutation skipped for {canonical_name}: missing attention head count in GGUF metadata"
        ));
    };

    let (out_dim, in_dim) = match hf_shape {
        [out_d, in_d] => (*out_d as usize, *in_d as usize),
        [out_d] => (*out_d as usize, 1usize),
        _ => return RopeUnpermuteResult::NotNeeded,
    };
    let n_heads_usize = n_heads as usize;
    if out_dim == 0 || in_dim == 0 || !out_dim.is_multiple_of(n_heads_usize) {
        return RopeUnpermuteResult::Skipped(format!(
            "RoPE Q/K unpermutation skipped for {canonical_name}: out_dim {out_dim} not divisible by {n_heads_usize} heads"
        ));
    }
    let head_dim = out_dim / n_heads_usize;
    if head_dim < 2 || !head_dim.is_multiple_of(2) {
        return RopeUnpermuteResult::NotNeeded;
    }
    let half_dim = head_dim / 2;
    let head_elems = head_dim.saturating_mul(in_dim);
    let complete_heads = (vals.len() / head_elems).min(n_heads_usize);
    if complete_heads == 0 {
        return RopeUnpermuteResult::Skipped(format!(
            "RoPE Q/K unpermutation skipped for {canonical_name}: loaded {} elements, need >= {head_elems} for 1 head (pass --max-elements {head_elems})",
            vals.len()
        ));
    }

    let total_out = complete_heads * head_elems;
    let mut out = vec![0.0f64; total_out];
    for h in 0..complete_heads {
        let base_row = h * head_dim;
        for k in 0..half_dim {
            let gguf_even = (base_row + 2 * k) * in_dim;
            let gguf_odd = (base_row + 2 * k + 1) * in_dim;
            let hf_first = (base_row + k) * in_dim;
            let hf_second = (base_row + half_dim + k) * in_dim;
            out[hf_first..hf_first + in_dim].copy_from_slice(&vals[gguf_even..gguf_even + in_dim]);
            out[hf_second..hf_second + in_dim].copy_from_slice(&vals[gguf_odd..gguf_odd + in_dim]);
        }
    }
    RopeUnpermuteResult::Unpermuted(out)
}
