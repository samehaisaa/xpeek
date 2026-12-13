use std::path::Path;
use tempfile::tempdir;
use xpeek::formats::{inspect_path, InspectOptions};
use xpeek::model_meta::{
    analyze_model_config, build_lora_summary, compute_lora_pair_metrics, lora_scaling,
};
use xpeek::render::{render_inspect_with_opts, OutputMode, RenderOptions};

fn build_safetensors(tensors: &[(&str, Vec<u64>, Vec<f32>)]) -> Vec<u8> {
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

/// Independent reference dense SVD-free power/Jacobi on DeltaW = scale * (B @ A) for testing.
fn dense_frobenius_and_svs(
    r: usize,
    d_in: usize,
    d_out: usize,
    a: &[f64],
    b: &[f64],
    scale: f64,
) -> (f64, Vec<f64>) {
    // DeltaW[i, j] = scale * sum_k B[i, k] * A[k, j]
    let mut dw = vec![0.0f64; d_out * d_in];
    for i in 0..d_out {
        for j in 0..d_in {
            let mut s = 0.0;
            for k in 0..r {
                s += b[i * r + k] * a[k * d_in + j];
            }
            dw[i * d_in + j] = scale * s;
        }
    }
    let frob = dw.iter().map(|v| v * v).sum::<f64>().sqrt();

    // Form Gram matrix C = DeltaW^T DeltaW (d_in x d_in) or DeltaW DeltaW^T (d_out x d_out),
    // whichever is smaller, and run a standalone Jacobi eigensolver to get reference singular values.
    let (n, mut mat) = if d_out <= d_in {
        let mut m = vec![0.0f64; d_out * d_out];
        for i in 0..d_out {
            for j in i..d_out {
                let mut s = 0.0;
                for k in 0..d_in {
                    s += dw[i * d_in + k] * dw[j * d_in + k];
                }
                m[i * d_out + j] = s;
                m[j * d_out + i] = s;
            }
        }
        (d_out, m)
    } else {
        let mut m = vec![0.0f64; d_in * d_in];
        for i in 0..d_in {
            for j in i..d_in {
                let mut s = 0.0;
                for k in 0..d_out {
                    s += dw[k * d_in + i] * dw[k * d_in + j];
                }
                m[i * d_in + j] = s;
                m[j * d_in + i] = s;
            }
        }
        (d_in, m)
    };

    for _ in 0..80 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat[p * n + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = mat[p * n + p];
                let aqq = mat[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                mat[p * n + p] = app - t * apq;
                mat[q * n + q] = aqq + t * apq;
                mat[p * n + q] = 0.0;
                mat[q * n + p] = 0.0;
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = mat[k * n + p];
                    let akq = mat[k * n + q];
                    mat[k * n + p] = c * akp - s * akq;
                    mat[p * n + k] = mat[k * n + p];
                    mat[k * n + q] = s * akp + c * akq;
                    mat[q * n + k] = mat[k * n + q];
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }

    let max_eig = (0..n).map(|i| mat[i * n + i]).fold(0.0f64, f64::max);
    let mut svs: Vec<f64> = (0..n)
        .filter_map(|i| {
            let e = mat[i * n + i];
            if e > max_eig * 1e-13 {
                Some(e.sqrt())
            } else {
                None
            }
        })
        .collect();
    svs.sort_by(|a, b| b.partial_cmp(a).unwrap());
    svs.truncate(r);
    (frob, svs)
}

#[test]
fn model_config_llama_gqa_deepseek_mla_and_mixtral_moe() {
    // 1. Llama-3 8B GQA 4:1
    let llama_cfg = serde_json::json!({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072
    })
    .to_string();
    let weights_16gb = 16 * 1024 * 1024 * 1024u64;
    let llama = analyze_model_config(&llama_cfg, weights_16gb, 8_030_000_000, &[]).unwrap();
    assert_eq!(llama.arch, "llama");
    assert_eq!(llama.attention, "GQA 4:1");
    // 32 layers * 8 kv_heads * 2 (K+V) * 128 head_dim * 2 bytes = 131072 bytes/tok
    assert_eq!(llama.kv_bytes_per_tok_fp16, Some(131_072));
    assert!(
        llama.vram_line.contains("+512.00 MB @4K"),
        "{}",
        llama.vram_line
    );
    assert!(
        llama.vram_line.contains("+1.00 GB @8K"),
        "{}",
        llama.vram_line
    );
    assert!(llama.vram_line.contains("q8_0 kv"), "{}", llama.vram_line);
    assert_eq!(llama.gpu_fit, "1x24GB");

    // 2. DeepSeek-V3 MLA
    let ds_cfg = serde_json::json!({
        "model_type": "deepseek_v3",
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "max_position_embeddings": 163840,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8
    })
    .to_string();
    let ds =
        analyze_model_config(&ds_cfg, 680 * 1024 * 1024 * 1024u64, 671_000_000_000, &[]).unwrap();
    assert_eq!(ds.arch, "deepseek_v3");
    assert_eq!(ds.attention, "MLA");
    // 61 * (512 + 64) * 2 = 70272 bytes/tok
    assert_eq!(ds.kv_bytes_per_tok_fp16, Some(70_272));
    assert_eq!(ds.num_experts, Some(256));
    assert_eq!(ds.active_experts, Some(8));

    // 3. Mixtral 8x7B MoE active vs total parameter accounting
    let mixtral_cfg = serde_json::json!({
        "model_type": "mixtral",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 32768
    })
    .to_string();
    let mut tensors: Vec<(String, u64)> = vec![
        ("model.embed_tokens.weight".into(), 100_000),
        ("model.layers.0.self_attn.q_proj.weight".into(), 200_000),
        ("model.layers.0.shared_expert.w1.weight".into(), 50_000),
    ];
    for e in 0..8 {
        tensors.push((
            format!("model.layers.0.block_sparse_moe.experts.{e}.w1.weight"),
            1_000_000,
        ));
    }
    let total_params: u64 = tensors.iter().map(|(_, n)| *n).sum();
    // Shared/dense = 350_000, routed = 8_000_000 -> active = 350_000 + 8_000_000 * 2/8 = 2_350_000
    let mixtral = analyze_model_config(
        &mixtral_cfg,
        90 * 1024 * 1024 * 1024u64,
        total_params,
        &tensors,
    )
    .unwrap();
    assert_eq!(mixtral.num_experts, Some(8));
    assert_eq!(mixtral.active_experts, Some(2));
    assert_eq!(mixtral.active_params, Some(2_350_000));
    assert_eq!(mixtral.gpu_fit, "2x80GB");
    assert!(mixtral.effective_bpw.is_some());

    // MoE CPU offload split + sensitive low-bit quant audit
    let mut mixtral_mut = mixtral.clone();
    xpeek::model_meta::attach_moe_offload_line(&mut mixtral_mut, 80 * 1024 * 1024 * 1024u64, true);
    let offload = mixtral_mut
        .moe_offload_line
        .as_ref()
        .expect("expected MoE offload line");
    assert!(offload.contains("10.00 GB shared/attn"), "{offload}");
    assert!(offload.contains("80.00 GB routed experts"), "{offload}");
    assert!(offload.contains(".ffn_.*_exps.=CPU"), "{offload}");

    let mut q_anoms = Vec::new();
    xpeek::model_meta::audit_gguf_quant_sensitivity(
        &[
            ("token_embd.weight".into(), "q2_k".into()),
            ("blk.0.ffn_gate.weight".into(), "q2_k".into()), // non-sensitive, should not flag
            ("blk.0.ffn_down_shexp.weight".into(), "iq3_s".into()),
        ],
        &mut q_anoms,
    );
    assert_eq!(q_anoms.len(), 2);
    assert!(q_anoms.iter().all(|a| a.code == "low_bit_sensitive_tensor"));
}

#[test]
fn lora_gram_matrix_exact_vs_dense_rslora_and_high_rank_fallback() {
    let r = 6usize;
    let d_in = 16usize;
    let d_out = 12usize;

    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_val = || -> f64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (seed >> 11) as f64 / ((1u64 << 53) as f64);
        bits * 2.0 - 1.0
    };
    let a: Vec<f64> = (0..r * d_in).map(|_| next_val()).collect();
    let b: Vec<f64> = (0..d_out * r).map(|_| next_val()).collect();

    let scale = lora_scaling(r, Some(12.0), false);
    assert!((scale - 2.0).abs() < 1e-12);
    let rslora_scale = lora_scaling(16, Some(32.0), true);
    assert!((rslora_scale - 8.0).abs() < 1e-12);

    let m = compute_lora_pair_metrics("layer0.q_proj".into(), r, d_in, d_out, &a, &b, scale)
        .expect("gram metrics");
    let (ref_frob, ref_svs) = dense_frobenius_and_svs(r, d_in, d_out, &a, &b, scale);
    let ref_spec = ref_svs[0];
    let ref_stable = (ref_frob * ref_frob) / (ref_spec * ref_spec);
    let sv_sum: f64 = ref_svs.iter().sum();
    let ref_entropy: f64 = ref_svs
        .iter()
        .map(|&s| {
            let p = s / sv_sum;
            -p * p.ln()
        })
        .sum();
    let ref_eff = ref_entropy.exp();

    assert!(
        (m.frob_norm - ref_frob).abs() < 1e-10,
        "frob {} vs {}",
        m.frob_norm,
        ref_frob
    );
    assert!(
        (m.spectral_norm.unwrap() - ref_spec).abs() < 1e-10,
        "spec {} vs {}",
        m.spectral_norm.unwrap(),
        ref_spec
    );
    assert!(
        (m.stable_rank.unwrap() - ref_stable).abs() < 1e-10,
        "stable {} vs {}",
        m.stable_rank.unwrap(),
        ref_stable
    );
    assert!(
        (m.effective_rank.unwrap() - ref_eff).abs() < 1e-10,
        "eff {} vs {}",
        m.effective_rank.unwrap(),
        ref_eff
    );

    // High-rank fallback (r = 140 > 128): skips eigensolver, keeps exact Frobenius norm.
    let big_r = 140usize;
    let small_d = 4usize;
    let a_big: Vec<f64> = (0..big_r * small_d)
        .map(|i| ((i as f64) * 0.13).sin() * 0.1)
        .collect();
    let b_big: Vec<f64> = (0..small_d * big_r)
        .map(|i| ((i as f64) * 0.17).cos() * 0.1)
        .collect();
    let big_scale = 0.5;
    let big_m = compute_lora_pair_metrics(
        "layer0.big".into(),
        big_r,
        small_d,
        small_d,
        &a_big,
        &b_big,
        big_scale,
    )
    .unwrap();
    let (big_ref_frob, _) =
        dense_frobenius_and_svs(big_r, small_d, small_d, &a_big, &b_big, big_scale);
    assert!((big_m.frob_norm - big_ref_frob).abs() < 1e-10);
    assert!(big_m.spectral_norm.is_none());
    assert!(big_m.stable_rank.is_none());
    assert!(big_m.effective_rank.is_none());
}

#[test]
fn lora_anomalies_and_local_safetensors_end_to_end() {
    let dir = tempdir().unwrap();

    // Adapter with 3 pairs:
    // 1. q_proj: healthy rank-4 update (orthogonal rows/cols -> r_eff ~= 4.0)
    // 2. k_proj: dead adapter (B = 0 -> ||dW||_F = 0 -> dead_lora_adapter)
    // 3. v_proj: rank-1 collapsed rank-4 adapter (only row 0 / col 0 nonzero -> r_eff = 1.0 < 1.25 -> collapsed_lora_rank)
    let r = 4usize;
    let d_in = 8usize;
    let d_out = 8usize;

    let mut q_a = vec![0.0f32; r * d_in];
    let mut q_b = vec![0.0f32; d_out * r];
    for k in 0..r {
        q_a[k * d_in + k] = 1.0;
        q_b[k * r + k] = 1.0;
    }

    let k_a = vec![0.5f32; r * d_in];
    let k_b = vec![0.0f32; d_out * r];

    let mut v_a = vec![0.0f32; r * d_in];
    let mut v_b = vec![0.0f32; d_out * r];
    for val in v_a.iter_mut().take(d_in) {
        *val = 1.0; // only row 0 non-zero
    }
    for i in 0..d_out {
        v_b[i * r] = 1.0; // only col 0 non-zero
    }

    let st_bytes = build_safetensors(&[
        (
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
            vec![r as u64, d_in as u64],
            q_a,
        ),
        (
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
            vec![d_out as u64, r as u64],
            q_b,
        ),
        (
            "base_model.model.layers.0.self_attn.k_proj.lora_A.weight",
            vec![r as u64, d_in as u64],
            k_a,
        ),
        (
            "base_model.model.layers.0.self_attn.k_proj.lora_B.weight",
            vec![d_out as u64, r as u64],
            k_b,
        ),
        (
            "base_model.model.layers.0.self_attn.v_proj.lora_A.weight",
            vec![r as u64, d_in as u64],
            v_a,
        ),
        (
            "base_model.model.layers.0.self_attn.v_proj.lora_B.weight",
            vec![d_out as u64, r as u64],
            v_b,
        ),
    ]);

    let adapter_path = dir.path().join("adapter_model.safetensors");
    std::fs::write(&adapter_path, &st_bytes).unwrap();
    let adapter_cfg = serde_json::json!({
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "use_rslora": false,
        "base_model_name_or_path": "meta-llama/Llama-3.2-3B-Instruct",
        "target_modules": ["q_proj", "k_proj", "v_proj"]
    })
    .to_string();
    std::fs::write(dir.path().join("adapter_config.json"), &adapter_cfg).unwrap();

    // L1 inspect (metadata-only)
    let rep_l1 = inspect_path(&adapter_path, &InspectOptions::default()).unwrap();
    let ls_l1 = rep_l1.lora_summary.as_ref().expect("L1 lora_summary");
    assert_eq!(ls_l1.rank, 4);
    assert_eq!(ls_l1.pair_count, 3);
    assert_eq!(ls_l1.scaling, 2.0);
    assert!(ls_l1.layers.is_empty());

    // L2 stats (computes exact Gram-matrix metrics & detects dead + collapsed adapters)
    let rep_l2 = inspect_path(
        &adapter_path,
        &InspectOptions {
            with_stats: true,
            ..Default::default()
        },
    )
    .unwrap();
    let ls_l2 = rep_l2.lora_summary.as_ref().expect("L2 lora_summary");
    assert_eq!(ls_l2.layers.len(), 3);
    assert_eq!(ls_l2.dead_layers, 1);
    assert_eq!(ls_l2.collapsed_layers, 1);

    let q_metric = ls_l2
        .layers
        .iter()
        .find(|m| m.module.contains("q_proj"))
        .unwrap();
    // scale = 2.0, B*A has 4 unit singular values -> ||dW||_F = 2 * sqrt(4) = 4.0, r_eff = 4.0
    assert!((q_metric.frob_norm - 4.0).abs() < 1e-6);
    assert!((q_metric.effective_rank.unwrap() - 4.0).abs() < 1e-6);

    assert!(rep_l2
        .anomalies
        .iter()
        .any(|a| a.code == "dead_lora_adapter" && a.target.contains("k_proj")));
    assert!(rep_l2
        .anomalies
        .iter()
        .any(|a| a.code == "collapsed_lora_rank" && a.target.contains("v_proj")));

    let human = render_inspect_with_opts(&rep_l2, OutputMode::Human, RenderOptions::default());
    assert!(human.contains("Adapter:"), "human:\n{human}");
    assert!(human.contains("LoRA Module"), "human:\n{human}");
    assert!(human.contains("dead_lora_adapter"), "human:\n{human}");
    assert!(human.contains("collapsed_lora_rank"), "human:\n{human}");

    let agent = render_inspect_with_opts(&rep_l2, OutputMode::Agent, RenderOptions::default());
    assert!(agent.contains("adapter:"), "agent:\n{agent}");
    assert!(agent.contains("adapter_layers:"), "agent:\n{agent}");

    // Also test pure name-based LoRA detection without adapter_config.json
    let mut no_cfg_anoms = Vec::new();
    let shapes = vec![
        ("model.layers.0.q_proj.lora_A.weight".into(), vec![8, 64]),
        ("model.layers.0.q_proj.lora_B.weight".into(), vec![64, 8]),
    ];
    let inferred = build_lora_summary(None, &shapes, Vec::new(), &mut no_cfg_anoms).unwrap();
    assert_eq!(inferred.rank, 8);
    assert_eq!(inferred.pair_count, 1);
    assert_eq!(inferred.target_modules, vec!["q_proj".to_string()]);
    assert!(Path::new(&adapter_path).exists());
}
