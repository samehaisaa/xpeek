use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

const EMBEDDED_SKILL_MD: &str = include_str!("../skills/xpeek/SKILL.md");

const HOOK_COMMAND: &str = "xpeek hook-read";

const BINARY_ML_EXTENSIONS: &[&str] = &[
    "parquet",
    "pq",
    "arrow",
    "ipc",
    "feather",
    "arrows",
    "safetensors",
    "onnx",
    "npy",
    "npz",
    "gguf",
    "pt",
    "pth",
    "ckpt",
    "pkl",
    "pickle",
];

const CURSOR_RULE_MDC: &str = "\
---
description: Use xpeek instead of reading binary ML/data files or writing ad-hoc inspection scripts
globs:
  - \"**/*.parquet\"
  - \"**/*.arrow\"
  - \"**/*.ipc\"
  - \"**/*.feather\"
  - \"**/*.safetensors\"
  - \"**/*.onnx\"
  - \"**/*.npy\"
  - \"**/*.npz\"
  - \"**/*.gguf\"
  - \"**/*.pt\"
  - \"**/*.pth\"
  - \"**/*.ckpt\"
  - \"**/*.pkl\"
  - \"**/pytorch_model*.bin\"
  - \"**/adapter_model*.bin\"
alwaysApply: false
---

Run `xpeek <file> --agent` (or `xpeek <file> --group --agent` on multi-layer checkpoints) instead of opening binary ML/data files directly or running `python -c` scripts.
Use `xpeek check <file|dir> --agent` for integrity and non-executing PyTorch pickle security checks, `xpeek stats <file> --agent` for distributions and NaN/Inf/zero checks, `xpeek slice <file> [selector] --head 10` for previews, and `xpeek diff <a> <b> --agent` for schema/value comparisons.
";

/// Strictly checks supported binary ML/data extensions only.
/// Never matches text or secret files (.env, .txt, .json, .csv, .py, etc.).
pub fn is_binary_ml_extension(path_str: &str) -> bool {
    let path = Path::new(path_str);
    if crate::formats::is_pytorch_bin_filename(path) {
        return true;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    BINARY_ML_EXTENSIONS.contains(&ext.as_str())
}

/// Evaluate a Claude Code / coding-agent `PreToolUse` JSON payload for the `Read` tool.
///
/// Security invariants:
/// - Only triggers on supported binary ML/data extensions.
/// - Never returns `permissionDecision: "allow"`.
/// - Never logs file paths or arguments to disk.
/// - Returns `(2, Some(stderr_redirect))` to redirect binary reads, or `(0, None)` silently.
pub fn evaluate_read_hook(stdin_json: &str) -> (i32, Option<String>) {
    let Ok(val) = serde_json::from_str::<Value>(stdin_json) else {
        return (0, None);
    };
    let tool_input = val.get("tool_input").unwrap_or(&val);
    let target = tool_input
        .get("file_path")
        .or_else(|| tool_input.get("path"))
        .and_then(|v| v.as_str());

    let Some(path) = target else {
        return (0, None);
    };
    if !is_binary_ml_extension(path) {
        return (0, None);
    }

    let msg = format!(
        "Binary ML/data file \"{path}\" cannot be Read directly. Run: xpeek \"{path}\" --agent"
    );
    (2, Some(msg))
}

#[derive(Debug, Clone, Default)]
pub struct InitOptions {
    pub claude: bool,
    pub codex: bool,
    pub cursor: bool,
    pub gemini: bool,
    pub antigravity: bool,
    pub all: bool,
    pub global: bool,
    pub dry_run: bool,
    pub uninstall: bool,
    pub root_override: Option<PathBuf>,
}

fn home_dir() -> Result<PathBuf, String> {
    if let Ok(h) = std::env::var("HOME") {
        if !h.is_empty() {
            return Ok(PathBuf::from(h));
        }
    }
    if let Ok(h) = std::env::var("USERPROFILE") {
        if !h.is_empty() {
            return Ok(PathBuf::from(h));
        }
    }
    Err("could not determine home directory (HOME / USERPROFILE not set)".to_string())
}

fn base_root(opts: &InitOptions) -> Result<PathBuf, String> {
    if let Some(root) = &opts.root_override {
        return Ok(root.clone());
    }
    if opts.global {
        home_dir()
    } else {
        std::env::current_dir().map_err(|e| format!("failed to get current directory: {e}"))
    }
}

fn is_xpeek_hook_entry(entry: &Value) -> bool {
    if let Some(hooks) = entry.get("hooks").and_then(|h| h.as_array()) {
        return hooks.iter().any(|h| {
            h.get("command")
                .and_then(|c| c.as_str())
                .map(|s| s.trim() == HOOK_COMMAND)
                .unwrap_or(false)
        });
    }
    false
}

fn merge_claude_settings(
    existing: Option<&str>,
    uninstall: bool,
) -> Result<Option<String>, String> {
    let mut root: Value = match existing {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("invalid JSON in settings.json: {e}"))?
        }
        _ => {
            if uninstall {
                return Ok(None);
            }
            json!({})
        }
    };

    let obj = root
        .as_object_mut()
        .ok_or_else(|| "settings.json root must be a JSON object".to_string())?;

    if uninstall {
        if let Some(hooks) = obj.get_mut("hooks").and_then(|h| h.as_object_mut()) {
            if let Some(pre) = hooks.get_mut("PreToolUse").and_then(|p| p.as_array_mut()) {
                pre.retain(|entry| !is_xpeek_hook_entry(entry));
                if pre.is_empty() {
                    hooks.remove("PreToolUse");
                }
            }
            if hooks.is_empty() {
                obj.remove("hooks");
            }
        }
        let rendered = serde_json::to_string_pretty(&root)
            .map_err(|e| format!("failed to serialize settings.json: {e}"))?;
        return Ok(Some(format!("{rendered}\n")));
    }

    let hooks_val = obj.entry("hooks").or_insert_with(|| json!({}));
    let hooks_obj = hooks_val
        .as_object_mut()
        .ok_or_else(|| "settings.json 'hooks' field must be an object".to_string())?;
    let pre_val = hooks_obj.entry("PreToolUse").or_insert_with(|| json!([]));
    let pre_arr = pre_val
        .as_array_mut()
        .ok_or_else(|| "settings.json 'hooks.PreToolUse' field must be an array".to_string())?;

    let desired = json!({
        "matcher": "Read",
        "hooks": [
            {
                "type": "command",
                "command": HOOK_COMMAND
            }
        ]
    });

    if !pre_arr.iter().any(is_xpeek_hook_entry) {
        pre_arr.push(desired);
    }

    let rendered = serde_json::to_string_pretty(&root)
        .map_err(|e| format!("failed to serialize settings.json: {e}"))?;
    Ok(Some(format!("{rendered}\n")))
}

fn write_or_remove_file(
    path: &Path,
    content: &str,
    opts: &InitOptions,
    actions: &mut Vec<String>,
) -> Result<(), String> {
    if opts.uninstall {
        if path.exists() {
            if opts.dry_run {
                actions.push(format!("[dry-run] remove {}", path.display()));
            } else {
                fs::remove_file(path)
                    .map_err(|e| format!("failed to remove '{}': {e}", path.display()))?;
                actions.push(format!("removed {}", path.display()));
            }
        }
        return Ok(());
    }

    if opts.dry_run {
        actions.push(format!("[dry-run] write {}", path.display()));
    } else {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
        }
        fs::write(path, content)
            .map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
        actions.push(format!("wrote {}", path.display()));
    }
    Ok(())
}

pub fn run_init(opts: &InitOptions) -> Result<String, String> {
    let any_selected =
        opts.all || opts.claude || opts.codex || opts.cursor || opts.gemini || opts.antigravity;
    let do_claude = opts.all || opts.claude || !any_selected;
    let do_codex = opts.all || opts.codex;
    let do_cursor = opts.all || opts.cursor;
    let do_gemini = opts.all || opts.gemini;
    let do_antigravity = opts.all || opts.antigravity;

    let root = base_root(opts)?;
    let mut actions = Vec::new();

    if do_claude {
        let settings_path = root.join(".claude").join("settings.json");
        let existing = if settings_path.exists() {
            Some(
                fs::read_to_string(&settings_path)
                    .map_err(|e| format!("failed to read '{}': {e}", settings_path.display()))?,
            )
        } else {
            None
        };
        if let Some(updated) = merge_claude_settings(existing.as_deref(), opts.uninstall)? {
            if opts.dry_run {
                let verb = if opts.uninstall { "clean" } else { "merge" };
                actions.push(format!(
                    "[dry-run] {verb} hook in {}",
                    settings_path.display()
                ));
            } else {
                if let Some(parent) = settings_path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
                }
                fs::write(&settings_path, updated)
                    .map_err(|e| format!("failed to write '{}': {e}", settings_path.display()))?;
                let verb = if opts.uninstall {
                    "removed hook from"
                } else {
                    "configured PreToolUse Read redirect in"
                };
                actions.push(format!("{verb} {}", settings_path.display()));
            }
        }
        let skill_path = root
            .join(".claude")
            .join("skills")
            .join("xpeek")
            .join("SKILL.md");
        write_or_remove_file(&skill_path, EMBEDDED_SKILL_MD, opts, &mut actions)?;
    }

    if do_codex {
        let skill_path = root
            .join(".codex")
            .join("skills")
            .join("xpeek")
            .join("SKILL.md");
        write_or_remove_file(&skill_path, EMBEDDED_SKILL_MD, opts, &mut actions)?;
    }

    if do_cursor {
        let rule_path = root.join(".cursor").join("rules").join("xpeek.mdc");
        write_or_remove_file(&rule_path, CURSOR_RULE_MDC, opts, &mut actions)?;
    }

    if do_gemini {
        let skill_path = root
            .join(".gemini")
            .join("skills")
            .join("xpeek")
            .join("SKILL.md");
        write_or_remove_file(&skill_path, EMBEDDED_SKILL_MD, opts, &mut actions)?;
    }

    if do_antigravity {
        let skill_path = if opts.global {
            root.join(".gemini")
                .join("antigravity")
                .join("skills")
                .join("xpeek")
                .join("SKILL.md")
        } else {
            root.join(".agents")
                .join("skills")
                .join("xpeek")
                .join("SKILL.md")
        };
        write_or_remove_file(&skill_path, EMBEDDED_SKILL_MD, opts, &mut actions)?;
    }

    if actions.is_empty() {
        Ok("nothing to change".to_string())
    } else {
        Ok(actions.join("\n"))
    }
}

fn format_catalog() -> Vec<Value> {
    vec![
        json!({
            "id": "parquet",
            "extensions": [".parquet", ".pq"],
            "kind": "table",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "Thrift footer inspect (<1 ms); Zstd, Snappy, Gzip and LZ4 projected local and remote Range slice/stats with row-group pruning; FixedSizeList float embedding zero-norm checks."
        }),
        json!({
            "id": "arrow",
            "extensions": [".arrow", ".ipc", ".feather", ".arrows"],
            "kind": "table",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "Supports both Arrow IPC File (ARROW1) and Stream formats (including Hugging Face datasets shards)."
        }),
        json!({
            "id": "safetensors",
            "extensions": [".safetensors", ".safetensors.index.json"],
            "kind": "tensor_tree",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "Zero-copy mmap header parser (single and sharded .index.json); FP8 (E4M3FN/E5M2), BF16, F16, F32, F64 and integer stats; sibling config.json VRAM/MoE/MLA/hybrid-KV summaries and tokenizer_config.json / chat_template.jinja audit; exact Gram-matrix LoRA X-Ray; local and remote sharded slice/stats."
        }),
        json!({
            "id": "pytorch",
            "extensions": [".pt", ".pth", ".ckpt", ".bin", ".pkl", ".pickle"],
            "kind": "tensor_tree",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "Non-executing Pickle v0 to v5 VM with SAFE/WARN/DANGER opcode audit including recursive _load_from_bytes scan; stats, slice and cross-format diff on ZIP checkpoints."
        }),
        json!({
            "id": "onnx",
            "extensions": [".onnx"],
            "kind": "tensor_tree",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "Pure-Rust streaming Protobuf wire reader skipping weight payloads in O(1) locally and over remote HTTP/S3/GCS Range; op histogram, graph inputs/outputs, and external data sidecar validation."
        }),
        json!({
            "id": "numpy",
            "extensions": [".npy", ".npz"],
            "kind": "tensor_tree",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "NumPy v1/v2/v3 headers; streaming .npz header peek without full archive decompression."
        }),
        json!({
            "id": "gguf",
            "extensions": [".gguf"],
            "kind": "tensor_tree",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "GGUF v1/v2/v3 header parser with weights + FP16/Q8_0 KV-cache VRAM (including sliding-window and hybrid linear-attention models), effective BPW, MoE CPU-offload split, chat_template audit/diff, GPU fit; pure-Rust dequantization (q4_0..q8_0, iq4_nl, mxfp4, f8_e4m3, q2_k..q8_k, iq4_xs) for local stats/slice/diff, remote block slice, and HF <-> GGUF aligned diff with RoPE Q/K unpermutation."
        }),
        json!({
            "id": "tabular",
            "extensions": [".csv", ".tsv", ".jsonl", ".ndjson"],
            "kind": "table",
            "capabilities": ["inspect", "stats", "slice", "diff", "check", "textconv"],
            "notes": "Streaming type inference, bounded row scanning, null/NaN/Inf checks, and sparklines."
        }),
    ]
}

pub fn render_help_json(format_filter: Option<&str>) -> Result<String, String> {
    let catalog = format_catalog();
    if let Some(req) = format_filter {
        let needle = req.trim().trim_start_matches('.').to_ascii_lowercase();
        let found = catalog.into_iter().find(|entry| {
            let id_match = entry
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s == needle)
                .unwrap_or(false);
            let ext_match = entry
                .get("extensions")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter().any(|e| {
                        e.as_str()
                            .map(|s| s.trim_start_matches('.') == needle)
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
            id_match || ext_match
        });
        let Some(item) = found else {
            return Err(format!(
                "unknown format '{req}' (try: parquet, arrow, safetensors, pytorch, onnx, numpy, gguf, tabular)"
            ));
        };
        return serde_json::to_string_pretty(&item)
            .map_err(|e| format!("failed to serialize format help: {e}"));
    }

    let doc = json!({
        "name": "xpeek",
        "version": env!("CARGO_PKG_VERSION"),
        "description": "Fast single-binary CLI to inspect, profile, slice, check, and diff ML and data files",
        "exit_codes": {
            "0": "clean",
            "1": "error, failed diff tolerance, corrupted storage, or DANGER security verdict",
            "2": "completed with warnings (NaN, Inf, constant, all-zero, zero-norm embedding, or WARN security verdict)"
        },
        "global_flags": [
            "--agent",
            "--json",
            "--group (-g)",
            "--recursive (-r)",
            "--offline",
            "--remote-budget-mb <N>",
            "--filter <glob>",
            "--limit <N>",
            "--color <auto|always|never>"
        ],
        "remote_uris": {
            "schemes": ["hf://", "https://", "http://", "s3://", "gs://"],
            "supported_formats": [".safetensors", ".safetensors.index.json", ".gguf", ".onnx", ".pt/.pth/.ckpt/.bin/.pkl", ".parquet", ".npy"],
            "notes": "Uses bounded HTTP/cloud Range requests without downloading full checkpoints (SigV4 for s3://, Bearer token for gs:// and hf://). Local paths stay offline and --offline blocks remote URLs."
        },
        "commands": [
            {"name": "inspect", "usage": "xpeek [inspect] <file|dir|hf://...|https://...|s3://...|gs://...|->", "summary": "Header/mmap or remote Range metadata inspection with arch/VRAM/MoE/MLA and LoRA summaries"},
            {"name": "stats", "usage": "xpeek stats <file|dir|url|->", "summary": "Numeric statistics, quantiles, GGUF dequantized stats, LoRA effective rank, and anomaly detection"},
            {"name": "slice", "usage": "xpeek slice <file|url|-> [selector] [--head N]", "summary": "Bounded preview of rows or tensor elements (including remote Parquet, sharded SafeTensors, and quantized GGUF)"},
            {"name": "diff", "usage": "xpeek diff <a> <b> [--sort drift|abs|cos|snr|name] [--group] [--filter <glob>] [--align-names] [--values] [--atol N] [--rtol N]", "summary": "Schema, shape, dtype, SQNR, and numerical drift comparison (local or remote, including HF <-> GGUF)"},
            {"name": "check", "usage": "xpeek check <file|dir|url|-> [-r]", "summary": "Integrity, non-executing PyTorch pickle security audit, LoRA health, and anomaly check"},
            {"name": "textconv", "usage": "xpeek textconv <file>", "summary": "Deterministic canonical output for git diff drivers (LFS-aware)"},
            {"name": "git-init", "usage": "xpeek git-init [--uninstall]", "summary": "Configure git diff textconv driver in .git/info/attributes"},
            {"name": "init", "usage": "xpeek init [--claude|--codex|--cursor|--gemini|--antigravity|--all] [--global] [--dry-run] [--uninstall]", "summary": "Install safe Read redirect hook and slim SKILL.md for coding agents"},
            {"name": "mcp", "usage": "xpeek mcp", "summary": "Run local read-only stdio MCP server"},
            {"name": "help", "usage": "xpeek help [format] --json", "summary": "Machine-readable CLI and format discovery schema"}
        ],
        "formats": catalog
    });

    serde_json::to_string_pretty(&doc).map_err(|e| format!("failed to serialize help JSON: {e}"))
}
