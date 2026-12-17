use crate::diff::{diff_paths, DiffOptions, DiffSort};
use crate::formats::{inspect_path, slice_tensor_or_table_with_budget, InspectOptions};
use crate::render::{render_diff_with_opts, render_inspect_with_opts, OutputMode, RenderOptions};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;

const DEFAULT_MCP_PROTOCOL_VERSION: &str = "2025-06-18";
const SUPPORTED_MCP_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

fn negotiate_protocol_version(params: &Value) -> &'static str {
    if let Some(req) = params.get("protocolVersion").and_then(|v| v.as_str()) {
        for &v in SUPPORTED_MCP_PROTOCOL_VERSIONS {
            if v == req {
                return v;
            }
        }
    }
    DEFAULT_MCP_PROTOCOL_VERSION
}

fn read_only_annotations() -> Value {
    json!({
        "readOnlyHint": true,
        "destructiveHint": false,
        "idempotentHint": true,
        "openWorldHint": true
    })
}

fn tool_definitions() -> Value {
    let ro = read_only_annotations();
    json!([
        {
            "name": "xpeek_inspect",
            "description": "Fast header/mmap or remote HTTP Range (hf://, https://, s3://, gs://) metadata inspection of ML and data files or directories (.parquet, .arrow, .safetensors, .pt/.pth/.ckpt/.bin/.pkl, .onnx, .npy/.npz, .gguf, .csv/.tsv/.jsonl) with architecture, MoE, MLA, VRAM and LoRA summaries without Python or executing pickle code.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Local file/directory path or remote URI (hf://org/repo, https://..., s3://..., gs://...)" },
                    "filter": { "type": "string", "description": "Optional glob filter for tensor, column, or file names" },
                    "group": { "type": "boolean", "description": "Collapse repeated indexed layers (e.g. model.layers.[0..31].q_proj)" },
                    "recursive": { "type": "boolean", "description": "Scan subdirectories when path is a directory" },
                    "offline": { "type": "boolean", "description": "Disable remote HTTP/cloud range requests" },
                    "remote_budget_mb": { "type": "integer", "description": "Max remote bytes fetched in MB (default 24)" },
                    "limit": { "type": "integer", "description": "Max items to return (0 = unlimited, default 40)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "xpeek_stats",
            "description": "Compute numeric distributions (min, max, mean, std, quantiles, sparklines), dequantized GGUF tensor stats and LoRA Gram-matrix update norms/effective rank on local or remote ML and data files. Use xpeek_check instead for security audits or pass/fail integrity validation.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File, directory path, or remote URI" },
                    "filter": { "type": "string", "description": "Optional glob filter for tensor or column names" },
                    "max_elements": { "type": "integer", "description": "Max elements/rows sampled per tensor or column (default 250000)" },
                    "offline": { "type": "boolean", "description": "Disable remote HTTP/cloud range requests" },
                    "remote_budget_mb": { "type": "integer", "description": "Max remote bytes fetched in MB (default 24)" },
                    "limit": { "type": "integer", "description": "Max tensors or columns to return (default 40)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "xpeek_slice",
            "description": "Safely preview bounded rows or tensor values from local or remote Parquet, Arrow, CSV, JSONL, Safetensors (single or sharded), GGUF (quantized or unquantized), PyTorch ZIP, ONNX, or NumPy files.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path or remote URI to slice" },
                    "selector": { "type": "string", "description": "Tensor name or comma-separated column names" },
                    "head": { "type": "integer", "description": "Max values or rows to preview (default 12)" },
                    "offline": { "type": "boolean", "description": "Disable remote HTTP/cloud range requests" },
                    "remote_budget_mb": { "type": "integer", "description": "Max remote bytes fetched in MB (default 24)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "xpeek_diff",
            "description": "Compare schema, shapes, dtypes, and numerical drift (MaxAbs, CosSim, SQNR dB, NormRatio) between two ML/data files, including HF SafeTensors vs GGUF with automatic name/shape/RoPE alignment, worst-first sorting, and grouped layer rollups.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path_a": { "type": "string", "description": "Baseline file path or remote URI" },
                    "path_b": { "type": "string", "description": "Comparison file path or remote URI" },
                    "filter": { "type": "string", "description": "Optional glob filter for tensor or column names" },
                    "group": { "type": "boolean", "description": "Collapse repeated indexed layers into worst/mean SQNR rollups" },
                    "sort": { "type": "string", "description": "Sort order: drift (default), abs, cos, snr, name" },
                    "align_names": { "type": "boolean", "description": "Force HF <-> GGUF canonical name alignment (auto-enabled for GGUF vs non-GGUF)" },
                    "values": { "type": "boolean", "description": "Fetch bounded remote tensor values within remote_budget_mb" },
                    "atol": { "type": "number", "description": "Absolute tolerance threshold" },
                    "rtol": { "type": "number", "description": "Relative tolerance threshold" },
                    "max_elements": { "type": "integer", "description": "Max elements compared per tensor (default 250000)" },
                    "offline": { "type": "boolean", "description": "Disable remote HTTP/cloud range requests" },
                    "remote_budget_mb": { "type": "integer", "description": "Max remote bytes fetched in MB (default 24)" },
                    "limit": { "type": "integer", "description": "Max diff entries or groups to return (default 40)" }
                },
                "required": ["path_a", "path_b"]
            }
        },
        {
            "name": "xpeek_check",
            "description": "Verify file integrity and run non-executing security and health gates (PyTorch pickle opcode and nested _load_from_bytes RCE audit, ONNX external sidecars, GGUF/SafeTensors bounds, NaN/Inf/dead-LoRA flags), returning pass/warn/fail exit status on a file, directory or remote URI. Use xpeek_stats instead for full numeric distributions and quantiles.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File, directory path, or remote URI to check" },
                    "filter": { "type": "string", "description": "Optional glob filter" },
                    "recursive": { "type": "boolean", "description": "Scan subdirectories recursively" },
                    "offline": { "type": "boolean", "description": "Disable remote HTTP/cloud range requests" },
                    "remote_budget_mb": { "type": "integer", "description": "Max remote bytes fetched in MB (default 24)" },
                    "max_elements": { "type": "integer", "description": "Max elements/rows sampled per tensor or column (default 250000)" }
                },
                "required": ["path"]
            }
        }
    ])
}

fn call_tool(name: &str, args: &Value) -> Result<(String, bool), String> {
    let remote_budget_mb = args
        .get("remote_budget_mb")
        .and_then(|v| v.as_u64())
        .unwrap_or(24);
    match name {
        "xpeek_inspect" => {
            let path_s = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required parameter 'path'".to_string())?;
            let group = args.get("group").and_then(|v| v.as_bool()).unwrap_or(false);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(40);
            let opts = InspectOptions {
                with_stats: false,
                verify_integrity: false,
                filter: args
                    .get("filter")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                limit: if group { 0 } else { limit },
                recursive: args
                    .get("recursive")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                offline: args
                    .get("offline")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                remote_budget_mb,
                ..Default::default()
            };
            let rep = inspect_path(Path::new(path_s), &opts)?;
            let code = rep.exit_code();
            let text = render_inspect_with_opts(
                &rep,
                OutputMode::Agent,
                RenderOptions {
                    color: false,
                    group,
                    limit,
                },
            );
            Ok((format!("{text}\nexit_code: {code}"), code == 1))
        }
        "xpeek_stats" => {
            let path_s = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required parameter 'path'".to_string())?;
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(40);
            let max_elements = args
                .get("max_elements")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(250_000);
            let opts = InspectOptions {
                with_stats: true,
                verify_integrity: false,
                filter: args
                    .get("filter")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                limit,
                max_elements,
                offline: args
                    .get("offline")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                remote_budget_mb,
                ..Default::default()
            };
            let rep = inspect_path(Path::new(path_s), &opts)?;
            let code = rep.exit_code();
            let text = render_inspect_with_opts(
                &rep,
                OutputMode::Agent,
                RenderOptions {
                    color: false,
                    group: false,
                    limit,
                },
            );
            Ok((format!("{text}\nexit_code: {code}"), code == 1))
        }
        "xpeek_slice" => {
            let path_s = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required parameter 'path'".to_string())?;
            let selector = args.get("selector").and_then(|v| v.as_str());
            let head = args
                .get("head")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(12);
            let offline = args
                .get("offline")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let text = slice_tensor_or_table_with_budget(
                Path::new(path_s),
                selector,
                head,
                offline,
                remote_budget_mb,
            )?;
            Ok((text, false))
        }
        "xpeek_diff" => {
            let path_a = args
                .get("path_a")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required parameter 'path_a'".to_string())?;
            let path_b = args
                .get("path_b")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required parameter 'path_b'".to_string())?;
            let group = args.get("group").and_then(|v| v.as_bool()).unwrap_or(false);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(40);
            let sort = match args.get("sort").and_then(|v| v.as_str()) {
                Some(s) => DiffSort::parse_str(s)?,
                None => DiffSort::Drift,
            };
            let opts = DiffOptions {
                atol: args.get("atol").and_then(|v| v.as_f64()),
                rtol: args.get("rtol").and_then(|v| v.as_f64()),
                max_elements: args
                    .get("max_elements")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(250_000),
                limit: if group { 0 } else { limit },
                offline: args
                    .get("offline")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                remote_budget_mb,
                filter: args
                    .get("filter")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                sort,
                align_names: args.get("align_names").and_then(|v| v.as_bool()),
                values: args
                    .get("values")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            };
            let rep = diff_paths(Path::new(path_a), Path::new(path_b), &opts)?;
            let failed = !rep.passed;
            let text = render_diff_with_opts(
                &rep,
                OutputMode::Agent,
                RenderOptions {
                    color: false,
                    group,
                    limit,
                },
            );
            Ok((text, failed))
        }
        "xpeek_check" => {
            let path_s = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required parameter 'path'".to_string())?;
            let max_elements = args
                .get("max_elements")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(250_000);
            let opts = InspectOptions {
                with_stats: true,
                verify_integrity: true,
                filter: args
                    .get("filter")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                limit: 0,
                max_elements,
                recursive: args
                    .get("recursive")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                offline: args
                    .get("offline")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                remote_budget_mb,
                ..Default::default()
            };
            let rep = inspect_path(Path::new(path_s), &opts)?;
            let code = rep.exit_code();
            let text = render_inspect_with_opts(
                &rep,
                OutputMode::Agent,
                RenderOptions {
                    color: false,
                    group: false,
                    limit: 0,
                },
            );
            Ok((format!("{text}\nexit_code: {code}"), code == 1))
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

fn handle_request(req: &Value) -> Option<Value> {
    let method = req.get("method").and_then(|m| m.as_str())?;
    let id = req.get("id").cloned();

    // JSON-RPC notifications have no id and must not receive a response.
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap();

    match method {
        "initialize" => {
            let params = req.get("params").unwrap_or(&Value::Null);
            let proto = negotiate_protocol_version(params);
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "xpeek",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }))
        }
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": tool_definitions()
            }
        })),
        "tools/call" => {
            let params = req.get("params").unwrap_or(&Value::Null);
            let tool_name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
            let args = params.get("arguments").unwrap_or(&Value::Null);
            let result = match call_tool(tool_name, args) {
                Ok((text, is_error)) => json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": is_error
                }),
                Err(err) => json!({
                    "content": [{ "type": "text", "text": format!("error: {err}") }],
                    "isError": true
                }),
            };
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }))
        }
        _ => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("method not found: {method}")
            }
        })),
    }
}

pub fn serve_mcp_io<R: BufRead, W: Write>(reader: R, mut writer: W) -> Result<(), String> {
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("mcp stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => handle_request(&req),
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32700,
                    "message": format!("parse error: {e}")
                }
            })),
        };
        if let Some(msg) = resp {
            let out =
                serde_json::to_string(&msg).map_err(|e| format!("mcp serialize error: {e}"))?;
            writeln!(writer, "{out}").map_err(|e| format!("mcp stdout write error: {e}"))?;
            writer
                .flush()
                .map_err(|e| format!("mcp stdout flush error: {e}"))?;
        }
    }
    Ok(())
}

pub fn serve_mcp_stdio() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_mcp_io(stdin.lock(), stdout.lock())
}
