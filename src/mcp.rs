use crate::diff::{diff_paths, DiffOptions};
use crate::formats::{inspect_path, slice_tensor_or_table_with_opts, InspectOptions};
use crate::render::{render_diff_with_opts, render_inspect_with_opts, OutputMode, RenderOptions};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

fn tool_definitions() -> Value {
    json!([
        {
            "name": "xpeek_inspect",
            "description": "Fast header/mmap or remote HTTP Range (hf://, https://) metadata inspection of ML and data files or directories (.parquet, .arrow, .safetensors, .pt/.pth/.pkl, .onnx, .npy/.npz, .gguf, .csv/.tsv/.jsonl) without Python or executing pickle code.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Local file/directory path or remote URI (hf://org/repo, https://...)" },
                    "filter": { "type": "string", "description": "Optional glob filter for tensor, column, or file names" },
                    "group": { "type": "boolean", "description": "Collapse repeated indexed layers (e.g. model.layers.[0..31].q_proj)" },
                    "recursive": { "type": "boolean", "description": "Scan subdirectories when path is a directory" },
                    "offline": { "type": "boolean", "description": "Disable remote HTTP Range requests" },
                    "limit": { "type": "integer", "description": "Max items to return (0 = unlimited, default 40)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "xpeek_stats",
            "description": "Compute streaming numeric statistics, quantiles, and NaN/Inf/zero/zero-norm-embedding anomalies on ML/data files.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File or directory path" },
                    "filter": { "type": "string", "description": "Optional glob filter for tensor or column names" },
                    "max_elements": { "type": "integer", "description": "Max elements/rows sampled per tensor or column (default 250000)" },
                    "limit": { "type": "integer", "description": "Max tensors or columns to return (default 40)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "xpeek_slice",
            "description": "Safely preview bounded rows or tensor values from a Parquet, Arrow, CSV, JSONL, Safetensors, PyTorch ZIP, ONNX, or NumPy file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path to slice" },
                    "selector": { "type": "string", "description": "Tensor name or comma-separated column names" },
                    "head": { "type": "integer", "description": "Max values or rows to preview (default 12)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "xpeek_diff",
            "description": "Compare schema, shapes, dtypes, and numerical drift between two ML/data files (including cross-format diffs like .pt vs .safetensors or .arrow vs .parquet).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path_a": { "type": "string", "description": "Baseline file path" },
                    "path_b": { "type": "string", "description": "Comparison file path" },
                    "atol": { "type": "number", "description": "Absolute tolerance threshold" },
                    "rtol": { "type": "number", "description": "Relative tolerance threshold" },
                    "max_elements": { "type": "integer", "description": "Max elements compared per tensor (default 250000)" },
                    "limit": { "type": "integer", "description": "Max diff entries to return (default 40)" }
                },
                "required": ["path_a", "path_b"]
            }
        },
        {
            "name": "xpeek_check",
            "description": "Run integrity checks, non-executing PyTorch pickle security audit (including nested _load_from_bytes), ONNX external sidecar validation, and numeric anomaly checks on a file or directory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File or directory path to check" },
                    "filter": { "type": "string", "description": "Optional glob filter" },
                    "recursive": { "type": "boolean", "description": "Scan subdirectories recursively" },
                    "max_elements": { "type": "integer", "description": "Max elements/rows sampled per tensor or column (default 250000)" }
                },
                "required": ["path"]
            }
        }
    ])
}

fn call_tool(name: &str, args: &Value) -> Result<(String, bool), String> {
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
                ..Default::default()
            };
            let rep = inspect_path(Path::new(path_s), &opts)?;
            let code = rep.exit_code();
            let text = render_inspect_with_opts(&rep, OutputMode::Agent, RenderOptions::default());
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
            let text = slice_tensor_or_table_with_opts(Path::new(path_s), selector, head, offline)?;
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
            let opts = DiffOptions {
                atol: args.get("atol").and_then(|v| v.as_f64()),
                rtol: args.get("rtol").and_then(|v| v.as_f64()),
                max_elements: args
                    .get("max_elements")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(250_000),
                limit: args
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(40),
                offline: args
                    .get("offline")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                ..Default::default()
            };
            let rep = diff_paths(Path::new(path_a), Path::new(path_b), &opts)?;
            let failed = !rep.passed;
            let text = render_diff_with_opts(&rep, OutputMode::Agent, RenderOptions::default());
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
                ..Default::default()
            };
            let rep = inspect_path(Path::new(path_s), &opts)?;
            let code = rep.exit_code();
            let text = render_inspect_with_opts(&rep, OutputMode::Agent, RenderOptions::default());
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
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "xpeek",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })),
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
