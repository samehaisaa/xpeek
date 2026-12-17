//! Inspect, check, slice and diff ML checkpoints and datasets without Python.
//!
//! `xpeek` ships primarily as a CLI binary and read-only stdio MCP server, with
//! its parsers, analyzers and renderers exposed here for Rust callers.
//!
//! Supported formats: SafeTensors (`.safetensors`, `.safetensors.index.json`),
//! GGUF (`.gguf`), PyTorch (`.pt`, `.pth`, `.ckpt`, `.bin`, `.pkl` via a
//! non-executing Pickle v0 to v5 VM), ONNX (`.onnx`), Parquet (`.parquet`),
//! Arrow IPC (`.arrow`, `.ipc`, `.feather`), NumPy (`.npy`, `.npz`) and text
//! tables (`.csv`, `.tsv`, `.jsonl`). Remote `hf://`, `https://`, `s3://` and
//! `gs://` targets read headers, slices and diffs over HTTP Range requests.
//!
//! # Modules
//!
//! - [`formats`]: local parsers, Pickle VM, GGUF dequantization and name alignment
//! - [`remote`]: HTTP Range reader, Hugging Face resolver, S3/GCS and remote diff
//! - [`model_meta`]: architecture, GQA/MLA KV cache VRAM, MoE offload and LoRA Gram norms
//! - [`stats`]: streaming quantiles, FP8 decoding and numeric anomaly checks
//! - [`diff`]: schema and numerical diffing (MaxAbs, CosSim, SQNR dB, RoPE alignment)
//! - [`ir`] and [`render`]: unified report types and human, `--agent`, JSON and `textconv` output
//! - [`mcp`] and [`agent`]: read-only stdio MCP server, Claude Code hook and `xpeek init`

pub mod agent;
pub mod diff;
pub mod formats;
pub mod git;
pub mod ir;
pub mod mcp;
pub mod model_meta;
pub mod remote;
pub mod render;
pub mod sigv4;
pub mod stats;
