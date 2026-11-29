# xpeek

Inspect, check, slice and diff ML weights and datasets locally or over HTTP Range without Python. Written in Rust.

[![ci](https://github.com/samehaisaa/xpeek/actions/workflows/ci.yml/badge.svg)](https://github.com/samehaisaa/xpeek/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/xpeek.svg)](https://crates.io/crates/xpeek)
[![license: MIT](https://img.shields.io/badge/license-MIT-59636e.svg)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="880" alt="xpeek inspecting a 256 MB PyTorch checkpoint with grouped layers, flagging a nested os.system payload in a poisoned pickle without running it, and profiling a Parquet table with sparklines and NaN counts">
</picture>

## Install

```sh
uvx xpeek hf://Qwen/Qwen2.5-72B-Instruct --group
```

```sh
pip install xpeek
brew install samehaisaa/tap/xpeek
cargo binstall xpeek
cargo install xpeek
```

Prebuilt binaries for Linux, macOS and Windows are attached to [GitHub Releases](https://github.com/samehaisaa/xpeek/releases).

## Remote peeking

Pass `hf://` or `https://` URLs to read headers over HTTP Range without downloading the weights.

```text
$ xpeek hf://Qwen/Qwen2.5-72B-Instruct --group
hf://Qwen/Qwen2.5-72B-Instruct  safetensors (37 shards) | 135.43 GB | 963 tensors | 72.71B params | 4294.7 ms
Dtypes:   bf16 (963, 135.43 GB)
Remote:   681.70 KB / 135.43 GB (39 reqs)
Meta:     format=pt  shards=37

  Tensor Group                               Count Shape              Dtype          Size
  lm_head.weight                                 1 [152064, 8192]     bf16        2.32 GB
  model.embed_tokens.weight                      1 [152064, 8192]     bf16        2.32 GB
  model.layers.[0..79].mlp.down_proj.weight    x80 [8192, 29568]      bf16       36.09 GB
  ...
```

GGUF headers also report weights and FP16 KV cache VRAM at 4K, 8K and 32K context:

```text
$ xpeek hf://bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf --group
hf://bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf  gguf v3 | 1.88 GB | 255 tensors | 3.21B params
Dtypes:   f32 (58, 684.25 KB), q4_k (168, 1.27 GB), q6_k (29, 618.31 MB)
Remote:   8.00 MB / 1.88 GB (2 reqs)
VRAM:     1.87 GB weights (+448.00 MB @4K, +896.00 MB @8K, +3.50 GB @32K fp16 kv)
```

```sh
xpeek check hf://BAAI/bge-small-en-v1.5/pytorch_model.bin
xpeek hf://datasets/stanfordnlp/imdb/plain_text/train-00000-of-00001.parquet
xpeek slice hf://openai-community/gpt2/model.safetensors wte.weight --head 6
xpeek diff hf://Qwen/Qwen2.5-0.5B-Instruct hf://Qwen/Qwen2.5-1.5B-Instruct
```

Local paths don't use the network and `--offline` blocks remote URLs. Set `HF_TOKEN` for private or gated repos.

## Speed and memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-speed-dark.svg">
  <img src="assets/bench-speed-light.svg" width="880" alt="Cold inspection time and peak RSS memory across PyTorch, ONNX, Parquet, NumPy and SafeTensors comparing xpeek against Python loaders">
</picture>

One command per file from cold process start on Linux WSL2 (Intel i5-10300H). Python runs include interpreter import and `torch.load` and `onnx.load` also load tensors into RAM, so an already running Python session has a different cost. Full fixtures and commands are in [benchmarks/README.md](benchmarks/README.md).

## Supported formats

| Format | Extensions | What `xpeek` reads | Remote Range |
| --- | --- | --- | --- |
| PyTorch | `.pt`, `.pth`, `.ckpt`, `.bin`, `.pkl` | Non-executing pickle v0 to v5 VM, opcode audit including nested `_load_from_bytes`, stats, slice and diff | Yes (ZIP/ZIP64 and legacy `.bin`) |
| SafeTensors | `.safetensors`, `.safetensors.index.json` | Zero-copy mmap header, shard map, FP8 (`E4M3FN`, `E5M2`), BF16, F16, F32, F64 and integer stats | Yes (single, sharded, slice, diff) |
| GGUF | `.gguf` | v1 to v3 header metadata, quantization types, tensor byte totals and FP16 KV cache VRAM math | Yes |
| Parquet | `.parquet`, `.pq` | Thrift footer metadata, Zstd, Snappy, Gzip and LZ4 projected stats, fixed-size float embedding zero-norm checks | Yes (footer and diff) |
| NumPy | `.npy`, `.npz` | v1 to v3 array headers and streaming `.npz` member peek without full decompression | `.npy` (inspect, slice, diff) |
| ONNX | `.onnx` | Streaming Protobuf wire reader skipping weight payloads, op histogram, graph signatures, external sidecars | Local |
| Arrow IPC | `.arrow`, `.ipc`, `.feather`, `.arrows` | Arrow IPC File and Stream formats including Hugging Face datasets shards | Local |
| Text tables | `.csv`, `.tsv`, `.jsonl`, `.ndjson` | Streaming type inference, bounded row preview, nulls, NaN/Inf checks and sparklines | Local |

Git LFS pointers are detected automatically and resolved from `.git/lfs/objects/` when present locally.

## Usage

### Inspect checkpoints and scan untrusted pickles

```sh
xpeek checkpoint.pt --group
xpeek model.onnx
xpeek ./checkpoints/
xpeek check ./checkpoints/ -r
git show HEAD:weights.npy | xpeek -
```

`xpeek check` exits `0` when clean, `1` on corrupted storage or dangerous pickle opcodes and `2` on warnings such as NaNs, Infs, zero-norm embeddings or non-allowlisted globals.

### Profile datasets and preview slices

```sh
xpeek stats train.parquet
xpeek slice train.parquet id,loss,label --head 5
xpeek slice examples/before.safetensors head.weight --head 4
```

### Diff checkpoints across formats and inside Git

```sh
xpeek diff examples/before.safetensors examples/after.safetensors --atol 0.01
xpeek diff checkpoint.pt checkpoint.safetensors --atol 1e-4
xpeek git-init
```

After `xpeek git-init`, `git diff` prints tensor and schema deltas instead of `Binary files differ` on tracked checkpoints and Git LFS blobs:

```diff
--- a/checkpoint.safetensors
+++ b/checkpoint.safetensors
@@ -1,6 +1,6 @@
 format: safetensors
-size_bytes: 700
+size_bytes: 701
 tensors: 2
-params: 136
+params: 264
 tensor head.bias shape=[8] dtype=f32 bytes=32
-tensor head.weight shape=[8, 16] dtype=f32 bytes=512
+tensor head.weight shape=[8, 32] dtype=bf16 bytes=512
```

### Coding agents and MCP

`--agent` prints compact key-value summaries sized for tool output, and `--json` prints structured JSON for scripts.

```sh
xpeek checkpoint.pt --group --agent
xpeek help --json
xpeek init --claude
xpeek mcp
```

`xpeek init` supports `--claude`, `--codex`, `--cursor`, `--gemini`, `--antigravity` and `--all` (with `--dry-run` and `--uninstall`). For Claude Code it installs a `PreToolUse` hook that exits `2` only on supported binary ML extensions and redirects `Read` to `xpeek`, without touching text files or auto-allowing commands. `xpeek mcp` runs a local read-only stdio MCP server exposing inspect, stats, slice, diff and check.

## License

MIT
