# xpeek

Inspect, check, slice and diff ML weights and datasets locally or over Range requests without Python. Written in Rust.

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

Pass `hf://`, `https://`, `s3://` or `gs://` URLs to read headers, slices and filtered stats over Range requests without downloading full checkpoints or datasets.

```sh
xpeek hf://Qwen/Qwen2.5-72B-Instruct --group
xpeek slice hf://Qwen/Qwen2.5-72B-Instruct model.embed_tokens.weight --head 6
xpeek slice hf://datasets/stanfordnlp/imdb/plain_text/train-00000-of-00001.parquet text,label --head 5
xpeek hf://bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf --group
xpeek slice hf://bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf blk.0.attn_q.weight --head 6
xpeek check hf://BAAI/bge-small-en-v1.5/pytorch_model.bin
xpeek s3://my-bucket/models/net.onnx
xpeek gs://my-bucket/train.parquet
```

When a model directory or Hugging Face repo has `config.json`, `xpeek` reports the architecture, attention type (GQA, MQA, MHA or DeepSeek MLA), MoE active parameters, FP16 and Q8_0 KV cache VRAM tiers, and a rough GPU fit estimate.

Local paths don't use the network and `--offline` blocks all remote schemes. Set `HF_TOKEN` for private Hugging Face repos, standard AWS env vars (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ENDPOINT_URL`) for S3 or R2/MinIO, and `GOOGLE_OAUTH_ACCESS_TOKEN` for private GCS buckets. `--remote-budget-mb` caps total remote bytes fetched (default 24 MB).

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
| SafeTensors | `.safetensors`, `.safetensors.index.json` | Zero-copy mmap header, shard map, FP8 (`E4M3FN`, `E5M2`), BF16, F16, F32, F64 and integer stats, VRAM and LoRA Gram-matrix effective rank | Yes (single, sharded, slice, stats, diff) |
| GGUF | `.gguf` | v1 to v3 header metadata, BPW, MoE CPU offload split, chat template audit/diff, FP16/Q8_0 KV VRAM, pure-Rust dequantization (`q4_0` to `q8_0`, `iq4_nl`, `q2_k` to `q8_k`, `iq4_xs`) | Yes (inspect, block slice, diff) |
| Parquet | `.parquet`, `.pq` | Thrift footer metadata, Zstd, Snappy, Gzip and LZ4 projected slice and stats with row-group pruning, fixed-size float embedding zero-norm checks | Yes (inspect, slice, stats, diff) |
| ONNX | `.onnx` | Streaming Protobuf wire reader skipping weight payloads, op histogram, graph signatures, external sidecars | Yes (inspect and schema diff) |
| NumPy | `.npy`, `.npz` | v1 to v3 array headers and streaming `.npz` member peek without full decompression | `.npy` (inspect, slice, diff) |
| Arrow IPC | `.arrow`, `.ipc`, `.feather`, `.arrows` | Arrow IPC File and Stream formats including Hugging Face datasets shards | Local |
| Text tables | `.csv`, `.tsv`, `.jsonl`, `.ndjson` | Streaming type inference, bounded row preview, nulls, NaN/Inf checks and sparklines | Local |

Git LFS pointers are detected automatically and resolved from `.git/lfs/objects/` when present locally.

## Usage

### Inspect checkpoints, LoRA adapters and untrusted pickles

```sh
xpeek checkpoint.pt --group
xpeek stats adapter_model.safetensors
xpeek model.onnx
xpeek ./checkpoints/
xpeek check ./checkpoints/ -r
git show HEAD:weights.npy | xpeek -
```

On LoRA adapters (`adapter_model.safetensors`), `xpeek stats` and `xpeek check` compute exact Frobenius norm, spectral norm, stable rank and effective rank of the scaled update via `r x r` Gram matrices, flagging dead (`||dW||_F == 0`) or collapsed-rank layers.

`xpeek check` exits `0` when clean, `1` on corrupted storage or dangerous pickle opcodes and `2` on warnings such as NaNs, Infs, zero-norm embeddings, dead or collapsed LoRA layers, or non-allowlisted globals.

### Profile datasets and preview slices

```sh
xpeek stats train.parquet
xpeek slice train.parquet id,loss,label --head 5
xpeek slice examples/before.safetensors head.weight --head 4
xpeek slice model-Q4_K_M.gguf blk.0.attn_q.weight --head 8
```

### Diff checkpoints across formats and inside Git

```sh
xpeek diff examples/before.safetensors examples/after.safetensors --atol 0.01
xpeek diff checkpoint.pt checkpoint.safetensors --atol 1e-4
xpeek diff model.safetensors model-Q4_K_M.gguf --sort cos --group
xpeek diff hf://org/model/a.safetensors hf://org/model/b.safetensors --filter "*layers.0*" --values
xpeek git-init
```

`xpeek diff` reports `MaxAbs`, `MaxRel`, `CosSim`, `SNR(dB)` (SQNR) and `NormRat`, sorted worst-first by default (`--sort drift|abs|cos|snr|name`). When comparing SafeTensors or PyTorch against GGUF, it aligns HF and GGUF tensor names, reverses GGML shapes and unpermutes RoPE Q/K attention rows automatically.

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

You can also install the skill or Claude Code plugin directly from this repository:

```sh
npx skills add samehaisaa/xpeek
/plugin marketplace add samehaisaa/xpeek
/plugin install xpeek@xpeek
```

`xpeek init` supports `--claude`, `--codex`, `--cursor`, `--gemini`, `--antigravity` and `--all` (with `--dry-run` and `--uninstall`). For Claude Code it installs a `PreToolUse` hook that exits `2` only on supported binary ML extensions and redirects `Read` to `xpeek`, without touching text files or auto-allowing commands. `xpeek mcp` runs a local read-only stdio MCP server exposing inspect, stats, slice, diff and check.

## License

MIT

<!-- mcp-name: io.github.samehaisaa/xpeek -->
