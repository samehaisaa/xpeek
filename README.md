# xpeek

Inspect, check, slice and diff ML weights and datasets locally or over Range requests without Python. Written in Rust.

[![ci](https://github.com/samehaisaa/xpeek/actions/workflows/ci.yml/badge.svg)](https://github.com/samehaisaa/xpeek/actions/workflows/ci.yml)
[![pypi](https://img.shields.io/pypi/v/xpeek.svg)](https://pypi.org/project/xpeek/)
[![crates.io](https://img.shields.io/crates/v/xpeek.svg)](https://crates.io/crates/xpeek)
[![mcp](https://img.shields.io/badge/MCP-registry-2f81f7.svg)](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.samehaisaa/xpeek)
[![license: MIT](https://img.shields.io/badge/license-MIT-59636e.svg)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/demo-dark.gif">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/demo-light.gif">
  <img src="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/demo-light.gif" width="880" alt="xpeek inspecting Qwen3-30B-A3B MoE GGUF over HTTP Range, diffing Hugging Face SafeTensors against GGUF Q4_K_M with RoPE unpermutation and SQNR, auditing LoRA effective rank and catching a nested os.system payload in a poisoned PyTorch pickle">
</picture>

## Try it

Run directly against a 135 GB model on Hugging Face without installing or downloading weights:

```sh
uvx xpeek hf://Qwen/Qwen2.5-72B-Instruct --group
```

Install the binary:

```sh
pip install xpeek
brew install samehaisaa/tap/xpeek
cargo binstall xpeek
cargo install xpeek
```

Prebuilt binaries for Linux, macOS and Windows are on [GitHub Releases](https://github.com/samehaisaa/xpeek/releases).

## Remote peeking

Pass `hf://`, `https://`, `s3://` or `gs://` URLs to inspect headers, slice tensors or Parquet columns, run filtered stats and diff weights over HTTP Range requests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/remote-bytes-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/remote-bytes-light.svg">
  <img src="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/remote-bytes-light.svg" width="880" alt="Log-scale chart comparing bytes fetched by xpeek over HTTP Range requests against full Hugging Face model and Parquet file sizes">
</picture>

```sh
xpeek hf://Qwen/Qwen2.5-72B-Instruct --group
xpeek slice hf://Qwen/Qwen2.5-72B-Instruct model.embed_tokens.weight --head 6
xpeek hf://unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-UD-Q4_K_XL.gguf --group
xpeek slice hf://bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf blk.0.attn_q.weight --head 6
xpeek slice hf://datasets/stanfordnlp/imdb/plain_text/train-00000-of-00001.parquet text,label --head 5
xpeek check hf://BAAI/bge-small-en-v1.5/pytorch_model.bin
xpeek s3://my-bucket/models/net.onnx
xpeek gs://my-bucket/train.parquet
```

When `config.json` or GGUF metadata is present, `xpeek` reports the architecture, attention type (GQA, MQA, MHA, sliding window, hybrid linear or DeepSeek MLA), effective bits per weight, MoE active parameters and CPU offload split, FP16 and Q8_0 KV cache VRAM tiers, chat template hash and GPU fit.

Local paths don't touch the network and `--offline` blocks all remote URLs. Set `HF_TOKEN` for private Hugging Face repos, standard AWS variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ENDPOINT_URL`) for S3, R2 or MinIO and `GOOGLE_OAUTH_ACCESS_TOKEN` for private GCS buckets. `--remote-budget-mb` caps total remote bytes fetched (default 24 MB).

## Quantization diff, LoRA and security checks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/output-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/output-light.svg">
  <img src="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/output-light.svg" width="880" alt="Terminal output of xpeek inspecting Qwen2.5-72B remotely, diffing TinyLlama SafeTensors against GGUF Q4_K_M with cosine similarity and SQNR dB, and computing exact LoRA Frobenius norm and effective rank">
</picture>

```sh
# Compare HF SafeTensors against a quantized GGUF (aligns names, shapes and RoPE Q/K automatically)
xpeek diff model.safetensors model-Q4_K_M.gguf --sort cos --group
xpeek diff hf://TinyLlama/TinyLlama-1.1B-Chat-v1.0 hf://TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --filter "*layers.0*" --sort cos --values

# Exact Gram-matrix LoRA update norms and effective rank without multiplying B @ A
xpeek stats adapter_model.safetensors

# Non-executing PyTorch pickle security scan and recursive directory check
xpeek check poisoned.pt
xpeek check ./checkpoints/ -r
```

`xpeek diff` reports `MaxAbs`, `MaxRel`, `CosSim`, `SNR(dB)` and `NormRat`, sorted worst-first by default (`--sort drift|abs|cos|snr|name`), and flags chat template or special-token changes across HF and GGUF checkpoints.

`xpeek check` exits `0` when clean, `1` on corrupted storage or dangerous pickle opcodes and `2` on warnings such as NaNs, Infs, zero-norm embeddings, dead or collapsed LoRA layers, sub-4-bit sensitive GGUF tensors or non-allowlisted globals.

### Git and Git LFS diffs

Run `xpeek git-init` once in a repository so `git diff` prints tensor and schema changes instead of `Binary files differ` on tracked weights and cached Git LFS blobs:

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

Pipe files from Git history or stdin directly with `-`:

```sh
git show HEAD:weights.npy | xpeek -
```

## Local speed and memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/bench-speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/bench-speed-light.svg">
  <img src="https://raw.githubusercontent.com/samehaisaa/xpeek/main/assets/bench-speed-light.svg" width="880" alt="Cold inspection time and peak RSS memory across PyTorch, ONNX, Parquet, NumPy and SafeTensors comparing xpeek against Python loaders">
</picture>

One command per file from cold process start on Linux WSL2 (Intel i5-10300H). Python timings include interpreter import and `torch.load` and `onnx.load` also load tensors into RAM, so an already running Python session has a different cost. Full fixtures and commands are in [benchmarks/README.md](benchmarks/README.md).

## Supported formats

| Format | Extensions | Local | Remote Range |
| --- | --- | --- | --- |
| PyTorch | `.pt`, `.pth`, `.ckpt`, `.bin`, `.pkl` | Non-executing pickle v0 to v5 VM, opcode audit incl. nested `_load_from_bytes`, stats, slice, diff | Inspect, check, schema diff (ZIP64 and legacy `.bin`) |
| SafeTensors | `.safetensors`, `.safetensors.index.json` | Zero-copy mmap, FP8/BF16/F16/F32/F64/int stats, VRAM, LoRA Gram effective rank, sharded inspect/slice/diff | Single and sharded inspect, slice, filtered stats, value diff |
| GGUF | `.gguf` | v1 to v3 header, BPW, MoE offload, hybrid KV, template audit, pure-Rust dequant (`q4_0..q8_0`, `iq4_nl`, `mxfp4`, `f8_e4m3`, `q2_k..q8_k`, `iq4_xs`) | Inspect, block slice, aligned HF/GGUF value diff |
| Parquet | `.parquet`, `.pq` | Thrift footer (<1 ms), Zstd/Snappy/Gzip/LZ4 slice and stats, embedding zero-norm checks | Inspect, projected slice, stats, schema diff |
| ONNX | `.onnx` | Streaming Protobuf reader skipping weight payloads, op histogram, external sidecar checks | Inspect, schema diff |
| NumPy | `.npy`, `.npz` | v1 to v3 headers, streaming `.npz` header peek without decompression | `.npy` inspect, slice, value diff |
| Arrow IPC | `.arrow`, `.ipc`, `.feather`, `.arrows` | IPC File and Stream formats incl. Hugging Face datasets shards | Local |
| Text tables | `.csv`, `.tsv`, `.jsonl`, `.ndjson` | Streaming type inference, bounded row slice, null/NaN/Inf checks, sparklines | Local |

Git LFS pointers are detected automatically and resolved from `.git/lfs/objects/` when present locally.

## Coding agents and MCP

`--agent` prints compact token-budgeted output and `--json` prints structured JSON. `xpeek mcp` runs a local read-only stdio MCP server (annotated `readOnlyHint: true`) exposing inspect, stats, slice, diff and check, listed on the [Official MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.samehaisaa/xpeek).

```sh
# Install the Open Agent Skill or Claude Code plugin directly
npx skills add samehaisaa/xpeek
/plugin marketplace add samehaisaa/xpeek
/plugin install xpeek@xpeek

# Or configure hooks and skills locally for Claude, Codex, Cursor, Gemini or Antigravity
xpeek init --claude
xpeek help --json
xpeek mcp
```

For Claude Code, the `PreToolUse` hook exits `2` only on supported binary ML files and redirects `Read` to `xpeek`, without touching text files or auto-allowing commands.

## License

MIT

<!-- mcp-name: io.github.samehaisaa/xpeek -->
