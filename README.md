# xpeek

Single zero-dependency binary to inspect, profile, slice, and diff ML and scientific data files in milliseconds, built for both human terminals and coding agents.

## Supported formats

- `.parquet` (fast Thrift footer metadata with row-group null/codec summary, plus projected stats, embedding zero-norm checks, slice, and diff)
- `.arrow`, `.ipc`, and `.feather` (Arrow IPC File and Stream formats, including Hugging Face datasets shards)
- `.safetensors` and `.safetensors.index.json` (mmap header parse, zero copy, FP8/BF16/F16/F32/F64 stats)
- `.pt`, `.pth`, `.ckpt`, and `.pkl` (non-executing pickle v0 to v5 VM, tiered security scan including nested `_load_from_bytes`, plus stats, slice, and diff on PyTorch ZIP checkpoints)
- `.onnx` (streaming Protobuf wire reader skipping weight payloads in O(1), op histogram, input/output signatures, external data sidecar checks, plus stats, slice, and diff)
- `.npy` and `.npz` (v1/v2/v3 headers, streaming zip peek without full decompression)
- `.gguf` (v1/v2/v3 header and metadata parser)
- `.csv`, `.tsv`, and `.jsonl` (streaming type inference, null/NaN checks, sparklines)
- Git LFS pointers (automatic detection and local `.git/lfs/objects/` resolution)

## Usage

```bash
# Header/mmap metadata inspection (<20 ms)
xpeek model.safetensors --group
xpeek checkpoint.pt
xpeek weights.gguf --filter "*attn*"
xpeek ./checkpoints/

# Integrity and security check on a file or directory (exit 0 clean, 1 error/danger, 2 warnings)
xpeek check checkpoint.pt
xpeek check ./checkpoints/ -r

# Pipe from stdin
git show HEAD:embeddings.npy | xpeek -

# Numeric statistics, sparklines, and NaN/Inf/zero checks
xpeek stats embeddings.npy
xpeek stats train.csv

# Safe bounded preview of values or rows
xpeek slice embeddings.npy --head 12
xpeek slice train.csv score,label --head 5

# Numerical and schema diff (exit 1 on tolerance failure)
xpeek diff v1.safetensors v2.safetensors --atol 1e-4
xpeek diff model.pt model.safetensors --atol 1e-4

# Compact output for coding agents or scripts
xpeek model.safetensors --agent
xpeek model.safetensors --json
xpeek help --json

# Install safe binary-Read redirect hook + SKILL.md for Claude Code, Codex, Cursor, Gemini, or Antigravity
xpeek init --claude
xpeek mcp

# Enable readable `git diff` on tracked binary ML files and Git LFS blobs
xpeek git-init
```

## Build from source

```bash
cargo build --release
cargo test
```

## Licence

MIT
