# xpeek

Single zero-dependency binary to inspect, profile, slice, and diff ML and scientific data files in milliseconds, built for both human terminals and coding agents.

## Supported formats (v0.0.1)

- `.safetensors` and `.safetensors.index.json` (mmap header parse, zero copy)
- `.npy` and `.npz` (v1/v2/v3 headers, streaming zip peek without full decompression)
- `.gguf` (v1/v2/v3 header and metadata parser)
- `.csv`, `.tsv`, and `.jsonl` (streaming type inference, null/NaN checks, sparklines)
- Git LFS pointers (automatic detection and local `.git/lfs/objects/` resolution)

## Usage

```bash
# Header/mmap metadata inspection (<20 ms)
xpeek model.safetensors
xpeek weights.gguf --filter "*attn*"

# Numeric statistics, sparklines, and NaN/Inf/zero checks
xpeek stats embeddings.npy
xpeek stats train.csv

# Safe bounded preview of values or rows
xpeek slice embeddings.npy --head 12
xpeek slice train.csv score,label --head 5

# Numerical and schema diff (exit 1 on tolerance failure)
xpeek diff v1.safetensors v2.safetensors --atol 1e-4

# Compact output for coding agents or scripts
xpeek model.safetensors --agent
xpeek model.safetensors --json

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
