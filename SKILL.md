---
name: xpeek
description: Inspect, profile, slice, check, and diff local or remote (hf://, https://) ML and scientific binary files (.parquet, .arrow, .ipc, .feather, .safetensors, .pt, .pth, .ckpt, .bin, .pkl, .onnx, .npy, .npz, .gguf, .csv, .tsv, .jsonl) without Python or downloading multi-GB checkpoints.
---

# xpeek

Use `xpeek` instead of `Read` or `python -c` when inspecting local or remote binary ML/data files or wide tabular files.

## Commands

- Fast metadata/schema inspect (header/mmap locally, HTTP Range for `hf://` or `https://`):
  `xpeek <file|dir|url> --agent`
- Collapse repeated layers on multi-block models (includes GGUF weights + FP16 KV VRAM math):
  `xpeek <file|url> --group --agent`
- Integrity and PyTorch pickle security check on a file, directory, or remote checkpoint (zero code execution):
  `xpeek check <file|dir|url> [-r] --agent`
- Numeric statistics, quantiles, and NaN/Inf/zero anomaly check (local files):
  `xpeek stats <file> --agent`
- Safe bounded preview of rows or tensor values (local files, or remote `.safetensors`/`.npy`):
  `xpeek slice <file|url> [selector] --head 10`
- Schema and numerical diff between local or remote files (CI exit codes):
  `xpeek diff <target_a> <target_b> --agent [--atol 1e-4] [--rtol 1e-2]`
- Filter large checkpoints by glob or force strict local offline mode:
  `xpeek <file> --filter "*attn*" --limit 20 --offline --agent`
- Machine-readable CLI and format discovery:
  `xpeek help --json`

## Exit codes

- `0`: clean
- `1`: error or failed diff/security check
- `2`: completed with warnings (NaN, Inf, constant or all-zero tensors/columns)
