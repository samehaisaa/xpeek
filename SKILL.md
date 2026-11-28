---
name: xpeek
description: Inspect, profile, slice, check, and diff ML and scientific binary files (.parquet, .arrow, .ipc, .feather, .safetensors, .pt, .pth, .ckpt, .pkl, .onnx, .npy, .npz, .gguf, .csv, .tsv, .jsonl) without writing ad-hoc Python scripts or loading multi-GB files into memory.
---

# xpeek

Use `xpeek` instead of `Read` or `python -c` when inspecting binary ML/data files or wide tabular files.

## Commands

- Fast metadata/schema inspect (<20 ms, header/mmap only):
  `xpeek <file|dir> --agent`
- Collapse repeated layers on multi-block models:
  `xpeek <file> --group --agent`
- Integrity and PyTorch pickle security check on a file or directory (zero code execution):
  `xpeek check <file|dir> [-r] --agent`
- Numeric statistics, quantiles, and NaN/Inf/zero anomaly check:
  `xpeek stats <file> --agent`
- Safe bounded preview of rows or tensor values:
  `xpeek slice <file> [selector] --head 10`
- Schema and numerical diff between two files (CI exit codes):
  `xpeek diff <file_a> <file_b> --agent [--atol 1e-4] [--rtol 1e-2]`
- Filter large checkpoints by glob:
  `xpeek <file> --filter "*attn*" --limit 20 --agent`
- Machine-readable CLI and format discovery:
  `xpeek help --json`

## Exit codes

- `0`: clean
- `1`: error or failed diff/security check
- `2`: completed with warnings (NaN, Inf, constant or all-zero tensors/columns)
