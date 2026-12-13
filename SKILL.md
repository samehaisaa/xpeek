---
name: xpeek
description: Inspect, profile, slice, check, and diff local or remote (hf://, https://, s3://, gs://) ML and scientific binary files (.parquet, .arrow, .ipc, .feather, .safetensors, .pt, .pth, .ckpt, .bin, .pkl, .onnx, .npy, .npz, .gguf, .csv, .tsv, .jsonl) without Python or downloading multi-GB checkpoints.
---

# xpeek

Use `xpeek` instead of `Read` or `python -c` when inspecting local or remote binary ML/data files or wide tabular files.

## Commands

- Fast metadata/schema inspect (header/mmap locally, HTTP/cloud Range for `hf://`, `https://`, `s3://`, `gs://`):
  `xpeek <file|dir|url> --agent`
- Collapse repeated layers on multi-block models (includes arch, MoE/MLA, weights + FP16/Q8_0 KV VRAM, GPU fit, and LoRA adapter summary):
  `xpeek <file|url> --group --agent`
- Integrity, LoRA health, and PyTorch pickle security check on a file, directory, or remote checkpoint (zero code execution):
  `xpeek check <file|dir|url> [-r] --agent`
- Numeric statistics, quantiles, GGUF dequantized stats, LoRA Gram-matrix effective rank, and NaN/Inf/zero checks (local, or remote Parquet / filtered SafeTensors):
  `xpeek stats <file|url> [--filter "<glob>"] --agent`
- Safe bounded preview of rows or tensor values (local or remote `.parquet`, `.safetensors`, sharded index, `.gguf`, `.npy`):
  `xpeek slice <file|url> [selector] --head 10`
- Schema and numerical diff between local or remote files (supports HF SafeTensors vs GGUF name/shape/RoPE alignment, SQNR, worst-first sort, grouped layer rollups, and `--values` for remote):
  `xpeek diff <target_a> <target_b> --agent [--sort drift|abs|cos|snr|name] [--group] [--filter "<glob>"] [--values] [--atol 1e-4] [--rtol 1e-2]`
- Filter large checkpoints by glob, cap remote bytes, or force strict local offline mode:
  `xpeek <file> --filter "*attn*" --limit 20 --remote-budget-mb 24 --offline --agent`
- Machine-readable CLI and format discovery:
  `xpeek help --json`

## Exit codes

- `0`: clean
- `1`: error or failed diff/security check
- `2`: completed with warnings (NaN, Inf, constant, all-zero, dead/collapsed LoRA, or non-allowlisted pickle global)
