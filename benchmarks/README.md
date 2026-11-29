# Inspection benchmarks

One command per file timed from cold process start. Each model and array fixture is 256 MB (64 float32 tensors of 4 MB each for ONNX and PyTorch). The Parquet fixture is 42.2 MB with 2,000,000 rows compressed with Zstd.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/bench-speed-dark.svg">
  <img src="../assets/bench-speed-light.svg" width="880" alt="Cold inspection time and peak RSS memory across PyTorch, ONNX, Parquet, NumPy and SafeTensors comparing xpeek against Python loaders">
</picture>

| File | Size | `xpeek` | Peak RSS | Python call | Time | Peak RSS | Speedup |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| PyTorch `.pt` | 256 MB | 2.45 ms | 5.2 MB | `torch.load(weights_only=True)` | 1,716.3 ms | 510.5 MB | 701x |
| ONNX `.onnx` | 256 MB | 1.94 ms | 5.0 MB | `onnx.load` | 509.8 ms | 559.8 MB | 263x |
| Parquet Zstd | 42.2 MB | 2.72 ms | 5.3 MB | `pyarrow.parquet.read_metadata` | 211.8 ms | 87.9 MB | 78x |
| NumPy `.npy` | 256 MB | 1.95 ms | 4.8 MB | `numpy.load(mmap_mode='r')` | 148.8 ms | 27.8 MB | 76x |
| SafeTensors | 256 MB | 2.47 ms | 5.1 MB | `safetensors.safe_open` | 150.9 ms | 28.7 MB | 61x |

Measured on an Intel i5-10300H under Linux on WSL2 using the stripped `xpeek` v0.1.0 release build (6.68 MB). Peak RSS is the maximum resident set size reported by `/usr/bin/time -v`.

Python timings include interpreter and package import startup. `onnx.load` and `torch.load` also materialize weights into memory, while `xpeek` reads the ONNX Protobuf graph with buffered seeks past weight payloads and parses PyTorch `data.pkl` without allocating tensor storage. Inside an already running Python session the relative cost is different.
