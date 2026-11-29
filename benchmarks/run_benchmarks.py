#!/usr/bin/env python3
"""Reproducible speed and peak-RAM benchmark harness for xpeek vs Python baselines.

Generates realistic multi-hundred-MB local fixtures in /tmp/xpeek-bench-fixtures,
runs warmup + timed iterations for xpeek and standard Python loaders, and records
median wall time (ms) and peak RSS (MB via /usr/bin/time -v) to benchmarks/results.json.
"""

from __future__ import annotations

import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "xpeek"
FIXTURE_DIR = Path(tempfile.gettempdir()) / "xpeek-bench-fixtures"
RESULTS_PATH = ROOT / "benchmarks" / "results.json"


def _push_varint(buf: bytearray, v: int) -> None:
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            buf.append(b | 0x80)
        else:
            buf.append(b)
            break


def _push_bytes_field(buf: bytearray, field: int, data: bytes) -> None:
    _push_varint(buf, (field << 3) | 2)
    _push_varint(buf, len(data))
    buf.extend(data)


def _push_varint_field(buf: bytearray, field: int, val: int) -> None:
    _push_varint(buf, (field << 3) | 0)
    _push_varint(buf, val)


def make_fixtures() -> dict[str, Path]:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. 256 MB .safetensors (32 transformer layers x 4 projections = 128 tensors)
    st_path = FIXTURE_DIR / "model_256mb.safetensors"
    if not st_path.exists():
        print("Generating 256 MB .safetensors fixture...")
        header: dict[str, object] = {"__metadata__": {"format": "pt", "arch": "llama"}}
        offset = 0
        # 128 tensors of [1024, 1024] bf16 (2 MB each) = 256 MB
        chunk = np.zeros(1024 * 1024, dtype=np.uint16).tobytes()
        for layer in range(32):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                name = f"model.layers.{layer}.self_attn.{proj}.weight"
                header[name] = {
                    "dtype": "BF16",
                    "shape": [1024, 1024],
                    "data_offsets": [offset, offset + len(chunk)],
                }
                offset += len(chunk)
        hb = json.dumps(header).encode("utf-8")
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for _ in range(128):
                f.write(chunk)
    paths["safetensors"] = st_path

    # 2. 256 MB .pt (real torch.save ZIP checkpoint, 32 layers x 2 tensors of [1024, 1024] f32)
    pt_path = FIXTURE_DIR / "checkpoint_256mb.pt"
    if not pt_path.exists():
        print("Generating 256 MB .pt fixture with torch.save...")
        sd = {}
        base = torch.linspace(-1.0, 1.0, 1024 * 1024, dtype=torch.float32).reshape(1024, 1024)
        for layer in range(32):
            sd[f"model.layers.{layer}.self_attn.q_proj.weight"] = base
            sd[f"model.layers.{layer}.mlp.up_proj.weight"] = base
        # Save unique clones so ZIP stores 256 MB across storages
        sd_real = {k: v.clone() for k, v in sd.items()}
        torch.save(sd_real, pt_path)
    paths["pytorch"] = pt_path

    # 3. 256 MB .onnx (valid ONNX IR v9 ModelProto with 64 x 4 MB float32 initializers)
    onnx_path = FIXTURE_DIR / "model_256mb.onnx"
    if not onnx_path.exists():
        print("Generating 256 MB .onnx fixture...")
        raw_4mb = np.linspace(-0.5, 0.5, 1024 * 1024, dtype=np.float32).tobytes()
        graph = bytearray()
        _push_bytes_field(graph, 2, b"transformer_block")
        for i in range(64):
            node = bytearray()
            _push_bytes_field(node, 3, f"matmul_{i}".encode())
            _push_bytes_field(node, 4, b"MatMul")
            _push_bytes_field(graph, 1, bytes(node))
        for i in range(64):
            t = bytearray()
            _push_varint_field(t, 1, 1024)
            _push_varint_field(t, 1, 1024)
            _push_varint_field(t, 2, 1)  # FLOAT
            _push_bytes_field(t, 8, f"layers.{i // 2}.proj.{i % 2}.weight".encode())
            _push_bytes_field(t, 9, raw_4mb)
            _push_bytes_field(graph, 5, bytes(t))
        opset = bytearray()
        _push_varint_field(opset, 2, 17)
        model = bytearray()
        _push_varint_field(model, 1, 9)
        _push_bytes_field(model, 2, b"pytorch")
        _push_bytes_field(model, 3, b"2.5")
        _push_bytes_field(model, 7, bytes(graph))
        _push_bytes_field(model, 8, bytes(opset))
        with open(onnx_path, "wb") as f:
            f.write(model)
    paths["onnx"] = onnx_path

    # 4. 256 MB .npy float32 [65536, 1024]
    npy_path = FIXTURE_DIR / "embeddings_256mb.npy"
    if not npy_path.exists():
        print("Generating 256 MB .npy fixture...")
        arr = np.zeros((65536, 1024), dtype=np.float32)
        arr[0] = np.linspace(-1.0, 1.0, 1024, dtype=np.float32)
        np.save(npy_path, arr)
    paths["npy"] = npy_path

    # 5. Zstd Parquet (2,000,000 rows x 5 cols, 8 row groups, ~60-100 MB compressed)
    pq_path = FIXTURE_DIR / "dataset_2m.parquet"
    if not pq_path.exists():
        print("Generating 2M-row Zstd .parquet fixture...")
        rng = np.random.default_rng(42)
        n = 2_000_000
        ids = np.arange(n, dtype=np.int64)
        age = rng.normal(35.0, 12.0, size=n).astype(np.float32)
        loss = rng.uniform(0.0, 1.0, size=n).astype(np.float64)
        loss[::10000] = np.nan
        splits = np.where(rng.random(n) < 0.8, "train", "val")
        score = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        table = pa.table(
            {
                "user_id": pa.array(ids),
                "age": pa.array(age),
                "loss_score": pa.array(loss),
                "score": pa.array(score),
                "split": pa.array(splits),
            }
        )
        pq.write_table(table, pq_path, compression="zstd", row_group_size=250_000)
    paths["parquet"] = pq_path

    return paths


def measure_cmd(cmd: list[str], warmup: int = 2, runs: int = 7) -> dict[str, float]:
    # Warmup runs (also primes OS page cache uniformly across both tools)
    for _ in range(warmup):
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if res.returncode not in (0, 2):
            raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\n{res.stderr.decode()}")

    times_ms: list[float] = []
    rss_mb_samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(
            ["/usr/bin/time", "-v", *cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if res.returncode not in (0, 2):
            raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\n{res.stderr}")
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", res.stderr)
        if m:
            rss_mb_samples.append(int(m.group(1)) / 1024.0)
        # Measure pure wall time without /usr/bin/time overhead in a separate clean run
        t1 = time.perf_counter()
        res2 = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wall_ms = (time.perf_counter() - t1) * 1000.0
        if res2.returncode not in (0, 2):
            raise RuntimeError(f"Timed run failed: {cmd}")
        times_ms.append(wall_ms)

    return {
        "median_ms": round(statistics.median(times_ms), 2),
        "min_ms": round(min(times_ms), 2),
        "max_ms": round(max(times_ms), 2),
        "peak_rss_mb": round(statistics.median(rss_mb_samples), 1) if rss_mb_samples else 0.0,
    }


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    if not BIN.exists():
        raise SystemExit(f"Release binary not found at {BIN}; run `cargo build --release` first.")

    py = sys.executable
    fixtures = make_fixtures()

    import numpy
    import onnx
    import pyarrow
    import safetensors
    import torch

    xpeek_ver = subprocess.check_output([str(BIN), "--version"], text=True).strip()
    bin_mb = round(BIN.stat().st_size / (1024 * 1024), 2)

    cases = [
        {
            "id": "pytorch",
            "label": "PyTorch .pt (256 MB)",
            "file_mb": round(fixtures["pytorch"].stat().st_size / (1024 * 1024), 1),
            "xpeek_cmd": [str(BIN), str(fixtures["pytorch"]), "--group"],
            "python_label": "torch.load (weights_only)",
            "python_cmd": [
                py,
                "-c",
                f"import torch; d=torch.load({str(fixtures['pytorch'])!r}, map_location='cpu', weights_only=True); print(len(d), [(k, tuple(v.shape)) for k,v in list(d.items())[:5]])",
            ],
        },
        {
            "id": "onnx",
            "label": "ONNX .onnx (256 MB)",
            "file_mb": round(fixtures["onnx"].stat().st_size / (1024 * 1024), 1),
            "xpeek_cmd": [str(BIN), str(fixtures["onnx"]), "--group"],
            "python_label": "onnx.load",
            "python_cmd": [
                py,
                "-c",
                f"import onnx; m=onnx.load({str(fixtures['onnx'])!r}); print(len(m.graph.initializer), len(m.graph.node))",
            ],
        },
        {
            "id": "parquet",
            "label": "Parquet Zstd (2M rows)",
            "file_mb": round(fixtures["parquet"].stat().st_size / (1024 * 1024), 1),
            "xpeek_cmd": [str(BIN), str(fixtures["parquet"])],
            "python_label": "pyarrow.parquet.read_metadata",
            "python_cmd": [
                py,
                "-c",
                f"import pyarrow.parquet as pq; m=pq.read_metadata({str(fixtures['parquet'])!r}); print(m.num_rows, m.num_columns, m.num_row_groups)",
            ],
        },
        {
            "id": "safetensors",
            "label": "Safetensors (256 MB)",
            "file_mb": round(fixtures["safetensors"].stat().st_size / (1024 * 1024), 1),
            "xpeek_cmd": [str(BIN), str(fixtures["safetensors"]), "--group"],
            "python_label": "safetensors.safe_open",
            "python_cmd": [
                py,
                "-c",
                f"from safetensors import safe_open\nwith safe_open({str(fixtures['safetensors'])!r}, framework='numpy') as f:\n    print(len(f.keys()), [(k, f.get_slice(k).get_shape()) for k in list(f.keys())[:5]])",
            ],
        },
        {
            "id": "npy",
            "label": "NumPy .npy (256 MB)",
            "file_mb": round(fixtures["npy"].stat().st_size / (1024 * 1024), 1),
            "xpeek_cmd": [str(BIN), str(fixtures["npy"])],
            "python_label": "numpy.load (mmap_mode='r')",
            "python_cmd": [
                py,
                "-c",
                f"import numpy as np; a=np.load({str(fixtures['npy'])!r}, mmap_mode='r'); print(a.shape, a.dtype)",
            ],
        },
    ]

    results = []
    for c in cases:
        print(f"Benchmarking {c['label']}...")
        xp = measure_cmd(c["xpeek_cmd"], warmup=3, runs=9)
        py_runs = 5 if c["id"] in ("pytorch", "onnx") else 7
        py_res = measure_cmd(c["python_cmd"], warmup=1, runs=py_runs)
        speedup = round(py_res["median_ms"] / max(xp["median_ms"], 0.01), 1)
        ram_ratio = round(py_res["peak_rss_mb"] / max(xp["peak_rss_mb"], 0.1), 1)
        row = {
            "id": c["id"],
            "label": c["label"],
            "file_mb": c["file_mb"],
            "python_label": c["python_label"],
            "xpeek": xp,
            "python": py_res,
            "speedup_x": speedup,
            "ram_ratio_x": ram_ratio,
        }
        print(
            f"  xpeek: {xp['median_ms']} ms / {xp['peak_rss_mb']} MB  |  "
            f"{c['python_label']}: {py_res['median_ms']} ms / {py_res['peak_rss_mb']} MB  "
            f"({speedup}x faster, {ram_ratio}x less RAM)"
        )
        results.append(row)

    payload = {
        "environment": {
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu": cpu_model(),
            "cpu_count": os.cpu_count(),
            "xpeek_version": xpeek_ver,
            "xpeek_binary_mb": bin_mb,
            "python_version": platform.python_version(),
            "packages": {
                "torch": torch.__version__,
                "onnx": onnx.__version__,
                "pyarrow": pyarrow.__version__,
                "safetensors": safetensors.__version__,
                "numpy": numpy.__version__,
            },
        },
        "benchmarks": results,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
