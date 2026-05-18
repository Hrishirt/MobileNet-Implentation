from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _time_fn(fn, device: str, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_conv(device: str, bs: int, channels: int, size: int) -> tuple[float, float]:
    x = torch.randn(bs, channels, size, size, device=device, requires_grad=True)
    w = torch.randn(channels, channels, 3, 3, device=device, requires_grad=True)

    def fwd():
        y = F.conv2d(x, w, stride=1, padding=1)
        return y

    def bwd():
        y = F.conv2d(x, w, stride=1, padding=1)
        loss = y.mean()
        loss.backward()
        x.grad = None
        w.grad = None

    return _time_fn(fwd, device), _time_fn(bwd, device)


def bench_matmul(device: str, n: int) -> tuple[float, float]:
    a = torch.randn(n, n, device=device, requires_grad=True)
    b = torch.randn(n, n, device=device, requires_grad=True)

    def fwd():
        return a @ b

    def bwd():
        y = a @ b
        loss = y.mean()
        loss.backward()
        a.grad = None
        b.grad = None

    return _time_fn(fwd, device), _time_fn(bwd, device)


def bench_pool(device: str, bs: int, channels: int, size: int) -> tuple[float, float]:
    x = torch.randn(bs, channels, size, size, device=device, requires_grad=True)

    def fwd():
        return F.max_pool2d(x, kernel_size=2, stride=2)

    def bwd():
        y = F.max_pool2d(x, kernel_size=2, stride=2)
        loss = y.mean()
        loss.backward()
        x.grad = None

    return _time_fn(fwd, device), _time_fn(bwd, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark primitive DL operators on CPU/GPU.")
    parser.add_argument("--output-csv", type=str, default="./reports/op_benchmark.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    rows = []
    for device in devices:
        conv_fwd, conv_bwd = bench_conv(device, bs=32, channels=64, size=32)
        mm_fwd, mm_bwd = bench_matmul(device, n=1024)
        pool_fwd, pool_bwd = bench_pool(device, bs=32, channels=64, size=64)

        rows.extend(
            [
                {"device": device, "op": "conv2d", "forward_ms": conv_fwd, "backward_ms": conv_bwd},
                {"device": device, "op": "matmul", "forward_ms": mm_fwd, "backward_ms": mm_bwd},
                {"device": device, "op": "max_pool2d", "forward_ms": pool_fwd, "backward_ms": pool_bwd},
            ]
        )

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["device", "op", "forward_ms", "backward_ms"])
        writer.writeheader()
        writer.writerows(rows)

    print("=== Operator Benchmark ===")
    for r in rows:
        print(
            f"{r['device']:4s} | {r['op']:10s} | "
            f"forward={r['forward_ms']:.3f} ms | backward={r['backward_ms']:.3f} ms"
        )
    print(f"Saved CSV: {out.resolve()}")


if __name__ == "__main__":
    main()
