from __future__ import annotations

import argparse
import csv
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.baselines import StandardConvNet
from src.mobilenet_v1 import MobileNetV1, MobileNetV1Config
from src.profiling import BenchmarkResult, count_params, cpu_inference_latency_ms, estimate_flops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark standard conv network vs MobileNet depthwise separable conv."
    )
    parser.add_argument("--alpha", type=float, default=1.0, help="Width multiplier.")
    parser.add_argument("--rho", type=float, default=1.0, help="Resolution multiplier.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--measure-iters", type=int, default=100)
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--output-csv", type=str, default="./reports/benchmark_conv_vs_dw.csv")
    return parser.parse_args()


def run_benchmark(args: argparse.Namespace) -> list[BenchmarkResult]:
    input_res = max(8, int(32 * args.rho))
    input_size = (args.batch_size, 3, input_res, input_res)

    standard = StandardConvNet(num_classes=10, alpha=args.alpha)
    mobile = MobileNetV1(
        MobileNetV1Config(alpha=args.alpha, num_classes=10, base_resolution=32, rho=args.rho)
    )

    models = [("standard_conv", standard), ("depthwise_separable", mobile)]
    rows: list[BenchmarkResult] = []
    for name, model in models:
        rows.append(
            BenchmarkResult(
                name=name,
                params=count_params(model),
                flops=estimate_flops(model, input_size=input_size),
                cpu_latency_ms=cpu_inference_latency_ms(
                    model,
                    input_size=input_size,
                    warmup_iters=args.warmup_iters,
                    measure_iters=args.measure_iters,
                ),
            )
        )
    return rows


def save_csv(rows: list[BenchmarkResult], output_csv: str) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "params", "flops", "cpu_latency_ms"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "name": row.name,
                    "params": row.params,
                    "flops": row.flops,
                    "cpu_latency_ms": row.cpu_latency_ms,
                }
            )


def main() -> None:
    args = parse_args()
    rows = run_benchmark(args)
    save_csv(rows, args.output_csv)

    print("=== Conv Benchmark (CPU) ===")
    for row in rows:
        print(
            f"{row.name:20s} | params={row.params:10d} | flops={row.flops:14d} | "
            f"latency={row.cpu_latency_ms:8.3f} ms"
        )
    print(f"Saved CSV: {Path(args.output_csv).resolve()}")


if __name__ == "__main__":
    main()
