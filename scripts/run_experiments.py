from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(f"\n[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run training + conv benchmark + SVD experiment.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--subset-train", type=int, default=None)
    parser.add_argument("--subset-test", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="./reports")
    args = parser.parse_args()

    suffix = f"a{args.alpha}_r{args.rho}".replace(".", "p")
    checkpoint = Path(args.output_dir) / f"mobilenet_v1_{suffix}.pt"

    py = sys.executable
    run(
        [
            py,
            "scripts/train_mobilenet.py",
            "--epochs",
            str(args.epochs),
            "--alpha",
            str(args.alpha),
            "--rho",
            str(args.rho),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--device",
            args.device,
            "--output-dir",
            args.output_dir,
            *(["--subset-train", str(args.subset_train)] if args.subset_train is not None else []),
            *(["--subset-test", str(args.subset_test)] if args.subset_test is not None else []),
        ]
    )

    run(
        [
            py,
            "scripts/benchmark_convs.py",
            "--alpha",
            str(args.alpha),
            "--rho",
            str(args.rho),
            "--output-csv",
            str(Path(args.output_dir) / "benchmark_conv_vs_dw.csv"),
        ]
    )

    run(
        [
            py,
            "scripts/svd_fc_experiment.py",
            "--checkpoint",
            str(checkpoint),
            "--alpha",
            str(args.alpha),
            "--rho",
            str(args.rho),
            "--device",
            args.device,
            "--num-workers",
            str(args.num_workers),
            "--output-csv",
            str(Path(args.output_dir) / "svd_fc_accuracy_vs_ratio.csv"),
            "--output-plot",
            str(Path(args.output_dir) / "svd_fc_accuracy_vs_ratio.png"),
            *(["--subset-test", str(args.subset_test)] if args.subset_test is not None else []),
        ]
    )

    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()
