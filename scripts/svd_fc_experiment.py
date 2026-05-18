from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.mobilenet_v1 import MobileNetV1, MobileNetV1Config
from src.train_utils import TrainConfig, build_cifar10_loaders, evaluate


class LowRankLinear(nn.Module):
    """Linear layer factorized into two smaller linear layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.first = nn.Linear(in_features, rank, bias=False)
        self.second = nn.Linear(rank, out_features, bias=bias is not None)
        if bias is not None:
            self.second.bias.data.copy_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(x))


def factorize_fc_layer(linear: nn.Linear, keep_percent: float) -> nn.Module:
    """
    Truncate SVD of FC weight matrix:
      W ≈ U_k S_k V_k^T
    and represent as (x V_k S_k) U_k^T.
    """
    with torch.no_grad():
        weight = linear.weight.data  # [out_features, in_features]
        bias = linear.bias.data.clone() if linear.bias is not None else None
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        max_rank = s.shape[0]
        rank = max(1, int(round(max_rank * keep_percent)))

        u_k = u[:, :rank]  # [out, k]
        s_k = s[:rank]  # [k]
        vh_k = vh[:rank, :]  # [k, in]

        low_rank = LowRankLinear(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=rank,
            bias=bias,
        )
        low_rank.first.weight.data.copy_(torch.diag(s_k) @ vh_k)
        low_rank.second.weight.data.copy_(u_k)
        return low_rank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVD compression experiment on MobileNetV1 FC layer.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--subset-test", type=int, default=None)
    parser.add_argument("--output-csv", type=str, default="./reports/svd_fc_accuracy_vs_ratio.csv")
    parser.add_argument("--output-plot", type=str, default="./reports/svd_fc_accuracy_vs_ratio.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    model = MobileNetV1(
        MobileNetV1Config(alpha=args.alpha, num_classes=10, base_resolution=32, rho=args.rho)
    )
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)

    train_cfg = TrainConfig(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=str(device),
        image_size=max(8, int(32 * args.rho)),
    )
    _, test_loader = build_cifar10_loaders(train_cfg, subset_test=args.subset_test)

    ratios = [1.0, 0.75, 0.50, 0.25]
    rows = []
    for ratio in ratios:
        compressed = deepcopy(model)
        if ratio < 1.0:
            assert isinstance(compressed.classifier, nn.Linear)
            compressed.classifier = factorize_fc_layer(compressed.classifier, ratio)
        _, acc = evaluate(compressed.to(device), test_loader, device)

        rows.append(
            {
                "compression_ratio": ratio,
                "rank_percent": int(ratio * 100),
                "test_accuracy": acc,
            }
        )
        print(f"ratio={ratio:.2f} | acc={acc:.4f}")

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["compression_ratio", "rank_percent", "test_accuracy"])
        writer.writeheader()
        writer.writerows(rows)

    x = [r["rank_percent"] for r in rows]
    y = [100.0 * r["test_accuracy"] for r in rows]
    plt.figure(figsize=(7, 4))
    plt.plot(x, y, marker="o", linewidth=2)
    plt.xlabel("SVD Rank Kept (%)")
    plt.ylabel("Top-1 Accuracy (%)")
    plt.title("MobileNetV1 FC SVD Compression on CIFAR-10")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xticks([100, 75, 50, 25])
    plt.tight_layout()

    output_plot = Path(args.output_plot)
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_plot, dpi=180)

    print(f"Saved CSV:  {output_csv.resolve()}")
    print(f"Saved plot: {output_plot.resolve()}")


if __name__ == "__main__":
    main()
