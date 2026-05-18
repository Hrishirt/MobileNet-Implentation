from __future__ import annotations

import argparse
from pathlib import Path

import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.mobilenet_v1 import MobileNetV1, MobileNetV1Config
from src.train_utils import (
    TrainConfig,
    build_cifar10_loaders,
    save_training_artifacts,
    train_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV1 on CIFAR-10.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Width multiplier.")
    parser.add_argument("--rho", type=float, default=1.0, help="Resolution multiplier.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./reports")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--subset-train", type=int, default=None)
    parser.add_argument("--subset-test", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_size = max(8, int(32 * args.rho))

    model_cfg = MobileNetV1Config(
        alpha=args.alpha,
        num_classes=10,
        base_resolution=32,
        rho=args.rho,
    )
    train_cfg = TrainConfig(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        image_size=image_size,
        output_dir=args.output_dir,
    )

    model = MobileNetV1(model_cfg)
    train_loader, test_loader = build_cifar10_loaders(
        train_cfg,
        subset_train=args.subset_train,
        subset_test=args.subset_test,
    )

    model, history = train_model(model, train_loader, test_loader, train_cfg)

    suffix = f"a{args.alpha}_r{args.rho}".replace(".", "p")
    model_name = f"mobilenet_v1_{suffix}"
    ckpt_path, hist_path, cfg_path = save_training_artifacts(model, history, train_cfg, model_name)
    print(f"Saved checkpoint: {Path(ckpt_path).resolve()}")
    print(f"Saved history:    {Path(hist_path).resolve()}")
    print(f"Saved config:     {Path(cfg_path).resolve()}")


if __name__ == "__main__":
    main()
