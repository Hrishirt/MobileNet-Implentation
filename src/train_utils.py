from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


@dataclass
class TrainConfig:
    data_dir: str = "./data"
    batch_size: int = 128
    num_workers: int = 2
    epochs: int = 20
    lr: float = 0.1
    weight_decay: float = 4e-5
    momentum: float = 0.9
    device: str = "cpu"
    image_size: int = 32
    output_dir: str = "./reports"


def build_cifar10_loaders(
    config: TrainConfig,
    subset_train: Optional[int] = None,
    subset_test: Optional[int] = None,
) -> tuple[DataLoader, DataLoader]:
    train_tfms = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.RandomCrop(config.image_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_tfms = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    train_ds = datasets.CIFAR10(
        root=config.data_dir, train=True, transform=train_tfms, download=True
    )
    test_ds = datasets.CIFAR10(
        root=config.data_dir, train=False, transform=test_tfms, download=True
    )

    if subset_train is not None:
        train_ds = torch.utils.data.Subset(train_ds, range(min(subset_train, len(train_ds))))
    if subset_test is not None:
        test_ds = torch.utils.data.Subset(test_ds, range(min(subset_test, len(test_ds))))

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.device.startswith("cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.device.startswith("cuda"),
    )
    return train_loader, test_loader


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == targets).float().mean().item()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, total_acc, total_samples = 0.0, 0.0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            bs = x.shape[0]
            total_samples += bs
            total_loss += loss.item() * bs
            total_acc += accuracy(logits, y) * bs

    return total_loss / total_samples, total_acc / total_samples


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    config: TrainConfig,
) -> tuple[nn.Module, list[dict[str, float]]]:
    device = torch.device(config.device)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    history: list[dict[str, float]] = []
    best_acc = -1.0
    best_state = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss, total_acc, total_samples = 0.0, 0.0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = x.shape[0]
            total_samples += bs
            total_loss += loss.item() * bs
            total_acc += accuracy(logits, y) * bs

        train_loss = total_loss / total_samples
        train_acc = total_acc / total_samples
        test_loss, test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"[epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_history_csv(history: list[dict[str, float]], output_csv: str) -> None:
    ensure_dir(Path(output_csv).parent)
    fieldnames = list(history[0].keys()) if history else []
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_training_artifacts(
    model: nn.Module,
    history: list[dict[str, float]],
    config: TrainConfig,
    model_name: str = "mobilenet_v1",
) -> tuple[str, str, str]:
    output_dir = Path(config.output_dir)
    ensure_dir(output_dir)

    ckpt_path = output_dir / f"{model_name}.pt"
    hist_path = output_dir / f"{model_name}_history.csv"
    cfg_path = output_dir / f"{model_name}_train_config.txt"

    torch.save(model.state_dict(), ckpt_path)
    save_history_csv(history, str(hist_path))
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(str(asdict(config)))

    return str(ckpt_path), str(hist_path), str(cfg_path)
