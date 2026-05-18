from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class BenchmarkResult:
    name: str
    params: int
    flops: int
    cpu_latency_ms: float


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_flops(model: nn.Module, input_size: tuple[int, int, int, int]) -> int:
    """
    Rough FLOPs estimator (multiply-add counted as 2 FLOPs):
      - Conv2d
      - Linear
    """
    flops = 0
    hooks = []

    def conv_hook(module: nn.Conv2d, inputs: tuple[torch.Tensor], output: torch.Tensor):
        nonlocal flops
        x = inputs[0]
        batch_size = x.shape[0]
        out_h, out_w = output.shape[2], output.shape[3]
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (
            module.in_channels // module.groups
        )
        output_elements = batch_size * module.out_channels * out_h * out_w
        flops += int(2 * kernel_ops * output_elements)

    def linear_hook(module: nn.Linear, inputs: tuple[torch.Tensor], _output: torch.Tensor):
        nonlocal flops
        x = inputs[0]
        batch_size = x.shape[0]
        flops += int(2 * batch_size * module.in_features * module.out_features)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        _ = model(torch.randn(*input_size))

    for hook in hooks:
        hook.remove()
    return flops


def cpu_inference_latency_ms(
    model: nn.Module,
    input_size: tuple[int, int, int, int],
    warmup_iters: int = 20,
    measure_iters: int = 100,
) -> float:
    model = model.cpu().eval()
    x = torch.randn(*input_size)

    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(x)

        start = time.perf_counter()
        for _ in range(measure_iters):
            _ = model(x)
        elapsed = time.perf_counter() - start

    return (elapsed / measure_iters) * 1000.0
