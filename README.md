# MobileNetV1 From Scratch (PyTorch)

Implementation and experiments based on:
- **Howard et al., 2017**: [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861)

This project includes:
- MobileNetV1 with **depthwise separable conv** blocks
- **BatchNorm + ReLU6** after each convolution
- **Width multiplier** (`alpha`) and **resolution multiplier** (`rho`) support
- CIFAR-10 training pipeline
- CPU benchmark comparing:
  - standard convolutions
  - depthwise separable convolutions
  with parameter count, FLOPs, and inference latency
- SVD compression of final FC layer with accuracy-vs-compression plot at `k = [100%, 75%, 50%, 25%]`

## Project Structure

- `src/mobilenet_v1.py` - MobileNetV1 model and building blocks
- `src/baselines.py` - standard-convolution baseline network
- `src/profiling.py` - params/FLOPs/CPU latency utilities
- `src/train_utils.py` - CIFAR-10 loaders, train/eval loops
- `scripts/train_mobilenet.py` - train MobileNetV1
- `scripts/benchmark_convs.py` - conv benchmark script
- `scripts/svd_fc_experiment.py` - FC SVD compression experiment + plot
- `scripts/op_benchmarks.py` - conv/matmul/pooling forward/backward benchmarking
- `scripts/run_experiments.py` - one-command pipeline

## Setup

From the project root (`Mobile_Net`):

```bash
# Optional: create virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Quick Start (Single Command)

Run train + benchmark + SVD experiment:

```bash
python scripts/run_experiments.py --epochs 10 --alpha 1.0 --rho 1.0 --batch-size 128 --num-workers 2 --device cpu
```

For GPU (if available):

```bash
python scripts/run_experiments.py --epochs 50 --alpha 1.0 --rho 1.0 --batch-size 128 --num-workers 2 --device cuda
```

## Train MobileNetV1 on CIFAR-10

```bash
python scripts/train_mobilenet.py --epochs 50 --alpha 1.0 --rho 1.0 --device cuda
```

Quick debug run:

```bash
python scripts/train_mobilenet.py --epochs 2 --subset-train 5000 --subset-test 2000 --device cpu
```

## Benchmark Standard Conv vs Depthwise Separable Conv

```bash
python scripts/benchmark_convs.py --alpha 1.0 --rho 1.0
```

Outputs:
- `reports/benchmark_conv_vs_dw.csv`

## SVD Compression on Final FC Layer

```bash
python scripts/svd_fc_experiment.py \
  --checkpoint reports/mobilenet_v1_a1p0_r1p0.pt \
  --alpha 1.0 --rho 1.0 --device cpu
```

Outputs:
- `reports/svd_fc_accuracy_vs_ratio.csv`
- `reports/svd_fc_accuracy_vs_ratio.png`

## Run Full Experiment Pipeline

```bash
python scripts/run_experiments.py --epochs 10 --alpha 1.0 --rho 1.0 --device cpu
```

## Benchmark Primitive DL Ops (CPU/GPU)

```bash
python scripts/op_benchmarks.py
```

Outputs:
- `reports/op_benchmark.csv`

## Resume-Oriented Notes

This repository is intentionally structured to demonstrate:
- Deep learning architecture modeling (**depthwise/pointwise ops**)
- Performance analysis across model designs (**params, FLOPs, CPU timing**)
- Linear algebra compression methods (**SVD factorization**)
- Reproducible experiment workflows and report artifacts

## Suggested Extensions (for stronger hardware profile)

- Add GPU benchmarks and compare speedups by batch size
- Add per-layer operator profiling for conv/matmul/pooling
- Implement optional quantization-aware or post-training quantization
- Export ONNX and benchmark with ONNX Runtime / TensorRT
- Add CUDA kernel-level profiling traces (Nsight Systems / Nsight Compute)
