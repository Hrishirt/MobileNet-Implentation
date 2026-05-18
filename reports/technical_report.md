# MobileNetV1 Technical Report (CIFAR-10)

## Objective

Implement and evaluate MobileNetV1 from scratch in PyTorch following Howard et al. (2017), then compare efficiency vs a standard convolutional baseline and evaluate SVD compression on the final FC layer.

## Implementation Highlights

- Core block: depthwise 3x3 convolution + pointwise 1x1 convolution
- Batch normalization and ReLU6 after every convolution
- Width multiplier (`alpha`) and resolution multiplier (`rho`) support
- CIFAR-10 training pipeline with augmentation and cosine LR scheduling

## Experiment Setup (Full Run)

- Dataset: CIFAR-10
- Device: CPU
- MobileNet configuration: `alpha=1.0`, `rho=1.0`
- Training run: 30 epochs, full CIFAR-10 train/test split

### How to Run This Setup

From the project root:

```bash
# Optional: create virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the same full setup used in this report:

```bash
python scripts/run_experiments.py --epochs 30 --alpha 1.0 --rho 1.0 --batch-size 128 --num-workers 0 --device cpu
```

## Results

### Training

- Epoch 1: train acc = 34.40%, test acc = 46.97%
- Epoch 30: train acc = 94.17%, test acc = 86.77%
- Best test accuracy during training: 86.87% (epoch 25)

### Standard Conv vs Depthwise Separable Benchmark (CPU)

- Standard Conv
  - Params: 28,279,338
  - FLOPs: 794,513,408
  - CPU latency: 21.750 ms
- Depthwise Separable (MobileNetV1)
  - Params: 3,217,226
  - FLOPs: 92,708,864
  - CPU latency: 9.510 ms

### SVD Compression on Final FC Layer

Accuracy vs rank kept:
- 100%: 86.87%
- 75%: 84.97%
- 50%: 72.71%
- 25%: 41.25%

Plot saved to `reports/svd_fc_accuracy_vs_ratio.png`.

### Primitive Operator Benchmarks (CPU)

- Conv2D: forward = 5.360 ms, backward = 18.885 ms
- MatMul: forward = 4.789 ms, backward = 17.613 ms
- MaxPool2D: forward = 6.345 ms, backward = 15.961 ms

Raw results saved in `reports/op_benchmark.csv`.

## Resume-Relevant Takeaways

- Demonstrated operator-level modeling of deep learning workloads (conv and matrix factorization)
- Produced reproducible CPU performance benchmarking (params/FLOPs/latency)
- Applied linear algebra compression (SVD) and quantified accuracy-compression tradeoff
- Structured outputs for technical reporting (`.csv`, `.png`, `.md`) and repeatable scripts

## Reproducibility Commands

```bash
python scripts/run_experiments.py --epochs 30 --alpha 1.0 --rho 1.0 --batch-size 128 --num-workers 0 --device cpu
```

For stronger final portfolio numbers, increase epochs and use full CIFAR-10:

```bash
python scripts/run_experiments.py --epochs 50 --alpha 1.0 --rho 1.0 --batch-size 128 --num-workers 2 --device cuda
```
