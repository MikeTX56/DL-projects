# Iris Classifier with *micrograd* Scalar Autograd

A 3-class Iris classifier built from scratch using a reverse-mode scalar `Value` autograd engine (`engine.py`), a minimal neural network module layer (`nn.py`), leak-free dataset splitting/standardization (`data.py`), and a mini-batch SGD training & evaluation pipeline (`train.py`). Inspired by Andrej Karpathy's *micrograd* walkthrough, it bridges first-principles backpropagation with standard tabular ML hygiene.

## Project Structure

```text
micrograd_iris/
├── data.py                  # Stratified 90/30/30 split + train-only standardization
├── engine.py                # Scalar Value autograd engine & reverse-mode backward()
├── nn.py                    # Module, Neuron, Layer, MLP
├── train.py                 # Mini-batch SGD loop, eval metrics, confusion matrix & plot
├── iris_micrograd_curves.png
├── zero_data.ipynb          # Scratchpad notebook for data checks & experiments
└── README.md
```

## Module Overview

- **`engine.py`**: Implements `Value` with `+`, `*`, `**`, `exp()`, `log()`, `tanh()`, subtraction/division helpers, topological sort construction, and `backward()`.
- **`nn.py`**: Implements `Module` (`zero_grad()`, `parameters()`), `Neuron` (scaled uniform init + optional `tanh`), `Layer`, and `MLP(4, [12, 3])`.
- **`data.py`**: Loads Iris (150 samples, 4 features, 3 classes), performs a stratified `90 / 30 / 30` train/validation/test split, and computes z-score parameters (`mu`, `sd`) strictly on `X_train` before transforming validation and test splits.
- **`train.py`**: Trains with mini-batch SGD (`batch_size=16`, `lr=0.05`, `epochs=40`) using max-shifted log-softmax cross-entropy loss, logs training/validation loss and accuracy per epoch, saves `iris_micrograd_curves.png`, and evaluates held-out test accuracy + confusion matrix.
- **`zero_data.ipynb`**: Interactive notebook used during exploration for shape/NaN checks, scaling verification, single-row gradient checks, and early experiments.

## Setup & Prerequisites

- Python 3.10+
- `numpy`
- `scikit-learn`
- `matplotlib`

Install dependencies if needed:

```bash
pip install numpy scikit-learn matplotlib
```

## Leakage & Training Hygiene

- **No scaler leakage**: `mu` and `sd` are fit exclusively on `X_train` (with `1e-8` epsilon guard).
- **No validation/test gradient updates**: Validation and test passes evaluate logits/loss/accuracy without calling `.backward()` or mutating parameters.
- **Explicit gradient resets**: `model.zero_grad()` clears accumulated `.grad` before each backward pass.
- **Numerical stability**: `cross_entropy_loss` uses the max-logit shift (log-sum-exp trick) before `exp()` and `log()`.
- **Single-shot test check**: `X_test` is evaluated only after training finishes.

## Training & Evaluation Results

- **Architecture**: `MLP(4, [12, 3])` (`tanh` hidden layer, linear output logits)
- **Optimizer**: Mini-batch SGD (`batch_size=16`, `lr=0.05`, `epochs=40`)
- **Loss trajectory**: `1.2646` (epoch 1) → `0.2744` (epoch 40)
- **Accuracy**: `0.933` train / `0.867` val at epoch 40; `0.933` (`28/30`) on the held-out test set

### Confusion Matrix (rows = true, cols = pred)

| | Setosa | Versicolor | Virginica |
| :--- | :---: | :---: | :---: |
| **Setosa** | 10 | 0 | 0 |
| **Versicolor** | 0 | 9 | 1 |
| **Virginica** | 0 | 1 | 9 |

The only misclassifications are one boundary swap in each direction between *Versicolor* and *Virginica*.

## Curves

![Training and validation loss/accuracy curves](iris_micrograd_curves.png)

## How to Run

```bash
python train.py
```

## Limitations & Next Steps

- **Scalar graph overhead**: Every element/activation allocates `Value` nodes, which is fine for 150 rows but impractical for high-dimensional inputs or large batches.
- **Small-sample variance**: On 30-row splits, single-sample flips move accuracy by ~3.3%.
- **Planned extensions**:
  - Add stratified $k$-fold cross-validation (fitting `mu`/`sd` inside each fold) to measure variance.
  - Add optional L2 weight decay and compare learning-rate / epoch schedules.
  - Port the forward/backward math to a vectorized NumPy MLP on MNIST to benchmark scalar vs. tensor throughput.
```