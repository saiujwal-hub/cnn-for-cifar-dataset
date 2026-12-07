# CNN for CIFAR-10

A PyTorch convolutional neural network trained from scratch on the CIFAR-10 dataset, reaching **76.05% test accuracy** after 10 epochs.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 32×32 colour images in 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

- 50,000 training images / 10,000 test images
- Downloaded automatically to `./data` on first run (~340 MB, git-ignored)
- Preprocessing: `ToTensor()` then `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`
- `DataLoader` batch size 64, shuffled for training, ordered for testing

## Model

Three convolutional blocks followed by a two-layer classifier.

| Layer | Config | Output shape |
|---|---|---|
| Conv2d | 3 → 32, 3×3, padding 1 | 32×32×32 |
| ReLU + MaxPool2d | 2×2 | 32×16×16 |
| Conv2d | 32 → 64, 3×3, padding 1 | 64×16×16 |
| ReLU + MaxPool2d | 2×2 | 64×8×8 |
| Conv2d | 64 → 128, 3×3, padding 1 | 128×8×8 |
| ReLU + MaxPool2d | 2×2 | 128×4×4 |
| Flatten | — | 2048 |
| Linear | 2048 → 256 | 256 |
| ReLU | — | 256 |
| Linear | 256 → 10 | 10 |

## Training

| Setting | Value |
|---|---|
| Loss | `CrossEntropyLoss` |
| Optimizer | `Adam`, default LR (1e-3) |
| Epochs | 10 |
| Device | CUDA if available, else CPU |

Average training loss per epoch:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Loss | 1.3387 | 0.9097 | 0.7294 | 0.6049 | 0.5079 | 0.4175 | 0.3332 | 0.2651 | 0.2037 | 0.1610 |

## Results

**Test accuracy: 76.05%** (10,000 test images, evaluated with `model.eval()` under `torch.no_grad()`).

For reference, a random classifier would score 10% and human performance is roughly 94%.

## Running it

```bash
pip install torch torchvision
jupyter notebook cnn_for_cifar10.ipynb
```

Then run all cells. Training takes roughly 5–10 minutes on a modern GPU; the dataset downloads on first run.

## Possible improvements

The current setup is a clean baseline with no regularization or tuning. Natural next steps:

- Data augmentation (random crop, horizontal flip) — usually the single biggest gain
- Batch normalization after each convolution
- A validation split to track overfitting and select epochs properly
- Learning-rate scheduling or a lower initial LR
- Dropout before the final linear layer

## Files

- `cnn_for_cifar10.ipynb` — dataset loading, model definition, training loop, and evaluation
- `.gitignore` — excludes the downloaded `data/` directory and notebook checkpoints
