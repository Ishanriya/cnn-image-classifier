# CNN Image Classifier — CIFAR-10

A reproducible PyTorch image-classification assignment. It trains a CNN from scratch, applies train-only augmentation, monitors a held-out validation split, restores the best checkpoint, and evaluates once on CIFAR-10's test set.

## Requirements

- Python 3.10 or later
- PyTorch and torchvision builds appropriate for your computer (CPU works; an NVIDIA GPU is used automatically when available)
- Internet access on the first run to download CIFAR-10

## Run on Windows

```powershell
cd "E:\AI GEN\cnn-image-classifier"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy matplotlib scikit-learn
python train.py --epochs 20
```

The script enforces a minimum of 10 epochs. Early stopping uses validation loss with a patience of four epochs, but will not stop before epoch 10. It saves the best validation checkpoint and reports test-set precision, recall, F1, and a confusion matrix.

## Model and training

- Dataset: CIFAR-10 (50,000 training images and 10,000 held-out test images, 10 classes)
- Architecture: four 3×3 convolution layers, batch normalization, ReLU, three max-pooling operations, dropout, and a fully connected classifier
- Augmentation: padded random crop, horizontal flip, and random rotation (training data only)
- Split: deterministic 45,000/5,000 train/validation split by default; test data is kept separate
- Optimizer: AdamW with weight decay; ReduceLROnPlateau scheduler
- Reproducibility: fixed seed (42 by default)

## Outputs

Written to `outputs/` (ignored by Git): `best_model.pt`, `training_history.csv`, `training_curves.png`, `classification_report.txt`, `classification_report.json`, `confusion_matrix.csv`, `confusion_matrix.png`, and `metrics.json`.

Adjust batch size, patience, seed, data path, or output path with CLI arguments. Use `python train.py --help` for options.
