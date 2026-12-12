"""Train and evaluate a CIFAR-10 CNN with augmentation and early stopping."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class CifarCNN(nn.Module):
    """Four convolution layers in three activation/pooling blocks."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.10),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.35), nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.bad_epochs = 0

    def update(self, validation_loss: float) -> tuple[bool, bool]:
        improved = validation_loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = validation_loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(data_dir: Path, batch_size: int, validation_size: int, seed: int, workers: int):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    augmented = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    validation_view = datasets.CIFAR10(root=data_dir, train=True, download=False, transform=eval_transform)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_transform)
    indices = torch.randperm(len(augmented), generator=torch.Generator().manual_seed(seed)).tolist()
    validation_indices, training_indices = indices[:validation_size], indices[validation_size:]

    loader_options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(Subset(augmented, training_indices), shuffle=True, **loader_options)
    validation_loader = DataLoader(Subset(validation_view, validation_indices), shuffle=False, **loader_options)
    test_loader = DataLoader(test_set, shuffle=False, **loader_options)
    return train_loader, validation_loader, test_loader


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / count, correct / count


def evaluate(model, loader, device, output_dir: Path) -> dict:
    model.eval()
    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predicted.extend(logits.argmax(1).cpu().tolist())
            actual.extend(labels.tolist())

    report = classification_report(actual, predicted, labels=range(10), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    report_text = classification_report(actual, predicted, labels=range(10), target_names=CLASSES,
                                        digits=4, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    (output_dir / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    matrix = confusion_matrix(actual, predicted, labels=range(10))
    np.savetxt(output_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                xticks_rotation=45, values_format="d")
    ax.set_title("CIFAR-10 Test Set Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return {"accuracy": report["accuracy"], "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"], "macro_f1": report["macro avg"]["f1-score"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20, help="Maximum epochs (default: 20; must be >=10).")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=0, help="Data-loader workers; 0 is reliable on Windows.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.epochs < 10:
        parser.error("--epochs must be at least 10 to meet the assignment requirement.")
    if not 0 < args.validation_size < 50000:
        parser.error("--validation-size must be between 1 and 49,999.")

    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; max epochs: {args.epochs}; early-stopping patience: {args.patience}")
    train_loader, validation_loader, test_loader = make_loaders(
        args.data_dir, args.batch_size, args.validation_size, args.seed, args.workers)
    model = CifarCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    stopper = EarlyStopping(patience=args.patience)
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
        validation_loss, validation_accuracy = run_epoch(model, validation_loader, loss_fn, device)
        scheduler.step(validation_loss)
        improved, should_stop = stopper.update(validation_loss)
        if improved:
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "validation_loss": validation_loss, "classes": CLASSES},
                       args.output_dir / "best_model.pt")
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "validation_loss": validation_loss, "validation_accuracy": validation_accuracy,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_accuracy:.3f}"
              f" | val loss {validation_loss:.4f} acc {validation_accuracy:.3f}"
              f"{' | best checkpoint' if improved else ''}")
        if should_stop and epoch >= 10:
            print(f"Early stopping at epoch {epoch}; best validation loss {stopper.best_loss:.4f}.")
            break

    with (args.output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train")
    axes[1].plot(epochs, [row["validation_accuracy"] for row in history], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    checkpoint = torch.load(args.output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device, args.output_dir)
    summary = {"dataset": "CIFAR-10", "device": str(device), "epochs_completed": len(history),
               "best_epoch": checkpoint["epoch"], "best_validation_loss": checkpoint["validation_loss"],
               "test": test_metrics, "seed": args.seed}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nTest metrics:")
    for name, value in test_metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"\nSaved checkpoint, history, curves, classification report, and confusion matrix in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
