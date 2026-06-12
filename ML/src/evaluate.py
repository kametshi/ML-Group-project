"""Evaluate a trained checkpoint on the RAF-DB test set.

This measures how good the FINAL model is on data it never trained on. It
computes accuracy, loss, F1/precision/recall, prints a per-class classification
report, and saves a confusion matrix + per-class accuracy bar chart. All numbers
go into reports/metrics.json (the source of truth for the report and slides).
"""
from __future__ import annotations

import json
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config
from src.data import build_dataloaders
from src.model import build_model


@torch.no_grad()  # no gradients needed during evaluation -> faster, less memory
def collect_predictions(model, loader, device, criterion):
    """Run the model over the whole test set and collect predictions.

    Returns (true_labels, predicted_labels, average_loss).
    """
    model.eval()  # evaluation mode (disables dropout etc.)
    all_preds, all_labels = [], []
    total_loss, total = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)                       # 7 scores per image
        total_loss += criterion(outputs, labels).item() * images.size(0)
        total += labels.size(0)
        preds = outputs.argmax(dim=1).cpu().numpy()   # predicted class index
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    return np.array(all_labels), np.array(all_preds), total_loss / total


def plot_confusion_matrix(cm, classes, out_path) -> None:
    """Draw the confusion matrix: rows = true class, columns = predicted class.

    The diagonal = correct predictions. Off-diagonal cells show which emotions
    get confused with which (e.g. fear predicted as surprise).
    """
    # Normalize each row so colors show the proportion, while annotations show counts.
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_norm, annot=cm, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
        cbar_kws={"label": "row-normalized"},
    )
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (RAF-DB test)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_per_class_accuracy(cm, classes, out_path) -> Dict[str, float]:
    """Bar chart of accuracy for each emotion. Returns {emotion: accuracy}.

    Per-class accuracy = (correct predictions of that class) / (all of that class)
    = the diagonal value divided by the row sum.
    """
    per_class = (cm.diagonal() / cm.sum(axis=1).clip(min=1)).tolist()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(classes, per_class, color="steelblue")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-class accuracy (RAF-DB test)")
    for i, v in enumerate(per_class):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return {cls: round(acc, 4) for cls, acc in zip(classes, per_class)}


def evaluate(checkpoint=config.MODEL_PATH) -> Dict[str, object]:
    """Load the saved model, evaluate it on the test set, save all metrics."""
    config.set_seed()
    device = torch.device(config.DEVICE)

    # Build loaders (we only use the test loader here) and the class names.
    data = build_dataloaders()
    test_loader = data["test_loader"]
    classes = [data["idx_to_class"][i] for i in range(config.NUM_CLASSES)]

    # Rebuild the architecture and load the trained weights.
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    print(f"Loaded checkpoint: {checkpoint}")

    # Get predictions over the entire test set.
    criterion = nn.CrossEntropyLoss()
    y_true, y_pred, test_loss = collect_predictions(model, test_loader, device, criterion)

    # --- Compute the headline metrics ---
    acc = accuracy_score(y_true, y_pred)
    metrics = {
        "test_accuracy": round(float(acc), 4),
        "test_loss": round(float(test_loss), 4),
        # macro = average over classes (treats every class equally -> good for imbalance)
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        # weighted = average weighted by class size
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }

    print("\n=== Test metrics ===")
    for k, v in metrics.items():
        print(f"{k:18}: {v}")

    # Detailed per-class precision/recall/F1 table.
    print("\n=== Classification report ===")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    # Confusion matrix + per-class accuracy figures.
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, config.FIGURES_DIR / "confusion_matrix.png")
    per_class_acc = plot_per_class_accuracy(cm, classes, config.FIGURES_DIR / "per_class_accuracy.png")
    metrics["per_class_accuracy"] = per_class_acc

    # Merge these test metrics into metrics.json (keeping the training history).
    config.METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    if config.METRICS_PATH.exists():
        try:
            payload = json.loads(config.METRICS_PATH.read_text())
        except json.JSONDecodeError:
            payload = {}
    payload.update(metrics)
    config.METRICS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nMetrics written to {config.METRICS_PATH}")
    print(f"Figures saved to {config.FIGURES_DIR}")
    return metrics


if __name__ == "__main__":
    evaluate()
