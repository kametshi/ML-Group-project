"""Training & validation loop with checkpointing for RAF-DB (MobileNetV2).

Two-phase strategy:
  Phase 1 (warmup): train ONLY the new classifier head, backbone frozen.
  Phase 2 (fine-tune): unfreeze the backbone and train the whole network at a
  lower learning rate.

The best model (by validation accuracy) is saved to models/best_model.pth, the
loss/accuracy history is written to reports/metrics.json, and the training
curves are plotted to reports/figures/training_curves.png.
"""
from __future__ import annotations

import json
import time
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # use a non-interactive backend (safe on Colab/servers)
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm  # progress bar

import config
from src.data import build_dataloaders
from src.model import build_model, set_backbone_trainable


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    """Run ONE full pass over `loader`. Returns (average_loss, accuracy).

    If train=True we update the weights; if train=False (validation) we only
    measure performance without changing anything.
    """
    # train() enables dropout/batchnorm updates; eval() disables them.
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    # Only build the computation graph (for backprop) during training.
    torch.set_grad_enabled(train)
    desc = "train" if train else "val"
    for images, labels in tqdm(loader, desc=desc, leave=False):
        # Move this batch to the GPU/CPU.
        images, labels = images.to(device), labels.to(device)

        if train:
            optimizer.zero_grad()      # clear gradients from the previous step
        outputs = model(images)        # forward pass -> 7 scores per image
        loss = criterion(outputs, labels)  # how wrong the predictions are
        if train:
            loss.backward()            # backprop: compute gradients
            optimizer.step()           # update the weights

        # Accumulate stats. loss.item()*batch_size gives the summed loss.
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)              # the predicted class per image
        correct += (preds == labels).sum().item() # how many were correct
        total += labels.size(0)
    torch.set_grad_enabled(True)

    return total_loss / total, correct / total     # average loss, accuracy


def plot_curves(history: Dict[str, List[float]], out_path) -> None:
    """Plot train/val loss and accuracy over epochs and save the figure."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left subplot: loss curves.
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="val")
    ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()

    # Right subplot: accuracy curves.
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="val")
    ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_history(history: Dict[str, List[float]], best_val_acc: float) -> None:
    """Save the epoch-by-epoch history into metrics.json (merging if it exists)."""
    config.METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"history": history, "best_val_acc": best_val_acc}
    # If metrics.json already has test metrics, keep them and add training history.
    if config.METRICS_PATH.exists():
        try:
            existing = json.loads(config.METRICS_PATH.read_text())
            existing.update(payload)
            payload = existing
        except json.JSONDecodeError:
            pass
    config.METRICS_PATH.write_text(json.dumps(payload, indent=2))


def train(epochs: int = config.EPOCHS) -> Dict[str, List[float]]:
    """Full training routine. Returns the loss/accuracy history."""
    config.set_seed()                      # reproducibility
    device = torch.device(config.DEVICE)   # 'cuda' on Colab, 'cpu' locally
    print(f"Using device: {device}")

    # Build the data loaders (train/val/test) and metadata.
    data = build_dataloaders()
    train_loader, val_loader = data["train_loader"], data["val_loader"]
    print(f"train={data['n_train']} val={data['n_val']} test={data['n_test']}")

    # Start in PHASE 1: backbone frozen, only the head trains.
    model = build_model(pretrained=True, freeze_backbone=True).to(device)

    # Loss = CrossEntropy, optionally weighted to fight class imbalance.
    class_weights = data["class_weights"].to(device) if config.USE_CLASS_WEIGHTS else None
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer updates the weights. We only pass parameters that require grad
    # (the head, since the backbone is frozen right now).
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LR, weight_decay=config.WEIGHT_DECAY,
    )
    # Scheduler lowers the LR (x0.5) when validation loss stops improving.
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0          # best validation accuracy seen so far
    epochs_no_improve = 0       # counter for early stopping
    unfrozen = False            # have we entered phase 2 yet?

    for epoch in range(1, epochs + 1):
        # --- Transition to PHASE 2 (fine-tuning) after the warmup epochs ---
        if not unfrozen and epoch > config.HEAD_ONLY_EPOCHS:
            print(f"--- Unfreezing backbone at epoch {epoch} (fine-tune) ---")
            set_backbone_trainable(model, True)          # unfreeze the backbone
            # Rebuild the optimizer to include ALL params at a smaller LR.
            optimizer = Adam(model.parameters(), lr=config.FINETUNE_LR, weight_decay=config.WEIGHT_DECAY)
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
            unfrozen = True

        # --- One training pass, then one validation pass ---
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(va_loss)   # let the scheduler react to validation loss

        # Record metrics for this epoch.
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val_loss {va_loss:.4f} acc {va_acc:.4f} | "
            f"{time.time() - t0:.0f}s"
        )

        # --- Checkpoint: save the model only when validation accuracy improves ---
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), config.MODEL_PATH)  # save weights only
            print(f"  saved best_model.pth (val_acc={va_acc:.4f})")
            epochs_no_improve = 0
        else:
            # --- Early stopping: stop if no improvement for N epochs ---
            epochs_no_improve += 1
            if epochs_no_improve >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch} (no improvement for "
                      f"{config.EARLY_STOPPING_PATIENCE} epochs)")
                break

    # After training: save curves and history.
    plot_curves(history, config.FIGURES_DIR / "training_curves.png")
    save_history(history, best_val_acc)
    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Checkpoint: {config.MODEL_PATH}")
    return history


if __name__ == "__main__":
    train()
