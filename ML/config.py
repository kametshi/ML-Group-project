"""Central configuration for the RAF-DB emotion recognition project.

All hyperparameters, paths, and the RAF-DB label mapping live in ONE place so
that the Colab training notebook and the local code never disagree. If you want
to change a setting (e.g. number of epochs), you change it here only.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# torch is optional here: this file may be imported in a minimal environment
# (e.g. just to read paths/classes) where torch is not installed.
try:
    import torch
except ImportError:  # torch may be absent in minimal installs
    torch = None  # type: ignore

# ---------------------------------------------------------------------------
# Paths
# Every important location is computed relative to THIS file, so the project
# works no matter where it is cloned on disk.
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent          # the ML/ folder itself
DATA_DIR = ROOT_DIR / "data"                          # dataset goes here (gitignored)
# RAF-DB (shuvoalok/raf-db-dataset) unzips to DATASET/train and DATASET/test.
# These are defaults; data.py also auto-detects a few possible layouts.
TRAIN_DIR = DATA_DIR / "DATASET" / "train"
TEST_DIR = DATA_DIR / "DATASET" / "test"

MODELS_DIR = ROOT_DIR / "models"                      # trained weights + labels
MODEL_PATH = MODELS_DIR / "best_model.pth"            # the saved model
LABELS_PATH = MODELS_DIR / "labels.json"              # idx -> emotion name

REPORTS_DIR = ROOT_DIR / "reports"                    # metrics + figures
FIGURES_DIR = REPORTS_DIR / "figures"                 # saved plots (.png)
METRICS_PATH = REPORTS_DIR / "metrics.json"           # final numbers

# ---------------------------------------------------------------------------
# RAF-DB classes
# RAF-DB stores classes as numeric subfolders "1".."7". PyTorch's ImageFolder
# loads folders in alphabetical order, which for single digits equals numeric
# order: folder "1" -> index 0, ..., folder "7" -> index 6.
# This dictionary translates each numeric folder into a human-readable emotion.
# ---------------------------------------------------------------------------
RAF_FOLDER_TO_EMOTION = {
    "1": "surprise",
    "2": "fear",
    "3": "disgust",
    "4": "happy",
    "5": "sad",
    "6": "anger",
    "7": "neutral",
}

# CLASSES = the emotion names in model-index order (index 0..6).
# Example: CLASSES[3] == "happy", which is exactly what model output index 3 means.
CLASSES = [RAF_FOLDER_TO_EMOTION[str(i)] for i in range(1, 8)]
NUM_CLASSES = len(CLASSES)                             # 7

# ---------------------------------------------------------------------------
# Image / model hyperparameters (the "knobs" we tuned)
# ---------------------------------------------------------------------------
IMG_SIZE = 224              # MobileNetV2 expects 224x224 input images
BATCH_SIZE = 64             # how many images are processed at once
EPOCHS = 30                 # max passes over the whole training set
LR = 1e-3                   # learning rate for the head-only warmup phase
FINETUNE_LR = 1e-4          # smaller learning rate once the backbone is unfrozen
HEAD_ONLY_EPOCHS = 3        # first N epochs train only the new head (backbone frozen)
WEIGHT_DECAY = 1e-4         # L2 regularization (helps prevent overfitting)
NUM_WORKERS = 2             # parallel processes that load images

# ImageNet normalization values. MobileNetV2 was pretrained on ImageNet using
# exactly these per-channel means/stds, so we normalize our images the same way
# to feed the network "familiar" input. RAF-DB is RGB, so all 3 channels are kept.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Fraction of the TRAIN set held out for validation (model selection during training).
VAL_SPLIT = 0.1             # 10% validation, 90% training

# Feature flags — toggle the techniques we use to fight class imbalance / overfit.
USE_AUGMENTATION = True        # random transforms on training images
USE_WEIGHTED_SAMPLER = True    # oversample rare classes each batch
USE_CLASS_WEIGHTS = True       # penalize errors on rare classes more in the loss

# Early stopping: if validation accuracy does not improve for this many epochs,
# stop training (saves time and avoids overfitting).
EARLY_STOPPING_PATIENCE = 6

# ---------------------------------------------------------------------------
# Reproducibility & device
# ---------------------------------------------------------------------------
SEED = 42                   # fixed random seed so results are reproducible


def _detect_device() -> str:
    """Use the GPU ('cuda') if available, otherwise fall back to the CPU."""
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = _detect_device()


def set_seed(seed: int = SEED) -> None:
    """Fix all random number generators so every run gives the same result.

    Without this, shuffling, augmentation, and weight initialization would be
    random each run, making results impossible to reproduce or compare.
    """
    random.seed(seed)                       # Python's RNG
    np.random.seed(seed)                    # NumPy's RNG
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)             # PyTorch CPU RNG
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)  # PyTorch GPU RNG
        # Force deterministic GPU algorithms (reproducible, slightly slower).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Quick self-check: `python config.py` prints the resolved paths and classes.
if __name__ == "__main__":
    print(f"ROOT_DIR    = {ROOT_DIR}")
    print(f"DEVICE      = {DEVICE}")
    print(f"CLASSES     = {CLASSES}")
    print(f"NUM_CLASSES = {NUM_CLASSES}")
