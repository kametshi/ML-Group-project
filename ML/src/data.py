"""Data pipeline for RAF-DB.

This file turns the raw RAF-DB image folders into PyTorch DataLoaders the model
can train on. It does four jobs:
  1. Define the image transforms (resize, normalize, augmentation).
  2. Load the images with torchvision's ImageFolder.
  3. Split the train set into train/validation, preserving class proportions.
  4. Handle class imbalance (WeightedRandomSampler + class weights).

RAF-DB stores classes as numeric subfolders "1".."7"; we translate those numbers
to emotion names via config.RAF_FOLDER_TO_EMOTION and save the mapping to
models/labels.json so the backend uses the exact same indexing.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

import config


# ---------------------------------------------------------------------------
# Dataset location
# ---------------------------------------------------------------------------
def resolve_split_dirs(data_dir: Path = config.DATA_DIR) -> Tuple[Path, Path]:
    """Find the train/ and test/ folders inside the unzipped RAF-DB download.

    Different Kaggle versions unzip into slightly different layouts, so we try a
    few likely paths and return the first that exists.
    """
    candidates = [
        (data_dir / "DATASET" / "train", data_dir / "DATASET" / "test"),
        (data_dir / "train", data_dir / "test"),
        (data_dir / "dataset" / "train", data_dir / "dataset" / "test"),
    ]
    for train_dir, test_dir in candidates:
        if train_dir.is_dir() and test_dir.is_dir():
            return train_dir, test_dir
    # If none matched, return the configured default (errors clearly if missing).
    return config.TRAIN_DIR, config.TEST_DIR


# ---------------------------------------------------------------------------
# Transforms (the preprocessing applied to every image)
# ---------------------------------------------------------------------------
def build_transforms(train: bool) -> transforms.Compose:
    """Return the preprocessing pipeline.

    Train and eval differ: augmentation (random changes) is applied ONLY during
    training. Validation/test images are left clean so we measure real accuracy.
    """
    # These two steps are applied in BOTH train and eval:
    #   ToTensor   -> convert PIL image to a tensor with values in [0, 1]
    #   Normalize  -> shift/scale each channel using ImageNet statistics
    common_tail = [
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ]

    # TRAIN pipeline: resize + random augmentations + the common tail.
    if train and config.USE_AUGMENTATION:
        return transforms.Compose(
            [
                transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),     # -> 224x224
                transforms.RandomHorizontalFlip(p=0.5),                    # mirror 50% of the time
                transforms.RandomRotation(12),                             # rotate +/- 12 degrees
                transforms.RandomAffine(degrees=0, translate=(0.06, 0.06)),# shift the face slightly
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # vary lighting/color
                *common_tail,
            ]
        )

    # EVAL pipeline: resize + the common tail only (NO augmentation).
    return transforms.Compose(
        [
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            *common_tail,
        ]
    )


# ---------------------------------------------------------------------------
# Labels mapping (model index -> emotion name)
# ---------------------------------------------------------------------------
def build_idx_to_class(image_folder: datasets.ImageFolder) -> Dict[int, str]:
    """Translate ImageFolder's numeric class names ("1".."7") to emotion names.

    ImageFolder gives us class_to_idx like {"1": 0, "2": 1, ...}; we flip it and
    map each numeric folder to its emotion via config.RAF_FOLDER_TO_EMOTION.
    """
    idx_to_folder = {v: k for k, v in image_folder.class_to_idx.items()}
    return {
        idx: config.RAF_FOLDER_TO_EMOTION.get(folder, folder)
        for idx, folder in idx_to_folder.items()
    }


def save_labels(idx_to_class: Dict[int, str], path=config.LABELS_PATH) -> None:
    """Write the idx -> emotion mapping to labels.json.

    The backend reads this same file, so the API reports "happy" instead of "3".
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in idx_to_class.items()}, f, indent=2)


def load_labels(path=config.LABELS_PATH) -> Dict[int, str]:
    """Read labels.json back into a {index: emotion} dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


# ---------------------------------------------------------------------------
# Stratified split (train -> train + validation)
# ---------------------------------------------------------------------------
def stratified_split_indices(
    targets: List[int], val_split: float, seed: int
) -> Tuple[List[int], List[int]]:
    """Split indices into (train, val) while keeping each class's proportion.

    "Stratified" means: if 38% of the data is 'happy', then 38% of BOTH the train
    and validation parts are 'happy'. This gives a fair, representative validation set.
    """
    rng = np.random.default_rng(seed)         # reproducible random generator
    targets_arr = np.array(targets)
    train_idx: List[int] = []
    val_idx: List[int] = []
    # Process one class at a time so each class is split by the same ratio.
    for cls in np.unique(targets_arr):
        cls_idx = np.where(targets_arr == cls)[0]   # all indices of this class
        rng.shuffle(cls_idx)                        # shuffle before splitting
        n_val = int(round(len(cls_idx) * val_split))
        val_idx.extend(cls_idx[:n_val].tolist())    # first chunk -> validation
        train_idx.extend(cls_idx[n_val:].tolist())  # rest -> training
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Class imbalance handling
# ---------------------------------------------------------------------------
def compute_class_weights(targets: List[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency weights for a class-weighted loss.

    Rare classes get a HIGHER weight, so the loss punishes mistakes on them more.
    Formula: weight[c] = total_samples / (num_classes * count_of_class_c).
    """
    counts = Counter(targets)
    total = len(targets)
    weights = [total / (num_classes * counts.get(c, 1)) for c in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float)


def build_weighted_sampler(targets: List[int], num_classes: int) -> WeightedRandomSampler:
    """Build a sampler that picks each class with ~equal probability.

    Each sample's draw-probability is 1/count_of_its_class, so rare classes are
    oversampled and every batch is roughly class-balanced.
    """
    counts = Counter(targets)
    class_weight = {c: 1.0 / counts.get(c, 1) for c in range(num_classes)}
    sample_weights = [class_weight[t] for t in targets]   # one weight per sample
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),   # draw as many samples as the dataset size
        replacement=True,                  # allow repeats (needed for oversampling)
    )


# ---------------------------------------------------------------------------
# Public entry point: build the three DataLoaders
# ---------------------------------------------------------------------------
def build_dataloaders(
    data_dir: Path = config.DATA_DIR,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    seed: int = config.SEED,
):
    """Build train / val / test DataLoaders for RAF-DB.

    Returns a dict with the three loaders plus useful metadata
    (class_weights for the loss, idx_to_class mapping, and split sizes).
    """
    train_dir, test_dir = resolve_split_dirs(data_dir)

    # We load the train folder TWICE with different transforms:
    #   - augmented view (for the actual training samples)
    #   - clean view (for validation samples carved from the same folder)
    full_train_aug = datasets.ImageFolder(train_dir, transform=build_transforms(train=True))
    full_train_clean = datasets.ImageFolder(train_dir, transform=build_transforms(train=False))
    # Test folder always uses the clean (eval) transform.
    test_ds = datasets.ImageFolder(test_dir, transform=build_transforms(train=False))

    # Save the index -> emotion mapping so training and serving stay in sync.
    idx_to_class = build_idx_to_class(full_train_aug)
    save_labels(idx_to_class)

    # Decide which samples go to train vs validation (stratified).
    targets = full_train_aug.targets                 # the class label of every image
    train_idx, val_idx = stratified_split_indices(targets, config.VAL_SPLIT, seed)

    # Subset wraps a dataset and exposes only the chosen indices.
    train_ds = Subset(full_train_aug, train_idx)     # augmented images for training
    val_ds = Subset(full_train_clean, val_idx)       # clean images for validation
    train_targets = [targets[i] for i in train_idx]  # labels of the train subset

    # Imbalance handling: a weighted sampler replaces normal shuffling.
    sampler = None
    shuffle = True
    if config.USE_WEIGHTED_SAMPLER:
        sampler = build_weighted_sampler(train_targets, config.NUM_CLASSES)
        shuffle = False  # a sampler and shuffle=True cannot be used together

    # Class weights for the (optional) weighted loss function.
    class_weights = compute_class_weights(train_targets, config.NUM_CLASSES)

    # DataLoaders feed batches to the model. pin_memory speeds up CPU->GPU copies.
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, shuffle=shuffle,
        num_workers=num_workers, pin_memory=(config.DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,   # never shuffle eval data
        num_workers=num_workers, pin_memory=(config.DEVICE == "cuda"),
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(config.DEVICE == "cuda"),
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_weights": class_weights,
        "idx_to_class": idx_to_class,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
    }


# Quick self-check: print sizes and one batch's shape.
if __name__ == "__main__":
    config.set_seed()
    data = build_dataloaders()
    print(f"train={data['n_train']} val={data['n_val']} test={data['n_test']}")
    print(f"idx_to_class = {data['idx_to_class']}")
    xb, yb = next(iter(data["train_loader"]))
    print(f"batch shape: {tuple(xb.shape)}  labels: {yb[:8].tolist()}")
