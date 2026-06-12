"""Exploratory Data Analysis (EDA) for RAF-DB.

Before training, it is good practice to LOOK at the data. This file counts how
many images each emotion has, plots the class distribution (revealing imbalance),
shows a grid of sample faces per emotion, and checks image size/format
consistency. Figures are saved to reports/figures/.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # headless / Colab-safe (no GUI window needed)
import matplotlib.pyplot as plt
from PIL import Image

import config
from src.data import resolve_split_dirs

# Accepted image file extensions.
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def count_per_class(split_dir) -> Dict[str, int]:
    """Count image files in each numeric subfolder, keyed by emotion name."""
    counts: Dict[str, int] = OrderedDict()
    for folder in sorted(config.RAF_FOLDER_TO_EMOTION.keys()):
        emotion = config.RAF_FOLDER_TO_EMOTION[folder]
        cls_dir = split_dir / folder
        if cls_dir.is_dir():
            # Count only files that look like images.
            counts[emotion] = sum(
                1 for f in os.listdir(cls_dir) if f.lower().endswith(IMAGE_EXTS)
            )
        else:
            counts[emotion] = 0
    return counts


def plot_class_distribution(train_counts, test_counts, out_path) -> None:
    """Bar chart comparing how many images each emotion has in train vs test.

    This visually reveals the class imbalance (e.g. happy >> fear/disgust).
    """
    classes = list(train_counts.keys())
    x = range(len(classes))
    width = 0.4  # bar width; train and test bars sit side by side

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - width / 2 for i in x], list(train_counts.values()), width, label="train")
    ax.bar([i + width / 2 for i in x], list(test_counts.values()), width, label="test")
    ax.set_xticks(list(x))
    ax.set_xticklabels(classes, rotation=30)
    ax.set_ylabel("Number of images")
    ax.set_title("RAF-DB class distribution (train vs test)")
    ax.legend()
    # Print the exact count above each train bar.
    for i, v in enumerate(train_counts.values()):
        ax.text(i - width / 2, v, str(v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_sample_grid(split_dir, out_path, per_class: int = 5) -> None:
    """Show a grid of example images: one ROW per emotion, `per_class` columns."""
    folders = sorted(config.RAF_FOLDER_TO_EMOTION.keys())
    fig, axes = plt.subplots(len(folders), per_class, figsize=(per_class * 1.6, len(folders) * 1.6))
    for r, folder in enumerate(folders):
        emotion = config.RAF_FOLDER_TO_EMOTION[folder]
        cls_dir = split_dir / folder
        files = (
            [f for f in os.listdir(cls_dir) if f.lower().endswith(IMAGE_EXTS)]
            if cls_dir.is_dir() else []
        )
        for c in range(per_class):
            ax = axes[r, c] if len(folders) > 1 else axes[c]
            ax.axis("off")
            if c < len(files):
                img = Image.open(cls_dir / files[c]).convert("RGB")
                ax.imshow(img)
            if c == 0:
                ax.set_title(emotion, loc="left", fontsize=9)  # label each row
    fig.suptitle("RAF-DB sample images per emotion")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def image_sanity_check(split_dir) -> Dict[str, object]:
    """Sample a few images per class to confirm sizes/color modes are consistent."""
    sizes = set()
    modes = set()
    sampled = 0
    for folder in config.RAF_FOLDER_TO_EMOTION:
        cls_dir = split_dir / folder
        if not cls_dir.is_dir():
            continue
        for f in os.listdir(cls_dir)[:20]:  # only check the first 20 per class
            if f.lower().endswith(IMAGE_EXTS):
                with Image.open(cls_dir / f) as img:
                    sizes.add(img.size)   # e.g. (100, 100)
                    modes.add(img.mode)   # e.g. 'RGB'
                sampled += 1
    return {"unique_sizes": sorted(sizes), "modes": sorted(modes), "sampled": sampled}


def run_eda(data_dir=config.DATA_DIR) -> Dict[str, object]:
    """Run the full EDA: print counts, save figures, return a summary dict."""
    train_dir, test_dir = resolve_split_dirs(data_dir)

    train_counts = count_per_class(train_dir)
    test_counts = count_per_class(test_dir)

    # Print a small table of per-class counts to the console.
    print("=== Per-class counts ===")
    print(f"{'emotion':<10}{'train':>8}{'test':>8}")
    for emotion in train_counts:
        print(f"{emotion:<10}{train_counts[emotion]:>8}{test_counts[emotion]:>8}")
    print(f"{'TOTAL':<10}{sum(train_counts.values()):>8}{sum(test_counts.values()):>8}")

    sanity = image_sanity_check(train_dir)
    print("\n=== Sanity check (train sample) ===")
    print(sanity)

    # Save the two EDA figures.
    plot_class_distribution(train_counts, test_counts, config.FIGURES_DIR / "class_distribution.png")
    plot_sample_grid(train_dir, config.FIGURES_DIR / "sample_grid.png")
    print(f"\nFigures saved to {config.FIGURES_DIR}")

    return {"train_counts": train_counts, "test_counts": test_counts, "sanity": sanity}


if __name__ == "__main__":
    run_eda()
