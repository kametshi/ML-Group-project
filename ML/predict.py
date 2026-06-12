"""Quick local test script for the trained model (command-line tool).

Loads models/best_model.pth and predicts the emotion for one image, or for every
image in a folder. Handy for quickly sanity-checking the model without starting
the web app.

Usage:
    python predict.py path/to/image.jpg
    python predict.py path/to/folder/        # predicts every image in the folder
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

import config
from src.data import build_transforms, load_labels
from src.model import build_model

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_classifier():
    """Load the trained model, the label mapping, and the eval transform once."""
    # Fail early with a clear message if the model file is missing.
    if not config.MODEL_PATH.exists():
        sys.exit(
            f"ERROR: {config.MODEL_PATH} not found.\n"
            "Move your trained best_model.pth (downloaded from Colab) into the "
            "models/ folder first."
        )
    device = torch.device("cpu")               # CPU is enough for single-image inference
    model = build_model(pretrained=False)      # rebuild the architecture...
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=device))  # ...load weights
    model.eval()                               # evaluation mode (no dropout)
    idx_to_class = load_labels()               # {0: 'surprise', ..., 6: 'neutral'}
    transform = build_transforms(train=False)  # same preprocessing as validation/test
    return model, idx_to_class, transform


@torch.no_grad()  # we only do inference, no gradients needed
def predict_one(path: Path, model, idx_to_class, transform):
    """Predict and print the emotion + probability bars for a single image."""
    image = Image.open(path).convert("RGB")        # always work in RGB
    x = transform(image).unsqueeze(0)              # preprocess + add batch dimension -> (1,3,224,224)
    probs = F.softmax(model(x), dim=1).squeeze(0).numpy()  # convert scores to probabilities (sum=1)

    # Sort emotions from most to least likely.
    ranked = sorted(
        ((idx_to_class[i], float(probs[i])) for i in range(len(probs))),
        key=lambda kv: kv[1],
        reverse=True,
    )
    label, top_prob = ranked[0]                    # the winning emotion
    print(f"\n{path.name}")
    print(f"  -> {label.upper()}  ({top_prob * 100:.1f}%)")
    # Print a little text bar chart for all 7 probabilities.
    for name, p in ranked:
        bar = "#" * int(p * 30)
        print(f"     {name:<9} {p * 100:5.1f}%  {bar}")
    return label


def main():
    """Parse the command-line argument and run prediction on a file or folder."""
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py <image-or-folder>")

    target = Path(sys.argv[1])
    model, idx_to_class, transform = load_classifier()

    if target.is_dir():
        # Predict every image inside the folder.
        images = sorted(
            p for p in target.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )
        if not images:
            sys.exit(f"No images found in {target}")
        for p in images:
            predict_one(p, model, idx_to_class, transform)
    elif target.is_file():
        predict_one(target, model, idx_to_class, transform)
    else:
        sys.exit(f"Path not found: {target}")


if __name__ == "__main__":
    main()
