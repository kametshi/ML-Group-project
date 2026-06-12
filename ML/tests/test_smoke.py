"""Smoke tests that run WITHOUT the RAF-DB dataset.

They use random tensors / synthetic images, so `pytest` passes on any machine
even before training or downloading data.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.model import build_model, set_backbone_trainable
from src.data import build_transforms, compute_class_weights


def test_model_forward_shape():
    model = build_model(pretrained=False)
    x = torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE)
    out = model(x)
    assert out.shape == (2, config.NUM_CLASSES)


def test_freeze_then_unfreeze():
    model = build_model(pretrained=False, freeze_backbone=True)
    frozen = [p.requires_grad for p in model.features.parameters()]
    assert not any(frozen)  # backbone frozen
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.features.parameters())


def test_eval_transform_output_shape():
    img = Image.fromarray(np.uint8(np.random.rand(100, 100, 3) * 255), mode="RGB")
    t = build_transforms(train=False)(img)
    assert t.shape == (3, config.IMG_SIZE, config.IMG_SIZE)


def test_train_transform_output_shape():
    img = Image.fromarray(np.uint8(np.random.rand(100, 100, 3) * 255), mode="RGB")
    t = build_transforms(train=True)(img)
    assert t.shape == (3, config.IMG_SIZE, config.IMG_SIZE)


def test_class_weights_length():
    targets = [0, 0, 1, 2, 2, 2, 3, 4, 5, 6]
    w = compute_class_weights(targets, config.NUM_CLASSES)
    assert w.shape == (config.NUM_CLASSES,)
    # The rarest class (1) must get a higher weight than the most common (2).
    assert w[1] > w[2]


def test_classes_mapping_consistent():
    # CLASSES must be in idx order 0..6 and match the RAF folder mapping.
    assert len(config.CLASSES) == config.NUM_CLASSES
    assert config.CLASSES[3] == "happy"  # folder "4" -> happy
    assert config.CLASSES[6] == "neutral"  # folder "7" -> neutral


def test_inference_style_softmax():
    """A forward pass + softmax should yield 7 probabilities summing to 1."""
    model = build_model(pretrained=False).eval()
    x = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0)
    assert probs.shape == (config.NUM_CLASSES,)
    assert abs(float(probs.sum()) - 1.0) < 1e-4
