"""Transfer-learning model: MobileNetV2 adapted to 7 emotion classes.

Transfer learning = take a network already trained on a huge dataset (ImageNet,
1.2M images, 1000 classes) and adapt it to our small task (7 emotions). The
network already knows how to detect edges, shapes and textures, which is useful
for faces too, so we reuse that knowledge instead of training from scratch.
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

import config


def build_model(
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Build a MobileNetV2 whose classifier head is replaced for `num_classes`.

    Args:
        num_classes: number of output emotions (7).
        pretrained: if True, load ImageNet weights (the transfer-learning part).
        freeze_backbone: if True, freeze the feature extractor so only the new
            head trains (used for the warmup phase).
        dropout: dropout probability before the final linear layer (regularization).
    """
    # 1) Load MobileNetV2. With pretrained=True it comes with ImageNet weights.
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    # 2) Optionally freeze the "backbone" (the convolutional feature extractor).
    #    requires_grad=False means these weights will NOT be updated during training.
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    # 3) Replace the classifier "head".
    #    The original MobileNetV2 head outputs 1000 classes (ImageNet). We need 7.
    #    model.classifier is Sequential(Dropout, Linear(1280, 1000)); we read the
    #    input size (1280) and build a fresh head: Dropout -> Linear(1280, 7).
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),                       # randomly zero 30% of features (anti-overfit)
        nn.Linear(in_features, num_classes),       # maps features -> 7 emotion scores
    )

    # 4) The new head is randomly initialized and must always be trainable,
    #    even when the backbone is frozen.
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze (False) or unfreeze (True) the feature extractor.

    Used to switch from the warmup phase (backbone frozen) to the fine-tuning
    phase (backbone trainable). The classifier head is left untouched.
    """
    for param in model.features.parameters():
        param.requires_grad = trainable


# Quick self-check: a random batch of 2 images should give output shape (2, 7).
if __name__ == "__main__":
    import torch

    m = build_model(pretrained=False)
    out = m(torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE))
    print("output shape:", tuple(out.shape))  # expect (2, 7)
