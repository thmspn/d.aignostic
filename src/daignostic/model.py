"""Our models. Each takes a batch of images and returns one logit per finding."""

import torch.nn as nn
from torchvision import models

from daignostic.labels import FINDINGS


def build_model(pretrained=True, arch="densenet121"):
    if arch == "rad-dino":
        from daignostic.rad_dino import build_rad_dino      # only then is transformers needed
        return build_rad_dino(pretrained)
    if arch != "densenet121":
        raise ValueError(f"Unknown arch: {arch!r}")
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, len(FINDINGS))
    return model
