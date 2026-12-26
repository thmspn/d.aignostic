"""Grad-CAM heatmaps for the DenseNet: which areas pushed one finding's score up?

A heatmap shows where the model looked. It does not show that the prediction is right.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def grad_cam(model, image, finding_index):
    """image: one transformed X-ray, shape (3, H, W). Returns (heatmap, probability).

    The heatmap is a small grid (10x10 at 320 px) of values >= 0. It is NOT scaled to 0-1,
    so an all-zero grid means "nothing pushed this score up".
    """
    model.eval()
    with torch.no_grad():
        grid = F.relu(model.features(image.unsqueeze(0)))          # (1, 1024, 10, 10)
    with torch.enable_grad():
        grid.requires_grad_()                                      # gradients from here on only
        logit = model.classifier(grid.mean(dim=(2, 3)))[0, finding_index]
        gradient, = torch.autograd.grad(logit, grid)               # how much each detector matters
    weights = gradient.mean(dim=(2, 3), keepdim=True)              # one weight per detector
    heatmap = F.relu((weights * grid).sum(dim=1))[0]               # keep what pushed the score UP
    return heatmap.detach().cpu().numpy(), torch.sigmoid(logit).item()


def overlay(xray, heatmap, strength=0.6):
    """Tint the X-ray (PIL image) red where the heatmap is strong. Returns a PIL image.

    Colours are relative to THIS heatmap's own peak, so always show the probability beside it.
    """
    gray = np.asarray(xray.convert("L"), dtype=np.float32)
    peak = float(heatmap.max())
    scaled = heatmap / peak if peak > 0 else heatmap
    big = Image.fromarray(scaled.astype(np.float32)).resize(xray.size, Image.Resampling.BILINEAR)
    alpha = (strength * np.asarray(big))[..., None]
    red = np.array([255, 0, 0], dtype=np.float32)
    mixed = gray[..., None] * (1 - alpha) + red * alpha
    return Image.fromarray(mixed.round().clip(0, 255).astype(np.uint8))
