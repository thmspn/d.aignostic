import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from daignostic.gradcam import grad_cam, overlay
from daignostic.model import build_model


class BrightSpotModel(nn.Module):
    """Finding 0 goes up with brightness, finding 1 goes down with it."""

    def __init__(self):
        super().__init__()
        self.features = nn.AvgPool2d(32)
        self.classifier = nn.Linear(3, 2, bias=False)
        self.classifier.weight = nn.Parameter(torch.tensor([[1.0] * 3, [-1.0] * 3]))


def bright_spot():
    image = torch.zeros(3, 320, 320)
    image[:, 64:96, 224:256] = 1.0                    # grid row 2, column 7
    return image


def test_heatmap_points_at_the_cause():
    heatmap, _ = grad_cam(BrightSpotModel(), bright_spot(), 0)
    assert np.unravel_index(heatmap.argmax(), heatmap.shape) == (2, 7)
    assert (heatmap > 0).sum() == 1


def test_evidence_against_a_finding_is_not_shown():
    heatmap, _ = grad_cam(BrightSpotModel(), bright_spot(), 1)
    assert heatmap.max() == 0


def test_densenet_grid_and_probability():
    model = build_model(pretrained=False).eval()
    image = torch.randn(3, 320, 320)
    heatmap, probability = grad_cam(model, image, 3)
    assert heatmap.shape == (10, 10) and heatmap.min() >= 0
    with torch.no_grad():
        expected = torch.sigmoid(model(image.unsqueeze(0)))[0, 3].item()
    assert probability == pytest.approx(expected, abs=1e-5)
    assert all(p.grad is None for p in model.parameters())      # leaves the model untouched


def test_overlay_tints_only_where_the_heatmap_is_strong():
    xray = Image.new("L", (100, 100), color=100)
    heatmap = np.zeros((10, 10), dtype=np.float32)
    assert (np.asarray(overlay(xray, heatmap)) == 100).all()    # empty map: X-ray unchanged
    heatmap[0, 0] = 5.0
    result = np.asarray(overlay(xray, heatmap))
    assert result.shape == (100, 100, 3)
    assert result[0, 0, 0] > 150 and result[0, 0, 1] < 100      # red corner
    assert (result[50:, 50:] == 100).all()                      # the rest is untouched
