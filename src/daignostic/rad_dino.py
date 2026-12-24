"""RAD-DINO (a vision transformer pretrained on chest X-rays) with LoRA adapters and our 7 outputs.

Needs the `transformers` package. https://huggingface.co/microsoft/rad-dino (research use only)
Its pretraining saw all NIH and CheXpert images, without labels: see docs/SPEC.md before comparing scores.
"""

import torch
from torch import nn

from daignostic.dataset import IMAGENET_MEAN, IMAGENET_STD
from daignostic.labels import FINDINGS

NAME = "microsoft/rad-dino"
MEAN, STD = 0.5307, 0.2583          # the brightness scale RAD-DINO was trained with


class LoRALinear(nn.Module):
    """A frozen layer plus a small trainable correction: output = layer(x) + up(down(x)) * scale."""

    def __init__(self, layer, rank=16, alpha=16):
        super().__init__()
        self.layer = layer.requires_grad_(False)
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)      # the correction starts at 0: training starts from RAD-DINO itself
        self.scale = alpha / rank

    def forward(self, x):
        return self.layer(x) + self.up(self.down(x)) * self.scale


class RadDinoClassifier(nn.Module):
    def __init__(self, backbone, rank=16):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        adapted = 0
        for block in list(backbone.modules()):
            for query, value in (("query", "value"), ("q_proj", "v_proj")):    # name depends on the version
                if isinstance(getattr(block, query, None), nn.Linear):
                    setattr(block, query, LoRALinear(getattr(block, query), rank))
                    setattr(block, value, LoRALinear(getattr(block, value), rank))
                    adapted += 1
        if adapted != backbone.config.num_hidden_layers:
            raise RuntimeError(f"Adapted {adapted} layers, expected {backbone.config.num_hidden_layers}")
        size = backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(2 * size), nn.Linear(2 * size, len(FINDINGS)))
        # Our images arrive scaled for ImageNet; these undo that and apply RAD-DINO's scale
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.register_buffer("rescale", std / STD, persistent=False)
        self.register_buffer("shift", (mean - MEAN) / STD, persistent=False)

    def forward(self, images):
        tokens = self.backbone(pixel_values=images * self.rescale + self.shift).last_hidden_state
        # First token = summary of the whole image; the rest = one per 14x14 patch
        return self.head(torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1))


def build_rad_dino(pretrained=True, rank=16):
    """pretrained=False builds the same shape without downloading (for loading our own saved weights)."""
    from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model

    if not pretrained:
        return RadDinoClassifier(Dinov2Model(Dinov2Config(image_size=518)), rank)
    processor = AutoImageProcessor.from_pretrained(NAME)
    actual = [*processor.image_mean, *processor.image_std]
    if not torch.allclose(torch.tensor(actual), torch.tensor([MEAN] * 3 + [STD] * 3), atol=1e-3):
        raise RuntimeError(f"RAD-DINO's normalization is {actual}, not {MEAN} / {STD}")
    return RadDinoClassifier(Dinov2Model.from_pretrained(NAME), rank)
