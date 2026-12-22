"""Training and prediction helpers."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def compute_pos_weight(labels, power=1.0):
    """pos_weight for the loss: (#negatives / #positives) ** power, per finding.

    Compute from TRAINING labels only. Ignored entries (-1) count as neither.
    A finding with no positives is treated as having 1.
    """
    positives = (labels == 1).sum(dim=0).float().clamp(min=1)
    negatives = (labels == 0).sum(dim=0).float()
    return (negatives / positives) ** power


class MaskedBCEWithLogits(nn.Module):
    """BCEWithLogitsLoss that skips entries whose target is -1 (uncertain)."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits, targets):
        mask = (targets >= 0).float()
        losses = F.binary_cross_entropy_with_logits(
            logits.float(), targets.clamp(min=0), pos_weight=self.pos_weight, reduction="none")
        return (losses * mask).sum() / mask.sum().clamp(min=1)


def lr_factor(step, total_steps, schedule="constant", warmup=0.05):
    """Multiplier for the base learning rate. Depends only on the step, so resuming is exact."""
    if schedule == "constant":
        return 1.0
    warmup_steps = max(1, round(total_steps * warmup))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def train_one_epoch(model, loader, optimizer, loss_fn, device="cpu", scaler=None, set_lr=None):
    """One pass over the loader. Returns the mean loss per image.

    scaler: a torch GradScaler turns on mixed precision. set_lr(batch_index) runs before each step.
    """
    model.train()
    total_loss, n_images = 0.0, 0
    for i, (images, labels) in enumerate(loader):
        if set_lr is not None:
            set_lr(i)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=scaler is not None):
            logits = model(images)
        loss = loss_fn(logits.float(), labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss became {loss.item()} at batch {i}")
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * len(images)   # undo the per-batch mean
        n_images += len(images)
    return total_loss / n_images


@torch.no_grad()
def predict_probs(model, loader, device="cpu", amp=False):
    """Return (probabilities, labels) for the whole loader, as CPU tensors."""
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=amp):
            logits = model(images.to(device, non_blocking=True))
        all_probs.append(torch.sigmoid(logits.float()).cpu())
        all_labels.append(labels)
    return torch.cat(all_probs), torch.cat(all_labels)
