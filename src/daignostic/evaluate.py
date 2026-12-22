"""Evaluation: AUROC per finding, per epoch, with patient-level bootstrap CIs."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from daignostic.calibrate import sigmoid, to_logits
from daignostic.dataset import ChestXrayDataset, get_transform
from daignostic.metrics import auroc, bootstrap_auroc_ci, compare_models, per_finding_auroc  # noqa: F401
from daignostic.run import build_frames
from daignostic.train import predict_probs


def make_val_loader(config, batch_size=64):
    """Validation loader in a fixed order, plus its DataFrame (for patient IDs)."""
    paths, _, val_df, _ = build_frames(config)
    dataset = ChestXrayDataset(val_df, paths, get_transform(config.image_size))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=config.num_workers)
    return loader, val_df


def predict_epoch(model, run_dir, epoch, loader, device):
    weights = Path(run_dir) / f"weights_epoch{epoch:02d}.pt"
    model.load_state_dict(torch.load(weights, map_location=device))
    probs, labels = predict_probs(model, loader, device)
    return probs.numpy(), labels.numpy()


def evaluate_epochs(model, run_dir, epochs, loader, device):
    """One row per epoch: AUROC per finding plus the macro average."""
    rows = []
    for epoch in epochs:
        probs, labels = predict_epoch(model, run_dir, epoch, loader, device)
        aucs = per_finding_auroc(probs, labels)
        rows.append({"epoch": epoch, **aucs, "macro": float(np.nanmean(list(aucs.values())))})
    return pd.DataFrame(rows)


def predict_average(model, run_dir, epochs, loader, device):
    """Average the raw scores (logits) of several saved epochs: a free ensemble."""
    logits = []
    for epoch in epochs:
        probs, labels = predict_epoch(model, run_dir, epoch, loader, device)
        logits.append(to_logits(probs))
    return sigmoid(np.mean(logits, axis=0)), labels
