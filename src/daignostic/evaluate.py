"""Evaluation: AUROC per finding, per epoch, with patient-level bootstrap CIs."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from daignostic.dataset import ChestXrayDataset, get_transform
from daignostic.labels import FINDINGS
from daignostic.run import build_frames
from daignostic.train import predict_probs


def average_ranks(values):
    """1-based ranks; tied values share the average of their ranks."""
    _, inverse, counts = np.unique(np.asarray(values, dtype=float),
                                   return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    starts = ends - counts + 1
    return ((starts + ends) / 2)[inverse]


def auroc(labels, scores):
    """P(random positive scores above random negative); ties count half. NaN if one class is missing."""
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = average_ranks(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_finding_auroc(probs, labels):
    return {name: auroc(labels[:, i], probs[:, i]) for i, name in enumerate(FINDINGS)}


def bootstrap_auroc_ci(labels, scores, groups, n_boot=1000, seed=0):
    """95% CI for AUROC, resampling PATIENTS (a patient's images stay together)."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inverse))[:-1])   # image indices per patient
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[g] for g in picked])
        values.append(auroc(labels[idx], scores[idx]))
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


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