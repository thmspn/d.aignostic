"""Calibration: make predicted probabilities match observed frequencies."""

import numpy as np
import pandas as pd

from daignostic.labels import FINDINGS

EPS = 1e-7


def to_logits(probs):
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_scaling(logits, labels, fit_bias=True, steps=50):
    """Fit p = sigmoid(a * logit + b) with Newton's method.

    fit_bias=False keeps b = 0: that is temperature scaling, with T = 1 / a.
    """
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=float)
    if y.min() == y.max():
        raise ValueError("Calibration needs both positive and negative examples")
    X = np.column_stack([z, np.ones_like(z)]) if fit_bias else z[:, None]
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y)
        hess = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(w))
        w -= np.linalg.solve(hess, grad)
    return float(w[0]), float(w[1]) if fit_bias else 0.0


def fit_calibrator(probs, labels, fit_bias=True):
    """One (a, b) per finding."""
    logits = to_logits(probs)
    return {name: fit_scaling(logits[:, i], labels[:, i], fit_bias)
            for i, name in enumerate(FINDINGS)}


def apply_calibrator(probs, calibrator):
    logits = to_logits(probs)
    out = np.empty_like(logits)
    for i, name in enumerate(FINDINGS):
        a, b = calibrator[name]
        out[:, i] = sigmoid(a * logits[:, i] + b)
    return out


def ece(probs, labels, n_bins=15):
    """Expected calibration error with equal-width bins."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            total += in_bin.mean() * abs(probs[in_bin].mean() - labels[in_bin].mean())
    return float(total)


def reliability_table(probs, labels, n_bins=10):
    """Per bin: how many predictions, their average, and the true positive rate."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            rows.append({"count": int(in_bin.sum()), "mean_pred": probs[in_bin].mean(),
                         "frac_pos": labels[in_bin].mean()})
    return pd.DataFrame(rows)
