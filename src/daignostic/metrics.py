"""AUROC, patient-level bootstrap intervals, and model comparison. Needs only numpy."""

import numpy as np

from daignostic.labels import FINDINGS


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


def macro(aucs):
    """Mean over the findings that could be scored (NaN if none could)."""
    values = [v for v in aucs.values() if v == v]
    return round(sum(values) / len(values), 5) if values else float("nan")


def _patient_members(groups):
    """List of image indices per patient."""
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inverse))[:-1])


def bootstrap_auroc_ci(labels, scores, groups, n_boot=1000, seed=0):
    """95% CI for AUROC, resampling PATIENTS (a patient's images stay together)."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    members = _patient_members(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[g] for g in picked])
        values.append(auroc(labels[idx], scores[idx]))
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def compare_models(labels, probs_a, probs_b, groups, n_boot=1000, seed=0):
    """Is model B better than model A? Paired bootstrap of the macro AUROC difference (B - A).

    Both models are scored on the SAME resampled patients each round, so shared luck cancels.
    Trust an improvement only if the whole interval is above 0.
    """
    labels = np.asarray(labels)
    members = _patient_members(groups)
    rng = np.random.default_rng(seed)

    def score(probs, idx):
        return np.nanmean([auroc(labels[idx, i], probs[idx, i]) for i in range(labels.shape[1])])

    everyone = np.arange(len(labels))
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        diffs.append(score(probs_b, idx) - score(probs_a, idx))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(score(probs_b, everyone) - score(probs_a, everyone)),
            "low": float(low), "high": float(high)}
