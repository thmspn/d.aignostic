"""Turn calibrated probabilities into statuses and the structured summary the chat reads."""

import numpy as np
import pandas as pd

from daignostic.labels import FINDINGS

SCHEMA_VERSION = "0.1"
DISCLAIMER = "Educational prototype. Not a diagnosis."
LIKELY_AT = 0.5


def low_threshold(probs, labels, sensitivity=0.95):
    """Highest threshold that keeps `sensitivity` of the positives at or above it."""
    positives = np.sort(np.asarray(probs, dtype=float)[np.asarray(labels, dtype=bool)])
    if len(positives) == 0:
        return 0.0
    k = int(np.floor((1 - sensitivity) * len(positives) + 1e-9))   # positives allowed below
    return float(positives[k])


def fit_bands(probs, labels, sensitivity=0.95, high=LIKELY_AT):
    return {name: {"low": low_threshold(probs[:, i], labels[:, i], sensitivity), "high": high}
            for i, name in enumerate(FINDINGS)}


def status_for(p, band):
    high = band["high"]
    low = min(band["low"], high)          # if low ends up above high, there is no "not sure" band
    if p >= high:
        return "likely"
    if p < low:
        return "unlikely"
    return "not sure"


def overall_status(statuses):
    if "likely" in statuses:
        return "findings_detected"
    if "not sure" in statuses:
        return "uncertain"
    return "none_of_seven_detected"


def build_summary(probs, bands, model_info, heatmap_regions=None):
    """The structured summary from SPEC section 9. The chat sees only this."""
    findings = []
    for i, name in enumerate(FINDINGS):
        p = float(probs[i])
        findings.append({"name": name, "probability": round(p, 3),
                         "status": status_for(p, bands[name]),
                         "heatmap_region": (heatmap_regions or {}).get(name)})
    return {"schema_version": SCHEMA_VERSION,
            "overall": {"status": overall_status([f["status"] for f in findings])},
            "findings": findings,
            "model_info": model_info,
            "disclaimer": DISCLAIMER}


def band_report(probs, labels, bands):
    """Per finding: share of images in each status, sensitivity, and precision of 'likely'."""
    rows = []
    for i, name in enumerate(FINDINGS):
        y = labels[:, i].astype(bool)
        status = np.array([status_for(p, bands[name]) for p in probs[:, i]])
        likely = status == "likely"
        rows.append({"finding": name, "low": bands[name]["low"],
                     "unlikely": (status == "unlikely").mean(),
                     "not_sure": (status == "not sure").mean(),
                     "likely": likely.mean(),
                     "sensitivity": (status[y] != "unlikely").mean() if y.any() else float("nan"),
                     "precision_likely": y[likely].mean() if likely.any() else float("nan")})
    return pd.DataFrame(rows)


def overall_counts(probs, bands):
    counts = {}
    for row in probs:
        s = overall_status([status_for(float(p), bands[n]) for p, n in zip(row, FINDINGS)])
        counts[s] = counts.get(s, 0) + 1
    return counts