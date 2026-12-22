"""Turn calibrated probabilities into statuses and the structured summary the chat reads."""

import numpy as np
import pandas as pd

from daignostic.labels import FINDINGS

SCHEMA_VERSION = "0.1"
DISCLAIMER = "Educational prototype. Not a diagnosis."
LIKELY_AT = 0.5
DEFAULT_K = 2.0


def fit_bands(labels, k=DEFAULT_K, high=LIKELY_AT):
    """'possible' starts at k times each finding's prevalence (capped at `high`).

    Fit on the same data the calibrator was fit on, so prevalence matches its probabilities.
    """
    prevalence = np.asarray(labels, dtype=float).mean(axis=0)
    bands = {}
    for i, name in enumerate(FINDINGS):
        low = k * prevalence[i] if prevalence[i] > 0 else high   # no positives: never "possible"
        bands[name] = {"prevalence": float(prevalence[i]), "low": float(min(low, high)),
                       "high": high}
    return bands


def status_for(p, band):
    if p >= band["high"]:
        return "likely"
    if p >= band["low"]:
        return "possible"
    return "unlikely"


def overall_status(statuses):
    if "likely" in statuses:
        return "findings_detected"
    if "possible" in statuses:
        return "possible_findings"
    return "none_of_seven_detected"

def build_summary(probs, bands, model_info, heatmap_regions=None):
    """The structured summary from SPEC section 9. The chat sees only this."""
    findings = []
    for i, name in enumerate(FINDINGS):
        p = float(probs[i])
        band = bands[name]
        findings.append({"name": name, "probability": round(p, 3),
                         "status": status_for(p, band),
                         "usual_rate": round(band["prevalence"], 3),
                         "times_usual_rate": round(p / band["prevalence"], 1)
                                             if band["prevalence"] > 0 else None,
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
                     "possible": (status == "possible").mean(),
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
