import json

import numpy as np

from daignostic.labels import FINDINGS
from daignostic.summary import band_report, build_summary, fit_bands, overall_status, status_for


def labels_with(positives_per_finding, n=10):
    labels = np.zeros((n, 7))
    for i, count in enumerate(positives_per_finding):
        labels[:count, i] = 1
    return labels


def test_fit_bands_uses_k_times_prevalence():
    bands = fit_bands(labels_with([2, 1, 0, 0, 0, 0, 0]), k=2)
    assert bands["Cardiomegaly"]["prevalence"] == 0.2
    assert bands["Cardiomegaly"]["low"] == 0.4
    assert bands["Pneumothorax"]["low"] == 0.2


def test_low_capped_at_high_and_no_positives_never_possible():
    bands = fit_bands(labels_with([4, 0, 0, 0, 0, 0, 0]), k=5)
    assert bands["Cardiomegaly"]["low"] == 0.5            # 5 * 0.4 = 2.0, capped
    assert status_for(0.4, bands["Pneumothorax"]) == "unlikely"


def test_status_boundaries():
    band = {"prevalence": 0.05, "low": 0.1, "high": 0.5}
    assert status_for(0.5, band) == "likely"
    assert status_for(0.1, band) == "possible"
    assert status_for(0.09, band) == "unlikely"


def test_overall_status_rules():
    assert overall_status(["unlikely", "likely", "possible"]) == "findings_detected"
    assert overall_status(["unlikely", "possible"]) == "possible_findings"
    assert overall_status(["unlikely"] * 7) == "none_of_seven_detected"


def test_summary_reports_times_usual_rate():
    bands = fit_bands(labels_with([1] * 7))                # prevalence 0.1, low 0.2
    probs = np.array([0.3, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    first = build_summary(probs, bands, {})["findings"][0]
    assert first["status"] == "possible"
    assert first["times_usual_rate"] == 3.0


def test_summary_shape_and_never_says_normal():
    bands = fit_bands(labels_with([1] * 7))
    summary = build_summary(np.full(7, 0.02), bands, {"architecture": "DenseNet-121"})
    assert summary["overall"]["status"] == "none_of_seven_detected"
    assert [f["name"] for f in summary["findings"]] == FINDINGS
    text = json.dumps(summary).lower()
    assert "normal" not in text and "healthy" not in text


def test_band_report_shares_add_up_to_one():
    rng = np.random.default_rng(0)
    labels = (rng.random((500, 7)) < 0.1).astype(float)
    report = band_report(rng.random((500, 7)), labels, fit_bands(labels))
    assert np.allclose(report["unlikely"] + report["possible"] + report["likely"], 1.0)
    assert (report["possible"] > 0).all()
