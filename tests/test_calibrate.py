import numpy as np
import pytest

from daignostic.calibrate import (apply_calibrator, ece, fit_calibrator, fit_scaling,
                                  sigmoid, to_logits)


def test_to_logits_undoes_sigmoid():
    z = np.array([-3.0, 0.0, 2.5])
    assert np.allclose(to_logits(sigmoid(z)), z)


def test_ece_examples():
    assert ece([0.0, 1.0, 1.0, 0.0], [0, 1, 1, 0]) == 0.0
    assert ece([0.5] * 4, [1, 0, 1, 0]) == 0.0
    assert ece([0.9] * 4, [1, 0, 1, 0]) == pytest.approx(0.4)


def test_fit_scaling_recovers_known_parameters():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20_000)
    y = rng.random(20_000) < sigmoid(0.5 * z - 1.0)
    a, b = fit_scaling(z, y)
    assert a == pytest.approx(0.5, abs=0.05)
    assert b == pytest.approx(-1.0, abs=0.1)


def test_temperature_keeps_bias_zero():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 1_000)
    y = rng.random(1_000) < sigmoid(z)
    assert fit_scaling(z, y, fit_bias=False)[1] == 0.0


def test_calibration_fixes_inflated_probabilities():
    rng = np.random.default_rng(2)
    true_logits = rng.normal(-2, 1.5, (5_000, 7))
    labels = (rng.random((5_000, 7)) < sigmoid(true_logits)).astype(float)
    inflated = sigmoid(true_logits + 3.0)               # like pos_weight's shift
    calibrated = apply_calibrator(inflated, fit_calibrator(inflated, labels))
    assert ece(calibrated[:, 0], labels[:, 0]) < ece(inflated[:, 0], labels[:, 0]) / 3


def test_identity_calibrator_changes_nothing():
    from daignostic.labels import FINDINGS
    probs = np.full((3, 7), 0.3)
    same = apply_calibrator(probs, {name: (1.0, 0.0) for name in FINDINGS})
    assert np.allclose(same, probs)


def test_calibration_refuses_a_single_class():
    with pytest.raises(ValueError):
        fit_scaling(np.array([0.1, 0.2, 0.3]), np.zeros(3))
