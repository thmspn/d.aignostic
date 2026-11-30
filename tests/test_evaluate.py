import math

import numpy as np

from daignostic.config import TrainConfig
from daignostic.evaluate import (auroc, bootstrap_auroc_ci, evaluate_epochs,
                                 make_val_loader, per_finding_auroc)
from daignostic.labels import FINDINGS
from daignostic.model import build_model
from daignostic.run import run_training


def test_auroc_perfect_and_reversed():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_auroc_hand_example():
    # pairs: 0.9>0.8 yes, 0.9>0.1 yes, 0.3>0.8 no, 0.3>0.1 yes -> 3/4
    assert auroc([1, 0, 1, 0], [0.9, 0.8, 0.3, 0.1]) == 0.75


def test_auroc_ties_count_half():
    assert auroc([1, 0], [0.5, 0.5]) == 0.5
    assert auroc([1, 1, 0, 0], [0.3, 0.3, 0.3, 0.3]) == 0.5


def test_auroc_needs_both_classes():
    assert math.isnan(auroc([0, 0, 0], [0.1, 0.5, 0.9]))


def test_per_finding_auroc_keys_and_missing_positives():
    labels = np.zeros((4, 7))
    labels[2:, 0] = 1                      # finding 0: 2 positives; others: none
    probs = labels * 0.9 + 0.05
    aucs = per_finding_auroc(probs, labels)
    assert list(aucs) == FINDINGS
    assert aucs["Cardiomegaly"] == 1.0
    assert math.isnan(aucs["Pneumonia"])


def test_bootstrap_ci_brackets_estimate_and_is_repeatable():
    rng = np.random.default_rng(0)
    labels = rng.random(400) < 0.3
    scores = labels + rng.normal(0, 1, 400)        # informative but noisy
    groups = np.arange(400) // 2                   # 200 patients, 2 images each
    estimate = auroc(labels, scores)
    low, high = bootstrap_auroc_ci(labels, scores, groups, n_boot=200, seed=0)
    assert low < estimate < high
    assert (low, high) == bootstrap_auroc_ci(labels, scores, groups, n_boot=200, seed=0)


def test_evaluate_epochs_end_to_end(fake_nih, tmp_path):
    config = TrainConfig(epochs=2, batch_size=4, image_size=32, pretrained=False,
                         val_fraction=0.2, data_root=str(fake_nih),
                         output_dir=str(tmp_path / "run"))
    out = run_training(config)
    loader, val_df = make_val_loader(config)
    table = evaluate_epochs(build_model(pretrained=False), out, [1, 2], loader, "cpu")
    assert list(table["epoch"]) == [1, 2]
    assert set(FINDINGS) | {"macro"} <= set(table.columns)
    assert len(val_df) == len(loader.dataset)