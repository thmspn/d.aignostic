import math

import pytest

from daignostic.labels import (CHEXPERT_TO_FINDING, FINDINGS, chexpert_row_to_vector,
                               nih_labels_to_vector)


def test_findings_are_seven_and_unique():
    assert len(FINDINGS) == 7
    assert len(set(FINDINGS)) == 7


def test_single_finding():
    assert nih_labels_to_vector("Cardiomegaly") == [1.0, 0, 0, 0, 0, 0, 0]


def test_effusion_name_is_mapped():
    v = nih_labels_to_vector("Effusion")
    assert v[FINDINGS.index("Pleural effusion")] == 1.0


def test_nodule_and_mass_merge():
    assert nih_labels_to_vector("Nodule|Mass") == nih_labels_to_vector("Mass")


def test_multi_label():
    assert sum(nih_labels_to_vector("Effusion|Atelectasis")) == 2.0


def test_no_finding_is_all_zero():
    assert nih_labels_to_vector("No Finding") == [0.0] * 7


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        nih_labels_to_vector("Effusoin")   # typo on purpose


def chexpert_row(**values):
    row = {column: math.nan for column in CHEXPERT_TO_FINDING}
    row.update({name.replace("_", " "): value for name, value in values.items()})
    return row


def test_chexpert_mapping_values():
    row = chexpert_row(Cardiomegaly=1.0, Pleural_Effusion=-1.0, Lung_Lesion=1.0,
                       Atelectasis=0.0, Edema=1.0)                          # Edema isn't ours
    assert chexpert_row_to_vector(row) == [1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]


def test_chexpert_covers_every_finding():
    assert set(CHEXPERT_TO_FINDING.values()) == set(FINDINGS)


def test_chexpert_bad_value_or_missing_column_raises():
    with pytest.raises(ValueError):
        chexpert_row_to_vector(chexpert_row(Cardiomegaly=2.0))
    with pytest.raises(KeyError):
        chexpert_row_to_vector({"Cardiomegaly": 1.0})
