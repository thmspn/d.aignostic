import pandas as pd
import pytest
from PIL import Image

from daignostic.labels import FINDINGS
from daignostic.preprocess import (CHEXPERT_LABELS, chexpert_table, copy_dataset, prepare_chexpert,
                                   prepare_dataset, resize_one)


def make_src(tmp_path):
    src = tmp_path / "src"
    folder = src / "images_001" / "images"
    folder.mkdir(parents=True)
    for i in range(3):
        Image.new("RGBA", (300, 200), (i * 50, 0, 0, 255)).save(folder / f"{i}.png")
    for name in ["Data_Entry_2017.csv", "train_val_list.txt", "test_list.txt"]:
        (src / name).write_text("x")
    return src


def test_resize_one_size_and_mode(tmp_path):
    src = make_src(tmp_path) / "images_001" / "images" / "0.png"
    dst = tmp_path / "out.png"
    assert resize_one(src, dst, 64) is True
    with Image.open(dst) as img:
        assert img.size == (64, 64) and img.mode == "L"


def test_resize_one_skips_existing(tmp_path):
    src = make_src(tmp_path) / "images_001" / "images" / "0.png"
    dst = tmp_path / "out.png"
    resize_one(src, dst, 64)
    assert resize_one(src, dst, 64) is False


def test_prepare_dataset_layout_and_resume(tmp_path):
    src = make_src(tmp_path)
    dst = tmp_path / "small"
    assert prepare_dataset(src, dst, size=32, workers=1) == 3
    assert sorted(p.name for p in (dst / "images").iterdir()) == ["0.png", "1.png", "2.png"]
    assert (dst / "Data_Entry_2017.csv").exists()
    assert prepare_dataset(src, dst, size=32, workers=1) == 0   # rerun: nothing to do

def test_copy_dataset_copies_and_resumes(tmp_path):
    src = make_src(tmp_path)
    dst = tmp_path / "local"
    assert copy_dataset(src, dst, threads=4) == 3
    assert sorted(p.name for p in (dst / "images").iterdir()) == ["0.png", "1.png", "2.png"]
    original = (src / "images_001" / "images" / "1.png").read_bytes()
    assert (dst / "images" / "1.png").read_bytes() == original
    assert (dst / "test_list.txt").exists()
    assert copy_dataset(src, dst, threads=4) == 0     # rerun: nothing left to copy


def test_chexpert_table_is_frontal_only_with_our_seven_targets(fake_chexpert):
    table = chexpert_table(fake_chexpert / "train.csv")
    assert len(table) == 5                                      # 5 lateral views dropped
    assert table["Image Index"][0] == "cx_patient00001_study1_view1_frontal.png"
    assert table["Patient ID"][0] == "cx_patient00001"
    row = table.loc[0, FINDINGS]
    assert row["Pleural effusion"] == 1 and row["Pneumonia"] == -1
    assert row["Pneumothorax"] == 0 and row["Cardiomegaly"] == 0        # a 0 and a blank


def test_chexpert_table_refuses_duplicate_names(fake_chexpert):
    raw = pd.read_csv(fake_chexpert / "train.csv")
    pd.concat([raw, raw]).to_csv(fake_chexpert / "train.csv", index=False)
    with pytest.raises(ValueError):
        chexpert_table(fake_chexpert / "train.csv")


@pytest.mark.parametrize("workers", [1, 2])
def test_prepare_chexpert_then_copy(fake_chexpert, tmp_path, workers):
    small, local = tmp_path / "small", tmp_path / "local"
    assert prepare_chexpert(fake_chexpert, small, size=16, workers=workers) == 5
    assert prepare_chexpert(fake_chexpert, small, size=16, workers=workers) == 0     # rerun resumes
    labels = pd.read_csv(small / CHEXPERT_LABELS)
    assert set(labels["Image Index"]) == {p.name for p in (small / "images").iterdir()}
    with Image.open(small / "images" / labels["Image Index"][0]) as img:
        assert img.size == (16, 16) and img.mode == "L"
    assert copy_dataset(small, local, threads=2, metadata=[CHEXPERT_LABELS]) == 5
    assert (local / CHEXPERT_LABELS).exists()
