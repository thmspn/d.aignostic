from PIL import Image

from daignostic.preprocess import prepare_dataset, resize_one
from daignostic.preprocess import copy_dataset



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