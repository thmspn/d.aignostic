"""Resize every image once, so training doesn't decode full-size images each epoch."""

import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from daignostic.dataset import index_images
from daignostic.labels import FINDINGS, chexpert_row_to_vector

METADATA_FILES = ["Data_Entry_2017.csv", "train_val_list.txt", "test_list.txt"]
CHEXPERT_LABELS = "chexpert_labels.csv"
CHEXPERT_PREFIX = "CheXpert-v1.0-small/"


def resize_one(src, dst, size):
    """Save a grayscale size x size copy of src at dst. Returns False if dst exists."""
    dst = Path(dst)
    if dst.exists():
        return False                                # already done: makes reruns resume
    with Image.open(src) as img:
        small = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    tmp = dst.with_name(dst.name + ".tmp")
    small.save(tmp, format="PNG", compress_level=1)
    tmp.replace(dst)                                # atomic, like checkpoints
    return True


def resize_all(srcs, dsts, size, workers):
    """resize_one for every pair, in parallel. Returns how many images were written."""
    sizes = [size] * len(srcs)
    if workers == 1:
        return sum(map(resize_one, srcs, dsts, sizes))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(resize_one, srcs, dsts, sizes, chunksize=64))


def prepare_dataset(src_root, dst_root, size=256, workers=4):
    """Copy the metadata files and write resized images to dst_root/images/.

    Returns how many images were written (skipped ones don't count).
    """
    src_root, dst_root = Path(src_root), Path(dst_root)
    (dst_root / "images").mkdir(parents=True, exist_ok=True)
    for name in METADATA_FILES:
        shutil.copy(src_root / name, dst_root / name)

    paths = index_images(src_root)
    srcs = list(paths.values())
    dsts = [dst_root / "images" / name for name in paths]
    return resize_all(srcs, dsts, size, workers)


def chexpert_table(csv_path):
    """CheXpert's train.csv -> one row per FRONTAL image: names, patient, and our 7 targets.

    Targets are 1, 0 or -1 (uncertain, ignored by the loss). Patients get a cx_ prefix so they
    can never be confused with NIH's numeric patient IDs.
    """
    raw = pd.read_csv(csv_path)
    raw = raw[raw["Frontal/Lateral"] == "Frontal"]
    source = raw["Path"].str.removeprefix(CHEXPERT_PREFIX)
    # train/patient00001/study1/view1_frontal.jpg -> cx_patient00001_study1_view1_frontal.png
    flat = source.str.removeprefix("train/").str.replace("/", "_").str.removesuffix(".jpg")
    table = pd.DataFrame([chexpert_row_to_vector(row) for row in raw.to_dict("records")],
                         columns=FINDINGS)
    table.insert(0, "Source", source.to_numpy())
    table.insert(0, "Patient ID", ("cx_" + source.str.extract(r"(patient\d+)")[0]).to_numpy())
    table.insert(0, "Image Index", ("cx_" + flat + ".png").to_numpy())
    if table["Image Index"].duplicated().any() or table["Patient ID"].isna().any():
        raise ValueError("CheXpert paths did not give unique image names and patient IDs")
    return table


def prepare_chexpert(src_root, dst_root, size=320, workers=8):
    """Resize CheXpert's frontal training images and write their labels. Returns images written."""
    src_root, dst_root = Path(src_root), Path(dst_root)
    (dst_root / "images").mkdir(parents=True, exist_ok=True)
    table = chexpert_table(src_root / "train.csv")
    written = resize_all([src_root / s for s in table["Source"]],
                         [dst_root / "images" / name for name in table["Image Index"]],
                         size, workers)
    table.drop(columns="Source").to_csv(dst_root / CHEXPERT_LABELS, index=False)
    return written

def copy_dataset(src_root, dst_root, threads=32, metadata=METADATA_FILES):
    """Copy the metadata files and all images to dst_root (for example local disk), in parallel.

    Skips images already copied, so a rerun only finishes the rest.
    Returns how many images were copied.
    """
    src_root, dst_root = Path(src_root), Path(dst_root)
    (dst_root / "images").mkdir(parents=True, exist_ok=True)
    for name in metadata:
        shutil.copyfile(src_root / name, dst_root / name)
    paths = index_images(src_root)

    def copy_one(item):
        name, src = item
        dst = dst_root / "images" / name
        if dst.exists():
            return False
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)                 # never leave a half-copied file
        return True

    with ThreadPoolExecutor(max_workers=threads) as pool:
        return sum(pool.map(copy_one, paths.items()))
