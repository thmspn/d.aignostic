"""Resize every image once, so training doesn't decode 1024x1024 PNGs each epoch."""

import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from daignostic.dataset import index_images

METADATA_FILES = ["Data_Entry_2017.csv", "train_val_list.txt", "test_list.txt"]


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
    sizes = [size] * len(srcs)
    if workers == 1:
        return sum(map(resize_one, srcs, dsts, sizes))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(resize_one, srcs, dsts, sizes, chunksize=64))