"""Prepare VinDr-CXR's test set, our external exam:

    python -m daignostic.vindr C:/data/vindr_raw C:/data/vindr

Credentialed data: it stays on this computer. Never commit it, upload it or paste it anywhere.
Needs pydicom:  pip install -e ".[vindr]"
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from daignostic.labels import FINDINGS          # VinDr uses exactly these seven names

LABELS_FILE = "vindr_labels.csv"
SIZES = (320, 518)                              # DenseNets, RAD-DINO


def dicom_to_image(path):
    """Read a DICOM X-ray as an 8-bit grayscale image that looks like NIH's: bones white, air black."""
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    scan = pydicom.dcmread(path)
    pixels = apply_modality_lut(scan.pixel_array, scan)
    pixels = apply_voi_lut(pixels, scan).astype(np.float32)      # the brightness the hospital chose
    if scan.PhotometricInterpretation == "MONOCHROME1":          # stored as a negative
        pixels = pixels.max() - pixels
    pixels -= pixels.min()
    peak = pixels.max()
    if peak == 0:
        raise ValueError(f"Blank image: {path}")
    return Image.fromarray((pixels / peak * 255).round().astype(np.uint8))


def convert_one(src, dst_root, sizes=SIZES):
    """Write one square PNG per size. Returns False if they all exist already."""
    targets = {size: Path(dst_root) / str(size) / f"{Path(src).stem}.png" for size in sizes}
    if all(t.exists() for t in targets.values()):
        return False                                             # makes reruns resume
    image = dicom_to_image(src)
    for size, dst in targets.items():
        tmp = dst.with_name(dst.name + ".tmp")
        image.resize((size, size), Image.Resampling.BILINEAR).save(tmp, format="PNG", compress_level=1)
        tmp.replace(dst)
    return True


def vindr_table(csv_path):
    """image_labels_test.csv -> image name plus our 7 findings as 0/1."""
    raw = pd.read_csv(csv_path)
    missing = [c for c in ["image_id", *FINDINGS] if c not in raw.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}. The file has: {list(raw.columns)}")
    table = raw[FINDINGS].astype(int)
    if not table.isin([0, 1]).all().all() or raw["image_id"].duplicated().any():
        raise ValueError("Expected one row per image with 0/1 labels")
    table.insert(0, "Image Index", raw["image_id"] + ".png")
    return table


def check_private(folder):
    """Refuse places that could upload the data by accident."""
    folder = Path(folder).resolve()
    if any("onedrive" in part.lower() for part in folder.parts):
        raise ValueError(f"{folder} is inside OneDrive, which would upload the data")
    if any((parent / ".git").exists() for parent in [folder, *folder.parents]):
        raise ValueError(f"{folder} is inside a Git repo; keep VinDr outside it")


def prepare_vindr(src_root, dst_root, sizes=SIZES, workers=4):
    """Convert every test DICOM and write the labels. Returns how many images were converted."""
    src_root, dst_root = Path(src_root), Path(dst_root)
    check_private(src_root)
    check_private(dst_root)
    csvs = list(src_root.rglob("image_labels_test.csv"))
    if len(csvs) != 1:
        raise ValueError(f"Expected one image_labels_test.csv under {src_root}, found {len(csvs)}")
    table = vindr_table(csvs[0])

    scans = {p.stem: p for p in src_root.rglob("*.dicom")}
    wanted = [Path(name).stem for name in table["Image Index"]]
    absent = [name for name in wanted if name not in scans]
    if absent:
        raise ValueError(f"{len(absent)} of {len(wanted)} images are missing. Is the download finished?")

    for size in sizes:
        (dst_root / str(size)).mkdir(parents=True, exist_ok=True)
    convert = partial(convert_one, dst_root=dst_root, sizes=sizes)
    sources = [scans[name] for name in wanted]
    if workers == 1:
        written = sum(map(convert, sources))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            written = sum(pool.map(convert, sources, chunksize=8))
    table.to_csv(dst_root / LABELS_FILE, index=False)            # last: its presence means "complete"
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print("converted:", prepare_vindr(args.src, args.dst, workers=args.workers))
    table = pd.read_csv(Path(args.dst) / LABELS_FILE)
    print("images:", len(table))
    print(table[FINDINGS].sum().to_string())


if __name__ == "__main__":
    main()
