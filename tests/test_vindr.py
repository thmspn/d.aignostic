import numpy as np
import pandas as pd
import pytest
from PIL import Image

from daignostic.dataset import CheXpertDataset, get_transform, index_images
from daignostic.labels import FINDINGS
from daignostic.vindr import LABELS_FILE, check_private, dicom_to_image, prepare_vindr, vindr_table

pydicom = pytest.importorskip("pydicom")


def write_dicom(path, pixels, photometric="MONOCHROME2", window=None):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    scan = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    scan.SOPClassUID, scan.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    scan.Rows, scan.Columns = pixels.shape
    scan.SamplesPerPixel, scan.PixelRepresentation = 1, 0
    scan.BitsAllocated, scan.BitsStored, scan.HighBit = 16, 12, 11
    scan.PhotometricInterpretation = photometric
    if window:
        scan.WindowCenter, scan.WindowWidth = window
    scan.PixelData = pixels.astype(np.uint16).tobytes()
    scan.save_as(path, enforce_file_format=True)


def ramp():
    """Dark on the left, bright on the right, 12-bit like a real X-ray."""
    return np.tile(np.linspace(0, 4095, 60), (40, 1)).round()


@pytest.fixture
def fake_vindr(tmp_path):
    root = tmp_path / "raw"
    (root / "test").mkdir(parents=True)
    (root / "annotations").mkdir()
    rows = []
    for i in range(3):
        write_dicom(root / "test" / f"scan{i}.dicom", ramp())
        rows.append({"image_id": f"scan{i}", "Edema": 0, **{f: int(i == 1) for f in FINDINGS}})
    pd.DataFrame(rows).to_csv(root / "annotations" / "image_labels_test.csv", index=False)
    return root


def test_dicom_becomes_8_bit(tmp_path):
    write_dicom(tmp_path / "a.dicom", ramp())
    image = np.asarray(dicom_to_image(tmp_path / "a.dicom"))
    assert image.dtype == np.uint8 and image[0, 0] == 0 and image[0, -1] == 255


def test_negative_scan_is_flipped(tmp_path):
    """The same body stored as a negative must give the same picture."""
    write_dicom(tmp_path / "a.dicom", ramp())
    write_dicom(tmp_path / "b.dicom", 4095 - ramp(), photometric="MONOCHROME1")
    a, b = (np.asarray(dicom_to_image(tmp_path / f"{n}.dicom")).astype(int) for n in "ab")
    assert abs(a - b).max() <= 1


def test_window_is_applied(tmp_path):
    write_dicom(tmp_path / "a.dicom", ramp(), window=(1000, 1000))
    image = np.asarray(dicom_to_image(tmp_path / "a.dicom"))
    assert (image[:, 30:] == 255).all()              # everything above the window is plain white


def test_prepare_then_load(fake_vindr, tmp_path):
    out = tmp_path / "out"
    assert prepare_vindr(fake_vindr, out, workers=1) == 3
    assert prepare_vindr(fake_vindr, out, workers=1) == 0          # a rerun has nothing to do
    assert Image.open(out / "518" / "scan0.png").size == (518, 518)
    dataset = CheXpertDataset(pd.read_csv(out / LABELS_FILE), index_images(out / "320"), get_transform(320))
    image, target = dataset[1]
    assert image.shape == (3, 320, 320) and target.tolist() == [1.0] * 7


def test_unfinished_download_is_refused(fake_vindr, tmp_path):
    (fake_vindr / "test" / "scan2.dicom").unlink()
    with pytest.raises(ValueError, match="1 of 3 images are missing"):
        prepare_vindr(fake_vindr, tmp_path / "out", workers=1)


def test_unexpected_columns_are_refused(tmp_path):
    pd.DataFrame({"image_id": ["a"], "labels": ["Pneumonia"]}).to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(ValueError, match="Columns not found"):
        vindr_table(tmp_path / "x.csv")


def test_unsafe_folders_are_refused(tmp_path):
    with pytest.raises(ValueError, match="OneDrive"):
        check_private(tmp_path / "OneDrive - Personal" / "vindr")
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="Git repo"):
        check_private(tmp_path / "repo" / "data")
