import pandas as pd
import pytest
from PIL import Image

LABELS = ["No Finding", "Effusion", "Cardiomegaly|Mass", "Atelectasis"]


@pytest.fixture
def fake_nih(tmp_path):
    root = tmp_path / "nih"
    (root / "images").mkdir(parents=True)
    rows, train_val, test = [], [], []
    for i in range(24):
        name = f"{i:03d}.png"
        patient = i // 2 + 1                       # 12 patients, 2 images each
        Image.new("L", (40, 40), color=10 * i).save(root / "images" / name)
        rows.append({"Image Index": name, "Finding Labels": LABELS[i % 4], "Patient ID": patient})
        (test if patient > 10 else train_val).append(name)
    pd.DataFrame(rows).to_csv(root / "Data_Entry_2017.csv", index=False)
    (root / "train_val_list.txt").write_text("\n".join(train_val))
    (root / "test_list.txt").write_text("\n".join(test))
    return root


@pytest.fixture
def fake_chexpert(tmp_path):
    """5 patients: a frontal and a lateral view each. Same columns and path style as the real train.csv."""
    root = tmp_path / "chexpert"
    findings = ["Cardiomegaly", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
                "Pneumothorax", "Pleural Effusion", "Lung Lesion"]
    rows = []
    for i in range(1, 6):
        folder = root / "train" / f"patient{i:05d}" / "study1"
        folder.mkdir(parents=True)
        for view, kind in [("view1_frontal", "Frontal"), ("view2_lateral", "Lateral")]:
            Image.new("L", (39, 32), color=40 * i).save(folder / f"{view}.jpg")
            row = {"Path": f"CheXpert-v1.0-small/train/patient{i:05d}/study1/{view}.jpg",
                   "Frontal/Lateral": kind, **dict.fromkeys(findings)}
            rows.append({**row, "Pleural Effusion": 1.0, "Edema": 1.0,
                         "Pneumonia": -1.0, "Pneumothorax": 0.0})
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
    return root
