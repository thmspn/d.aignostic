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