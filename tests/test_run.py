import json

import pytest
import torch
from PIL import Image

from daignostic.config import TrainConfig
from daignostic.dataset import get_transform
from daignostic.preprocess import CHEXPERT_LABELS, prepare_chexpert
from daignostic.run import build_frames, build_loaders, run_training, trim_log

def config_for(root, tmp_path, **changes):
    settings = dict(epochs=2, batch_size=4, image_size=32, pretrained=False,
                    val_fraction=0.2, data_root=str(root), output_dir=str(tmp_path / "run"))
    settings.update(changes)
    return TrainConfig(**settings)


def logged_epochs(out):
    lines = (out / "log.jsonl").read_text().splitlines()
    return [json.loads(line)["epoch"] for line in lines]


def test_transform_size():
    assert get_transform(32)(Image.new("RGB", (40, 40))).shape == (3, 32, 32)


def test_run_writes_log_and_checkpoint(fake_nih, tmp_path):
    out = run_training(config_for(fake_nih, tmp_path))
    assert logged_epochs(out) == [1, 2]
    assert (out / "last.pt").exists() and (out / "config.json").exists()


def test_resume_adds_only_missing_epochs(fake_nih, tmp_path):
    run_training(config_for(fake_nih, tmp_path, epochs=1))
    out = run_training(config_for(fake_nih, tmp_path, epochs=2))
    assert logged_epochs(out) == [1, 2]


def test_different_config_same_folder_raises(fake_nih, tmp_path):
    run_training(config_for(fake_nih, tmp_path, epochs=1))
    with pytest.raises(ValueError):
        run_training(config_for(fake_nih, tmp_path, lr=0.5))

def test_resume_drops_log_lines_the_checkpoint_never_saved(fake_nih, tmp_path):
    out = run_training(config_for(fake_nih, tmp_path, epochs=2))
    with open(out / "log.jsonl", "a") as f:       # epoch 3 logged, then cut off
        f.write('{"epoch": 3, "train_loss": 9, "val_loss": 9}\n')
    run_training(config_for(fake_nih, tmp_path, epochs=3))
    assert logged_epochs(out) == [1, 2, 3]


def test_trim_log_skips_half_written_line(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text('{"epoch": 1}\n{"epoch": 2}\n{"epo')
    trim_log(log, 1)
    assert log.read_text() == '{"epoch": 1}\n'

def test_run_saves_weights_each_epoch_and_times(fake_nih, tmp_path):
    out = run_training(config_for(fake_nih, tmp_path))
    assert (out / "weights_epoch01.pt").exists() and (out / "weights_epoch02.pt").exists()
    first = json.loads((out / "log.jsonl").read_text().splitlines()[0])
    assert first["seconds"] >= 0


def test_changing_seed_keeps_the_same_validation_patients(fake_nih, tmp_path):
    val = [set(build_frames(config_for(fake_nih, tmp_path, seed=s))[2]["Patient ID"]) for s in range(3)]
    assert val[0] == val[1] == val[2]


@pytest.mark.parametrize("extra", [{}, {"schedule": "cosine", "augment": True, "weight_decay": 0.01}])
def test_resumed_run_equals_uninterrupted_run(fake_nih, tmp_path, monkeypatch, extra):
    full = run_training(config_for(fake_nih, tmp_path, output_dir=str(tmp_path / "full"), **extra))
    config = config_for(fake_nih, tmp_path, output_dir=str(tmp_path / "cut"), **extra)

    import daignostic.run as run
    real, calls = run.train_one_epoch, []

    def cut_off_in_second_epoch(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(run, "train_one_epoch", cut_off_in_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        run_training(config)
    monkeypatch.setattr(run, "train_one_epoch", real)
    cut = run_training(config)

    a, b = (torch.load(d / "weights_epoch02.pt") for d in (full, cut))
    assert all(torch.equal(a[key], b[key]) for key in a)


def test_log_records_validation_auroc(fake_nih, tmp_path):
    out = run_training(config_for(fake_nih, tmp_path, epochs=1))
    record = json.loads((out / "log.jsonl").read_text())
    assert "val_macro_auroc" in record and len(record["val_auroc"]) == 7


def test_old_config_files_still_load(tmp_path):
    from daignostic.config import load_config
    path = tmp_path / "old.json"
    path.write_text('{"seed": 0, "epochs": 10}')
    config = load_config(path)
    assert (config.split_seed, config.augment, config.amp, config.pos_weight_power) == (0, False, False, 1.0)


@pytest.fixture
def prepared_chexpert(fake_chexpert, tmp_path):
    prepare_chexpert(fake_chexpert, tmp_path / "cx", size=32, workers=1)
    return tmp_path / "cx"


def test_chexpert_adds_training_images_and_leaves_validation_alone(fake_nih, prepared_chexpert, tmp_path):
    train, val, labels = build_loaders(config_for(fake_nih, tmp_path))
    train2, val2, labels2 = build_loaders(config_for(fake_nih, tmp_path,
                                                     chexpert_root=str(prepared_chexpert)))
    assert len(train2.dataset) == len(train.dataset) + 5
    assert val2.dataset.paths == val.dataset.paths
    assert len(labels2) == len(train2.dataset)
    assert (labels2 == -1).sum() == 5 and (labels == -1).sum() == 0
    assert all(torch.equal(train2.dataset[i][1], labels2[i]) for i in range(len(labels2)))


def test_training_on_both_datasets_runs_end_to_end(fake_nih, prepared_chexpert, tmp_path):
    out = run_training(config_for(fake_nih, tmp_path, epochs=1, pos_weight_power=0.0,
                                  chexpert_root=str(prepared_chexpert)))
    record = json.loads((out / "log.jsonl").read_text())
    assert record["train_loss"] == record["train_loss"] and (out / "last.pt").exists()


def test_bad_chexpert_label_is_refused(fake_nih, prepared_chexpert, tmp_path):
    path = prepared_chexpert / CHEXPERT_LABELS
    path.write_text(path.read_text().replace("-1.0", "7.0"))
    with pytest.raises(ValueError):
        build_loaders(config_for(fake_nih, tmp_path, chexpert_root=str(prepared_chexpert)))
