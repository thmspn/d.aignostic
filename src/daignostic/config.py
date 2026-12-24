"""Training configuration, loaded from a JSON file."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    seed: int = 0                      # weight init, shuffling, augmentation
    split_seed: int = 0                # train/val patients. Keep at 0 so every run shares one val set
    arch: str = "densenet121"          # or "rad-dino"
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-4
    val_fraction: float = 0.1
    image_size: int = 224
    pretrained: bool = True
    num_workers: int = 0
    augment: bool = False              # small random rotation/shift/zoom/brightness (training only)
    amp: bool = False                  # mixed precision, GPU only
    schedule: str = "constant"         # or "cosine": short warm-up, then decay to 0
    weight_decay: float = 0.0
    pos_weight_power: float = 1.0      # 1 = full neg/pos weight, 0.5 = square root, 0 = none
    max_images: int | None = None      # cap per split, for quick debugging
    data_root: str = "data/nih"
    chexpert_root: str | None = None   # prepared CheXpert folder: extra TRAINING images only
    output_dir: str = "runs/debug"

    def __post_init__(self):
        if self.schedule not in ("constant", "cosine"):
            raise ValueError(f"Unknown schedule: {self.schedule!r}")
        if self.arch not in ("densenet121", "rad-dino"):
            raise ValueError(f"Unknown arch: {self.arch!r}")
        if self.arch == "rad-dino" and self.image_size % 14:
            raise ValueError("rad-dino needs an image_size that is a multiple of 14, such as 322 or 518")


def load_config(path):
    """Read a JSON file into a TrainConfig. Unknown keys raise TypeError."""
    return TrainConfig(**json.loads(Path(path).read_text()))


def save_config(config, path):
    Path(path).write_text(json.dumps(asdict(config), indent=2))
