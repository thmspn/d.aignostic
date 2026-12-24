"""Train from a config file:  python -m daignostic.run path/to/config.json"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from daignostic.checkpoint import load_checkpoint, save_checkpoint, save_weights
from daignostic.config import load_config, save_config
from daignostic.dataset import CheXpertDataset, ChestXrayDataset, get_transform, index_images
from daignostic.metrics import macro, per_finding_auroc
from daignostic.model import build_model
from daignostic.preprocess import CHEXPERT_LABELS
from daignostic.reproducibility import set_seed
from daignostic.splits import make_splits, read_image_list
from daignostic.train import (MaskedBCEWithLogits, compute_pos_weight, lr_factor, predict_probs,
                              train_one_epoch)


def build_frames(config):
    """Return (paths, train_df, val_df, test_df) for this config."""
    root = Path(config.data_root)
    df = pd.read_csv(root / "Data_Entry_2017.csv")
    paths = index_images(root)
    df = df[df["Image Index"].isin(paths)]          # only images that exist here
    if df.empty:
        raise ValueError(f"No images found under {root}")
    train_df, val_df, test_df = make_splits(
        df,
        read_image_list(root / "train_val_list.txt"),
        read_image_list(root / "test_list.txt"),
        config.val_fraction,
        config.split_seed,
    )
    if config.max_images is not None:
        train_df = train_df.head(config.max_images)
        val_df = val_df.head(config.max_images)
    return paths, train_df, val_df, test_df


def load_chexpert(config, transform):
    """Prepared CheXpert images as extra training data. Validation and test stay NIH only."""
    root = Path(config.chexpert_root)
    df = pd.read_csv(root / CHEXPERT_LABELS)
    if config.max_images is not None:
        df = df.head(config.max_images)
    return CheXpertDataset(df, index_images(root), transform)


def build_loaders(config):
    paths, train_df, val_df, _test_df = build_frames(config)   # test: never used in training
    train_transform = get_transform(config.image_size, config.augment)
    train_ds = ChestXrayDataset(train_df, paths, train_transform)
    train_labels = train_ds.labels
    val_ds = ChestXrayDataset(val_df, paths, get_transform(config.image_size))
    if config.chexpert_root is not None:
        extra = load_chexpert(config, train_transform)
        train_ds = ConcatDataset([train_ds, extra])
        train_labels = torch.cat([train_labels, extra.labels])
    print(f"Training images: {len(train_ds):,}  validation images: {len(val_ds):,}")
    common = {"num_workers": config.num_workers, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                              drop_last=True, **common)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, **common)
    return train_loader, val_loader, train_labels


def trim_log(log_path, last_epoch):
    """Keep only log lines for epochs the checkpoint actually contains."""
    if not log_path.exists():
        return
    kept = []
    for line in log_path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue                          # half-written line from a cut-off
        if record["epoch"] <= last_epoch:
            kept.append(line)
    log_path.write_text("".join(line + "\n" for line in kept))

def run_training(config):
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists():
        old = load_config(config_path)
        # A longer constant-rate run is the same experiment; a longer cosine run is not (its curve changes)
        same = old if config.schedule == "cosine" else replace(old, epochs=config.epochs)
        if same != config:
            raise ValueError(f"{out} holds a run with a different config; use a new output_dir")
    save_config(config, config_path)

    set_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, train_labels = build_loaders(config)
    model = build_model(config.pretrained, config.arch).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)
    pos_weight = compute_pos_weight(train_labels, config.pos_weight_power)   # training labels only
    loss_fn = MaskedBCEWithLogits(pos_weight).to(device)
    scaler = torch.amp.GradScaler() if config.amp and device == "cuda" else None

    start = 0
    if (out / "last.pt").exists():
        start = load_checkpoint(out / "last.pt", model, optimizer, map_location=device, scaler=scaler)
        print(f"Resuming after epoch {start}")

    trim_log(out / "log.jsonl", start)
    steps = len(train_loader)

    for epoch in range(start, config.epochs):
        t0 = time.time()
        set_seed(config.seed * 100_000 + epoch)      # each epoch has its own order, resumed or not

        def set_lr(i, epoch=epoch):
            factor = lr_factor(epoch * steps + i, config.epochs * steps, config.schedule)
            for group in optimizer.param_groups:
                group["lr"] = config.lr * factor

        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler, set_lr)
        probs, labels = predict_probs(model, val_loader, device, amp=scaler is not None)
        aucs = per_finding_auroc(probs.numpy(), labels.numpy())
        record = {"epoch": epoch + 1, "train_loss": round(train_loss, 4),
                  "val_loss": round(F.binary_cross_entropy(probs, labels).item(), 4),
                  "val_macro_auroc": macro(aucs),
                  "val_auroc": {name: round(value, 4) for name, value in aucs.items()},
                  "seconds": round(time.time() - t0)}
        print(record)
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        save_weights(out / f"weights_epoch{epoch + 1:02d}.pt", model)
        save_checkpoint(out / "last.pt", model, optimizer, epoch + 1,
                        extra={"scaler": scaler.state_dict()} if scaler else None)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    run_training(load_config(parser.parse_args().config))

if __name__ == "__main__":
    main()
