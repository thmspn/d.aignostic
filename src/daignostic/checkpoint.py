"""Save and load training checkpoints."""

import os
from pathlib import Path

import torch


def save_checkpoint(path, model, optimizer, epoch, extra=None):
    """Write atomically. `epoch` = number of epochs completed so far."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "extra": extra or {},
        },
        tmp,
    )
    os.replace(tmp, path)           # rename: a cut-off never leaves a half-written file


def load_checkpoint(path, model, optimizer=None, map_location="cpu", scaler=None):
    """Load weights (and optimizer / mixed-precision state) in place. Returns the saved epoch."""
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and "scaler" in state["extra"]:
        scaler.load_state_dict(state["extra"]["scaler"])
    return state["epoch"]

def save_weights(path, model):
    """Save only the model weights, for evaluating a chosen epoch later. Atomic."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)
