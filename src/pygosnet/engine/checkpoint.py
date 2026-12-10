"""Atomic checkpoint save/load helpers."""
from __future__ import annotations

import os
from pathlib import Path
import random

import numpy as np
import torch


def save_checkpoint(path, model, optimizer, epoch, best_score=float("inf"), scheduler=None,
                    config=None, *, training_state=None):
    payload = {
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best_score": float(best_score),
        "config": config or {},
        "training_state": training_state or {},
    }
    atomic_torch_save(payload, path)


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return {"epoch": int(payload.get("epoch", 0)),
            "best_score": float(payload.get("best_score", float("inf"))),
            "config": payload.get("config", {}), "training_state": payload.get("training_state", {})}


def capture_rng(cuda=False):
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if cuda else []}


def restore_rng(state, cuda=False):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"].cpu())
    if cuda and state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
