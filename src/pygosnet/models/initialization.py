"""Load one audited, untrained initialization into all four ablation models."""
from pathlib import Path
import hashlib

import torch


FORMAT = "pygosnet_shared_initialization_v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_shared_initialization(model, path):
    """Load model weights only, before creating the optimizer.

    Baseline variants intentionally omit context.*; every other key must match.
    This does not resume an experiment or reset training/DataLoader RNG state.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError("Expected an untrained shared-initialization file, not a checkpoint.")
    source = payload["model"]
    target = model.state_dict()
    missing = set(target) - set(source)
    extra = set(source) - set(target)
    permitted_extra = {key for key in extra if key.startswith("context.")} if not model.use_dcb else set()
    if missing or extra != permitted_extra:
        raise ValueError(f"Initialization keys differ: missing={sorted(missing)}, extra={sorted(extra - permitted_extra)}")
    for key, value in target.items():
        if value.shape != source[key].shape or value.dtype != source[key].dtype:
            raise ValueError(f"Initialization shape or dtype differs for {key}.")
    model.load_state_dict({key: source[key] for key in target}, strict=True)
    return {**payload["metadata"], "initialization_sha256": file_sha256(path)}
