"""Store and apply the per-seed weights shared by all Pygos-Net variants."""
from pathlib import Path

import torch

from .checkpoint import atomic_torch_save


SHARED_MODULES = ("encoder", "segmentation_head", "density_head")


def apply_shared_initialization(model, path, seed, *, create=False):
    path = Path(path)
    if create:
        if getattr(model, "use_dcb", False):
            raise ValueError("Create the shared initialization with the Baseline configuration first")
        state = {name: getattr(model, name).state_dict() for name in SHARED_MODULES}
        atomic_torch_save({"seed": seed, "modules": state}, path)
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["seed"] != seed or set(artifact["modules"]) != set(SHARED_MODULES):
        raise ValueError(f"Shared initialization has an unexpected seed or module set: {path}")
    for name in SHARED_MODULES:
        getattr(model, name).load_state_dict(artifact["modules"][name], strict=True)
