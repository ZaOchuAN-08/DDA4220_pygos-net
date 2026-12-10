import pytest
import torch
from torch import nn

from pygosnet.models.initialization import FORMAT, load_shared_initialization


class SmallModel(nn.Module):
    def __init__(self, use_dcb):
        super().__init__()
        self.use_dcb = use_dcb
        self.encoder = nn.Linear(2, 2)
        self.context = nn.Linear(2, 2) if use_dcb else nn.Identity()
        self.density_head = nn.Linear(2, 1)
        self.segmentation_head = nn.Linear(2, 1)


def save_initialization(path, state):
    torch.save({"format": FORMAT, "model": state, "metadata": {"training_steps": 0}}, path)


def test_all_four_variants_get_identical_relevant_tensors(tmp_path):
    source = SmallModel(True)
    path = tmp_path / "init.pt"
    save_initialization(path, source.state_dict())
    for use_dcb in (False, True, False, True):
        target = SmallModel(use_dcb)
        info = load_shared_initialization(target, path)
        assert info["training_steps"] == 0
        assert len(info["initialization_sha256"]) == 64
        for key, value in target.state_dict().items():
            assert torch.equal(value, source.state_dict()[key])


def test_resume_checkpoint_cannot_be_mistaken_for_initialization(tmp_path):
    path = tmp_path / "best.pt"
    torch.save({"epoch": 158, "model": SmallModel(True).state_dict()}, path)
    with pytest.raises(ValueError, match="not a checkpoint"):
        load_shared_initialization(SmallModel(False), path)


@pytest.mark.parametrize("problem", ["missing_head", "unexpected_key", "wrong_shape", "wrong_dtype"])
def test_incompatible_initialization_is_rejected(tmp_path, problem):
    state = SmallModel(True).state_dict()
    if problem == "missing_head":
        del state["density_head.bias"]
    elif problem == "unexpected_key":
        state["other.weight"] = torch.ones(1)
    elif problem == "wrong_shape":
        state["density_head.bias"] = torch.zeros(3)
    else:
        state["density_head.bias"] = state["density_head.bias"].double()
    path = tmp_path / "bad.pt"
    save_initialization(path, state)
    with pytest.raises(ValueError):
        load_shared_initialization(SmallModel(False), path)
