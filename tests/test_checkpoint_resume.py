import csv
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pygosnet.engine import Trainer
from pygosnet.engine.initialization import SHARED_MODULES, apply_shared_initialization


class RandomBatch(Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, index):
        image = torch.tensor([index + random.random(), np.random.random(), torch.rand(()).item()])
        return {"image": image, "density": torch.ones(1), "count": torch.tensor(1.0)}


class CountingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(p=0.25), nn.Linear(3, 1), nn.Softplus())
        self.training_inputs = []

    def forward(self, image):
        if self.training:
            self.training_inputs.extend(image.tolist())
        density = self.head(image)
        return {"density": density, "segmentation": torch.ones_like(density)}


class CountingLoss(nn.Module):
    def forward(self, output, batch):
        return {"total": (output["density"] - batch["density"]).square().mean()}


def new_run(path, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = CountingModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    trainer = Trainer(model, CountingLoss(), optimizer, "cpu", path,
                      selection_start_epoch=2, scheduler=scheduler)
    train = DataLoader(RandomBatch(), batch_size=2, shuffle=True,
                       generator=torch.Generator().manual_seed(seed))
    val = DataLoader(RandomBatch(), batch_size=2, generator=torch.Generator().manual_seed(seed + 1))
    return trainer, train, val


def history(path):
    with (path / "history.csv").open(newline="", encoding="utf-8") as stream:
        return [{key: value for key, value in row.items() if key != "epoch_seconds"}
                for row in csv.DictReader(stream)]


def test_resume_epoch_six_matches_continuous_training(tmp_path):
    continuous_path = tmp_path / "continuous"
    resume_path = tmp_path / "resumed"
    continuous, train, val = new_run(continuous_path, 42)
    continuous.fit(train, val, 6)
    first, train, val = new_run(resume_path, 42)
    first.fit(train, val, 5)
    resumed, train, val = new_run(resume_path, 987)
    state = resumed.resume(resume_path / "last.pt")
    assert state["epoch"] == 5
    assert resumed.start_epoch == 6
    resumed.fit(train, val, 6)
    assert continuous.model.training_inputs == first.model.training_inputs + resumed.model.training_inputs
    assert all(torch.equal(a, b) for a, b in zip(continuous.model.parameters(), resumed.model.parameters()))
    assert continuous.scheduler.state_dict() == resumed.scheduler.state_dict()
    expected = continuous.optimizer.state_dict()
    actual = resumed.optimizer.state_dict()
    assert expected["param_groups"] == actual["param_groups"]
    for parameter_id, entry in expected["state"].items():
        assert all(torch.equal(value, actual["state"][parameter_id][key]) for key, value in entry.items())
    assert history(continuous_path) == history(resume_path)
    for filename in ("best.pt", "best_mae.pt", "best_rmse.pt", "last.pt"):
        original = torch.load(continuous_path / filename, weights_only=False)
        restarted = torch.load(resume_path / filename, weights_only=False)
        assert original["epoch"] == restarted["epoch"]


def test_shared_initialization_leaves_variant_module_intact(tmp_path):
    baseline = nn.Module()
    variant = nn.Module()
    for name in SHARED_MODULES:
        setattr(baseline, name, nn.Linear(2, 2))
        setattr(variant, name, nn.Linear(2, 2))
    variant.context = nn.Linear(2, 2)
    context = variant.context.weight.detach().clone()
    path = tmp_path / "init.pt"
    apply_shared_initialization(baseline, path, 42, create=True)
    apply_shared_initialization(variant, path, 42)
    for name in SHARED_MODULES:
        assert torch.equal(getattr(baseline, name).weight, getattr(variant, name).weight)
    assert torch.equal(variant.context.weight, context)
