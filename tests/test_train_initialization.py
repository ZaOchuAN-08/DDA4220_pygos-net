import json
import random
import sys

import pytest
import torch
from torch import nn
import yaml

from pygosnet.models.initialization import FORMAT, file_sha256
from scripts import train


class EntryModel(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        assert pretrained is False
        self.use_dcb = False
        self.encoder = nn.Linear(2, 2)


def test_final_entry_loads_b_weights_and_records_verified_hash(tmp_path, monkeypatch):
    weights = tmp_path / "init.pt"
    source = EntryModel(pretrained=False)
    torch.save({"format": FORMAT, "model": source.state_dict(), "metadata": {"seed": 42}}, weights)
    expected = file_sha256(weights)
    (tmp_path / "manifest.jsonl").touch()
    config = {
        "seed": 42, "output_dir": "run", "shared_initialization": weights.name,
        "shared_initialization_sha256": expected,
        "model": {"class_path": "model", "kwargs": {"pretrained": True}},
        "loss": {"class_path": "loss"},
        "data": {"train_manifest": "manifest.jsonl", "val_manifest": "manifest.jsonl"},
        "training": {"epochs": 1, "lr": 1e-5, "weight_decay": 1e-4, "selection_start_epoch": 1},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(path), "--project-root", str(tmp_path)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "load_class", {"model": EntryModel, "loss": nn.Identity}.__getitem__)

    def assert_reseeded(config, root):
        assert random.random() == random.Random(42).random()
        expected_rng = torch.Generator().manual_seed(42)
        assert torch.equal(torch.get_rng_state(), expected_rng.get_state())
        return None, None

    monkeypatch.setattr(train, "build_loaders", assert_reseeded)

    def check_weights(trainer, train_loader, val_loader, epochs, effective_config):
        for key, tensor in trainer.model.state_dict().items():
            assert torch.equal(tensor, source.state_dict()[key])
        assert effective_config["initialization_sha256"] == expected

    monkeypatch.setattr(train.Trainer, "fit", check_weights)
    train.main()
    metadata = json.loads((tmp_path / "run/run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["initialization_sha256"] == expected


def test_final_entry_rejects_wrong_hash_before_model_creation(tmp_path, monkeypatch, capsys):
    (tmp_path / "init.pt").write_bytes(b"invalid weights")
    config = {"seed": 42, "output_dir": "run", "shared_initialization": "init.pt",
              "shared_initialization_sha256": "0" * 64, "training": {"epochs": 1}, "model": {}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(path), "--project-root", str(tmp_path)])

    def unexpected_model_load(path):
        pytest.fail(f"Constructed a model before checking the weight file: {path}")

    monkeypatch.setattr(train, "load_class", unexpected_model_load)
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2
    assert "Shared initialization SHA-256 mismatch" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
