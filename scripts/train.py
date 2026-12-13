#!/usr/bin/env python
"""Training entry point; imports the Model and Loss modules owned by B and C."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import math
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

from pygosnet.data.loader import build_loaders
from pygosnet.engine import Trainer
from pygosnet.models.initialization import file_sha256, load_shared_initialization


def seed_everything(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def load_class(path: str):
    module_name, class_name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


def merge_config(base, overrides):
    result = base.copy()
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = merge_config(result[key], value)
        result[key] = value
    return result


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    common = config.pop("common_training", None)
    if common:
        base = yaml.safe_load((path.parent / common).read_text(encoding="utf-8"))
        config = merge_config(base, config)
    return config


def build_optimizer(model, config):
    lr = float(config["lr"])
    weight_decay = float(config["weight_decay"])
    if config.get("encoder_lr") is None:
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    encoder_lr = float(config["encoder_lr"])
    if not math.isfinite(encoder_lr) or encoder_lr < 0:
        raise ValueError("training.encoder_lr must be finite and non-negative")
    encoder = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder}
    other = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]
    if not encoder or not other:
        raise ValueError("training.encoder_lr requires encoder and non-encoder parameters")
    return torch.optim.Adam([
        {"name": "encoder", "params": encoder, "lr": encoder_lr},
        {"name": "other", "params": other, "lr": lr},
    ], lr=lr, weight_decay=weight_decay)


def git_output(root, *args):
    try:
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                text=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def run_metadata(root, config, device, initialization_sha256):
    code_root = Path(__file__).resolve().parents[1]
    paths = {key: root / config["data"][key] for key in ("train_manifest", "val_manifest")}
    if "test_manifest" in config["data"]:
        paths["test_manifest"] = root / config["data"]["test_manifest"]
    dirty = git_output(root, "status", "--porcelain")
    return {
        "seed": config["seed"], "training": config["training"], "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // 2**20 if device == "cuda" else None,
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "torchvision": importlib.metadata.version("torchvision"),
        "cuda": torch.version.cuda, "numpy": np.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "git_commit": git_output(root, "rev-parse", "HEAD"),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "git_status": dirty,
        "training_source_sha256": {
            path.relative_to(code_root).as_posix(): file_sha256(path)
            for path in [Path(__file__).resolve(), *sorted((code_root / "src/pygosnet").rglob("*.py"))]
        },
        "manifest_sha256": {key: file_sha256(path) for key, path in paths.items()},
        "initialization_sha256": initialization_sha256,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--epochs", type=int, default=None, help="Override for short debug runs")
    parser.add_argument("--output-dir", type=Path, help="Override the run directory")
    parser.add_argument("--stop-after", type=int, help="Pause after this epoch within the configured budget")
    parser.add_argument("--require-cuda", action="store_true", help="Fail if CUDA is unavailable")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_config(args.config)
    seed = int(config["seed"])
    deterministic = bool(config.get("deterministic", True))
    seed_everything(seed, deterministic)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_cuda and device != "cuda":
        parser.error("CUDA is unavailable in this Python environment")
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    final_run = bool(config.get("shared_initialization"))
    if args.epochs is not None:
        if final_run and not args.output_dir:
            parser.error("Use --output-dir with --epochs to keep debug outputs in a separate run")
        config["training"]["epochs"] = args.epochs
    epochs = int(config["training"]["epochs"])
    stop = args.stop_after if args.stop_after is not None else epochs
    if not 1 <= stop <= epochs:
        parser.error("Epochs must be positive and --stop-after must be inside the configured budget")
    run_dir = root / config["output_dir"]
    if not args.resume and any((run_dir / name).exists() for name in ("history.csv", "last.pt")):
        parser.error(f"Run already exists at {run_dir}. Use --resume or select a new output directory")

    kwargs = config["model"].get("kwargs", {}).copy()
    initialization = None
    initialization_sha256 = None
    expected_hash = config.get("shared_initialization_sha256")
    if final_run:
        initialization = root / config["shared_initialization"]
        if not expected_hash:
            parser.error("shared_initialization_sha256 is required for shared weights")
        try:
            initialization_sha256 = file_sha256(initialization)
        except OSError as error:
            parser.error(f"Cannot read shared initialization {initialization}: {error}")
        if initialization_sha256 != expected_hash:
            parser.error(f"Shared initialization SHA-256 mismatch for {initialization}. "
                         f"Expected {expected_hash}, got {initialization_sha256}")
        kwargs["pretrained"] = False
        config["model"]["kwargs"] = kwargs
    elif expected_hash is not None:
        parser.error("shared_initialization is required with shared_initialization_sha256")

    model_cls = load_class(config["model"]["class_path"])
    loss_cls = load_class(config["loss"]["class_path"])
    model = model_cls(**kwargs)
    if initialization is not None and not args.resume:
        info = load_shared_initialization(model, initialization)
        if info["initialization_sha256"] != initialization_sha256:
            parser.error(f"Shared initialization changed during loading: {initialization}")
        if info.get("seed") != seed:
            parser.error(f"Shared initialization was generated for seed {info.get('seed')}; configured seed is {seed}")
    model = model.to(device)
    criterion = loss_cls(**config["loss"].get("kwargs", {})).to(device)
    if final_run:
        seed_everything(seed, deterministic)
    optimizer = build_optimizer(model, config["training"])
    train_loader, val_loader = build_loaders(config, root)
    trainer = Trainer(model, criterion, optimizer, device, run_dir,
                      selection_start_epoch=int(config["training"]["selection_start_epoch"]),
                      grad_clip_norm=config["training"].get("grad_clip_norm"))
    if final_run:
        metadata = run_metadata(root, config, device, initialization_sha256)
        config["data_sha256"] = metadata["manifest_sha256"]
        config["initialization_sha256"] = metadata["initialization_sha256"]
    if args.resume:
        saved = trainer.resume(args.resume)
        if final_run:
            saved_config = saved["config"]
            saved_training = saved_config.get("training", {})
            # The training entry point uses constant learning rates, so raising
            # the stopping budget does not change the optimizer or RNG schedule.
            if args.epochs is not None and epochs > int(saved_training.get("epochs", epochs)):
                saved_config = {**saved_config, "training": {**saved_training, "epochs": epochs}}
            for key in ("seed", "data", "data_sha256", "training", "model", "loss", "initialization_sha256"):
                if config[key] != saved_config.get(key):
                    parser.error(f"Resume configuration differs from checkpoint at {key}")
        if stop < trainer.start_epoch:
            parser.error(f"Target epoch {stop} is already complete")
    if final_run:
        if config["training"].get("encoder_lr") is not None:
            metadata["optimizer_param_groups"] = [
                {"name": group["name"], "lr": group["lr"], "weight_decay": group["weight_decay"],
                 "parameter_count": sum(parameter.numel() for parameter in group["params"])}
                for group in optimizer.param_groups
            ]
        config_path = run_dir / "config.yaml"
        metadata_path = run_dir / "run_metadata.json"
        if not args.resume or not config_path.exists() or config != saved["config"]:
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        if args.resume and metadata_path.exists():
            original = json.loads(metadata_path.read_text(encoding="utf-8"))
            original.setdefault("resumes", []).append({**metadata, "resume_epoch": trainer.start_epoch})
            metadata = original
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    trainer.fit(train_loader, val_loader, stop, config)


if __name__ == "__main__":
    main()
