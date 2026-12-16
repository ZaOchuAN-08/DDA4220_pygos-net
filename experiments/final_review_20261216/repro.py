"""Run two independent 32-step Full trajectories per determinism mode."""
import csv
import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import sys

import torch

sys.path[:0] = ["src", "scripts"]
from train import build_optimizer, seed_everything, load_config
from pygosnet.data.loader import build_loaders
from pygosnet.engine import Trainer
from pygosnet.losses.combined import CombinedLoss
from pygosnet.models.initialization import load_shared_initialization
from pygosnet.models.pygosnet import PygosNet

OUT = Path(__file__).parent


def digest(tensors):
    checksum = hashlib.sha256()
    for tensor in tensors:
        checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def trace(mode, replica):
    config = load_config(Path("experiments/final_ablation_epoch200_20261211/pygos_net/config.yaml"))
    torch.use_deterministic_algorithms(mode == "strict")
    seed_everything(42)
    model = PygosNet(**config["model"]["kwargs"])
    info = load_shared_initialization(model, config["shared_initialization"])
    assert info["initialization_sha256"] == config["shared_initialization_sha256"]
    model.cuda()
    criterion = CombinedLoss(**config["loss"]["kwargs"]).cuda()
    seed_everything(42)
    optimizer = build_optimizer(model, config["training"])
    loader, _ = build_loaders(config)
    trainer = Trainer(model, criterion, optimizer, "cuda", "outputs/global_review/repro")
    rows = []

    def inputs():
        for step, batch in enumerate(itertools.islice(loader, 32), 1):
            rows.append(dict(mode=mode, replica=replica, step=step, tile=batch["image_id"][0],
                             inputs=digest([batch["image"],batch["density"],batch["seg_mask"]])))
            yield batch

    def forward(module, args, result):
        rows[-1]["output"] = digest([result["density"],result["segmentation_logits"]])

    def gradients(optimizer, args, kwargs):
        rows[-1]["gradient"] = digest(p.grad for p in model.parameters() if p.grad is not None)

    def updated(optimizer, args, kwargs):
        rows[-1]["weights"] = digest(model.parameters())

    model.register_forward_hook(forward)
    optimizer.register_step_pre_hook(gradients)
    optimizer.register_step_post_hook(updated)
    trainer.train_one_epoch(inputs())
    with (OUT / f"trace_{mode}_{replica}.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        trace(*sys.argv[1:])
    else:
        print(torch.__version__,torch.cuda.get_device_name(0),torch.version.cuda,flush=True)
        for mode in ("default","strict"):
            env = os.environ.copy()
            if mode == "strict":
                env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            for replica in ("1","2"):
                subprocess.run([sys.executable,"-B",__file__,mode,replica],check=True,env=env)
                print(mode,replica,flush=True)
