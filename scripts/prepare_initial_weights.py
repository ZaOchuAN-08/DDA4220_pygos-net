"""Create and verify untrained shared weights; never starts model training."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess

import torch
import torchvision
from torchvision.models import VGG19_Weights

from pygosnet.models import PygosNet
from pygosnet.models.initialization import FORMAT, file_sha256, load_shared_initialization


def verify(path):
    models = [PygosNet(use_dcb=value, pretrained=False) for value in (False, True)]
    for model in models:
        load_shared_initialization(model, path)
    baseline, dcb = (model.state_dict() for model in models)
    for key, value in baseline.items():
        if not torch.equal(value, dcb[key]):
            raise RuntimeError(f"Shared parameters differ: {key}")
    # A second DCB variant represents the Full configuration.
    full = PygosNet(use_dcb=True, pretrained=False)
    load_shared_initialization(full, path)
    for key, value in full.state_dict().items():
        if not torch.equal(value, dcb[key]):
            raise RuntimeError(f"DCB/Full initializations differ: {key}")
    return {
        "common_tensors_exactly_equal": len(baseline),
        "dcb_and_full_all_tensors_exactly_equal": len(dcb),
        "baseline_and_hardnegative_share_same_loader_and_model_structure": True,
        "initialization_sha256": file_sha256(path),
        "training_started": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/shared_initialization/shared_init_seed42.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = args.output.resolve()
    if args.verify_only:
        print(json.dumps(verify(path), indent=2))
        return
    if path.exists():
        raise FileExistsError(f"Refusing to replace existing shared weights: {path}. Use --verify-only.")
    torch.manual_seed(args.seed)
    # No fallback: a failed official weight load stops the script.
    model = PygosNet(use_dcb=True, pretrained=True).cpu()
    weights = VGG19_Weights.IMAGENET1K_V1
    official_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    official_hash = file_sha256(official_path)
    expected_prefix = official_path.stem.rsplit("-", 1)[1]
    if not official_hash.startswith(expected_prefix):
        raise RuntimeError("Cached official VGG-19 file failed its published hash-prefix check.")
    reference = torch.load(official_path, map_location="cpu", weights_only=True)
    encoder_keys = model.encoder.features.state_dict()
    for key, value in encoder_keys.items():
        if not torch.equal(value, reference[f"features.{key}"]):
            raise RuntimeError(f"Loaded VGG-19 tensor differs from official weights: {key}")
    del reference
    gc.collect()
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    source_paths = [Path(__file__).resolve(), root / "src/pygosnet/models/initialization.py",
                    *[root / f"src/pygosnet/models/{name}.py" for name in ("pygosnet", "backbone", "dcb")]]
    metadata = {
        "seed": args.seed,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "source_files_sha256": {str(p.relative_to(root)): file_sha256(p) for p in source_paths},
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "generation_device": "cpu",
        "pretrained_weights": "VGG19_Weights.IMAGENET1K_V1",
        "pretrained_url": weights.url,
        "pretrained_file_sha256": official_hash,
        "pretrained_encoder_tensors_verified": len(encoder_keys),
        "unused_pretrained_layers": "classifier; pool5 has no parameters",
        "random_convolution_initialization": "normal(mean=0, std=0.01); bias=0",
        "dcb_branch_channels": 128,
        "training_steps": 0,
        "optimizer_state_included": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format": FORMAT, "model": model.state_dict(), "metadata": metadata}, temp)
    temp.replace(path)
    del model, encoder_keys
    gc.collect()
    checks = verify(path)
    report = {"weights_file": path.name, "metadata": metadata, "verification": checks}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    path.with_suffix(".pt.sha256").write_text(f"{checks['initialization_sha256']}  {path.name}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
