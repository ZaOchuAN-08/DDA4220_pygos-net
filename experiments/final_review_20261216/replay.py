"""Replay the selected models once. Run from the repository root."""
import csv
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path[:0] = ["src", "scripts"]
from pygosnet.data.dataset import PenguinDataset
from pygosnet.models.pygosnet import PygosNet
from test_real_data_pipeline import unwrap_state_dict

SOURCE = Path("results/final_test_20261216")
CACHE = Path("outputs/global_review/maps")


def weights(key, run):
    path = SOURCE / "eval_weights" / f"{key}_best_eval.pt"
    if path.exists():
        content = path.read_bytes()
    else:
        with zipfile.ZipFile(f"outputs/a_seed45_46_eval_weights/{key}_eval.zip") as archive:
            name, = [p for p in archive.namelist() if p.endswith(".pt")]
            content = archive.read(name)
    digest = hashlib.sha256(content).hexdigest()
    payload = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    if digest != run["sha256"]:
        config = payload["config"]
        assert int(run["epoch"]) == payload["epoch"] and int(run["seed"]) == config["seed"]
        assert config["shared_initialization_sha256"] == run["shared_init_sha256"]
        assert config["loss"]["kwargs"]["use_hard_negative"] == (run["model"] in ("plus_hardneg", "pygos_net"))
    return unwrap_state_dict(payload), digest


@torch.inference_mode()
def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with (SOURCE / "weights.csv").open(encoding="utf-8-sig") as stream:
        runs = list(csv.DictReader(stream))
    for split in ("val", "test"):
        dataset = PenguinDataset(f"data/splits/{split}.jsonl", split=split)
        batches = list(DataLoader(dataset, batch_size=2))
        ids = np.array([name for batch in batches for name in batch["image_id"]])
        targets = torch.cat([b["density"] for b in batches]).numpy()[:, 0]
        np.savez(CACHE / f"{split}_gt.npz", ids=ids, density=targets)
        for run in runs:
            key = f"seed{run['seed']}_{run['model']}"
            path = CACHE / f"{split}_{key}.npz"
            state, digest = weights(key, run)
            if path.exists():
                with np.load(path) as saved:
                    if str(saved["digest"]) == digest and np.array_equal(saved["ids"], ids):
                        continue
            model = PygosNet(pretrained=False, use_dcb=run["model"] in ("plus_dcb", "pygos_net"))
            model.load_state_dict(state)
            model.to(device).eval()
            raw, final = [], []
            for batch in batches:
                pred = model.predict(batch["image"].to(device))
                raw.append(pred["density"].cpu())
                final.append(pred["density_masked"].cpu())
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, ids=ids, raw=torch.cat(raw).numpy()[:, 0],
                     final=torch.cat(final).numpy()[:, 0], digest=digest)
            temp.replace(path)
            print(split, key, device, flush=True)


if __name__ == "__main__":
    main()
