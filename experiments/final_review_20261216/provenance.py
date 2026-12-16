"""Distinguish the evaluated file, available export and tensor comparison."""
import hashlib
import json
import subprocess

import torch
from compare import OUT, TEST, read, write
from replay import weights


def main():
    torch.set_num_threads(2)
    checkpoint_root = OUT.parents[1] / "outputs/a_seed45_46"
    best = {}
    for seed in ("42","43","44"):
        folder = (OUT.parent/"final_ablation_epoch200_20261211" if seed=="42" else
                  OUT.parent/"final_ablation_epoch200_20261215"/f"seed{seed}")
        reference = json.loads((folder/"summary.json").read_bytes())
        best[seed] = {r["checkpoint_sha256"]["best.pt"]:r["best"]["best_epoch"] for r in reference["runs"]}
    rows = []
    for run in read(TEST/"weights.csv"):
        model, seed = run["model"], run["seed"]
        key = f"seed{seed}_{model}"
        state, digest = weights(key, run)
        exported = TEST / "eval_weights" / f"{key}_best_eval.pt"
        record = dict(seed=seed, model=model, epoch=run["epoch"], listed=run["sha256"], export=digest,
                      file_match=digest==run["sha256"], tracked_export=exported.exists(),
                      listed_matches_training_best=best[seed].get(run["sha256"])==int(run["epoch"]) if seed in best else "",
                      tensors_vs_local_checkpoint="unavailable")
        if exported.exists():
            committed = subprocess.check_output(["git","rev-parse","HEAD:"+exported.as_posix()]).strip()
            assert committed == subprocess.check_output(["git","hash-object",str(exported)]).strip()
        else:
            checkpoint = checkpoint_root / f"seed{seed}" / model / "best.pt"
            with checkpoint.open("rb") as stream:
                record["local_checkpoint"] = hashlib.file_digest(stream,"sha256").hexdigest()
            original = torch.load(checkpoint,map_location="cpu",weights_only=True)
            assert original["epoch"]==int(run["epoch"])
            assert state.keys()==original["model"].keys()
            for k,t in state.items():
                assert t.dtype==original["model"][k].dtype and torch.equal(t,original["model"][k])
            record["tensors_vs_local_checkpoint"]="equal"
            del original
        record.setdefault("local_checkpoint","")
        tensor_hash = hashlib.sha256()
        for k,t in sorted(state.items()):
            tensor_hash.update(json.dumps([k,str(t.dtype),list(t.shape)]).encode())
            tensor_hash.update(t.contiguous().numpy().tobytes())
        record["export_tensor_digest"] = tensor_hash.hexdigest()
        rows.append(record)
    write("provenance.csv",rows)
    print("file matches",sum(r["file_match"] for r in rows),"training matches",sum(r["listed_matches_training_best"] is True for r in rows),
          "direct comparisons",sum(r["tensors_vs_local_checkpoint"]=="equal" for r in rows))


if __name__=="__main__":
    main()
