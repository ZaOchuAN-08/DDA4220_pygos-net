"""Paired evaluation using equal seed budgets and the frozen 0.5 threshold."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from pygosnet.eval.error_analysis import gaussian_breakdown

OUT = Path(__file__).parent
CACHE = Path("outputs/global_review/maps")
TEST = Path("results/final_test_20261216")
MODELS = ["baseline", "plus_dcb", "plus_hardneg", "pygos_net"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(e):
    return np.array([np.mean(abs(e)), np.sqrt(np.mean(e**2)), np.mean(e),
                     np.mean(np.maximum(-e, 0)), np.mean(np.maximum(e, 0))])


def compare(split, validation_gap):
    with np.load(CACHE / f"{split}_gt.npz") as data:
        names, targets = data["ids"], data["density"]
    manifest = [json.loads(s) for s in Path(f"data/splits/{split}.jsonl").read_bytes().splitlines()]
    assert list(names) == [r["image_id"] for r in manifest]
    gt = np.array([len(r["points"]) for r in manifest])
    assert np.max(abs(targets.sum((1,2), dtype=float)-gt)) < .0001
    groups = np.array([name.split(".chop.")[0] for name in names])
    tier = np.digitize(gt, [0,100,500,1000], right=True)
    masks = {"all":gt>=0, "L0-L1":gt<=100, "L3-L4":gt>500,
             **{f"L{i}":tier==i for i in range(5)}}
    old = {(r["model"],int(r["seed"]),r["name"]):float(r["pred_count"]) for r in read(TEST / "per_image.csv")}
    val = {(r["model"],int(r["seed"])):r for r in read(Path("experiments/final_ablation_epoch200_20261216/validation.csv"))}
    audit, spatial, ensemble, sensitivity = [], [], [], []
    for model in MODELS:
        errors = []
        archived_errors = []
        for run in sorted((r for r in read(TEST / "weights.csv") if r["model"]==model), key=lambda r:r["seed"]):
            seed = int(run["seed"])
            with np.load(CACHE / f"{split}_seed{seed}_{model}.npz") as data:
                assert np.array_equal(names,data["ids"])
                raw, final, digest = data["raw"], data["final"], str(data["digest"])
            e = final.sum((1,2),dtype=float)-gt
            errors.append(e)
            reference = val[model,seed]
            assert int(reference["epoch"])==int(run["epoch"])
            if split=="test":
                archived = np.array([old[model,seed,k] for k in names])-gt
                archived_errors.append(archived)
                diff = abs(e - archived)
                metric_delta = metrics(e)-metrics(archived)
                audit.append(dict(seed=seed,model=model,epoch=run["epoch"],listed=run["sha256"],export=digest,
                                  same_file=digest==run["sha256"],
                                  test_mae_difference=metric_delta[0],test_rmse_difference=metric_delta[1],
                                  mean_abs_count_difference=diff.mean(),max_abs_count_difference=diff.max(),
                                  val_mae_difference=validation_gap[model,seed][0],val_rmse_difference=validation_gap[model,seed][1]))
            else:
                validation_gap[model,seed] = metrics(e)[:2]-[float(reference["mae"]),float(reference["rmse"])]
            records = []
            for t, r, f in zip(targets,raw,final):
                identity = gaussian_breakdown(t,t)
                assert identity["gaussian_deficit"]==identity["gaussian_excess"]==identity["gaussian_background"]==0
                before, after = gaussian_breakdown(r,t), gaussian_breakdown(f,t)
                for density, d in [(r,before),(f,after)]:
                    residual = d["gaussian_excess"]+d["gaussian_background"]-d["gaussian_deficit"]
                    assert abs(residual-(density.sum(dtype=float)-t.sum(dtype=float)))<1e-6
                records.append({**{"raw_"+k:v for k,v in before.items()}, **after,
                                "matched_removed":before["gaussian_matched"]-after["gaussian_matched"]})
            for label, mask in masks.items():
                spatial.append(dict(split=split,model=model,seed=seed,tier=label,n=int(mask.sum()),
                                    count_under=metrics(e[mask])[3],count_over=metrics(e[mask])[4],
                                    **{k:np.mean([d[k] for d,m in zip(records,mask) if m]) for k in records[0]}))
        errors = np.array(errors)
        assert errors.shape==(5,146)
        for label, idx in [("42-44",[0,1,2]),("45-46",[3,4]),("42-46",list(range(5)))]:
            pair = errors[idx]
            avg = pair.mean(axis=0)
            for group, mask in masks.items():
                scores = [metrics(x[mask]) for x in pair]
                row = dict(split=split,model=model,seeds=label,tier=group,n=int(mask.sum()))
                for key, values in [("single_mean",np.mean(scores,axis=0)),("ensemble",metrics(avg[mask]))]:
                    row.update({key+"_"+k:v for k,v in zip(("mae","rmse","bias","under","over"),values)})
                row.update(best_single_mae=min(v[0] for v in scores),best_single_rmse=min(v[1] for v in scores))
                row.update(archived_ensemble_mae="",archived_ensemble_rmse="")
                if archived_errors:
                    archived_avg = np.array(archived_errors)[idx].mean(axis=0)
                    row["archived_ensemble_mae"],row["archived_ensemble_rmse"] = metrics(archived_avg[mask])[:2]
                ensemble.append(row)
            for group in np.unique(groups):
                keep = groups!=group
                delta = metrics(avg[keep])[:2]-np.min([metrics(x[keep])[:2] for x in pair],axis=0)
                sensitivity.append(dict(split=split,model=model,seeds=label,excluded=group,
                                        delta_mae_vs_best=delta[0],delta_rmse_vs_best=delta[1]))
    if audit:
        write("weight_checks.csv",audit)
    return spatial,ensemble,sensitivity


if __name__=="__main__":
    validation_gap = {}
    for filename, parts in zip(("spatial.csv","ensemble.csv","ensemble_sensitivity.csv"),
                               zip(compare("val", validation_gap),compare("test", validation_gap))):
        write(filename,parts[0]+parts[1])
