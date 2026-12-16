"""Build source, stability and reproducibility tables from existing archives."""
import json
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare import OUT, MODELS, TEST, read, write


def source_audit():
    items = {}
    for split in ("train","val","test"):
        for line in Path(f"data/splits/{split}.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            match = re.fullmatch(r"(.+)\.chop\.x(\d+)\.y(\d+)\.png", row["image_id"])
            group, x, y = match.groups()
            key = group, int(x), int(y)
            assert key not in items
            items[key] = split, row["count"]
    assert len(items)==738
    rows = []
    for group in sorted({key[0] for key in items}):
        row = {"source":group}
        for split in ("train","val","test"):
            tiles = [(x,y) for (g,x,y),(s,n) in items.items() if g==group and s==split]
            row[split] = len(tiles)
            row[split+"_dense"] = sum(items[group,x,y][1]>500 for x,y in tiles)
            if split!="train":
                row[split+"_train_edge"] = sum(any(
                    items.get((group,x+dx,y+dy),("",))[0]=="train"
                    for dx,dy in ((448,0),(-448,0),(0,448),(0,-448))) for x,y in tiles)
        rows.append(row)
    write("source_overlap.csv",rows)
    print("Source totals", {k:sum(r[k] for r in rows) for k in rows[0] if k!="source"})
    return rows


def stability():
    data = read(TEST/"per_image.csv")
    sources = sorted({r["name"].split(".chop.")[0] for r in data})
    names = sorted({r["name"] for r in data})
    groups = np.array([n.split(".chop.")[0] for n in names])
    values = {(r["model"],int(r["seed"]),r["name"]):float(r["signed_error"]) for r in data}
    assert len(values)==len(data)==2920
    errors = np.array([[[values[m,s,n] for n in names] for s in range(42,47)] for m in MODELS])
    matrix = np.array([groups==g for g in sources],dtype=float)
    rng = np.random.default_rng(20261216)
    weights = rng.multinomial(len(sources),np.full(len(sources),1/len(sources)),10000) @ matrix
    seeds = rng.multinomial(5,np.full(5,.2),10000)/5
    rows, omissions = [], []
    for metric, loss in [("MAE",abs(errors)),("RMSE",errors**2)]:
        def aggregate(w):
            means = (w @ loss.reshape(20,146).T)/w.sum(axis=1,keepdims=True)
            return (np.sqrt(means) if metric=="RMSE" else means).reshape(-1,4,5)
        point = aggregate(np.ones((1,146)))[0]
        boot = (aggregate(weights)*seeds[:,None,:]).sum(axis=2)
        leave = aggregate(1-matrix).mean(axis=2)
        for g, v in zip(sources,leave):
            omissions.append(dict(source=g,metric=metric,**dict(zip(MODELS,v))))
        for i,j in [(1,0),(2,0),(3,0),(3,1),(3,2),(1,2)]:
            diff = point[i]-point[j]
            limits = np.quantile(boot[:,i]-boot[:,j],[.025,.975])
            rows.append(dict(metric=metric,model=MODELS[i],reference=MODELS[j],delta=diff.mean(),
                             lower=limits[0],upper=limits[1],wins=int((diff<0).sum()),
                             leave_group_min=min(leave[:,i]-leave[:,j]),leave_group_max=max(leave[:,i]-leave[:,j])))
        interaction = point[3]-point[1]-point[2]+point[0]
        limits = np.quantile(boot[:,3]-boot[:,1]-boot[:,2]+boot[:,0],[.025,.975])
        rows.append(dict(metric=metric,model="DCB x HN",reference="additive",delta=interaction.mean(),
                         lower=limits[0],upper=limits[1],wins=int((interaction<0).sum())))
    write("paired_intervals.csv",rows)
    write("leave_source_out.csv",omissions)
    return rows


def trajectories():
    comparison = []
    for mode in ("default","strict"):
        a,b = [read(OUT/f"trace_{mode}_{rep}.csv") for rep in (1,2)]
        assert len(a)==len(b)==32
        for k in ("tile","inputs","output","gradient","weights"):
            different = [i for i,(x,y) in enumerate(zip(a,b),1) if x[k]!=y[k]]
            comparison.append(dict(mode=mode,field=k,matched=32-len(different),
                                   first_difference=different[0] if different else ""))
    write("repro_summary.csv",comparison)


def selection():
    curves = []
    rows = []
    for seed in range(42,47):
        by_model = []
        for model in MODELS:
            if seed == 42:
                path = OUT.parent / "final_ablation_epoch200_20261211" / model
            elif seed < 45:
                path = OUT.parent / "final_ablation_epoch200_20261215" / f"seed{seed}" / model
            elif model in ("baseline","pygos_net"):
                path = Path("results/a_seed45_46_epoch200_20261215") / f"seed{seed}" / model / "snapshot"
            else:
                path = OUT.parent / "final_ablation_epoch200_20261216" / f"seed{seed}" / model
            history = read(path/"history.csv")
            assert [int(r["epoch"]) for r in history] == list(range(1,201))
            scores = np.array([float(r["selection_score"]) for r in history])
            by_model.append(scores)
            rows.append(dict(seed=seed,model=model,best_epoch=scores.argmin()+1,best=scores.min(),
                             late_median=np.median(scores[-50:]),within_5pct=int((scores<=scores.min()*1.05).sum())))
        curves.append(by_model)
    write("selection.csv",rows)
    scores = np.array(curves)
    winners = scores.min(axis=2).argmin(axis=1)
    budgets = []
    for epoch in (44,50,100,120,160,200):
        leading = scores[:,:,:epoch].min(axis=2).argmin(axis=1)
        budgets.append(dict(epoch=epoch,same_as_final=int((leading==winners).sum()),
                            **{f"seed{i+42}":MODELS[m] for i,m in enumerate(leading)}))
    write("budget.csv",budgets)


def plot(sources, pairs):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(12,6.8),layout="constrained")
    labels = ["train","val","test"]
    counts = np.array([[r[k] for k in labels] for r in sources])
    ax.imshow(counts,cmap="Blues",aspect="auto")
    for (i,j),n in np.ndenumerate(counts):
        ax.text(j,i,str(n),ha="center",va="center",color="white" if n>counts.max()*.56 else "#142d40")
    ax.set_xticks(range(3),labels)
    ax.set_yticks(range(len(sources)),[r["source"].removeprefix("Bas2019_").removesuffix("_rg") for r in sources],fontsize=9)
    ax.set_title("Tiles by source image",loc="left",weight="bold")
    bx.axvline(0,color="#acb5c1",ls="--")
    for i,r in enumerate(pairs[:7]):
        for idx,color,offset in [(i,"#176492",-.13),(i+7,"#be501e",.13)]:
            row = pairs[idx]
            bx.plot([row["lower"],row["upper"]],[i+offset]*2,color=color,lw=2)
            bx.scatter(row["delta"],i+offset,color=color,label=row["metric"] if i==0 else None)
    bx.set_yticks(range(7),["DCB − Base","HN − Base","Full − Base","Full − DCB","Full − HN","DCB − HN","Interaction"])
    bx.invert_yaxis()
    bx.legend(frameon=False,ncol=2,loc="lower right")
    bx.set_ylim(7,-.6)
    bx.set_title("Test differences across five seeds",loc="left",weight="bold")
    bx.set_xlabel("Counts per tile · paired 95% bootstrap intervals")
    bx.spines[["top","right","left"]].set_visible(False)
    fig.savefig(OUT/"review.png",dpi=155)


if __name__=="__main__":
    plot(source_audit(),stability())
    trajectories()
    selection()
