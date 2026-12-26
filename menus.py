"""Post hoc paired changes in recorded hits and candidate counts. No new fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from diagnose import G,bootstrap


def paired(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = pd.read_csv(out/"nested_membership.csv")
    ref = pd.read_csv(G/"data/replay/nested_sets.csv").query("model=='sym_triplet'")
    fields = list(ref.columns)
    allrows = pd.concat([data[fields],ref],ignore_index=True)
    fig,axes = plt.subplots(2,2,figsize=(10.6,6.6))
    fig.subplots_adjust(left=.13,right=.97,top=.83,bottom=.14,hspace=.60,wspace=.48)
    fig.text(.03,.94,"Candidate burden and recorded-substrate coverage",size=17,weight="bold",color="#142e41")
    fig.text(.03,.89,"Exploratory nested calibration   /   289 single-record loci   /   Fixed outer predictions",size=11,color="#456074")
    rows = []
    names = dict(family="Family",L12="Family + L12",L7="Family + L7",sym_triplet="Triplet",dual="Family + dual")
    for i,split in enumerate(["joint","genus"]):
        z = np.load(G/f"data/replay/{split}_scores.npz")
        groups = pd.Series(z["groups"],index=z["ids"])
        for j,target in enumerate([.8,.9]):
            frame = allrows.query("split==@split and target==@target")
            hits = frame.pivot(index="pul",columns="model",values="covered").astype(int)
            sizes = frame.pivot(index="pul",columns="model",values="size")
            assert len(hits)==289 and sizes.notna().all().all()
            g = groups.loc[hits.index].to_numpy()
            ax = axes[i,j]
            for y,model in enumerate(names):
                x = sizes[model].mean()
                c = hits[model].mean()
                color = "#00766f" if model=="dual" else "#748da3"
                ax.barh(y,x,height=.53,color=color)
                ax.text(x+.09,y,f"{x:.2f}",va="center",size=10)
                ax.text(10.9,y,f"{c:.1%}",va="center",ha="right",size=10,
                    color="#a53822" if c<target else "#132e40",weight="bold")
                if model=="dual":
                    continue
                change = (hits.dual-hits[model]).to_numpy()
                saved = (sizes[model]-sizes.dual).to_numpy()
                lo,hi = bootstrap(saved,g)
                cl,ch = bootstrap(change,g)
                rows.append(dict(split=split,target=target,comparator=model,
                    added=(change>0).sum(),lost=(change<0).sum(),both=(hits.dual*hits[model]).sum(),
                    saved_total=saved.sum(),saved_mean=saved.mean(),lo=lo,hi=hi,
                    coverage_delta=change.mean(),coverage_lo=cl,coverage_hi=ch))
            ax.set_title(f"{split.capitalize()}  /  {target:.0%} target",loc="left",size=12,weight="bold")
            ax.set_yticks(range(len(names)),names.values(),fontsize=10)
            ax.set_xlim(0,11)
            ax.set_xticks([])
            ax.invert_yaxis()
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
    fig.text(.03,.045,"Bar length = mean candidates per locus. Right column = observed coverage. Red indicates missed target.",size=10,color="#456074")
    fig.savefig(out/"menus.png",dpi=180)
    fig.savefig(out/"menus.pdf")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out/"menu_changes.csv",index=False)
