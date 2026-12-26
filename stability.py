"""Exploratory rank stability of all pairs and simultaneous deviations from the same L12 control."""
from pathlib import Path
import itertools
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from encode import ROOT
sys.path.insert(0,str(ROOT/"PUL-GitHub/PUL_scan42"))
from compare import draws


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    src = ROOT/"PUL-GitHub/PUL_scan42/results/35m"
    z = np.load(src/"joint.npz")
    mil = np.load(src/"joint_mil.npz")["scores"]
    pairs = list(itertools.combinations(range(12),2))
    matrices = {(i,j):.5*z["family"]+.25*(mil[i]+mil[j]) for i,j in pairs}
    matrices["baseline"] = .5*(z["family"]+mil[11])
    y = z["Y"]
    dist = draws(y,z["groups"],matrices)
    values = np.stack([dist[p] for p in pairs])
    effects = values-dist["baseline"]
    ap = np.array([average_precision_score(y,matrices[p]) for p in pairs])
    point = ap-average_precision_score(y,matrices["baseline"])
    # Common unstudentized sup-norm bootstrap band; conditional on saved predictors.
    radius = np.quantile(np.max(abs(effects-point[:,None]),axis=0),.95)
    ranks = np.argsort(np.argsort(-values,axis=0,kind="stable"),axis=0)+1
    rows = []
    for m,(i,j) in enumerate(pairs):
        lo,hi = np.quantile(effects[m],[.025,.975])
        rows.append(dict(a=i+1,b=j+1,ap=ap[m],valid=values.shape[1],
            first=int((ranks[m]==1).sum()),top5=int((ranks[m]<=5).sum()),median_rank=np.median(ranks[m]),
            delta_vs_L12=point[m],lo=lo,hi=hi,simultaneous_lo=point[m]-radius,simultaneous_hi=point[m]+radius))
    result = pd.DataFrame(rows).sort_values("ap",ascending=False)
    assert result["first"].sum()==values.shape[1]
    result.to_csv(out/"joint_bootstrap.csv",index=False)
    print(result.head().to_string(index=False))


if __name__=="__main__":
    run(Path(sys.argv[1])/"stability")
