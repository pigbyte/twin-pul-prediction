"""Rebuild L7, L12 and Family calibration data without using any held-out target."""
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from encode import ROOT, CFG
from cohort import validate_groups


def predict(x,parent,y,mask,tr,te,protein):
    """Local rows are protein instances for MIL, identity rows for Family."""
    counts = np.bincount(parent)
    w = 1/counts[parent]
    np.testing.assert_allclose(np.bincount(parent,weights=w),1.)
    assert not (tr&te).any()
    take = te[parent]
    target = parent[take]
    scores = np.full((te.sum(),y.shape[1]),np.nan)
    for j in range(y.shape[1]):
        use = (tr&mask[:,j])[parent]
        weights = w[use] if protein else None
        scaler = StandardScaler().fit(x[use],sample_weight=weights)
        model = LogisticRegression(C=CFG["C"],class_weight="balanced",max_iter=CFG["max_iter"],
                                   solver="lbfgs",random_state=CFG["lr_seed"])
        model.fit(scaler.transform(x[use]),y[parent[use],j],sample_weight=weights)
        p = model.predict_proba(scaler.transform(x[take]))[:,1]
        for row,k in enumerate(np.flatnonzero(te)):
            part = p[target==k]
            scores[row,j] = .5 * part.mean() + .5 * part.max()
    assert np.isfinite(scores).all()
    return scores


def rebuild(dest):
    dest.mkdir(exist_ok=True,parents=True)
    repo = ROOT/"PUL-GitHub"
    a = np.load(repo/"data/replay/frozen_inputs.npz")
    y = a["Y"]
    mask = a["fit_mask"].astype(bool)
    emb = np.load(repo/"data/dual/train35.npz")["emb"]
    original = np.load(ROOT/"extension/archive/p0_1/inner_cv_mil_oof_35m.npz")
    rows,save = [],{}
    for split in ("joint","genus"):
        z = np.load(repo/f"PUL_scan42/results/35m/{split}.npz")
        np.testing.assert_array_equal(a["ids"],z["ids"])
        np.testing.assert_array_equal(y,z["Y"])
        fold = z["folds"]
        validate_groups(fold,z["groups"])
        for layer in (None,6,11):
            x = a["family"].astype(float) if layer is None else emb[:,layer]
            owner = np.arange(len(y)) if layer is None else a["parent"]
            buf = np.full((5,*y.shape),np.nan)
            for u,v in combinations(range(5),2):
                te = (fold==u)|(fold==v)
                for outer,inner in ((u,v),(v,u)):
                    buf[outer,fold==inner] = predict(x,owner,y,mask,~te,fold==inner,layer is not None)
            for k in range(5):
                tag = f"{split[0]}_f{k}"
                key = f"fam_{tag}" if layer is None else f"mil_{tag}_L{layer}"
                assert np.isnan(buf[k,fold==k]).all()
                save[key] = buf[k,fold!=k]
                err = abs(save[key]-original[key]).max()
                rows.append(dict(key=key,max_abs=err,n_train=(fold!=k).sum()))
                pd.DataFrame(rows).to_csv(dest/"errors.csv",index=False)
                np.testing.assert_allclose(save[key],original[key],atol=1e-8,rtol=0)
            print(split,layer,"passed",flush=True)
    np.savez_compressed(dest/"inner.npz",**save)


if __name__=="__main__":
    rebuild(Path(sys.argv[1])/"refit")
