"""Reproduce Table 1 matched-protocol inner-tuned and fixed-C ESM-2 35M RBF-SVM on Genus and Joint splits."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parent.parent
PUL_GH = REPO / "PUL-GitHub"
OUT = Path(__file__).resolve().parent / "runs_out"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PUL_GH / "research_project" / "scripts"))
from pul_rbf_study.models import fit_tuned, scores, SEED

d = np.load(PUL_GH / "data" / "replay" / "frozen_inputs.npz", allow_pickle=True)
ids, labels, Y = d["ids"], d["labels"], d["Y"]
X = d["pul_35m"].astype(float)
n_prot = np.bincount(d["parent"])
single_mask, multi_mask = (n_prot == 1), (n_prot > 1)

def strat(y_true, y_score, mask):
    aps, aucs = [], []
    for j in range(y_true.shape[1]):
        yj = y_true[mask, j]
        if yj.sum() >= 2 and (len(yj) - yj.sum()) >= 2:
            aps.append(average_precision_score(yj, y_score[mask, j]))
            aucs.append(roc_auc_score(yj, y_score[mask, j]))
    return float(np.mean(aps)), float(np.mean(aucs))

rows = []
for sp in ("genus", "joint"):
    db = np.load(PUL_GH / "data" / "replay" / f"{sp}_scores.npz", allow_pickle=True)
    folds, groups = db["folds"], db["groups"]
    oof_tuned = np.full(Y.shape, np.nan, dtype=float)
    oof_fixed = np.full(Y.shape, np.nan, dtype=float)
    for f in range(5):
        te = (folds == f)
        tr = ~te
        for j, lab in enumerate(labels):
            m, _ = fit_tuned(X[tr], Y[tr, j], groups[tr], ids[tr], kind="svm", seed=SEED, jobs=4)
            oof_tuned[te, j] = scores(m, X[te])
            mf = Pipeline([("s", StandardScaler()), ("c", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=SEED))])
            mf.fit(X[tr], Y[tr, j])
            oof_fixed[te, j] = mf.decision_function(X[te])
    for mode, oof in [("inner_tuned", oof_tuned), ("fixed_C1", oof_fixed)]:
        s_ap, s_auc = strat(Y, oof, single_mask)
        m_ap, m_auc = strat(Y, oof, multi_mask)
        rows.append({
            "split": sp, "mode": mode,
            "all_AP": average_precision_score(Y, oof), "all_AUROC": roc_auc_score(Y, oof),
            "single_AP": s_ap, "single_AUROC": s_auc, "multi_AP": m_ap, "multi_AUROC": m_auc,
        })

res = pd.DataFrame(rows)
res.to_csv(OUT / "rbf_svm_summary_recomputed.csv", index=False)
print(res.to_string(index=False))
