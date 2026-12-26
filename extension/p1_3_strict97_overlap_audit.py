"""P1-3 Audit: Quantify exact locus/genus/sequence/citation overlap between strict97 and 421 internal PULs."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[1] / "PUL-GitHub"
OUT = Path(__import__("os").environ["PUL_EXT"]) / "p1_3"
OUT.mkdir(parents=True, exist_ok=True)

frozen = np.load(REPO / "data/replay/frozen_inputs.npz", allow_pickle=False)
lab_df = pd.read_csv(REPO / "data/dual/training_labels.csv")
elig = pd.read_csv(REPO / "data/dual/historical_evidence_eligibility.csv")
s97 = np.load(REPO / "data/dual/strict97.npz", allow_pickle=False)

tr_ids = set(lab_df["pul_id"].astype(str))
tr_genera = set(np.load(REPO / "data/replay/genus_scores.npz", allow_pickle=False)["groups"].astype(str))
te_ids = s97["te_ids"].astype(str)
te_genera = s97["te_genera"].astype(str)
cmask = s97["cmask"].astype(bool)
eval_js = s97["eval_js"].astype(int)
te_labels = s97["te_labels"].astype(str)
Y_te = s97["Y_te"].astype(int)

scorable_mask = cmask[:, eval_js].any(axis=1)
scorable_ids = te_ids[scorable_mask]
scorable_genera = te_genera[scorable_mask]

# Check exact protein embedding cosine similarity between strict97 test proteins (L12) and train 421 proteins (L12)
tr_emb = np.load(REPO / "data/dual/train35.npz", allow_pickle=False)["emb"][:, 11, :].astype(np.float64)
te_emb = s97["emb"][:, 11, :].astype(np.float64)
tr_n = tr_emb / np.maximum(np.linalg.norm(tr_emb, axis=1, keepdims=True), 1e-12)
te_n = te_emb / np.maximum(np.linalg.norm(te_emb, axis=1, keepdims=True), 1e-12)
max_cos_per_te_prot = (te_n @ tr_n.T).max(axis=1)
# Aggregate max cosine per test PUL
puls_te = s97["puls"].astype(str)
pul_max_cos = pd.Series(max_cos_per_te_prot).groupby(puls_te).max()

per_class = []
for j in eval_js:
    m = cmask[:, j]
    n_pos = int(Y_te[m, j].sum())
    n_tot = int(m.sum())
    g_pos = set(te_genera[m & (Y_te[:, j] == 1)])
    g_seen = len(g_pos & tr_genera)
    per_class.append({
        "label": str(te_labels[j]), "n_scorable": n_tot, "n_pos": n_pos,
        "pos_genera_total": len(g_pos), "pos_genera_seen_in_2023": g_seen,
    })

# Check if exact strict97_cohort.csv has identity column
cohort_csv = Path(__file__).resolve().parents[1] / "inputs/work/external/temporal/strict97_cohort.csv"
id_strata = {}
if cohort_csv.exists():
    cdf = pd.read_csv(cohort_csv)
    print("strict97_cohort columns:", list(cdf.columns))
    for col in cdf.columns:
        if "ident" in col.lower() or "pident" in col.lower() or "sim" in col.lower():
            vals = cdf[col].dropna()
            id_strata[col] = {
                "n": int(len(vals)), "median": round(float(vals.median()), 2),
                "n_ge_70": int((vals >= 70).sum()), "n_50_70": int(((vals >= 50) & (vals < 70)).sum()),
                "n_lt_50": int((vals < 50).sum()),
            }

audit = {
    "n_train_all": len(tr_ids),
    "n_train_2023_eligible": int(elig["historically_eligible"].sum()),
    "n_strict97_records": int(len(te_ids)),
    "n_strict97_scorable_6cls": int(scorable_mask.sum()),
    "pul_id_overlap": len(tr_ids & set(te_ids)),
    "scorable_genera_total": int(len(set(scorable_genera))),
    "scorable_genera_overlap_with_2023_train": int(len(set(scorable_genera) & tr_genera)),
    "scorable_loci_in_seen_2023_genera": int(sum(g in tr_genera for g in scorable_genera)),
    "scorable_loci_in_unseen_genera": int(sum(g not in tr_genera for g in scorable_genera)),
    "te_pul_max_L12_cos_median_p90_ge099": [
        round(float(pul_max_cos.median()), 4),
        round(float(pul_max_cos.quantile(0.90)), 4),
        int((pul_max_cos >= 0.99).sum()),
    ],
    "identity_strata": id_strata,
    "per_class_6": per_class,
    "re_use_warning": (
        "strict97 has been evaluated repeatedly across baseline MIL, Symmetric 3-way, L11/L12 probe, "
        "and Dual-Depth L6/L7/L10/L11/L12 sweeps. Therefore strict97 is a historical cross-version "
        "validation benchmark, NOT an untouched prospective blind test."
    ),
}
(OUT / "p1_3_strict97_overlap_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
