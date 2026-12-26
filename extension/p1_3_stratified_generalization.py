"""
P1-3: Stratified Historical Cross-Version Generalization Audit (Unseen vs. Seen Genera)
======================================================================================
Audits the 93 scored 2025 dbCAN-PUL loci (strict97, out of 97 new loci) by:
1. Full 93-locus cohort (revisited historical cross-version benchmark, NOT untouched blind test)
2. Unseen-genus stratum (loci whose bacterial genus NEVER appeared in 2023 training)
3. Seen-genus stratum (loci whose bacterial genus appeared in 2023 training)
4. Per-class AP breakdown across all 6 evaluated substrates (highlighting n_pos=2..10 small-sample limits)

Zero modification to PUL-GitHub. All outputs written to p0_p1_mechanistic_audit/p1_3/.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1] / "PUL-GitHub"
OUT = Path(__import__("os").environ["PUL_EXT"]) / "p1_3"
OUT.mkdir(parents=True, exist_ok=True)


def fit_s97_mil(X_tr, par_tr, n_tr_loci, Y_tr, X_te, puls_te, te_ids, n_eval_c, C=1.0):
    counts = np.bincount(par_tr, minlength=n_tr_loci).astype(np.float64)
    w_tr = 1.0 / np.maximum(counts[par_tr], 1.0)
    sc = StandardScaler().fit(X_tr)  # exact parity with eval_dual_depth_strict97.py
    Xtr_s = sc.transform(X_tr)
    Xte_s = sc.transform(X_te)
    p_pro = np.zeros((len(X_te), n_eval_c), dtype=np.float64)
    for k in range(n_eval_c):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
        clf.fit(Xtr_s, Y_tr[par_tr, k], sample_weight=w_tr)
        p_pro[:, k] = clf.predict_proba(Xte_s)[:, 1]
    id_map = {p: i for i, p in enumerate(te_ids)}
    out = np.zeros((len(te_ids), n_eval_c), dtype=np.float64)
    for pid, grp in pd.Series(range(len(puls_te))).groupby(puls_te):
        if pid in id_map:
            idx = grp.to_numpy()
            out[id_map[pid]] = 0.5 * p_pro[idx].mean(0) + 0.5 * p_pro[idx].max(0)
    return out


def eval_stratum(Y_te, cmask, eval_js, te_labels, score_mat, row_mask):
    aps, aucs, per_cls = [], [], {}
    for k, j in enumerate(eval_js):
        m = row_mask & cmask[:, j]
        y = Y_te[m, j]
        s = score_mat[m, k]
        n_pos = int(y.sum())
        n_tot = int(len(y))
        if n_pos > 0 and n_pos < n_tot:
            ap = float(average_precision_score(y, s))
            auc = float(roc_auc_score(y, s))
            aps.append(ap)
            aucs.append(auc)
            per_cls[str(te_labels[j])] = {"n": n_tot, "n_pos": n_pos, "AP": round(ap, 4), "AUROC": round(auc, 4)}
        else:
            per_cls[str(te_labels[j])] = {"n": n_tot, "n_pos": n_pos, "AP": None, "AUROC": None}
    return {
        "n_loci": int((row_mask & cmask[:, eval_js].any(axis=1)).sum()),
        "n_evaluable_classes": len(aps),
        "macro_AP": round(float(np.mean(aps)), 5) if aps else np.nan,
        "macro_AUROC": round(float(np.mean(aucs)), 5) if aucs else np.nan,
        "per_class": per_cls,
    }


def main():
    frozen = np.load(REPO / "data/replay/frozen_inputs.npz", allow_pickle=False)
    ids = frozen["ids"].astype(str)
    parent = frozen["parent"].astype(np.int64)
    emb35 = np.load(REPO / "data/dual/train35.npz", allow_pickle=False)["emb"].astype(np.float64)

    s97 = np.load(REPO / "data/dual/strict97.npz", allow_pickle=False)
    te_ids = s97["te_ids"].astype(str)
    te_labels = s97["te_labels"].astype(str)
    Y_te = s97["Y_te"].astype(np.int64)
    fam_te = s97["fam_te"].astype(np.float64)[:, s97["eval_js"].astype(np.int64)]
    cmask = s97["cmask"].astype(bool)
    te_genera = s97["te_genera"].astype(str)
    eval_js = s97["eval_js"].astype(np.int64)
    puls_te = s97["puls"].astype(str)
    emb_s97 = s97["emb"].astype(np.float64)

    elig = pd.read_csv(REPO / "data/dual/historical_evidence_eligibility.csv")
    hdiff = pd.read_csv(REPO / "data/dual/historical_label_differences.csv")
    lab_df = pd.read_csv(REPO / "data/dual/training_labels.csv")
    pul_ids_421 = lab_df["pul_id"].astype(str).tolist()
    labels_14 = [c for c in lab_df.columns if c not in ("pul_id", "genus")]
    Y_hist_14 = lab_df[labels_14].values.astype(np.int64).copy()
    pid2i = {p: i for i, p in enumerate(pul_ids_421)}
    l2j_14 = {l: j for j, l in enumerate(labels_14)}
    for r in hdiff.itertuples(index=False):
        if r.pul_id in pid2i and r.label in l2j_14:
            Y_hist_14[pid2i[r.pul_id], l2j_14[r.label]] = int(r.historical2023_y)
    elig_map = dict(zip(elig["pul_id"].astype(str), elig["historically_eligible"].astype(bool)))
    tr_408_mask = np.array([elig_map[p] for p in pul_ids_421], dtype=bool)
    z_g = np.load(REPO / "PUL_scan42/results/35m/genus.npz", allow_pickle=False)
    genera_421 = z_g["groups"].astype(str)
    train_genera = {g for p, g in zip(ids, genera_421) if elig_map.get(p, False)}
    eval_j_tr = [l2j_14[te_labels[j]] for j in eval_js]

    prot_pul_names = ids[parent]
    tr_prot_i_421 = np.array([pid2i[p] for p in prot_pul_names], dtype=np.int64)
    tr_hist_idx = np.flatnonzero(tr_408_mask)
    m_hist = np.full(len(pul_ids_421), -1, dtype=np.int64)
    m_hist[tr_hist_idx] = np.arange(len(tr_hist_idx))
    p_hist_sel = m_hist[tr_prot_i_421] >= 0
    par_hist = m_hist[tr_prot_i_421[p_hist_sel]]
    Y_hist_6 = Y_hist_14[tr_hist_idx][:, eval_j_tr]

    scored_mask = cmask[:, eval_js].any(axis=1)
    unseen_mask = np.array([g not in train_genera for g in te_genera], dtype=bool)
    seen_mask = ~unseen_mask
    print(f"strict97 total={len(te_ids)}, scored={scored_mask.sum()}, unseen_genus_scored={(unseen_mask & scored_mask).sum()}, seen_genus_scored={(seen_mask & scored_mask).sum()}")

    mil = {}
    for L in [6, 7, 8, 10, 11, 12]:
        mil[L] = fit_s97_mil(emb35[p_hist_sel, L - 1, :], par_hist, len(tr_hist_idx), Y_hist_6,
                             emb_s97[:, L - 1, :], puls_te, te_ids, len(eval_js))

    models = {
        "Family LR": fam_te,
        "Single L7 MIL": mil[7],
        "Single L10 MIL": mil[10],
        "Single L11 MIL": mil[11],
        "Single L12 MIL": mil[12],
        "Dual MIL L7+L12": 0.5 * mil[7] + 0.5 * mil[12],
        "Dual MIL L10+L12 (2023-sel)": 0.5 * mil[10] + 0.5 * mil[12],
        "Adjacent MIL L11+L12": 0.5 * mil[11] + 0.5 * mil[12],
        "Fam + Single L7 MIL": 0.5 * fam_te + 0.5 * mil[7],
        "Fam + Single L10 MIL": 0.5 * fam_te + 0.5 * mil[10],
        "Fam + Single L11 MIL": 0.5 * fam_te + 0.5 * mil[11],
        "Fam + Single L12 MIL": 0.5 * fam_te + 0.5 * mil[12],
        "Fam + Dual MIL L7+L12": 0.5 * fam_te + 0.25 * mil[7] + 0.25 * mil[12],
        "Fam + Dual MIL L10+L12 (2023-sel)": 0.5 * fam_te + 0.25 * mil[10] + 0.25 * mil[12],
        "Fam + Adjacent MIL L11+L12": 0.5 * fam_te + 0.25 * mil[11] + 0.25 * mil[12],
    }

    all_mask = np.ones(len(te_ids), dtype=bool)
    # Preserve historical field names for archived CSV/JSON and plot compatibility.
    # See n_loci in each stratum. For the 408-locus training subset the counts are 54/39.
    rows = []
    detail = {}
    for name, score in models.items():
        r_all = eval_stratum(Y_te, cmask, eval_js, te_labels, score, all_mask)
        r_un = eval_stratum(Y_te, cmask, eval_js, te_labels, score, unseen_mask)
        r_sn = eval_stratum(Y_te, cmask, eval_js, te_labels, score, seen_mask)
        rows.append({
            "model": name,
            "all93_AP": r_all["macro_AP"], "all93_AUROC": r_all["macro_AUROC"],
            "unseen51_ncls": r_un["n_evaluable_classes"],
            "unseen51_AP": r_un["macro_AP"], "unseen51_AUROC": r_un["macro_AUROC"],
            "seen42_ncls": r_sn["n_evaluable_classes"],
            "seen42_AP": r_sn["macro_AP"], "seen42_AUROC": r_sn["macro_AUROC"],
        })
        detail[name] = {"all93": r_all, "unseen51": r_un, "seen42": r_sn}

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1_3_stratified_generalization.csv", index=False)
    (OUT / "p1_3_stratified_detail.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    print("\n=== P1-3 STRATIFIED STRICT97 RESULTS ===")
    print(df.to_string(index=False))
    print("\n--- Per-class breakdown (Family LR vs Fam+L12 vs Fam+Dual L7+L12) ---")
    for m in ["Family LR", "Fam + Single L12 MIL", "Fam + Dual MIL L7+L12"]:
        print(f"  [{m}] unseen51:", {k: (v["n_pos"], v["AP"]) for k, v in detail[m]["unseen51"]["per_class"].items()})
        print(f"  [{m}] seen42  :", {k: (v["n_pos"], v["AP"]) for k, v in detail[m]["seen42"]["per_class"].items()})


if __name__ == "__main__":
    main()
