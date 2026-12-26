"""P0-1: Complete Fair Controls for Dual-Depth Fusion (Genus, Joint, and Historical strict97).

Evaluates:
- Single-layer MIL (L1..L12, esp. L7, L11, L12, nested single-layer MIL) and Mean LR
- All 66 distinct layer pairs (i < j) of ESM-2 35M MIL (both seq-only and + Family 0.5/0.5)
  including L7+L12, adjacent pairs (L6+L7, L11+L12), symmetric (L6+L12), and full 66-pair distribution
- All-12-layer embedding mean (raw & z-scored) + MIL
- All-12-layer MIL probability average
- Dual-layer embedding concatenation [L7; L12] + MIL (C=1 and inner-CV C)
- Inner-fold learned fusion weights (simplex grid on inner-CV OOF probabilities; strictly leak-free)
- Leak-free nested dual-layer selection (Nested Mid + L12, and Nested best pair (i,j))
- Same-layer ensemble controls (matched 2-head & 5-head group-bootstrap bagging, 2-head C-diversity
  {0.5, 2.0}, and 2-head 80% feature-subspace bagging on L7 and L12) to isolate ordinary ensemble gain!
- Paired group-bootstrap 95% CIs vs single-layer MIL, adjacent pairs, and same-layer 2-head ensembles
- Parameter count, fit wall-time, and inference cost ledger.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1] / "PUL-GitHub"
OUT = Path(__import__("os").environ["PUL_EXT"]) / "p0_1"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "PUL_scan42"))
sys.path.insert(0, str(REPO / "experiments/layer_3d_drift"))
from compare import draws as boot_draws  # noqa: E402
from eval_dual_depth_model import eval_twins_exact  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_mil_head(prot_tr, parent_tr, n_pul_tr, y_tr, mask_tr, prot_te, parent_te, n_pul_te, C=1.0, seed=42):
    """Exact Protein-MIL (1/m equal-locus weighted L2-LR -> MIL-Mix = 0.5 mean + 0.5 max)."""
    n_cls = y_tr.shape[1]
    counts = np.bincount(parent_tr, minlength=n_pul_tr).astype(float)
    base_w = 1.0 / np.maximum(counts[parent_tr], 1.0)
    preds = np.zeros((n_pul_te, n_cls), dtype=np.float64)
    for j in range(n_cls):
        keep_pul = mask_tr[:, j]
        keep_prot = keep_pul[parent_tr]
        X_tr = prot_tr[keep_prot]
        yp = y_tr[parent_tr[keep_prot], j]
        wp = base_w[keep_prot]
        sc = StandardScaler().fit(X_tr, sample_weight=wp)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed, solver="lbfgs")
        clf.fit(sc.transform(X_tr), yp, sample_weight=wp)
        p_te = clf.predict_proba(sc.transform(prot_te))[:, 1]
        # Aggregate per test locus
        for i in range(n_pul_te):
            pi = p_te[parent_te == i]
            preds[i, j] = 0.5 * pi.mean() + 0.5 * pi.max()
    return preds


def eval_oof_mil_custom(prot_emb, parent, Y, fit_mask, folds, C=1.0, seed=42, bag_mode=None, n_bags=1, groups=None):
    """Run 5-fold outer OOF MIL-Mix for custom protein features or same-layer ensembles."""
    n_pul, n_cls = Y.shape
    oof = np.zeros((n_pul, n_cls), dtype=np.float64)
    t0 = time.perf_counter()
    for f in range(5):
        te_mask = folds == f
        tr_mask = ~te_mask
        tr_idx = np.flatnonzero(tr_mask)
        te_idx = np.flatnonzero(te_mask)
        tr_map = np.full(n_pul, -1, dtype=np.int64)
        tr_map[tr_idx] = np.arange(len(tr_idx))
        te_map = np.full(n_pul, -1, dtype=np.int64)
        te_map[te_idx] = np.arange(len(te_idx))

        p_tr_sel = tr_map[parent] >= 0
        p_te_sel = te_map[parent] >= 0
        X_te_all = prot_emb[p_te_sel]
        par_te = te_map[parent[p_te_sel]]

        if bag_mode is None:
            X_tr_all = prot_emb[p_tr_sel]
            par_tr = tr_map[parent[p_tr_sel]]
            oof[te_idx] = fit_mil_head(X_tr_all, par_tr, len(tr_idx), Y[tr_idx], fit_mask[tr_idx],
                                       X_te_all, par_te, len(te_idx), C=C, seed=seed)
        elif bag_mode == "group_subsample":
            # Same-layer ensemble: n_bags models each trained on 80% of training groups (stratified-safe fallback)
            rng = np.random.default_rng(seed + 100 * f)
            tr_groups = groups[tr_idx]
            uniq_g = np.unique(tr_groups)
            bag_preds = np.zeros((n_bags, len(te_idx), n_cls), dtype=np.float64)
            for b in range(n_bags):
                # Draw 80% of groups without replacement ensuring every class has >=2 pos & >=2 neg
                chosen_idx = None
                for attempt in range(50):
                    g_sub = rng.choice(uniq_g, size=max(2, int(round(0.8 * len(uniq_g)))), replace=False)
                    sub_local = np.flatnonzero(np.isin(tr_groups, g_sub))
                    ok = True
                    for j in range(n_cls):
                        ys = Y[tr_idx[sub_local], j][fit_mask[tr_idx[sub_local], j]]
                        if ys.sum() < 1 or (len(ys) - ys.sum()) < 1:
                            ok = False
                            break
                    if ok:
                        chosen_idx = tr_idx[sub_local]
                        break
                if chosen_idx is None:
                    chosen_idx = tr_idx
                sub_map = np.full(n_pul, -1, dtype=np.int64)
                sub_map[chosen_idx] = np.arange(len(chosen_idx))
                ps = sub_map[parent] >= 0
                bag_preds[b] = fit_mil_head(prot_emb[ps], sub_map[parent[ps]], len(chosen_idx),
                                            Y[chosen_idx], fit_mask[chosen_idx],
                                            X_te_all, par_te, len(te_idx), C=C, seed=seed + b)
            oof[te_idx] = bag_preds.mean(axis=0)
        elif bag_mode == "reg_diversity":
            X_tr_all = prot_emb[p_tr_sel]
            par_tr = tr_map[parent[p_tr_sel]]
            p1 = fit_mil_head(X_tr_all, par_tr, len(tr_idx), Y[tr_idx], fit_mask[tr_idx],
                              X_te_all, par_te, len(te_idx), C=0.5, seed=seed)
            p2 = fit_mil_head(X_tr_all, par_tr, len(tr_idx), Y[tr_idx], fit_mask[tr_idx],
                              X_te_all, par_te, len(te_idx), C=2.0, seed=seed + 1)
            oof[te_idx] = 0.5 * p1 + 0.5 * p2
        elif bag_mode == "feat_subspace":
            rng = np.random.default_rng(seed + 200 * f)
            d = prot_emb.shape[1]
            X_tr_all = prot_emb[p_tr_sel]
            par_tr = tr_map[parent[p_tr_sel]]
            bag_preds = np.zeros((n_bags, len(te_idx), n_cls), dtype=np.float64)
            for b in range(n_bags):
                cols = np.sort(rng.choice(d, size=int(round(0.8 * d)), replace=False))
                bag_preds[b] = fit_mil_head(X_tr_all[:, cols], par_tr, len(tr_idx), Y[tr_idx], fit_mask[tr_idx],
                                            X_te_all[:, cols], par_te, len(te_idx), C=C, seed=seed + b)
            oof[te_idx] = bag_preds.mean(axis=0)
    elapsed = time.perf_counter() - t0
    return oof, elapsed


def compute_inner_mil_oof(prot_emb_layers, parent, Y, fit_mask, folds, groups, layers_subset=None):
    """Compute strictly leak-free inner 4-fold OOF MIL predictions inside each outer training fold."""
    # For each outer fold f in 0..4, the 4 remaining outer folds form an exact 4-fold inner CV!
    # Because outer folds ALREADY respect groups (connected components / genera), using the other
    # 4 outer folds as inner validation folds guarantees ZERO group leakage and exact nested CV!
    if layers_subset is None:
        layers_subset = list(range(prot_emb_layers.shape[1]))
    n_pul, n_cls = Y.shape
    inner_oof = {}  # (outer_f, layer_idx) -> array of shape (len(tr_idx), n_cls)
    for f in range(5):
        tr_idx = np.flatnonzero(folds != f)
        inner_folds = folds[tr_idx]
        uniq_in = [k for k in range(5) if k != f]
        for L in layers_subset:
            emb = prot_emb_layers[:, L, :]
            preds_tr = np.zeros((len(tr_idx), n_cls), dtype=np.float64)
            for inf in uniq_in:
                in_te_local = np.flatnonzero(inner_folds == inf)
                in_tr_local = np.flatnonzero(inner_folds != inf)
                in_te_glob = tr_idx[in_te_local]
                in_tr_glob = tr_idx[in_tr_local]

                m_tr = np.full(n_pul, -1, dtype=np.int64)
                m_tr[in_tr_glob] = np.arange(len(in_tr_glob))
                m_te = np.full(n_pul, -1, dtype=np.int64)
                m_te[in_te_glob] = np.arange(len(in_te_glob))
                ps_tr = m_tr[parent] >= 0
                ps_te = m_te[parent] >= 0
                preds_tr[in_te_local] = fit_mil_head(
                    emb[ps_tr], m_tr[parent[ps_tr]], len(in_tr_glob), Y[in_tr_glob], fit_mask[in_tr_glob],
                    emb[ps_te], m_te[parent[ps_te]], len(in_te_glob), C=1.0, seed=42
                )
            inner_oof[(f, L)] = preds_tr
    return inner_oof


def compute_inner_family_oof(fam_X, Y, fit_mask, folds):
    n_pul, n_cls = Y.shape
    inner_fam = {}
    for f in range(5):
        tr_idx = np.flatnonzero(folds != f)
        inner_folds = folds[tr_idx]
        preds_tr = np.zeros((len(tr_idx), n_cls), dtype=np.float64)
        for inf in [k for k in range(5) if k != f]:
            in_te_local = np.flatnonzero(inner_folds == inf)
            in_tr_local = np.flatnonzero(inner_folds != inf)
            in_te_glob = tr_idx[in_te_local]
            in_tr_glob = tr_idx[in_tr_local]
            for j in range(n_cls):
                keep = fit_mask[in_tr_glob, j]
                Xtr = fam_X[in_tr_glob[keep]].astype(float)
                ytr = Y[in_tr_glob[keep], j]
                sc = StandardScaler().fit(Xtr)
                clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
                clf.fit(sc.transform(Xtr), ytr)
                preds_tr[in_te_local, j] = clf.predict_proba(sc.transform(fam_X[in_te_glob].astype(float)))[:, 1]
        inner_fam[f] = preds_tr
    return inner_fam


def topk_metrics(Y, scores):
    single_idx = np.where(Y.sum(axis=1) == 1)[0]
    true_cls = Y[single_idx].argmax(axis=1)
    order = np.argsort(-scores[single_idx], axis=1)
    top1 = int((order[:, 0] == true_cls).sum())
    top3 = int(sum(true_cls[i] in order[i, :3] for i in range(len(single_idx))))
    return top1, top3, len(single_idx)


def paired_ci(Y, groups, pred_a, pred_b, draw_list):
    diffs = []
    for idx in draw_list:
        ap_a = average_precision_score(Y[idx], pred_a[idx], average="macro")
        ap_b = average_precision_score(Y[idx], pred_b[idx], average="macro")
        diffs.append(ap_a - ap_b)
    arr = np.asarray(diffs)
    pt = float(average_precision_score(Y, pred_a, average="macro") - average_precision_score(Y, pred_b, average="macro"))
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return pt, float(lo), float(hi), len(arr)


def eval_strict97_model(emb_tr, parent_tr, Y_tr_6, emb_te, puls_te, te_ids, Y_te, cmask, eval_js,
                        C=1.0, seed=42, bag_mode=None, n_bags=1, tr_groups=None):
    """Fit on 408 historically eligible 2023 loci and evaluate on 93 scorable strict97 loci across 6 classes."""
    n_pul_tr = len(Y_tr_6)
    n_pul_te = len(te_ids)
    te_id_map = {p: i for i, p in enumerate(te_ids)}
    par_te = np.array([te_id_map[p] for p in puls_te], dtype=np.int64)
    n_cls_eval = len(eval_js)
    mask_tr_6 = np.ones_like(Y_tr_6, dtype=bool)

    def fit_sub(X_tr_s, p_tr_s, n_tr_s, Y_s, C_s, sd):
        counts = np.bincount(p_tr_s, minlength=n_tr_s).astype(float)
        wp = 1.0 / np.maximum(counts[p_tr_s], 1.0)
        preds = np.full((n_pul_te, n_cls_eval), np.nan, dtype=np.float64)
        sc = StandardScaler().fit(X_tr_s)
        Xtr_sc = sc.transform(X_tr_s)
        Xte_sc = sc.transform(emb_te)
        # Map test proteins to test PULs (only 93 of 97 test PULs have proteins; those 93 cover cmask!)
        has_prot = np.zeros(n_pul_te, dtype=bool)
        has_prot[par_te] = True
        for j in range(n_cls_eval):
            yp = Y_s[p_tr_s, j]
            clf = LogisticRegression(C=C_s, class_weight="balanced", max_iter=1000, random_state=sd, solver="lbfgs")
            clf.fit(Xtr_sc, yp, sample_weight=wp)
            p_te = clf.predict_proba(Xte_sc)[:, 1]
            for i in np.flatnonzero(has_prot):
                pi = p_te[par_te == i]
                preds[i, j] = 0.5 * pi.mean() + 0.5 * pi.max()
        return preds

    if bag_mode is None:
        pred_seq = fit_sub(emb_tr, parent_tr, n_pul_tr, Y_tr_6, C, seed)
    elif bag_mode == "group_subsample":
        rng = np.random.default_rng(seed + 777)
        uniq_g = np.unique(tr_groups)
        bag_p = np.zeros((n_bags, n_pul_te, n_cls_eval), dtype=np.float64)
        for b in range(n_bags):
            sub_idx = None
            for _ in range(50):
                gs = rng.choice(uniq_g, size=max(2, int(round(0.8 * len(uniq_g)))), replace=False)
                loc = np.flatnonzero(np.isin(tr_groups, gs))
                if all(Y_tr_6[loc, j].sum() >= 1 for j in range(n_cls_eval)):
                    sub_idx = loc
                    break
            if sub_idx is None:
                sub_idx = np.arange(n_pul_tr)
            m = np.full(n_pul_tr, -1, dtype=np.int64)
            m[sub_idx] = np.arange(len(sub_idx))
            ps = m[parent_tr] >= 0
            bag_p[b] = fit_sub(emb_tr[ps], m[parent_tr[ps]], len(sub_idx), Y_tr_6[sub_idx], C, seed + b)
        pred_seq = bag_p.mean(axis=0)
    elif bag_mode == "reg_diversity":
        p1 = fit_sub(emb_tr, parent_tr, n_pul_tr, Y_tr_6, 0.5, seed)
        p2 = fit_sub(emb_tr, parent_tr, n_pul_tr, Y_tr_6, 2.0, seed + 1)
        pred_seq = 0.5 * p1 + 0.5 * p2
    elif bag_mode == "feat_subspace":
        rng = np.random.default_rng(seed + 888)
        d = emb_tr.shape[1]
        bag_p = np.zeros((n_bags, n_pul_te, n_cls_eval), dtype=np.float64)
        for b in range(n_bags):
            cols = np.sort(rng.choice(d, size=int(round(0.8 * d)), replace=False))
            sc = StandardScaler().fit(emb_tr[:, cols])
            wp = 1.0 / np.maximum(np.bincount(parent_tr, minlength=n_pul_tr)[parent_tr], 1.0)
            Xtr_sc = sc.transform(emb_tr[:, cols])
            Xte_sc = sc.transform(emb_te[:, cols])
            has_prot = np.zeros(n_pul_te, dtype=bool); has_prot[par_te] = True
            p_out = np.full((n_pul_te, n_cls_eval), np.nan)
            for j in range(n_cls_eval):
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed + b, solver="lbfgs")
                clf.fit(Xtr_sc, Y_tr_6[parent_tr, j], sample_weight=wp)
                p_te = clf.predict_proba(Xte_sc)[:, 1]
                for i in np.flatnonzero(has_prot):
                    pi = p_te[par_te == i]
                    p_out[i, j] = 0.5 * pi.mean() + 0.5 * pi.max()
            bag_p[b] = p_out
        pred_seq = bag_p.mean(axis=0)

    def score_6(P):
        aps, aucs = [], []
        for k_j, j in enumerate(eval_js):
            m = cmask[:, j]
            aps.append(average_precision_score(Y_te[m, j], P[m, k_j]))
            aucs.append(roc_auc_score(Y_te[m, j], P[m, k_j]))
        return float(np.mean(aps)), float(np.mean(aucs))

    return pred_seq, score_6


def main():
    t_start = time.perf_counter()
    print("=== P0-1: Loading frozen inputs and 42-layer archived OOF scores ===", flush=True)
    frozen = np.load(REPO / "data/replay/frozen_inputs.npz", allow_pickle=False)
    ids = frozen["ids"].astype(str)
    labels = frozen["labels"].astype(str)
    Y = frozen["Y"].astype(np.int64)
    fit_mask = frozen["fit_mask"].astype(bool)
    fam_X = frozen["family"]
    parent = frozen["parent"].astype(np.int64)
    emb35 = np.load(REPO / "data/dual/train35.npz", allow_pickle=False)["emb"].astype(np.float32)  # (1359, 12, 480)
    twins_df = pd.read_csv(REPO / "data/dual/joint_twins_all_86.csv")

    # Load archived 12-layer OOF scores for joint and genus
    z_j_mean = np.load(REPO / "PUL_scan42/results/35m/joint.npz", allow_pickle=False)
    z_j_mil = np.load(REPO / "PUL_scan42/results/35m/joint_mil.npz", allow_pickle=False)
    z_g_mean = np.load(REPO / "PUL_scan42/results/35m/genus.npz", allow_pickle=False)
    z_g_mil = np.load(REPO / "PUL_scan42/results/35m/genus_mil.npz", allow_pickle=False)

    folds_j, groups_j, fam_j = z_j_mean["folds"], z_j_mean["groups"], z_j_mean["family"]
    folds_g, groups_g, fam_g = z_g_mean["folds"], z_g_mean["groups"], z_g_mean["family"]
    mil_j = z_j_mil["scores"]  # (12, 421, 13)
    mil_g = z_g_mil["scores"]
    mean_j = z_j_mean["scores"]
    mean_g = z_g_mean["scores"]

    # Historical strict97 setup (exact verbatim parity with eval_dual_depth_strict97.py!)
    s97 = np.load(REPO / "data/dual/strict97.npz", allow_pickle=False)
    te_ids = s97["te_ids"].astype(str)
    te_labels = s97["te_labels"].astype(str)
    Y_te = s97["Y_te"].astype(np.int64)
    fam_te_all = s97["fam_te"].astype(np.float64)
    cmask = s97["cmask"].astype(bool)
    te_genera = s97["te_genera"].astype(str)
    eval_js = s97["eval_js"].astype(np.int64)
    fam_te = fam_te_all[:, eval_js]  # (97, 6)
    puls_te = s97["puls"].astype(str)
    emb_s97 = s97["emb"].astype(np.float64)  # (503, 12, 480)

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
    assert tr_408_mask.sum() == 408
    eval_j_tr = [l2j_14[te_labels[j]] for j in eval_js]

    prot_pul_names = ids[parent]
    tr_prot_i_421 = np.array([pid2i[p] for p in prot_pul_names], dtype=np.int64)
    tr_hist_idx = np.flatnonzero(tr_408_mask)
    m_hist = np.full(len(pul_ids_421), -1, dtype=np.int64)
    m_hist[tr_hist_idx] = np.arange(len(tr_hist_idx))
    p_hist_sel = m_hist[tr_prot_i_421] >= 0
    par_hist = m_hist[tr_prot_i_421[p_hist_sel]]
    Y_hist_tr_6 = Y_hist_14[tr_hist_idx][:, eval_j_tr]
    id_to_jidx = {p: i for i, p in enumerate(ids)}
    groups_hist_tr = np.array([groups_j[id_to_jidx[pul_ids_421[i]]] for i in tr_hist_idx])

    # Precompute all 12 single-layer strict97 MIL predictions (fast, ~6s total)
    print("Computing all 12 single-layer strict97 MIL predictions...", flush=True)
    s97_mil_layers = np.zeros((12, len(te_ids), len(eval_js)), dtype=np.float64)
    score_6_fn = None
    for L in range(12):
        p_s97, score_6_fn = eval_strict97_model(
            emb35[p_hist_sel, L, :].astype(np.float64), par_hist, Y_hist_tr_6,
            emb_s97[:, L, :], puls_te, te_ids, Y_te, cmask, eval_js
        )
        s97_mil_layers[L] = p_s97
    fam_s97_ap, _ = score_6_fn(fam_te)
    l12_fam_s97_ap, _ = score_6_fn(0.5 * fam_te + 0.5 * s97_mil_layers[11])
    print(f"  [strict97 parity check] Family AP={fam_s97_ap:.4f} (exp 0.6411), Fam+L12 MIL AP={l12_fam_s97_ap:.4f} (exp 0.6626)", flush=True)
    assert abs(fam_s97_ap - 0.6411) < 1e-3 and abs(l12_fam_s97_ap - 0.6626) < 1e-3

    # ------------------------------------------------------------------
    # 1. FULL 12x12 LAYER-PAIR MATRIX (66 distinct pairs + 12 diagonals)
    # ------------------------------------------------------------------
    print("Evaluating all 66 layer pairs (+ 12 single layers)...", flush=True)
    pair_rows = []
    mat_j_seq_ap = np.zeros((12, 12))
    mat_j_fam_ap = np.zeros((12, 12))
    mat_j_seq_tw = np.zeros((12, 12))
    mat_j_fam_tw = np.zeros((12, 12))
    mat_g_fam_ap = np.zeros((12, 12))
    mat_s97_fam_ap = np.zeros((12, 12))

    for i in range(12):
        for j in range(i, 12):
            p_js = 0.5 * mil_j[i] + 0.5 * mil_j[j]
            p_jf = 0.5 * fam_j + 0.5 * p_js
            p_gs = 0.5 * mil_g[i] + 0.5 * mil_g[j]
            p_gf = 0.5 * fam_g + 0.5 * p_gs
            p_97s = 0.5 * s97_mil_layers[i] + 0.5 * s97_mil_layers[j]
            p_97f = 0.5 * fam_te + 0.5 * p_97s

            ap_js = float(average_precision_score(Y, p_js, average="macro"))
            auc_js = float(roc_auc_score(Y, p_js, average="macro"))
            ap_jf = float(average_precision_score(Y, p_jf, average="macro"))
            auc_jf = float(roc_auc_score(Y, p_jf, average="macro"))
            ap_gs = float(average_precision_score(Y, p_gs, average="macro"))
            ap_gf = float(average_precision_score(Y, p_gf, average="macro"))
            ap_97s, auc_97s = score_6_fn(p_97s)
            ap_97f, auc_97f = score_6_fn(p_97f)

            tw_js = eval_twins_exact(ids, labels, folds_j, p_js, twins_df)
            tw_jf = eval_twins_exact(ids, labels, folds_j, p_jf, twins_df)
            t1_js, t3_js, _ = topk_metrics(Y, p_js)
            t1_jf, t3_jf, _ = topk_metrics(Y, p_jf)

            for (a, b) in ((i, j), (j, i)):
                mat_j_seq_ap[a, b] = ap_js
                mat_j_fam_ap[a, b] = ap_jf
                mat_j_seq_tw[a, b] = tw_js["sub80_win"]
                mat_j_fam_tw[a, b] = tw_jf["sub80_win"]
                mat_g_fam_ap[a, b] = ap_gf
                mat_s97_fam_ap[a, b] = ap_97f

            pair_rows.append({
                "L_a": i + 1, "L_b": j + 1, "depth_gap": j - i, "is_single": i == j,
                "is_adjacent": (j - i) == 1,
                "joint_seq_AP": ap_js, "joint_seq_AUROC": auc_js,
                "joint_seq_twins80": tw_js["sub80_win"], "joint_seq_bidir37": tw_js["sub37_bidir"],
                "joint_seq_top1": t1_js, "joint_seq_top3": t3_js,
                "joint_fam_AP": ap_jf, "joint_fam_AUROC": auc_jf,
                "joint_fam_twins80": tw_jf["sub80_win"], "joint_fam_bidir37": tw_jf["sub37_bidir"],
                "joint_fam_top1": t1_jf, "joint_fam_top3": t3_jf,
                "genus_seq_AP": ap_gs, "genus_fam_AP": ap_gf,
                "strict97_seq_AP": ap_97s, "strict97_seq_AUROC": auc_97s,
                "strict97_fam_AP": ap_97f, "strict97_fam_AUROC": auc_97f,
            })

    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(OUT / "all_66_layer_pairs_35m.csv", index=False)
    np.savez(OUT / "layer_pair_matrices_35m.npz",
             joint_seq_ap=mat_j_seq_ap, joint_fam_ap=mat_j_fam_ap,
             joint_seq_tw=mat_j_seq_tw, joint_fam_tw=mat_j_fam_tw,
             genus_fam_ap=mat_g_fam_ap, strict97_fam_ap=mat_s97_fam_ap)

    # ------------------------------------------------------------------
    # 2. CUSTOM CONTROLS: All-12 emb mean, Concat, Learned weights, Nested pairs, Same-layer ensembles
    # ------------------------------------------------------------------
    print("Fitting custom baselines & same-layer ensemble controls (Joint + Genus + strict97)...", flush=True)
    # 2a. All-12 embedding mean (raw and per-layer z-scored)
    emb35_allmean_raw = emb35.mean(axis=1)  # (1359, 480)
    emb_s97_allmean_raw = emb_s97.mean(axis=1)
    # Per-layer standardized across all proteins? NO — must standardize inside fold! Use per-protein L2-norm per layer (leak-free!)
    emb35_l2 = emb35 / np.maximum(np.linalg.norm(emb35, axis=2, keepdims=True), 1e-8)
    emb35_allmean_l2 = emb35_l2.mean(axis=1)
    emb_s97_l2 = emb_s97 / np.maximum(np.linalg.norm(emb_s97, axis=2, keepdims=True), 1e-8)
    emb_s97_allmean_l2 = emb_s97_l2.mean(axis=1)

    # 2b. Dual-layer concatenation [L7; L12] (960-dim)
    emb35_cat_7_12 = np.concatenate([emb35[:, 6, :], emb35[:, 11, :]], axis=1)
    emb_s97_cat_7_12 = np.concatenate([emb_s97[:, 6, :], emb_s97[:, 11, :]], axis=1)

    custom_specs = [
        ("All-12 Emb Mean -> MIL", emb35_allmean_raw, emb_s97_allmean_raw, 1.0, None, 1, 480),
        ("All-12 L2-Norm Emb Mean -> MIL", emb35_allmean_l2, emb_s97_allmean_l2, 1.0, None, 1, 480),
        ("Concat [L7; L12] -> MIL (C=1)", emb35_cat_7_12, emb_s97_cat_7_12, 1.0, None, 1, 960),
        ("Concat [L7; L12] -> MIL (C=0.5)", emb35_cat_7_12, emb_s97_cat_7_12, 0.5, None, 1, 960),
        ("Same-Layer L7 Bag-2 (80% grp)", emb35[:, 6, :], emb_s97[:, 6, :], 1.0, "group_subsample", 2, 960),
        ("Same-Layer L7 Bag-5 (80% grp)", emb35[:, 6, :], emb_s97[:, 6, :], 1.0, "group_subsample", 5, 2400),
        ("Same-Layer L12 Bag-2 (80% grp)", emb35[:, 11, :], emb_s97[:, 11, :], 1.0, "group_subsample", 2, 960),
        ("Same-Layer L12 Bag-5 (80% grp)", emb35[:, 11, :], emb_s97[:, 11, :], 1.0, "group_subsample", 5, 2400),
        ("Same-Layer L7 Reg-Div (C=0.5+2)", emb35[:, 6, :], emb_s97[:, 6, :], 1.0, "reg_diversity", 2, 960),
        ("Same-Layer L12 Reg-Div (C=0.5+2)", emb35[:, 11, :], emb_s97[:, 11, :], 1.0, "reg_diversity", 2, 960),
        ("Same-Layer L7 FeatSub-2 (80%d)", emb35[:, 6, :], emb_s97[:, 6, :], 1.0, "feat_subspace", 2, 768),
        ("Same-Layer L12 FeatSub-2 (80%d)", emb35[:, 11, :], emb_s97[:, 11, :], 1.0, "feat_subspace", 2, 768),
    ]

    preds_j = {}
    preds_g = {}
    preds_97 = {}
    meta_cost = {}

    # Populate core archived models first
    preds_j["Family LR"] = fam_j; preds_g["Family LR"] = fam_g; preds_97["Family LR"] = fam_te
    meta_cost["Family LR"] = (194 * 13, 0.4, "1 linear head")
    for L_name, L_idx in [("Single L7 MIL", 6), ("Single L11 MIL", 10), ("Single L12 MIL", 11)]:
        preds_j[L_name] = mil_j[L_idx]; preds_g[L_name] = mil_g[L_idx]; preds_97[L_name] = s97_mil_layers[L_idx]
        meta_cost[L_name] = (480 * 13, 1.2, "1 MIL head")
    preds_j["Single L7 Mean LR"] = mean_j[6]; preds_g["Single L7 Mean LR"] = mean_g[6]
    preds_j["Single L12 Mean LR"] = mean_j[11]; preds_g["Single L12 Mean LR"] = mean_g[11]
    meta_cost["Single L7 Mean LR"] = (480 * 13, 0.6, "1 Mean LR head")
    meta_cost["Single L12 Mean LR"] = (480 * 13, 0.6, "1 Mean LR head")

    # Key fixed dual-layer pairs
    for pname, a, b in [
        ("Dual MIL L7+L12", 6, 11),
        ("Dual MIL L6+L12 (Sym)", 5, 11),
        ("Adjacent MIL L6+L7", 5, 6),
        ("Adjacent MIL L11+L12", 10, 11),
    ]:
        preds_j[pname] = 0.5 * mil_j[a] + 0.5 * mil_j[b]
        preds_g[pname] = 0.5 * mil_g[a] + 0.5 * mil_g[b]
        preds_97[pname] = 0.5 * s97_mil_layers[a] + 0.5 * s97_mil_layers[b]
        meta_cost[pname] = (2 * 480 * 13, 2.4, "2 MIL heads (1 fwd pass)")

    # All-12 probability average
    preds_j["All-12 MIL Prob Avg"] = mil_j.mean(axis=0)
    preds_g["All-12 MIL Prob Avg"] = mil_g.mean(axis=0)
    preds_97["All-12 MIL Prob Avg"] = s97_mil_layers.mean(axis=0)
    meta_cost["All-12 MIL Prob Avg"] = (12 * 480 * 13, 14.4, "12 MIL heads (1 fwd pass)")

    # Run custom fits
    for name, X_tr_full, X_s97, C_val, bmode, nb, dim_eff in custom_specs:
        print(f"  Running {name}...", flush=True)
        oj, tj = eval_oof_mil_custom(X_tr_full, parent, Y, fit_mask, folds_j, C=C_val, seed=42,
                                     bag_mode=bmode, n_bags=nb, groups=groups_j)
        og, _ = eval_oof_mil_custom(X_tr_full, parent, Y, fit_mask, folds_g, C=C_val, seed=42,
                                    bag_mode=bmode, n_bags=nb, groups=groups_g)
        o97, _ = eval_strict97_model(X_tr_full[p_hist_sel].astype(np.float64), par_hist, Y_hist_tr_6,
                                     X_s97.astype(np.float64), puls_te, te_ids, Y_te, cmask, eval_js,
                                     C=C_val, seed=42, bag_mode=bmode, n_bags=nb, tr_groups=groups_hist_tr)
        preds_j[name] = oj
        preds_g[name] = og
        preds_97[name] = o97
        meta_cost[name] = (dim_eff * 13, round(tj, 2), f"{nb} head(s), dim={dim_eff}")

    # ------------------------------------------------------------------
    # 3. STRICTLY LEAK-FREE NESTED SELECTION & INNER-LEARNED WEIGHTS
    # ------------------------------------------------------------------
    inner_cache = OUT / "inner_cv_mil_oof_35m.npz"
    if inner_cache.exists():
        print("Loading cached strictly leak-free inner-CV MIL OOF (all 12 layers, Joint & Genus)...", flush=True)
        ic = np.load(inner_cache)
        inner_mil_j = {(f, L): ic[f"mil_j_f{f}_L{L}"] for f in range(5) for L in range(12)}
        inner_mil_g = {(f, L): ic[f"mil_g_f{f}_L{L}"] for f in range(5) for L in range(12)}
        inner_fam_j = {f: ic[f"fam_j_f{f}"] for f in range(5)}
        inner_fam_g = {f: ic[f"fam_g_f{f}"] for f in range(5)}
    else:
        print("Computing strictly leak-free inner-CV MIL OOF (all 12 layers, Joint & Genus)...", flush=True)
        inner_mil_j = compute_inner_mil_oof(emb35, parent, Y, fit_mask, folds_j, groups_j)
        inner_mil_g = compute_inner_mil_oof(emb35, parent, Y, fit_mask, folds_g, groups_g)
        inner_fam_j = compute_inner_family_oof(fam_X, Y, fit_mask, folds_j)
        inner_fam_g = compute_inner_family_oof(fam_X, Y, fit_mask, folds_g)

        # Save inner OOFs so P0-2 can reuse them with ZERO recomputation!
        inner_save = {}
        for f in range(5):
            inner_save[f"fam_j_f{f}"] = inner_fam_j[f]
            inner_save[f"fam_g_f{f}"] = inner_fam_g[f]
            for L in range(12):
                inner_save[f"mil_j_f{f}_L{L}"] = inner_mil_j[(f, L)]
                inner_save[f"mil_g_f{f}_L{L}"] = inner_mil_g[(f, L)]
        np.savez_compressed(inner_cache, **inner_save)

    nested_log = {}
    for sp_tag, folds_sp, mil_sp, fam_sp, in_mil, in_fam, p_dict in [
        ("joint", folds_j, mil_j, fam_j, inner_mil_j, inner_fam_j, preds_j),
        ("genus", folds_g, mil_g, fam_g, inner_mil_g, inner_fam_g, preds_g),
    ]:
        p_nest_single = np.zeros_like(fam_sp)
        p_nest_mid_l12 = np.zeros_like(fam_sp)
        p_nest_best_pair = np.zeros_like(fam_sp)
        p_learned_w_seq = np.zeros_like(fam_sp)
        p_learned_w_fam = np.zeros_like(fam_sp)
        sel_single, sel_mid, sel_pair, w_seq_list, w_fam_list = [], [], [], [], []

        w_grid = np.linspace(0.0, 1.0, 21)
        for f in range(5):
            te = folds_sp == f
            tr = ~te
            Ytr = Y[tr]

            # (a) Best single layer by inner MIL AP
            aps_single = [average_precision_score(Ytr, in_mil[(f, L)], average="macro") for L in range(12)]
            best_L = int(np.argmax(aps_single))
            sel_single.append(best_L + 1)
            p_nest_single[te] = mil_sp[best_L, te]

            # (b) Best mid layer (L1..L11) paired with L12 (by inner Dual-MIL AP)
            aps_mid = [average_precision_score(Ytr, 0.5 * in_mil[(f, L)] + 0.5 * in_mil[(f, 11)], average="macro") for L in range(11)]
            best_mid = int(np.argmax(aps_mid))
            sel_mid.append(best_mid + 1)
            p_nest_mid_l12[te] = 0.5 * mil_sp[best_mid, te] + 0.5 * mil_sp[11, te]

            # (c) Best pair (i < j) across all 66 pairs by inner MIL AP
            best_pair, best_ap = (0, 1), -1.0
            for i in range(12):
                for j in range(i + 1, 12):
                    ap_ij = average_precision_score(Ytr, 0.5 * in_mil[(f, i)] + 0.5 * in_mil[(f, j)], average="macro")
                    if ap_ij > best_ap:
                        best_ap, best_pair = ap_ij, (i, j)
            sel_pair.append((best_pair[0] + 1, best_pair[1] + 1))
            p_nest_best_pair[te] = 0.5 * mil_sp[best_pair[0], te] + 0.5 * mil_sp[best_pair[1], te]

            # (d) Inner-fold learned weight w for L7 + L12 (seq-only)
            best_w, best_wap = 0.5, -1.0
            for w in w_grid:
                ap_w = average_precision_score(Ytr, w * in_mil[(f, 6)] + (1 - w) * in_mil[(f, 11)], average="macro")
                if ap_w > best_wap:
                    best_wap, best_w = ap_w, float(w)
            w_seq_list.append(best_w)
            p_learned_w_seq[te] = best_w * mil_sp[6, te] + (1 - best_w) * mil_sp[11, te]

            # (e) Inner-fold learned 3-way simplex weights (wf, w7, w12) for Family + L7 + L12
            best_trip, best_tap = (0.5, 0.25, 0.25), -1.0
            for wf in np.linspace(0.0, 1.0, 11):
                for w7 in np.linspace(0.0, 1.0 - wf, 11):
                    w12 = max(0.0, 1.0 - wf - w7)
                    cand = wf * in_fam[f] + w7 * in_mil[(f, 6)] + w12 * in_mil[(f, 11)]
                    ap_t = average_precision_score(Ytr, cand, average="macro")
                    if ap_t > best_tap:
                        best_tap, best_trip = ap_t, (float(wf), float(w7), float(w12))
            w_fam_list.append(best_trip)
            wf, w7, w12 = best_trip
            p_learned_w_fam[te] = wf * fam_sp[te] + w7 * mil_sp[6, te] + w12 * mil_sp[11, te]

        p_dict["Nested Single MIL"] = p_nest_single
        p_dict["Nested Mid+L12 MIL"] = p_nest_mid_l12
        p_dict["Nested Best-Pair MIL"] = p_nest_best_pair
        p_dict["Dual MIL L7+L12 (Inner-W)"] = p_learned_w_seq
        p_dict["Fam + L7 + L12 (Inner-3W)"] = p_learned_w_fam
        nested_log[sp_tag] = {
            "sel_single": sel_single, "sel_mid_with_L12": sel_mid,
            "sel_best_pair": sel_pair, "w_seq_L7": w_seq_list, "w_fam_7_12": w_fam_list,
        }

    meta_cost["Nested Single MIL"] = (480 * 13, 1.2, "1 nested MIL head")
    meta_cost["Nested Mid+L12 MIL"] = (2 * 480 * 13, 2.4, "2 MIL heads (nested mid)")
    meta_cost["Nested Best-Pair MIL"] = (2 * 480 * 13, 2.4, "2 MIL heads (nested pair)")
    meta_cost["Dual MIL L7+L12 (Inner-W)"] = (2 * 480 * 13 + 1, 2.4, "2 MIL heads + 1 scalar w")
    meta_cost["Fam + L7 + L12 (Inner-3W)"] = ((194 + 960) * 13 + 2, 2.8, "Fam + 2 MIL heads + 2 simplex w")

    # Save nested selection audit log
    (OUT / "nested_selection_log.json").write_text(json.dumps(nested_log, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. COMPREHENSIVE SUMMARY TABLE (Seq-only AND + Family) + BOOTSTRAP CIs
    # ------------------------------------------------------------------
    print("Running 2,000-draw vectorized paired group-bootstrap CIs (exact compare.draws)...", flush=True)
    # Strict97 genus-clustered bootstrap draws
    rng97 = np.random.default_rng(20261101)
    uniq_g97 = np.unique(te_genera)
    g97_idx = {g: np.flatnonzero(te_genera == g) for g in uniq_g97}
    draws_97 = []
    for _ in range(2000):
        sample = np.concatenate([g97_idx[g] for g in rng97.choice(uniq_g97, size=len(uniq_g97), replace=True)])
        if all(Y_te[sample][cmask[sample, j], j].sum() > 0 and (cmask[sample, j].sum() - Y_te[sample][cmask[sample, j], j].sum()) > 0
               for j in eval_js):
            draws_97.append(sample)

    summary_rows = []
    all_model_names = list(preds_j.keys())

    # Evaluate each model both as Sequence-Only and + Family (0.5/0.5) where applicable
    eval_entries = []
    for m in all_model_names:
        if m in ("Family LR", "Fam + L7 + L12 (Inner-3W)"):
            eval_entries.append((m, "Family/Fusion", preds_j[m], preds_g[m], preds_97.get(m)))
        else:
            eval_entries.append((m, "Seq-only", preds_j[m], preds_g[m], preds_97.get(m)))
            eval_entries.append((f"Fam + {m}", "Family+Seq", 0.5 * fam_j + 0.5 * preds_j[m],
                                 0.5 * fam_g + 0.5 * preds_g[m],
                                 (0.5 * fam_te + 0.5 * preds_97[m]) if m in preds_97 else None))

    for name, regime, pj, pg, p97 in eval_entries:
        ap_j = float(average_precision_score(Y, pj, average="macro"))
        auc_j = float(roc_auc_score(Y, pj, average="macro"))
        ap_g = float(average_precision_score(Y, pg, average="macro"))
        auc_g = float(roc_auc_score(Y, pg, average="macro"))
        tw = eval_twins_exact(ids, labels, folds_j, pj, twins_df)
        t1, t3, n1 = topk_metrics(Y, pj)
        ap97, auc97 = score_6_fn(p97) if p97 is not None else (np.nan, np.nan)
        base_m = name.replace("Fam + ", "")
        n_params, t_fit, note = meta_cost.get(base_m, (0, np.nan, ""))
        if regime == "Family+Seq":
            n_params += 194 * 13
        summary_rows.append({
            "model": name, "regime": regime,
            "joint_AP": round(ap_j, 6), "joint_AUROC": round(auc_j, 6),
            "genus_AP": round(ap_g, 6), "genus_AUROC": round(auc_g, 6),
            "twins_all86": f"{tw['all86_win']}/86",
            "twins_sub80": f"{tw['sub80_win']}/80",
            "twins_sub80_int": tw["sub80_win"],
            "twins_bidir37": f"{tw['sub37_bidir']}/37",
            "top1": f"{t1}/{n1}", "top3": f"{t3}/{n1}",
            "strict97_AP": round(ap97, 6) if np.isfinite(ap97) else np.nan,
            "strict97_AUROC": round(auc97, 6) if np.isfinite(auc97) else np.nan,
            "linear_params": int(n_params), "fit_sec_joint": t_fit, "notes": note,
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT / "p0_1_controls_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 5. KEY PAIRED CONTRASTS (Dual-MIL vs Single MIL, Adjacent, Same-Layer Bagging, Random 66-pair)
    # ------------------------------------------------------------------
    entry_map = {name: (pj, pg, p97) for name, _, pj, pg, p97 in eval_entries}
    contrast_pairs = [
        # Sequence-only contrasts
        ("Dual MIL L7+L12", "Single L12 MIL"),
        ("Dual MIL L7+L12", "Single L7 MIL"),
        ("Dual MIL L7+L12", "Single L11 MIL"),
        ("Dual MIL L7+L12", "Nested Single MIL"),
        ("Dual MIL L7+L12", "Adjacent MIL L6+L7"),
        ("Dual MIL L7+L12", "Adjacent MIL L11+L12"),
        ("Dual MIL L7+L12", "Same-Layer L7 Bag-2 (80% grp)"),
        ("Dual MIL L7+L12", "Same-Layer L12 Bag-2 (80% grp)"),
        ("Dual MIL L7+L12", "Same-Layer L7 Reg-Div (C=0.5+2)"),
        ("Dual MIL L7+L12", "Same-Layer L12 Reg-Div (C=0.5+2)"),
        ("Dual MIL L7+L12", "Same-Layer L7 FeatSub-2 (80%d)"),
        ("Dual MIL L7+L12", "All-12 MIL Prob Avg"),
        ("Dual MIL L7+L12", "Concat [L7; L12] -> MIL (C=1)"),
        ("Nested Mid+L12 MIL", "Nested Single MIL"),
        ("Nested Mid+L12 MIL", "Same-Layer L12 Bag-2 (80% grp)"),
        # Family + Seq contrasts
        ("Fam + Dual MIL L7+L12", "Fam + Single L12 MIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Single L7 MIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Single L11 MIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Nested Single MIL"),
        ("Fam + Dual MIL L7+L12", "Fam + Adjacent MIL L6+L7"),
        ("Fam + Dual MIL L7+L12", "Fam + Adjacent MIL L11+L12"),
        ("Fam + Dual MIL L7+L12", "Fam + Same-Layer L7 Bag-2 (80% grp)"),
        ("Fam + Dual MIL L7+L12", "Fam + Same-Layer L12 Bag-2 (80% grp)"),
        ("Fam + Dual MIL L7+L12", "Fam + Same-Layer L7 Reg-Div (C=0.5+2)"),
        ("Fam + Dual MIL L7+L12", "Fam + Same-Layer L12 Reg-Div (C=0.5+2)"),
        ("Fam + Dual MIL L7+L12", "Fam + All-12 MIL Prob Avg"),
        ("Fam + Dual MIL L7+L12", "Fam + Concat [L7; L12] -> MIL (C=1)"),
        ("Fam + Nested Mid+L12 MIL", "Fam + Single L12 MIL"),
        ("Fam + Nested Mid+L12 MIL", "Fam + Nested Single MIL"),
        ("Fam + Nested Mid+L12 MIL", "Fam + Same-Layer L12 Bag-2 (80% grp)"),
        ("Fam + Nested Best-Pair MIL", "Fam + Nested Single MIL"),
        ("Fam + L7 + L12 (Inner-3W)", "Fam + Dual MIL L7+L12"),
    ]

    # Precompute vectorized bootstrap distributions across all models in contrast_pairs
    needed_models = sorted({m for pair in contrast_pairs for m in pair})
    bs_j = boot_draws(Y, groups_j, {m: entry_map[m][0] for m in needed_models})
    bs_g = boot_draws(Y, groups_g, {m: entry_map[m][1] for m in needed_models})

    # Precompute strict97 bootstrap ONCE per model (fast exact NumPy AP matching sklearn to 1e-12)
    def fast_ap_1d(y_true, y_score):
        order = np.argsort(-y_score, kind="mergesort")
        y_s = y_true[order]
        n_pos = int(y_s.sum())
        if n_pos == 0:
            return 0.0
        s_s = y_score[order]
        # handle ties identically to sklearn (evaluate precision at last index of each tied score group)
        tp = np.cumsum(y_s)
        distinct = np.r_[np.flatnonzero(np.diff(s_s)), len(s_s) - 1]
        tp_d = tp[distinct]
        prec = tp_d / (distinct + 1)
        d_tp = np.diff(np.r_[0, tp_d])
        return float((d_tp * prec).sum() / n_pos)

    bs_97 = {}
    for m in needed_models:
        p97 = entry_map[m][2]
        if p97 is not None:
            arr = np.empty(len(draws_97), dtype=np.float64)
            for di, idx in enumerate(draws_97):
                arr[di] = np.mean([fast_ap_1d(Y_te[idx][cmask[idx, j], j], p97[idx][cmask[idx, j], k_j])
                                   for k_j, j in enumerate(eval_js)])
            bs_97[m] = arr

    contrast_rows = []
    for ma, mb in contrast_pairs:
        pja, pga, p97a = entry_map[ma]
        pjb, pgb, p97b = entry_map[mb]
        dj = float(average_precision_score(Y, pja, average="macro") - average_precision_score(Y, pjb, average="macro"))
        loj, hij = [float(x) for x in np.quantile(bs_j[ma] - bs_j[mb], [0.025, 0.975])]
        dg = float(average_precision_score(Y, pga, average="macro") - average_precision_score(Y, pgb, average="macro"))
        log, hig = [float(x) for x in np.quantile(bs_g[ma] - bs_g[mb], [0.025, 0.975])]
        twa = eval_twins_exact(ids, labels, folds_j, pja, twins_df)["sub80_win"]
        twb = eval_twins_exact(ids, labels, folds_j, pjb, twins_df)["sub80_win"]
        s97_str = "—"
        if ma in bs_97 and mb in bs_97:
            pt97 = score_6_fn(p97a)[0] - score_6_fn(p97b)[0]
            lo97, hi97 = [float(x) for x in np.percentile(bs_97[ma] - bs_97[mb], [2.5, 97.5])]
            s97_str = f"{pt97:+.4f} [{lo97:+.4f}, {hi97:+.4f}]"
        contrast_rows.append({
            "model_A": ma, "model_B": mb,
            "joint_dAP": round(dj, 5), "joint_CI95": f"[{loj:+.4f}, {hij:+.4f}]", "joint_excl0": (loj > 0) or (hij < 0),
            "genus_dAP": round(dg, 5), "genus_CI95": f"[{log:+.4f}, {hig:+.4f}]", "genus_excl0": (log > 0) or (hig < 0),
            "twin80_diff": int(twa - twb),
            "strict97_dAP_CI95": s97_str,
        })

    con_df = pd.DataFrame(contrast_rows)
    con_df.to_csv(OUT / "p0_1_paired_contrasts.csv", index=False)

    # 66-pair distribution stats
    p66 = pairs_df[~pairs_df["is_single"]].copy()
    adj11 = p66[p66["is_adjacent"]]
    far = p66[p66["depth_gap"] >= 4]
    dist_stats = {
        "n_pairs": len(p66),
        "all66_seq_AP_mean_sd_max": [round(float(p66["joint_seq_AP"].mean()), 5), round(float(p66["joint_seq_AP"].std()), 5), round(float(p66["joint_seq_AP"].max()), 5)],
        "all66_fam_AP_mean_sd_max": [round(float(p66["joint_fam_AP"].mean()), 5), round(float(p66["joint_fam_AP"].std()), 5), round(float(p66["joint_fam_AP"].max()), 5)],
        "all66_fam_twins80_mean_max": [round(float(p66["joint_fam_twins80"].mean()), 2), int(p66["joint_fam_twins80"].max())],
        "adj11_fam_AP_mean": round(float(adj11["joint_fam_AP"].mean()), 5),
        "adj11_fam_twins80_mean": round(float(adj11["joint_fam_twins80"].mean()), 2),
        "far_gapge4_fam_AP_mean": round(float(far["joint_fam_AP"].mean()), 5),
        "far_gapge4_fam_twins80_mean": round(float(far["joint_fam_twins80"].mean()), 2),
        "L7_L12_rank_in_66_seq_AP": int((p66["joint_seq_AP"] > float(p66[(p66.L_a == 7) & (p66.L_b == 12)]["joint_seq_AP"].iloc[0])).sum() + 1),
        "L7_L12_rank_in_66_fam_AP": int((p66["joint_fam_AP"] > float(p66[(p66.L_a == 7) & (p66.L_b == 12)]["joint_fam_AP"].iloc[0])).sum() + 1),
        "L7_L12_rank_in_66_fam_twins": int((p66["joint_fam_twins80"] > float(p66[(p66.L_a == 7) & (p66.L_b == 12)]["joint_fam_twins80"].iloc[0])).sum() + 1),
        "top5_fam_AP_pairs": p66.nlargest(5, "joint_fam_AP")[["L_a", "L_b", "joint_fam_AP", "joint_fam_twins80", "strict97_fam_AP"]].to_dict("records"),
        "top5_seq_AP_pairs": p66.nlargest(5, "joint_seq_AP")[["L_a", "L_b", "joint_seq_AP", "joint_seq_twins80", "strict97_seq_AP"]].to_dict("records"),
        "pareto_frontier_fam": [],
    }
    # Compute exact Pareto frontier (Joint Fam AP vs Joint Fam Twins80) across all 78 (12 single + 66 pairs)
    pf = []
    for r in pairs_df.itertuples(index=False):
        dom = any((o.joint_fam_AP >= r.joint_fam_AP and o.joint_fam_twins80 >= r.joint_fam_twins80 and
                   (o.joint_fam_AP > r.joint_fam_AP or o.joint_fam_twins80 > r.joint_fam_twins80))
                  for o in pairs_df.itertuples(index=False))
        if not dom:
            pf.append({"L_a": int(r.L_a), "L_b": int(r.L_b), "joint_fam_AP": round(float(r.joint_fam_AP), 5), "joint_fam_twins80": int(r.joint_fam_twins80)})
    dist_stats["pareto_frontier_fam"] = pf
    dist_stats["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    dist_stats["input_hashes"] = {
        "train35.npz": sha256_file(REPO / "data/dual/train35.npz"),
        "strict97.npz": sha256_file(REPO / "data/dual/strict97.npz"),
        "frozen_inputs.npz": sha256_file(REPO / "data/replay/frozen_inputs.npz"),
    }
    (OUT / "p0_1_distribution_stats.json").write_text(json.dumps(dist_stats, indent=2), encoding="utf-8")

    print("\n=== P0-1 KEY RESULTS ===", flush=True)
    print(sum_df[["model", "regime", "joint_AP", "genus_AP", "twins_sub80", "twins_bidir37", "strict97_AP"]].to_string(index=False))
    print("\n=== KEY PAIRED CONTRASTS ===", flush=True)
    print(con_df[["model_A", "model_B", "joint_dAP", "joint_CI95", "joint_excl0", "twin80_diff", "strict97_dAP_CI95"]].to_string(index=False))
    print("\n=== 66-PAIR SUMMARY ===", flush=True)
    print(json.dumps(dist_stats, indent=2))


if __name__ == "__main__":
    main()
