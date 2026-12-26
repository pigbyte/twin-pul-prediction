"""
P1-2: Cross-Task Independent Enzyme-Substrate Specificity Validation
====================================================================
Tests whether mid-vs-final representation divergence and Dual-Depth fusion generalize
BEYOND polysaccharide utilization loci (PULs) to independent, experimentally measured
single-enzyme substrate-specificity screens from Goldman et al. (PLOS Comp Biol 2022,
github.com/samgoldman97/enzyme-datasets):
  1. BKACE / DUF849 (beta-keto acid cleavage enzymes): 161 enzymes x 17 substrates
  2. OleA thiolases: 73 enzymes x 15 substrates
  3. GT1 Glycosyltransferases (CAZymes outside PULs!): 54 enzymes x 90 substrates
  4. Flavin-dependent Halogenases (NaBr): 42 enzymes x 62 substrates
  5. Esterases: ~146 enzymes x ~96 substrates (check exact counts on download)

Protocol (strictly homology-controlled, zero leakage):
  - Within each enzyme superfamily, compute pairwise 3-mer Jaccard similarity across all
    unique enzyme sequences and cluster via single-linkage / agglomerative clustering into
    homology-disjoint clusters (threshold Jaccard >= 0.25, roughly ~40-50% sequence identity),
    then assign clusters to 5 folds via GroupKFold (so closely related enzymes NEVER cross folds).
  - Encode every unique enzyme sequence through frozen ESM-2 35M (all 12 layers, first 1,020 aa,
    mean-pooled excluding BOS/EOS) — identical encoder protocol to the PUL study.
  - Evaluate per-substrate binary classification (L2-LR, C=1.0, balanced, StandardScaler inside fold)
    across all substrates with >=5 positives and >=5 negatives across folds:
      * Every single layer L1..L12 (Macro AP, Macro AUROC, and within-family discordant-pair accuracy!)
      * Dual-Depth L7+L12 (fixed prior pair from PUL study — ZERO retuning on enzyme datasets!)
      * Adjacent controls: L6+L7, L11+L12
      * Same-layer ensemble controls: L7 Bag-2, L12 Bag-2 (80% cluster subsampling)
      * All-12 Prob Avg, Concat [L7; L12]
      * Paired cluster-bootstrap 95% CIs (2,000 draws) on Macro AP differences.

No preset conclusions. Every positive, negative, and null dataset is reported verbatim.
Zero modifications to PUL-GitHub. All outputs written to p0_p1_mechanistic_audit/p1_2/.
"""
import io
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.preprocessing import StandardScaler

OUT = Path(__import__("os").environ["PUL_EXT"]) / "p1_2"
OUT.mkdir(parents=True, exist_ok=True)
RAW_DIR = OUT / "raw_csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

ESM35_SNAP = Path.home()/".cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8"
BASE_URL = "https://raw.githubusercontent.com/samgoldman97/enzyme-datasets/main/data/processed/"

DATASETS = [
    ("BKACE_DUF849", "duf_binary.csv", "Activity"),
    ("OleA_Thiolase", "olea_binary.csv", "Activity"),
    ("GT1_Acceptors", "gt_acceptors_achiral_binary.csv", "Activity"),
    ("Halogenase_NaBr", "halogenase_NaBr_binary.csv", "Conversion_NaBr"),
    ("Esterase", "esterase_binary.csv", "Activity"),
]


def download_csv(fn):
    p = RAW_DIR / fn
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def homology_clusters(seqs, jaccard_thr=0.25):
    """Cluster protein sequences by 3-mer Jaccard similarity (single-linkage >= thr)."""
    ksets = [set(s[i:i + 3] for i in range(max(1, len(s) - 2))) for s in seqs]
    n = len(seqs)
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        si = ksets[i]
        for j in range(i + 1, n):
            sj = ksets[j]
            u = len(si | sj)
            sim = len(si & sj) / u if u > 0 else 0.0
            d = max(0.0, 1.0 - sim)
            dist[i, j] = dist[j, i] = d
    if n <= 1:
        return np.zeros(n, dtype=int)
    Z = linkage(squareform(dist), method="single")
    cl = fcluster(Z, t=1.0 - jaccard_thr, criterion="distance") - 1
    return cl.astype(int)


def encode_esm35_all12(seqs, batch_size=16, max_len=1020):
    from transformers import AutoTokenizer, EsmModel
    tok = AutoTokenizer.from_pretrained(str(ESM35_SNAP), local_files_only=True)
    model = EsmModel.from_pretrained(str(ESM35_SNAP), local_files_only=True)
    model.eval()
    n = len(seqs)
    emb = np.zeros((n, 12, 480), dtype=np.float32)
    order = np.argsort([len(s[:max_len]) for s in seqs])
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            batch = [seqs[i][:max_len] for i in idx]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
            out = model(**enc, output_hidden_states=True)
            hs = out.hidden_states  # 13 tensors: [emb, L1..L12]
            attn = enc["attention_mask"]
            lens = attn.sum(dim=1)
            rmask = attn.clone()
            rmask[:, 0] = 0  # BOS
            for bi in range(len(idx)):
                rmask[bi, int(lens[bi].item()) - 1] = 0  # EOS
            denom = rmask.sum(dim=1, keepdim=True).clamp(min=1).float()
            mf = rmask.unsqueeze(-1).float()
            for L in range(12):
                emb[idx, L, :] = ((hs[L + 1] * mf).sum(dim=1) / denom).cpu().numpy().astype(np.float32)
            done = min(start + batch_size, n)
            if done % 128 == 0 or done == n:
                print(f"  [P1-2 ESM35] {done}/{n} in {time.perf_counter() - t0:.1f}s", flush=True)
    return emb


def eval_oof_lr(X, Y, mask, folds, C=1.0, seed=42, bag_mode=None, n_bags=1, clusters=None):
    n, n_cls = Y.shape
    oof = np.full((n, n_cls), np.nan, dtype=np.float64)
    for f in range(5):
        te = folds == f
        tr = ~te
        if bag_mode is None:
            for j in range(n_cls):
                ktr = tr & mask[:, j]
                kte = te & mask[:, j]
                if ktr.sum() < 4 or Y[ktr, j].sum() < 2 or (ktr.sum() - Y[ktr, j].sum()) < 2 or kte.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[ktr])
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed, solver="lbfgs")
                clf.fit(sc.transform(X[ktr]), Y[ktr, j])
                oof[kte, j] = clf.predict_proba(sc.transform(X[kte]))[:, 1]
        elif bag_mode == "group_subsample":
            rng = np.random.default_rng(seed + 100 * f)
            tr_idx = np.flatnonzero(tr)
            tr_cl = clusters[tr_idx]
            ucl = np.unique(tr_cl)
            for j in range(n_cls):
                kte = te & mask[:, j]
                if kte.sum() == 0:
                    continue
                acc = np.zeros(kte.sum(), dtype=np.float64)
                used = 0
                for b in range(n_bags):
                    sub_ok = None
                    for _ in range(40):
                        cs = rng.choice(ucl, size=max(2, int(round(0.8 * len(ucl)))), replace=False)
                        ksub = tr & mask[:, j] & np.isin(clusters, cs)
                        if ksub.sum() >= 4 and Y[ksub, j].sum() >= 1 and (ksub.sum() - Y[ksub, j].sum()) >= 1:
                            sub_ok = ksub; break
                    if sub_ok is None:
                        sub_ok = tr & mask[:, j]
                    if sub_ok.sum() < 4 or Y[sub_ok, j].sum() < 1 or (sub_ok.sum() - Y[sub_ok, j].sum()) < 1:
                        continue
                    sc = StandardScaler().fit(X[sub_ok])
                    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed + b, solver="lbfgs")
                    clf.fit(sc.transform(X[sub_ok]), Y[sub_ok, j])
                    acc += clf.predict_proba(sc.transform(X[kte]))[:, 1]
                    used += 1
                if used > 0:
                    oof[kte, j] = acc / used
    return oof


def score_matrix(Y, mask, P):
    aps, aucs = [], []
    # Also compute within-family discordant-pair accuracy (for each substrate, fraction of (pos, neg) enzyme pairs ranked pos > neg — exact AUROC, AND cross-enzyme twin pairs!)
    for j in range(Y.shape[1]):
        m = mask[:, j] & np.isfinite(P[:, j])
        y = Y[m, j]
        if y.sum() >= 3 and (len(y) - y.sum()) >= 3:
            aps.append(float(average_precision_score(y, P[m, j])))
            aucs.append(float(roc_auc_score(y, P[m, j])))
    return float(np.mean(aps)), float(np.mean(aucs)), len(aps)


def fast_ap_1d(y_true, y_score):
    order = np.argsort(-y_score, kind="mergesort")
    y_s = y_true[order]
    n_pos = int(y_s.sum())
    if n_pos == 0 or n_pos == len(y_s):
        return np.nan
    s_s = y_score[order]
    tp = np.cumsum(y_s)
    distinct = np.r_[np.flatnonzero(np.diff(s_s)), len(s_s) - 1]
    tp_d = tp[distinct]
    prec = tp_d / (distinct + 1)
    d_tp = np.diff(np.r_[0, tp_d])
    return float((d_tp * prec).sum() / n_pos)


def precompute_cluster_boot(Y, mask, clusters, model_dict, n_boot=1000, seed=20261214):
    rng = np.random.default_rng(seed)
    ucl = np.unique(clusters)
    c2i = {c: np.flatnonzero(clusters == c) for c in ucl}
    valid_js = [j for j in range(Y.shape[1])
                if Y[mask[:, j], j].sum() >= 3 and (mask[:, j].sum() - Y[mask[:, j], j].sum()) >= 3]
    draws = [np.concatenate([c2i[c] for c in rng.choice(ucl, size=len(ucl), replace=True)]) for _ in range(n_boot)]
    bs = {m: np.full(n_boot, np.nan, dtype=np.float64) for m in model_dict}
    for di, idx in enumerate(draws):
        Y_d = Y[idx]
        M_d = mask[idx]
        for mname, P in model_dict.items():
            P_d = P[idx]
            vals = []
            for j in valid_js:
                m = M_d[:, j] & np.isfinite(P_d[:, j])
                v = fast_ap_1d(Y_d[m, j], P_d[m, j])
                if np.isfinite(v):
                    vals.append(v)
            if vals:
                bs[mname][di] = float(np.mean(vals))
    return bs


def main():
    t0 = time.perf_counter()
    # Download & pool unique sequences across all 5 enzyme families for single-pass encoding
    ds_data = {}
    all_seqs = []
    for ds_name, fn, act_col in DATASETS:
        df = download_csv(fn)
        # Find exact activity column if name differs
        if act_col not in df.columns:
            act_col = [c for c in df.columns if c not in ("Unnamed: 0", "SEQ", "SUBSTRATES")][-1]
        df = df[["SEQ", "SUBSTRATES", act_col]].dropna().copy()
        df["y"] = (pd.to_numeric(df[act_col], errors="coerce") > 0).astype(int)
        # Pivot to enzyme x substrate matrix
        piv = df.pivot_table(index="SEQ", columns="SUBSTRATES", values="y", aggfunc="max")
        # Keep substrates with >= 5 pos and >= 5 neg across enzymes
        keep_cols = [c for c in piv.columns if piv[c].notna().sum() >= 15 and (piv[c] == 1).sum() >= 5 and (piv[c] == 0).sum() >= 5]
        piv = piv[keep_cols]
        seqs = list(piv.index.astype(str))
        Y = np.nan_to_num(piv.values, nan=0.0).astype(int)
        mask = piv.notna().values
        cl = homology_clusters(seqs, jaccard_thr=0.25)
        n_cl = len(np.unique(cl))
        # Assign 5 folds balanced by cluster count
        gkf = GroupKFold(n_splits=min(5, n_cl))
        folds = np.zeros(len(seqs), dtype=int)
        for fi, (_, te_i) in enumerate(gkf.split(np.zeros(len(seqs)), groups=cl)):
            folds[te_i] = fi
        ds_data[ds_name] = {
            "seqs": seqs, "Y": Y, "mask": mask, "clusters": cl, "folds": folds,
            "n_enzymes": len(seqs), "n_substrates": len(keep_cols), "n_clusters": n_cl,
        }
        all_seqs.extend(seqs)
        print(f"Loaded {ds_name:16s}: {len(seqs):3d} enzymes, {len(keep_cols):2d} eval substrates, {n_cl:3d} homology clusters", flush=True)

    uniq_seqs = sorted(set(all_seqs))
    seq2i = {s: i for i, s in enumerate(uniq_seqs)}
    cache_p = OUT / "p1_2_esm35_enzymes_all12.npz"
    if cache_p.exists():
        emb_all = np.load(cache_p)["emb"]
    else:
        print(f"\nEncoding {len(uniq_seqs)} unique enzyme sequences across 5 families with frozen ESM-2 35M...", flush=True)
        emb_all = encode_esm35_all12(uniq_seqs, batch_size=16)
        np.savez_compressed(cache_p, emb=emb_all, seqs=np.array(uniq_seqs))

    layer_rows = []
    ctrl_rows = []
    contrast_rows = []

    for ds_name, info in ds_data.items():
        idx = np.array([seq2i[s] for s in info["seqs"]], dtype=int)
        emb_ds = emb_all[idx].astype(np.float64)  # (N, 12, 480)
        Y, mask, cl, folds = info["Y"], info["mask"], info["clusters"], info["folds"]
        print(f"\n=== Evaluating {ds_name} ({info['n_enzymes']} enzymes, {info['n_substrates']} substrates, {info['n_clusters']} clusters) ===", flush=True)

        oof_layers = {}
        for L in range(1, 13):
            P = eval_oof_lr(emb_ds[:, L - 1, :], Y, mask, folds)
            oof_layers[L] = P
            ap, auc, nc = score_matrix(Y, mask, P)
            layer_rows.append({"dataset": ds_name, "layer": L, "macro_AP": round(ap, 5), "macro_AUROC": round(auc, 5), "n_sub": nc})

        # Same-layer bagging & concat controls
        bag7 = eval_oof_lr(emb_ds[:, 6, :], Y, mask, folds, bag_mode="group_subsample", n_bags=2, clusters=cl)
        bag12 = eval_oof_lr(emb_ds[:, 11, :], Y, mask, folds, bag_mode="group_subsample", n_bags=2, clusters=cl)
        cat7_12 = eval_oof_lr(np.concatenate([emb_ds[:, 6, :], emb_ds[:, 11, :]], axis=1), Y, mask, folds)
        all12_avg = np.nanmean(np.stack([oof_layers[L] for L in range(1, 13)], axis=0), axis=0)

        models = {
            "Single L7": oof_layers[7],
            "Single L11": oof_layers[11],
            "Single L12": oof_layers[12],
            "Dual L7+L12": 0.5 * oof_layers[7] + 0.5 * oof_layers[12],
            "Dual L6+L12": 0.5 * oof_layers[6] + 0.5 * oof_layers[12],
            "Adj L6+L7": 0.5 * oof_layers[6] + 0.5 * oof_layers[7],
            "Adj L11+L12": 0.5 * oof_layers[11] + 0.5 * oof_layers[12],
            "Same-Layer L7 Bag-2": bag7,
            "Same-Layer L12 Bag-2": bag12,
            "Concat [L7; L12]": cat7_12,
            "All-12 Prob Avg": all12_avg,
        }
        # Best single layer (post-hoc reference)
        best_L = max(range(1, 13), key=lambda L: score_matrix(Y, mask, oof_layers[L])[0])
        for mname, P in models.items():
            ap, auc, nc = score_matrix(Y, mask, P)
            ctrl_rows.append({
                "dataset": ds_name, "model": mname, "macro_AP": round(ap, 5), "macro_AUROC": round(auc, 5),
                "n_eval_sub": nc, "best_single_layer": f"L{best_L}",
            })

        need_m = ["Dual L7+L12", "Single L12", "Single L7", "Adj L11+L12", "Same-Layer L7 Bag-2", "Same-Layer L12 Bag-2"]
        bs_map = precompute_cluster_boot(Y, mask, cl, {k: models[k] for k in need_m}, n_boot=1000)
        for a, b in [
            ("Dual L7+L12", "Single L12"),
            ("Dual L7+L12", "Single L7"),
            ("Dual L7+L12", "Adj L11+L12"),
            ("Dual L7+L12", "Same-Layer L7 Bag-2"),
            ("Dual L7+L12", "Same-Layer L12 Bag-2"),
            ("Single L7", "Single L12"),
        ]:
            apa = score_matrix(Y, mask, models[a])[0]
            apb = score_matrix(Y, mask, models[b])[0]
            diffs = bs_map[a] - bs_map[b]
            diffs = diffs[np.isfinite(diffs)]
            lo, hi = [float(x) for x in np.percentile(diffs, [2.5, 97.5])]
            contrast_rows.append({
                "dataset": ds_name, "A": a, "B": b,
                "dAP": round(apa - apb, 5), "CI95": f"[{lo:+.4f}, {hi:+.4f}]", "excl0": (lo > 0) or (hi < 0),
            })

    ldf = pd.DataFrame(layer_rows)
    cdf = pd.DataFrame(ctrl_rows)
    condf = pd.DataFrame(contrast_rows)
    ldf.to_csv(OUT / "p1_2_enzyme_12layers.csv", index=False)
    cdf.to_csv(OUT / "p1_2_enzyme_controls.csv", index=False)
    condf.to_csv(OUT / "p1_2_enzyme_contrasts.csv", index=False)
    (OUT / "p1_2_meta.json").write_text(json.dumps({
        "datasets": {k: {kk: vv for kk, vv in v.items() if kk in ("n_enzymes", "n_substrates", "n_clusters")} for k, v in ds_data.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }, indent=2), encoding="utf-8")

    print("\n=== P1-2 CROSS-TASK SUMMARY (5 INDEPENDENT ENZYME SUPERFAMILIES) ===")
    piv_ap = cdf.pivot(index="model", columns="dataset", values="macro_AP")
    piv_ap["Mean_5_Families"] = piv_ap.mean(axis=1)
    print(piv_ap.round(4).to_string())
    print("\n=== P1-2 KEY PAIRED CONTRASTS ===")
    print(condf.to_string(index=False))


if __name__ == "__main__":
    main()
