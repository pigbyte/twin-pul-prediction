"""Historical external evaluation (strict97: 408 2023-v5 train -> 93 2025 <90%-id test, 6 classes)
for Dual-Depth ESM-2 35M models (L7+L12, L6+L12, L11+L12, and 2023-only nested-CV selected mid-layer + L12).
"""
import os
import shutil
import sys
import time
from pathlib import Path
from study_paths import ROOT, DATA, SCAN42, SOURCE, SCRATCH, BRAIN, ST, FROZEN_NPZ, YOU


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler



FAA_DIR = YOU / "outputs/PUL_Research/archive/03_Reencoded_features_and_additional_checks/historical_source/new_faa"

MODEL_35M = "facebook/esm2_t12_35M_UR50D"


def load_strict97_test_proteins():
    pm = np.load(
        YOU / "work/external/temporal/experiment_B/historical_eligible_2023/prediction_matrices.npz",
        allow_pickle=True,
    )
    te_ids = [str(x) for x in pm["ids"]]
    te_labels = [str(x) for x in pm["labels"]]
    Y_te = pm["Y"].astype(int)
    fam_te = pm["family_lr"].astype(float)
    esm_arch_te = pm["esm_lr"].astype(float)
    cmask = pm["common_mask"].astype(bool)
    p2 = pd.read_csv(YOU / "outputs/PUL_Research/archive/01_Paper_inputs_and_archived_results/02_基准/跨版本历史/predictions_per_pul.csv")
    gmap = dict(zip(p2["pul_id"].astype(str), p2["genus"].astype(str)))
    te_genera = [gmap[p] for p in te_ids]

    eval_js = [
        j for j in range(len(te_labels))
        if (cmask[:, j] & np.isfinite(fam_te[:, j]) & np.isfinite(esm_arch_te[:, j])).sum() > 0
        and Y_te[cmask[:, j], j].sum() > 0
        and (Y_te[cmask[:, j], j] == 0).sum() > 0
    ]

    p_te = np.load(YOU / "work/external/reencoded_temporal/stage12_new_protein_emb.npz", allow_pickle=True)
    keys = p_te["keys"].astype(str)
    puls = p_te["pul"].astype(str)
    lengths = p_te["length"].astype(int)
    arch_emb = p_te["emb"].astype(np.float32)

    te_set = set(te_ids)
    # Parse FASTA sequences for all test PULs
    faa_seqs = {}
    for pid in sorted(te_set):
        fp = FAA_DIR / f"{pid}.faa"
        assert fp.exists(), f"Missing FASTA: {fp}"
        cur = None
        buf = []
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(">"):
                if cur is not None:
                    faa_seqs[(pid, cur)] = "".join(buf).upper()
                cur = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if cur is not None:
            faa_seqs[(pid, cur)] = "".join(buf).upper()

    sel_idx = [i for i, p in enumerate(puls) if p in te_set]
    test_rows = []
    for i in sel_idx:
        pid, prot_tok = keys[i].split("|", 1)
        raw_seq = faa_seqs[(pid, prot_tok)]
        assert len(raw_seq) == int(lengths[i]), f"Length mismatch {keys[i]}: {len(raw_seq)} vs {lengths[i]}"
        test_rows.append((keys[i], pid, raw_seq[:1020], arch_emb[i]))

    print(f"Matched {len(test_rows)} proteins across {len(te_set)} strict97 test PULs (6 classes: {[te_labels[j] for j in eval_js]})", flush=True)
    return dict(
        te_ids=te_ids, te_labels=te_labels, Y_te=Y_te, fam_te=fam_te,
        esm_arch_te=esm_arch_te, cmask=cmask, te_genera=np.array(te_genera),
        eval_js=eval_js, test_rows=test_rows,
    )


def encode_strict97_35m_all_layers(test_rows, threads=8, batch_size=8):
    cache_path = SCRATCH / "strict97_35m_all12.npz"
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        print(f"Loaded cached strict97 35M 12-layer embeddings: {z['emb'].shape}", flush=True)
        return z["keys"].astype(str), z["puls"].astype(str), z["emb"].astype(np.float32)

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    snap = Path(snapshot_download(MODEL_35M, local_files_only=True))
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    model = AutoModel.from_pretrained(snap, local_files_only=True).float().eval()

    keys = [r[0] for r in test_rows]
    puls = [r[1] for r in test_rows]
    seqs = [r[2] for r in test_rows]
    arch = np.stack([r[3] for r in test_rows])

    out_arr = np.zeros((len(seqs), 12, 480), dtype=np.float32)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            b = [seqs[i] for i in b_idx]
            btok = tok(b, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
            out = model(**btok, output_hidden_states=True)
            hs = out.hidden_states
            layers_t = [*hs[1:12], out.last_hidden_state]
            for j, orig_i in enumerate(b_idx):
                s = seqs[orig_i]
                out_arr[orig_i] = torch.stack([t[j, 1 : 1 + len(s)].float().mean(dim=0) for t in layers_t]).cpu().numpy()
            done = start + len(b_idx)
            if done % 100 < batch_size or done == len(order):
                print(f"  [strict97 35M] {done}/{len(order)} in {time.perf_counter() - t0:.1f}s", flush=True)

    np.savez(cache_path, keys=np.array(keys), puls=np.array(puls), emb=out_arr)
    max_err = float(np.abs(out_arr[:, 11, :] - arch).max())
    print(f"[PARITY CHECK] strict97 L12 vs archived stage12_new_protein_emb.npz: max_abs_diff = {max_err:.2e}", flush=True)
    assert max_err < 1e-4, f"L12 parity mismatch: {max_err}"
    return np.array(keys), np.array(puls), out_arr


def paired_genus_bootstrap(Y_te, cmask, eval_js, genera, score_dict, n_draws=2000, seed=20261101):
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(genera)
    g_to_idx = {g: np.where(genera == g)[0] for g in uniq_g}
    # Multiplicities reproduce the original resampling without duplicating score rows.
    assert len(genera) == len(Y_te)
    weights = []
    for _ in range(n_draws):
        sampled = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([g_to_idx[g] for g in sampled])
        weights.append(np.bincount(idx, minlength=len(genera)))
    weights = np.stack(weights)
    pos = weights @ (cmask[:, eval_js] * Y_te[:, eval_js])
    valid = ((pos > 0) & (pos < weights @ cmask[:, eval_js])).all(axis=1)
    weights = weights[valid]
    out = {}
    for name, scores in score_dict.items():
        aps = []
        for j in eval_js:
            ii = np.flatnonzero(cmask[:, j])
            order = ii[np.argsort(-scores[ii, j], kind="stable")]
            ends = np.r_[np.flatnonzero(np.diff(scores[order, j])), len(order)-1]
            w = weights[:, order]
            tp = (w * Y_te[order, j]).cumsum(1)[:, ends]
            total = w.cumsum(1)[:, ends]
            precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total>0)
            aps.append((precision * np.diff(tp, axis=1, prepend=0)).sum(1) / tp[:, -1])
        out[name] = np.mean(aps, axis=0)
    print(f"Valid bootstrap draws: {valid.sum()}/{n_draws}")
    return out, int(valid.sum())


def main():
    with np.load(DATA / "strict97.npz", allow_pickle=False) as z:
        s97 = dict(z)
    te_prot_pul, te_all12 = s97.pop("puls"), s97.pop("emb")
    assert len(s97["te_ids"]) == 97 and len(s97["eval_js"]) == 6
    assert s97["cmask"][:, s97["eval_js"]].any(axis=1).sum() == 93
    assert set(te_prot_pul) == set(s97["te_ids"][s97["cmask"][:, s97["eval_js"]].any(axis=1)])
    # Load historical 408 training setup (matching validate_mil_strict97.py verbatim)
    elig = pd.read_csv(DATA / "historical_evidence_eligibility.csv")
    hdiff = pd.read_csv(DATA / "historical_label_differences.csv")
    lab_df = pd.read_csv(DATA / "training_labels.csv")
    pul_ids_421 = lab_df["pul_id"].tolist()
    labels_14 = [c for c in lab_df.columns if c not in ("pul_id", "genus")]
    Y_hist = lab_df[labels_14].values.astype(int).copy()
    pid2i = {p: i for i, p in enumerate(pul_ids_421)}
    l2j = {l: j for j, l in enumerate(labels_14)}
    for _, r in hdiff.iterrows():
        if r["pul_id"] in pid2i and r["label"] in l2j:
            Y_hist[pid2i[r["pul_id"]], l2j[r["label"]]] = int(r["historical2023_y"])
    elig_map = dict(zip(elig["pul_id"], elig["historically_eligible"].astype(bool)))
    tr_408_mask = np.array([elig_map[p] for p in pul_ids_421], dtype=bool)
    assert tr_408_mask.sum() == 408

    # Align PUL_scan42/cache/35m.npy (1359, 12, 480) to pul_ids_421
    with np.load(FROZEN_NPZ) as z:
        f_ids = z["ids"].astype(str)
        f_parent = z["parent"].astype(int)
    prot_pul_names = f_ids[f_parent]
    tr_prot_i = np.array([pid2i[p] for p in prot_pul_names])
    n_prot_tr = np.bincount(tr_prot_i, minlength=len(pul_ids_421))
    tr_all12 = np.load(DATA / "train35.npz")["emb"].astype(np.float64)
    assert tr_all12.shape == (1359, 12, 480)

    # Leakage-free 2023-only nested layer selection: use ONLY 408 historical PULs' joint folds to pick best single mid layer!
    z_joint = np.load(SCAN42 / "results/35m/joint.npz", allow_pickle=False)
    j_id_map = {str(p): i for i, p in enumerate(z_joint["ids"])}
    folds_421 = np.array([int(z_joint["folds"][j_id_map[p]]) for p in pul_ids_421])
    eval_j_tr = [l2j[s97["te_labels"][j]] for j in s97["eval_js"]]

    # Select best single layer (1..12) by pooled OOF Macro AP on the 408 historical PULs (using historical 2023 labels!)
    inner_ap = []
    for L in range(1, 13):
        X_tr_L = np.zeros((421, 480), dtype=np.float64)
        np.add.at(X_tr_L, tr_prot_i, tr_all12[:, L - 1, :])
        X_tr_L /= n_prot_tr[:, None]
        oof = np.zeros((408, len(eval_j_tr)))
        idx408 = np.where(tr_408_mask)[0]
        f408 = folds_421[idx408]
        for fold in range(5):
            tr_f = f408 != fold
            va_f = f408 == fold
            sc = StandardScaler().fit(X_tr_L[idx408[tr_f]])
            Xtr = sc.transform(X_tr_L[idx408[tr_f]])
            Xva = sc.transform(X_tr_L[idx408[va_f]])
            for cj, j_tr in enumerate(eval_j_tr):
                clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
                clf.fit(Xtr, Y_hist[idx408[tr_f], j_tr])
                oof[va_f, cj] = clf.predict_proba(Xva)[:, 1]
        aps = [average_precision_score(Y_hist[idx408, j_tr], oof[:, cj]) for cj, j_tr in enumerate(eval_j_tr)]
        inner_ap.append((L, float(np.mean(aps))))
    best_nested_L, best_nested_ap = max(inner_ap, key=lambda x: (x[1], x[0]))
    print("2023-only 408-PUL internal CV layer APs:", [(L, round(ap, 4)) for L, ap in inner_ap])
    print(f"--> Leakage-free 2023-selected layer = L{best_nested_L} (internal 408-PUL AP = {best_nested_ap:.4f})", flush=True)

    # Index strict97 test proteins by PUL
    pid_te_rows = {}
    for idx, p in enumerate(te_prot_pul):
        pid_te_rows.setdefault(p, []).append(idx)

    # Fit Mean LR & Protein-MIL LR on 408 historical PULs for all layers of interest
    target_Ls = sorted(set([6, 7, 11, 12, best_nested_L]))
    S_mean = {}
    S_mil = {}
    tr_p_ok = tr_408_mask[tr_prot_i]

    for L in target_Ls:
        tr_p_emb = tr_all12[:, L - 1, :]
        X_tr_m = np.zeros((421, 480), dtype=np.float64)
        np.add.at(X_tr_m, tr_prot_i, tr_p_emb)
        X_tr_m /= n_prot_tr[:, None]

        sm = np.full_like(s97["fam_te"], np.nan)
        sp_mix = np.full_like(s97["fam_te"], np.nan)

        for j in s97["eval_js"]:
            j_tr = l2j[s97["te_labels"][j]]
            sc_m = StandardScaler()
            clf_m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf_m.fit(sc_m.fit_transform(X_tr_m[tr_408_mask]), Y_hist[tr_408_mask, j_tr])

            y_p = Y_hist[tr_prot_i[tr_p_ok], j_tr]
            w_p = 1.0 / n_prot_tr[tr_prot_i[tr_p_ok]]
            sc_p = StandardScaler()
            clf_p = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf_p.fit(sc_p.fit_transform(tr_p_emb[tr_p_ok]), y_p, sample_weight=w_p)

            for i_te, pid in enumerate(s97["te_ids"]):
                if pid not in pid_te_rows:
                    continue
                emb_sub = te_all12[pid_te_rows[pid], L - 1, :].astype(np.float64)
                sm[i_te, j] = clf_m.predict_proba(sc_m.transform(emb_sub.mean(axis=0, keepdims=True)))[0, 1]
                probs = clf_p.predict_proba(sc_p.transform(emb_sub))[:, 1]
                sp_mix[i_te, j] = 0.5 * probs.max() + 0.5 * probs.mean()

        S_mean[L] = sm
        S_mil[L] = sp_mix

    fam = s97["fam_te"]
    models = {
        "Family LR (Table 2 baseline)": fam,
        "35M Mean L12 (paper)": S_mean[12],
        "35M Mean L7": S_mean[7],
        f"35M Mean L{best_nested_L} (2023-selected)": S_mean[best_nested_L],
        "35M MIL-Mix L12 (paper)": S_mil[12],
        "35M MIL-Mix L7": S_mil[7],
        "35M Dual-Depth Mean (L7+L12)": 0.5 * S_mean[7] + 0.5 * S_mean[12],
        f"35M Dual-Depth Mean (L{best_nested_L}+L12, 2023-sel)": 0.5 * S_mean[best_nested_L] + 0.5 * S_mean[12],
        "35M Dual-Depth MIL (L7+L12)": 0.5 * S_mil[7] + 0.5 * S_mil[12],
        "35M Dual-Depth MIL (L6+L12, 50%+100%)": 0.5 * S_mil[6] + 0.5 * S_mil[12],
        f"35M Dual-Depth MIL (L{best_nested_L}+L12, 2023-sel)": 0.5 * S_mil[best_nested_L] + 0.5 * S_mil[12],
        "Fam + 35M MIL L12 (paper best)": 0.5 * fam + 0.5 * S_mil[12],
        "Fam + 35M Dual MIL (L7+L12)": 0.5 * fam + 0.25 * S_mil[7] + 0.25 * S_mil[12],
        "Fam + 35M Dual MIL (L6+L12, 50%+100%)": 0.5 * fam + 0.25 * S_mil[6] + 0.25 * S_mil[12],
        "Fam + 35M Dual MIL (L11+L12)": 0.5 * fam + 0.25 * S_mil[11] + 0.25 * S_mil[12],
        f"Fam + 35M Dual MIL (L{best_nested_L}+L12, 2023-sel)": 0.5 * fam + 0.25 * S_mil[best_nested_L] + 0.25 * S_mil[12],
        "Fam + 35M Hybrid (L7 MIL + L12 Mean)": 0.5 * fam + 0.25 * S_mil[7] + 0.25 * S_mean[12],
    }

    np.savez_compressed(SCRATCH / "historical_predictions.npz", **models)
    bs, valid_draws = paired_genus_bootstrap(s97["Y_te"], s97["cmask"], s97["eval_js"], s97["te_genera"], models)

    rows = []
    ref_fam = "Family LR (Table 2 baseline)"
    ref_paper = "Fam + 35M MIL L12 (paper best)"
    ap_fam = float(np.mean([average_precision_score(s97["Y_te"][s97["cmask"][:, j], j], fam[s97["cmask"][:, j], j]) for j in s97["eval_js"]]))
    ap_paper = float(np.mean([average_precision_score(s97["Y_te"][s97["cmask"][:, j], j], models[ref_paper][s97["cmask"][:, j], j]) for j in s97["eval_js"]]))

    for name, S in models.items():
        aps = [average_precision_score(s97["Y_te"][s97["cmask"][:, j], j], S[s97["cmask"][:, j], j]) for j in s97["eval_js"]]
        aucs = [roc_auc_score(s97["Y_te"][s97["cmask"][:, j], j], S[s97["cmask"][:, j], j]) for j in s97["eval_js"]]
        ap = float(np.mean(aps))
        auc = float(np.mean(aucs))

        dfam = bs[name] - bs[ref_fam]
        dpap = bs[name] - bs[ref_paper]
        f_lo, f_hi = np.quantile(dfam, [0.025, 0.975])
        p_lo, p_hi = np.quantile(dpap, [0.025, 0.975])
        rows.append(dict(
            model=name,
            strict97_AP=ap,
            strict97_AUROC=auc,
            dAP_vs_Family=f"{ap - ap_fam:+.4f} [{f_lo:+.4f}, {f_hi:+.4f}]" if name != ref_fam else "REF",
            dAP_vs_PaperBest=f"{ap - ap_paper:+.4f} [{p_lo:+.4f}, {p_hi:+.4f}]" if name != ref_paper else "REF",
        ))

    out_df = pd.DataFrame(rows)
    out_csv = SCRATCH / "dual_depth_strict97_eval.csv"
    out_df.to_csv(out_csv, index=False)
    print("\n================ STRICT97 CROSS-VERSION EVALUATION (93 LOCI, 6 CLASSES) ================")
    print(out_df.to_string(index=False))



if __name__ == "__main__":
    main()

