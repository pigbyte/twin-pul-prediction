"""Evaluate Dual-Depth (Mid + Final Layer) PUL Models strictly on Joint, Genus, Twins, Top-k, and cross-fold set diagnostics."""
import sys
from pathlib import Path
from study_paths import ROOT, DATA, SCAN42, SOURCE, SCRATCH, BRAIN, ST, FROZEN_NPZ, YOU


import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score




sys.path.insert(0, str(SCAN42))
from compare import draws  # noqa: E402


def eval_twins_exact(ids, labels, folds, scores, twins_df):
    id_map = {p: i for i, p in enumerate(ids)}
    lbl_map = {l: i for i, l in enumerate(labels)}
    # Strict exact-subfamily 80 comparisons (43 pairs) + all 86 + same-genus 24
    sub80 = twins_df[twins_df["same_subfamily_counts"].astype(str).str.lower() == "true"]
    res = {}
    for tag, df in [("all86", twins_df), ("sub80", sub80)]:
        wins = ties = 0
        pair_ok = {}
        for r in df.itertuples(index=False):
            ia, ib = id_map[r.pul_a], id_map[r.pul_b]
            assert folds[ia] == folds[ib]
            j = lbl_map[r.label]
            pos_i, neg_i = (ia, ib) if r.record_positive == r.pul_a else (ib, ia)
            diff = float(scores[pos_i, j] - scores[neg_i, j])
            ok = diff > 1e-10
            if ok:
                wins += 1
            elif abs(diff) <= 1e-10:
                ties += 1
            pair_ok.setdefault(r.pair_key, []).append(ok)
        res[f"{tag}_win"] = wins
        if tag == "sub80":
            bidir = [v for v in pair_ok.values() if len(v) == 2]
            res["sub37_bidir"] = sum(all(v) for v in bidir)
    return res


def eval_topk_and_conformal(Y, folds, scores, alpha=0.20):
    # 289 single-positive PULs across the 13 evaluable classes
    pos_cnt = Y.sum(axis=1)
    single_idx = np.where(pos_cnt == 1)[0]
    true_cls = Y[single_idx].argmax(axis=1)
    s_sub = scores[single_idx]
    f_sub = folds[single_idx]

    # Top-1 and Top-3 (ties broken conservatively or argsort descending)
    order = np.argsort(-s_sub, axis=1)
    top1 = int((order[:, 0] == true_cls).sum())
    top3 = int(sum(true_cls[i] in order[i, :3] for i in range(len(single_idx))))

    # Cross-fold OOF diagnostic (models overlap across folds) (calibrate threshold on other 4 outer folds' single-pos PULs)
    cov_flags = []
    sizes = []
    for f in range(5):
        cal = f_sub != f
        tst = f_sub == f
        cal_nonconf = 1.0 - s_sub[cal, true_cls[cal]]
        n_cal = len(cal_nonconf)
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q = float(np.quantile(cal_nonconf, q_level, method="higher"))
        tst_nonconf = 1.0 - s_sub[tst]
        in_set = tst_nonconf <= q
        for row_idx, tc in zip(range(in_set.shape[0]), true_cls[tst]):
            cov_flags.append(bool(in_set[row_idx, tc]))
            sizes.append(int(in_set[row_idx].sum()))
    return top1, top3, float(np.mean(cov_flags)), float(np.mean(sizes))


def main():
    twins_df = pd.read_csv(DATA / "joint_twins_all_86.csv")

    data = {}
    for scale in ("35m", "150m"):
        for sp in ("joint", "genus"):
            z_mean = np.load(SCAN42 / "results" / scale / f"{sp}.npz", allow_pickle=False)
            z_mil = np.load(SCAN42 / "results" / scale / f"{sp}_mil.npz", allow_pickle=False)
            data[(scale, sp)] = {
                "mean": z_mean["scores"],       # (depth, 421, 13)
                "mean_nested": z_mean["nested"],
                "mil": z_mil["scores"],
                "mil_nested": z_mil["nested"],
                "family": z_mean["family"],
                "Y": z_mean["Y"],
                "folds": z_mean["folds"],
                "groups": z_mean["groups"],
                "ids": z_mean["ids"].astype(str),
                "labels": z_mean["labels"].astype(str),
                "selected": z_mean["selected"],
            }

    Y_j = data[("35m", "joint")]["Y"]
    folds_j = data[("35m", "joint")]["folds"]
    groups_j = data[("35m", "joint")]["groups"]
    ids_j = data[("35m", "joint")]["ids"]
    labels_j = data[("35m", "joint")]["labels"]
    Y_g = data[("35m", "genus")]["Y"]

    def get_models(sp):
        d35 = data[("35m", sp)]
        d150 = data[("150m", sp)]
        fam = d35["family"]
        m35_L7, m35_L11, m35_L12 = d35["mean"][6], d35["mean"][10], d35["mean"][11]
        m35_L6 = d35["mean"][5]
        mil35_L7, mil35_L11, mil35_L12 = d35["mil"][6], d35["mil"][10], d35["mil"][11]
        mil35_L6 = d35["mil"][5]
        m150_L10, m150_L15, m150_L29, m150_L30 = d150["mean"][9], d150["mean"][14], d150["mean"][28], d150["mean"][29]
        mil150_L10, mil150_L15, mil150_L30 = d150["mil"][9], d150["mil"][14], d150["mil"][29]

        return {
            # Baselines
            "Family LR": fam,
            "35M Mean L12 (paper)": m35_L12,
            "35M Mean L7": m35_L7,
            "35M Mean L11": m35_L11,
            "150M Mean L30 (paper)": m150_L30,
            "150M Mean L10": m150_L10,
            "35M Fam+MIL L12 (paper)": 0.5 * fam + 0.5 * mil35_L12,
            "35M Sym3 L12 (paper)": 0.5 * fam + 0.25 * m35_L12 + 0.25 * mil35_L12,
            # Standalone Dual-Depth (no Family) — tests Mid (pocket) + Final (scaffold) synergy!
            "35M Dual-Depth Mean (L7+L12)": 0.5 * m35_L7 + 0.5 * m35_L12,
            "35M Dual-Depth Mean (L6+L12, 50%+100%)": 0.5 * m35_L6 + 0.5 * m35_L12,
            "35M Dual-Depth Mean (Nested+L12)": 0.5 * d35["mean_nested"] + 0.5 * m35_L12,
            "150M Dual-Depth Mean (L10+L30)": 0.5 * m150_L10 + 0.5 * m150_L30,
            "150M Dual-Depth Mean (L15+L30, 50%+100%)": 0.5 * m150_L15 + 0.5 * m150_L30,
            "150M Dual-Depth Mean (Nested+L30)": 0.5 * d150["mean_nested"] + 0.5 * m150_L30,
            # Dual-Depth MIL (no Family)
            "35M Dual-Depth MIL (L7+L12)": 0.5 * mil35_L7 + 0.5 * mil35_L12,
            "150M Dual-Depth MIL (L10+L30)": 0.5 * mil150_L10 + 0.5 * mil150_L30,
            # Family + Dual-Depth Fusion
            "Fam + 35M Dual MIL (L7+L12)": 0.5 * fam + 0.25 * mil35_L7 + 0.25 * mil35_L12,
            "Fam + 35M Dual MIL (L6+L12)": 0.5 * fam + 0.25 * mil35_L6 + 0.25 * mil35_L12,
            "Fam + 35M Dual MIL (L11+L12)": 0.5 * fam + 0.25 * mil35_L11 + 0.25 * mil35_L12,
            "Fam + 35M Dual MIL (Nested+L12)": 0.5 * fam + 0.25 * d35["mil_nested"] + 0.25 * mil35_L12,
            "Fam + 35M Hybrid (L7 MIL + L12 Mean)": 0.5 * fam + 0.25 * mil35_L7 + 0.25 * m35_L12,
            "Fam + 150M Dual MIL (L10+L30)": 0.5 * fam + 0.25 * mil150_L10 + 0.25 * mil150_L30,
            "Fam + 150M Dual MIL (L15+L30)": 0.5 * fam + 0.25 * mil150_L15 + 0.25 * mil150_L30,
            "Fam + 150M Dual MIL (Nested+L30)": 0.5 * fam + 0.25 * d150["mil_nested"] + 0.25 * mil150_L30,
            "Fam + 150M Hybrid (L10 MIL + L30 Mean)": 0.5 * fam + 0.25 * mil150_L10 + 0.25 * m150_L30,
            "Fam + 150M Hybrid (Nested MIL + L30 Mean)": 0.5 * fam + 0.25 * d150["mil_nested"] + 0.25 * m150_L30,
        }

    jm = get_models("joint")
    gm = get_models("genus")

    # Paired bootstrap on Joint AP for key models
    bs = draws(Y_j, groups_j, jm)
    ref_fam_mil = "35M Fam+MIL L12 (paper)"
    ref_mean35 = "35M Mean L12 (paper)"
    ref_mean150 = "150M Mean L30 (paper)"

    rows = []
    for name, sc_j in jm.items():
        ap_j = float(average_precision_score(Y_j, sc_j))
        auc_j = float(roc_auc_score(Y_j, sc_j))
        ap_g = float(average_precision_score(Y_g, gm[name]))
        tw = eval_twins_exact(ids_j, labels_j, folds_j, sc_j, twins_df)
        t1, t3, cov80, sz80 = eval_topk_and_conformal(Y_j, folds_j, sc_j, alpha=0.20)

        # Pick relevant CI reference
        if name.startswith("Fam") or "Fam+" in name or "Sym3" in name:
            ref_k = ref_fam_mil
        elif "150M" in name:
            ref_k = ref_mean150
        else:
            ref_k = ref_mean35
        diff_arr = bs[name] - bs[ref_k]
        lo, hi = np.quantile(diff_arr, [0.025, 0.975])
        d_ap = ap_j - float(average_precision_score(Y_j, jm[ref_k]))

        rows.append(dict(
            model=name,
            joint_AP=ap_j,
            dAP_vs_ref=f"{d_ap:+.4f} [{lo:+.4f}, {hi:+.4f}]" if name != ref_k else "REF",
            joint_AUC=auc_j,
            genus_AP=ap_g,
            sub80=f"{tw['sub80_win']}/80",
            bidir37=f"{tw['sub37_bidir']}/37",
            top1=f"{t1}/289",
            top3=f"{t3}/289",
            conf80=f"{cov80*100:.1f}% / {sz80:.2f}",
        ))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(SCRATCH / "dual_depth_model_eval.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
