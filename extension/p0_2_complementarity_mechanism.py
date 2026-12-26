"""P0-2: Quantify Cross-Layer Functional Complementarity & Mechanism-Driven Layer Selection.

1. Encodes all 12 layers (L1..L12) of frozen ESM-2 35M across all 937 unique prospective 3D probes
   (21 pairs, 37 endpoints, 6 independent components) to obtain exact per-layer:
   - Pocket perturbation sensitivity (median component k/20, median Delta pp, raw pocket logit)
   - Distal perturbation sensitivity (far_all_pct, raw distal logit)
   - Whole-locus Macro AP (Mean LR & Protein-MIL)
   - Exact-subfamily twin win rate (/80)
2. Across all 66 layer pairs (i < j), computes:
   - Continuous OOF prediction error correlation (Pearson & Spearman on residual p - y)
   - Binary twin error correlation and complementary error-correction rate (i right & j wrong + vice versa)
   - Fusion gain over max single layer: Delta_AP_fusion(i,j) = AP(i+j) - max(AP(i), AP(j))
   - Spatial sensitivity divergence: |k(i) - k(j)| and |dpp(i) - dpp(j)|
   - Tests whether spatial divergence predicts lower error correlation, higher complementarity,
     and larger fusion gain (raw & partial Spearman controlling for depth gap |i-j| and mean single AP,
     with 10,000 layer-label permutation tests accounting for pair dependence!).
3. Five-fold selection comparison. Rule C here is the original overlap diagnostic.
   - Rule A: Inner-CV Macro AP pair selection
   - Rule B: Inner-CV Prediction Complementarity selection (single AP + low error corr / high fix rate)
   - Original Rule C filters spatial endpoints by fold. The heads that generated them may
     have seen the outer test fold. See diagnose.py for double exclusion (C_refit).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[1] / "PUL-GitHub"
P0_1 = Path(__import__("os").environ["PUL_EXT"]) / "p0_1"
OUT = Path(__import__("os").environ["PUL_EXT"]) / "p0_2"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "experiments/layer_3d_drift"))
sys.path.insert(0, str(REPO / "audits/structural"))
sys.path.insert(0, str(REPO / "PUL_scan42"))
from run_prospective_3d_cohort import build_prospective_probes  # noqa: E402
from eval_dual_depth_model import eval_twins_exact  # noqa: E402
from compare import draws as boot_draws  # noqa: E402


def encode_probes_all12(uniq_df: pd.DataFrame, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        if len(z["emb"]) == len(uniq_df):
            print(f"Loaded cached 12-layer probes: {z['emb'].shape}", flush=True)
            return z["emb"].astype(np.float32)

    torch.set_num_threads(16)
    snap = Path(snapshot_download("facebook/esm2_t12_35M_UR50D", local_files_only=True))
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    model = AutoModel.from_pretrained(snap, local_files_only=True).float().eval()

    seqs = [s[:1020] for s in uniq_df["sequence"].tolist()]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = np.zeros((len(seqs), 12, 480), dtype=np.float32)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            idxs = order[start : start + 16]
            bseqs = [seqs[i] for i in idxs]
            btok = tok(bseqs, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
            mo = model(**btok, output_hidden_states=True)
            hs = mo.hidden_states
            # Layers 1..11 from hidden_states[1..11], Layer 12 from last_hidden_state (exact match to train35.npz)
            ts = [hs[L] for L in range(1, 12)] + [mo.last_hidden_state]
            for bi, (idx, s) in enumerate(zip(idxs, bseqs)):
                L_s = len(s)
                out[idx] = torch.stack([t[bi, 1 : 1 + L_s].float().mean(dim=0) for t in ts]).cpu().numpy()
            done = min(start + 16, len(order))
            if done % 256 < 16 or done == len(order):
                print(f"  [probes12] {done}/{len(order)} in {time.perf_counter()-t0:.1f}s", flush=True)
    np.savez_compressed(cache_path, emb=out, hashes=uniq_df["seq_sha256"].astype(str).to_numpy())
    return out


def partial_spearman(x, y, covars):
    """Rank-based partial Spearman correlation of x and y controlling for covars (2D array)."""
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    Z = np.column_stack([np.ones(len(rx))] + [pd.Series(c).rank().to_numpy() for c in covars])
    bx, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
    res_x = rx - Z @ bx
    res_y = ry - Z @ by
    r, p = pearsonr(res_x, res_y)
    return float(r), float(p)


def layer_permutation_pvalue(mat_x, mat_y, obs_r, n_perm=10000, seed=42):
    """Mantel-style node permutation test over the 12 layer labels (accounts for pair non-independence!)."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(12, k=1)
    y_vec = mat_y[iu]
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(12)
        xp = mat_x[np.ix_(perm, perm)][iu]
        r_p = spearmanr(xp, y_vec).statistic
        if abs(r_p) >= abs(obs_r) - 1e-12:
            cnt += 1
    return float((cnt + 1) / (n_perm + 1))


def main():
    t0 = time.perf_counter()
    print("=== P0-2: Cross-Layer Complementarity & Spatial Sensitivity Mechanism ===", flush=True)
    frozen = np.load(REPO / "data/replay/frozen_inputs.npz", allow_pickle=False)
    ids = frozen["ids"].astype(str)
    labels = frozen["labels"].astype(str)
    Y = frozen["Y"].astype(np.int64)
    fit_mask = frozen["fit_mask"].astype(bool)
    parent = frozen["parent"].astype(np.int64)
    prot_ids = frozen["protein_ids"].astype(str)
    counts = np.bincount(parent, minlength=len(ids))
    p_index = pd.Index(prot_ids)

    emb35 = np.load(REPO / "data/dual/train35.npz", allow_pickle=False)["emb"].astype(np.float64)
    z_j_mean = np.load(REPO / "PUL_scan42/results/35m/joint.npz", allow_pickle=False)
    z_j_mil = np.load(REPO / "PUL_scan42/results/35m/joint_mil.npz", allow_pickle=False)
    folds_j, groups_j, fam_j = z_j_mean["folds"], z_j_mean["groups"], z_j_mean["family"]
    mil_j = z_j_mil["scores"]    # (12, 421, 13)
    mean_j = z_j_mean["scores"]
    twins_df = pd.read_csv(REPO / "data/dual/joint_twins_all_86.csv")
    sub80_df = twins_df[twins_df["same_subfamily_counts"].astype(str).str.lower() == "true"].reset_index(drop=True)

    # 1. Encode & score ALL 12 layers on the 21 prospective 3D pairs (reusing probes35_all12.npz!)
    import audit_prospective_eligibility as ape  # noqa: E402
    import run_prospective_3d_cohort as r3d  # noqa: E402
    ape.FAA = Path(__file__).resolve().parents[1] / "inputs/research_project/data/raw/r2025/PUL_12112023.faa"
    r3d.BRAIN = Path(__file__).resolve().parents[1] / "inputs/structures"
    r3d.SCRATCH = OUT
    prosp, probe_df, _, uniq_probes = r3d.build_prospective_probes()
    probe_emb12 = encode_probes_all12(uniq_probes, OUT / "probes35_all12.npz")
    h_to_row = {h: i for i, h in enumerate(uniq_probes["seq_sha256"].astype(str))}
    probe_hash = {(r.pair_key, r.probe, r.side): r.seq_sha256 for r in probe_df.itertuples(index=False)}
    jt_sub = twins_df[twins_df["pair_key"].isin(set(prosp["pair_key"]))].copy()
    probe_names = ["le12", "gt20"] + [f"random_far_{i:02d}" for i in range(1, 21)]

    print("Scoring all 12 layers across 21 prospective 3D pairs (37 endpoints, 6 components)...", flush=True)
    all_ep_rows = []
    layer_profile = []

    def fit_head_fn(x, y, w=None):
        sc = StandardScaler().fit(x, sample_weight=w)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
        clf.fit(sc.transform(x), y, sample_weight=w)
        return lambda arr: clf.decision_function(sc.transform(arr))

    for L_idx in range(12):
        L_num = L_idx + 1
        proteins = emb35[:, L_idx, :]
        means = np.zeros((len(ids), 480), dtype=np.float64)
        np.add.at(means, parent, proteins)
        means /= counts[:, None]
        head_cache = {}
        ep_L = []
        for r in prosp.itertuples(index=False):
            pk, comp = r.pair_key, r.component
            prot = p_index.get_indexer([r.cid_a, r.cid_b])
            ii = parent[prot]
            wild = proteins[prot]
            recoded = np.stack([probe_emb12[h_to_row[probe_hash[(pk, "wild_type", s)]], L_idx].astype(np.float64) for s in ("a", "b")])
            f = int(folds_j[ii[0]])
            held = folds_j == f
            pair_probes = {
                pname: np.stack([probe_emb12[h_to_row[probe_hash[(pk, pname, s)]], L_idx].astype(np.float64) for s in ("a", "b")]) - recoded + wild
                for pname in probe_names
            }
            for ep in jt_sub[jt_sub["pair_key"] == pk].itertuples(index=False):
                label = ep.label
                sign = 1 if ep.record_positive == r.pul_a else -1
                j = list(labels).index(label)
                tr = (~held) & fit_mask[:, j]
                pp = tr[parent]
                for mtype in ("mil", "mean"):
                    ck = (f, j, mtype)
                    if ck not in head_cache:
                        if mtype == "mean":
                            head_cache[ck] = fit_head_fn(means[tr], Y[tr, j])
                        else:
                            head_cache[ck] = fit_head_fn(proteins[pp], Y[parent[pp], j], 1.0 / counts[parent[pp]])
                    head = head_cache[ck]
                    is_m = (mtype == "mean")
                    base = head(means[ii] if is_m else wild)
                    full_o = head(means[ii] + (wild[::-1] - wild) if is_m else wild[::-1])
                    den = float((sign * np.array([full_o[0] - base[0], base[1] - full_o[1]])).sum())
                    res_p = {}
                    for pname, pvec in pair_probes.items():
                        lg = head(means[ii] + (pvec - wild) if is_m else pvec)
                        res_p[pname] = float((sign * np.array([lg[0] - base[0], base[1] - lg[1]])).sum())
                    pkt_raw = res_p["le12"]
                    far_raw = res_p["gt20"]
                    rand_raws = np.array([res_p[f"random_far_{i:02d}"] for i in range(1, 21)])
                    pkt_pct = 100.0 * pkt_raw / den if abs(den) > 1e-10 else np.nan
                    far_pct = 100.0 * far_raw / den if abs(den) > 1e-10 else np.nan
                    rand_pcts = 100.0 * rand_raws / den if abs(den) > 1e-10 else np.full(20, np.nan)
                    k_w = float((pkt_pct > rand_pcts).sum() + 0.5 * (pkt_pct == rand_pcts).sum()) if abs(den) > 1e-10 else np.nan
                    row_ep = {
                        "layer": L_num, "model": mtype, "fold": f, "component": comp, "pair_key": pk, "label": label,
                        "pkt_raw": pkt_raw, "far_raw": far_raw, "rand_raw_mean": float(rand_raws.mean()),
                        "pkt_pct": pkt_pct, "far_pct": far_pct, "delta_pp": float(pkt_pct - rand_pcts.mean()),
                        "k_of_20": k_w, "full_den": den,
                    }
                    ep_L.append(row_ep)
                    all_ep_rows.append(row_ep)

        df_eL = pd.DataFrame(ep_L)
        c_mil = df_eL[df_eL["model"] == "mil"].groupby(["component", "pair_key"])[["k_of_20", "delta_pp", "pkt_raw", "far_raw", "rand_raw_mean", "pkt_pct", "far_pct"]].mean().groupby(level=0).mean()
        c_mean = df_eL[df_eL["model"] == "mean"].groupby(["component", "pair_key"])[["k_of_20", "delta_pp", "pkt_raw", "far_raw"]].mean().groupby(level=0).mean()
        tw_mil = eval_twins_exact(ids, labels, folds_j, mil_j[L_idx], twins_df)
        tw_mean = eval_twins_exact(ids, labels, folds_j, mean_j[L_idx], twins_df)
        layer_profile.append({
            "layer": L_num,
            "mil_AP": float(average_precision_score(Y, mil_j[L_idx], average="macro")),
            "fam_mil_AP": float(average_precision_score(Y, 0.5 * fam_j + 0.5 * mil_j[L_idx], average="macro")),
            "mean_AP": float(average_precision_score(Y, mean_j[L_idx], average="macro")),
            "mil_tw80": tw_mil["sub80_win"],
            "mean_tw80": tw_mean["sub80_win"],
            "mil_3d_med_k": float(c_mil["k_of_20"].median()),
            "mil_3d_mean_k": float(c_mil["k_of_20"].mean()),
            "mil_3d_med_dpp": float(c_mil["delta_pp"].median()),
            "mil_3d_med_pkt_raw": float(c_mil["pkt_raw"].median()),
            "mil_3d_med_far_raw": float(c_mil["far_raw"].median()),
            "mil_3d_med_pkt_pct": float(c_mil["pkt_pct"].median()),
            "mil_3d_med_far_pct": float(c_mil["far_pct"].median()),
            "mean_3d_med_k": float(c_mean["k_of_20"].median()),
            "mean_3d_med_dpp": float(c_mean["delta_pp"].median()),
        })

    df_ep_all12 = pd.DataFrame(all_ep_rows)
    df_ep_all12.to_csv(OUT / "p0_2_all12_3d_endpoints.csv", index=False)
    df_prof = pd.DataFrame(layer_profile)
    df_prof.to_csv(OUT / "p0_2_layer_profiles_12.csv", index=False)

    # 2. Pairwise error correlation, twin complementarity, and spatial-divergence regression across 66 pairs
    id_map = {p: i for i, p in enumerate(ids)}
    lbl_map = {l: j for j, l in enumerate(labels)}
    # Binary correctness vector across 80 strict twins per layer (MIL)
    twin_ok = np.zeros((12, len(sub80_df)), dtype=bool)
    for L in range(12):
        sc = mil_j[L]
        for r_i, r in enumerate(sub80_df.itertuples(index=False)):
            ia, ib = id_map[r.pul_a], id_map[r.pul_b]
            j = lbl_map[r.label]
            pos_i, neg_i = (ia, ib) if r.record_positive == r.pul_a else (ib, ia)
            twin_ok[L, r_i] = (sc[pos_i, j] - sc[neg_i, j]) > 1e-10

    # Residuals across 421x13
    resids = mil_j - Y[None, :, :]  # (12, 421, 13)
    resids_flat = resids.reshape(12, -1)

    p66_rows = []
    mat_sp_diff = np.zeros((12, 12))
    mat_err_corr = np.zeros((12, 12))
    mat_comp_fix = np.zeros((12, 12))
    mat_fus_gain_seq = np.zeros((12, 12))
    mat_fus_gain_fam = np.zeros((12, 12))
    mat_tw_gain = np.zeros((12, 12))

    k_vec = df_prof["mil_3d_med_k"].to_numpy()
    dpp_vec = df_prof["mil_3d_med_dpp"].to_numpy()
    ap_seq_vec = df_prof["mil_AP"].to_numpy()
    ap_fam_vec = df_prof["fam_mil_AP"].to_numpy()
    tw_vec = df_prof["mil_tw80"].to_numpy()

    for i in range(12):
        for j in range(i + 1, 12):
            p_seq = 0.5 * mil_j[i] + 0.5 * mil_j[j]
            p_fam = 0.5 * fam_j + 0.5 * p_seq
            ap_s = float(average_precision_score(Y, p_seq, average="macro"))
            ap_f = float(average_precision_score(Y, p_fam, average="macro"))
            tw_s = eval_twins_exact(ids, labels, folds_j, p_seq, twins_df)["sub80_win"]
            tw_f = eval_twins_exact(ids, labels, folds_j, p_fam, twins_df)["sub80_win"]

            err_r = float(pearsonr(resids_flat[i], resids_flat[j]).statistic)
            # Twin disagreement & complementary error correction
            both_ok = int((twin_ok[i] & twin_ok[j]).sum())
            only_i = int((twin_ok[i] & ~twin_ok[j]).sum())
            only_j = int((~twin_ok[i] & twin_ok[j]).sum())
            both_err = int((~twin_ok[i] & ~twin_ok[j]).sum())
            disagree = only_i + only_j
            # Fraction of single-layer errors (union of errors) that the OTHER layer gets right
            union_err = only_i + only_j + both_err
            comp_fix_rate = float(disagree / union_err) if union_err > 0 else 0.0

            sp_diff_k = float(abs(k_vec[i] - k_vec[j]))
            sp_diff_dpp = float(abs(dpp_vec[i] - dpp_vec[j]))
            gain_seq = ap_s - max(ap_seq_vec[i], ap_seq_vec[j])
            gain_fam = ap_f - max(ap_fam_vec[i], ap_fam_vec[j])
            tw_gain = int(tw_s - max(tw_vec[i], tw_vec[j]))

            for a, b in ((i, j), (j, i)):
                mat_sp_diff[a, b] = sp_diff_k
                mat_err_corr[a, b] = err_r
                mat_comp_fix[a, b] = comp_fix_rate
                mat_fus_gain_seq[a, b] = gain_seq
                mat_fus_gain_fam[a, b] = gain_fam
                mat_tw_gain[a, b] = tw_gain

            p66_rows.append({
                "L_a": i + 1, "L_b": j + 1, "depth_gap": j - i,
                "mean_single_seq_AP": 0.5 * (ap_seq_vec[i] + ap_seq_vec[j]),
                "spatial_diff_k": round(sp_diff_k, 4),
                "spatial_diff_dpp": round(sp_diff_dpp, 3),
                "resid_corr_pearson": round(err_r, 5),
                "twin_both_ok": both_ok, "twin_only_a": only_i, "twin_only_b": only_j, "twin_both_err": both_err,
                "twin_disagree_rate": round(disagree / 80.0, 4),
                "twin_comp_fix_rate": round(comp_fix_rate, 4),
                "seq_AP": round(ap_s, 5), "seq_gain_over_max": round(gain_seq, 5),
                "fam_AP": round(ap_f, 5), "fam_gain_over_max": round(gain_fam, 5),
                "seq_tw80": tw_s, "fam_tw80": tw_f, "tw_gain_over_max": tw_gain,
            })

    df_p66 = pd.DataFrame(p66_rows)
    df_p66.to_csv(OUT / "p0_2_66pairs_complementarity.csv", index=False)

    # Mechanism correlation tests (raw Spearman + layer-permutation P + partial Spearman controlling depth_gap & mean_single_AP)
    corr_tests = []
    for y_col, y_mat, desc in [
        ("resid_corr_pearson", mat_err_corr, "Residual error correlation"),
        ("twin_comp_fix_rate", mat_comp_fix, "Twin complementary fix rate"),
        ("seq_gain_over_max", mat_fus_gain_seq, "Seq-only fusion AP gain over max single"),
        ("fam_gain_over_max", mat_fus_gain_fam, "Family+Seq fusion AP gain over max single"),
        ("tw_gain_over_max", mat_tw_gain, "Strict twin gain over max single"),
    ]:
        r_raw, p_raw = spearmanr(df_p66["spatial_diff_k"], df_p66[y_col])
        p_perm = layer_permutation_pvalue(mat_sp_diff, y_mat, r_raw, n_perm=10000, seed=42)
        r_part_gap, p_part_gap = partial_spearman(df_p66["spatial_diff_k"], df_p66[y_col], [df_p66["depth_gap"]])
        r_part_both, p_part_both = partial_spearman(df_p66["spatial_diff_k"], df_p66[y_col], [df_p66["depth_gap"], df_p66["mean_single_seq_AP"]])
        # Also test depth_gap alone as predictor for fair comparison!
        r_gap, _ = spearmanr(df_p66["depth_gap"], df_p66[y_col])
        # Also test resid_corr_pearson -> fusion gain!
        corr_tests.append({
            "outcome": desc,
            "spearman_r_spatial_diff": round(float(r_raw), 4),
            "layer_perm_P_10k": round(p_perm, 4),
            "partial_r_ctrl_depth_gap": round(r_part_gap, 4),
            "partial_P_ctrl_gap": round(p_part_gap, 4),
            "partial_r_ctrl_gap_and_meanAP": round(r_part_both, 4),
            "partial_P_ctrl_both": round(p_part_both, 4),
            "spearman_r_depth_gap_alone": round(float(r_gap), 4),
        })
    # Also test error_corr -> fusion gain directly
    r_ec_g, p_ec_g = spearmanr(df_p66["resid_corr_pearson"], df_p66["seq_gain_over_max"])
    p_ec_perm = layer_permutation_pvalue(mat_err_corr, mat_fus_gain_seq, r_ec_g, n_perm=10000, seed=43)
    df_corr = pd.DataFrame(corr_tests)
    df_corr.to_csv(OUT / "p0_2_mechanism_correlations.csv", index=False)

    # 3. Selection rules A, B and original C. The latter reuses spatial heads.
    print("Evaluating rules A, B and original C (spatial heads may overlap the outer test fold)...", flush=True)
    in_z = np.load(P0_1 / "inner_cv_mil_oof_35m.npz", allow_pickle=False)
    sel_rules = {
        "RuleA_InnerAP_Only": np.zeros_like(fam_j),
        "RuleB_InnerComp_AP_minus_ErrCorr": np.zeros_like(fam_j),
        "RuleC_TrainOnly_SpatialDiv_plus_AP": np.zeros_like(fam_j),
    }
    sel_choices = {k: [] for k in sel_rules}
    train_spatial_audit = []

    for f in range(5):
        te = folds_j == f
        tr = ~te
        Ytr = Y[tr]
        in_preds = [in_z[f"mil_j_f{f}_L{L}"] for L in range(12)]
        in_resids = [in_preds[L] - Ytr for L in range(12)]
        in_single_ap = [float(average_precision_score(Ytr, in_preds[L], average="macro")) for L in range(12)]

        # Filter endpoints only. These heads did not exclude fold f during their fitting.
        df_tr_sp = df_ep_all12[(df_ep_all12["model"] == "mil") & (df_ep_all12["fold"] != f)]
        n_tr_comps = df_tr_sp["component"].nunique()
        n_tr_pairs = df_tr_sp["pair_key"].nunique()
        train_spatial_audit.append({"outer_fold": f, "n_train_3d_comps": int(n_tr_comps), "n_train_3d_pairs": int(n_tr_pairs)})
        k_tr = np.zeros(12)
        for L in range(12):
            sub_L = df_tr_sp[df_tr_sp["layer"] == L + 1]
            c_L = sub_L.groupby(["component", "pair_key"])["k_of_20"].mean().groupby(level=0).mean()
            k_tr[L] = float(c_L.median())

        # Compute the scores for all 66 pairs using these endpoints.
        pairs_f = []
        for i in range(12):
            for j in range(i + 1, 12):
                ap_ij = float(average_precision_score(Ytr, 0.5 * in_preds[i] + 0.5 * in_preds[j], average="macro"))
                ec_ij = float(pearsonr(in_resids[i].ravel(), in_resids[j].ravel()).statistic)
                mean_ap_ij = 0.5 * (in_single_ap[i] + in_single_ap[j])
                sp_div_ij = float(abs(k_tr[i] - k_tr[j]))
                pairs_f.append((i, j, ap_ij, ec_ij, mean_ap_ij, sp_div_ij))
        pf_df = pd.DataFrame(pairs_f, columns=["i", "j", "ap_ij", "ec_ij", "mean_ap", "sp_div"])
        # Z-score helper
        def zs(s):
            return (s - s.mean()) / max(s.std(), 1e-8)

        # Rule A: max inner fusion AP
        best_a = pf_df.loc[pf_df["ap_ij"].idxmax()]
        # Rule B: high mean single AP + low residual error correlation (equal z-score sum)
        pf_df["score_B"] = zs(pf_df["mean_ap"]) - zs(pf_df["ec_ij"])
        best_b = pf_df.loc[pf_df["score_B"].idxmax()]
        # Original Rule C uses mean single-layer AP and spatial divergence.
        pf_df["score_C"] = zs(pf_df["mean_ap"]) + zs(pf_df["sp_div"])
        best_c = pf_df.loc[pf_df["score_C"].idxmax()]

        for rname, brow in [
            ("RuleA_InnerAP_Only", best_a),
            ("RuleB_InnerComp_AP_minus_ErrCorr", best_b),
            ("RuleC_TrainOnly_SpatialDiv_plus_AP", best_c),
        ]:
            ia, ib = int(brow["i"]), int(brow["j"])
            sel_choices[rname].append((ia + 1, ib + 1))
            sel_rules[rname][te] = 0.5 * mil_j[ia, te] + 0.5 * mil_j[ib, te]

    sel_rows = []
    for rname, p_seq in sel_rules.items():
        p_fam = 0.5 * fam_j + 0.5 * p_seq
        tw_s = eval_twins_exact(ids, labels, folds_j, p_seq, twins_df)
        tw_f = eval_twins_exact(ids, labels, folds_j, p_fam, twins_df)
        sel_rows.append({
            "selection_rule": rname,
            "selected_pairs_f0_to_f4": str(sel_choices[rname]),
            "seq_joint_AP": round(float(average_precision_score(Y, p_seq, average="macro")), 5),
            "seq_twins80": tw_s["sub80_win"],
            "fam_joint_AP": round(float(average_precision_score(Y, p_fam, average="macro")), 5),
            "fam_twins80": tw_f["sub80_win"],
            "fam_bidir37": tw_f["sub37_bidir"],
        })
    df_sel = pd.DataFrame(sel_rows)
    df_sel.to_csv(OUT / "p0_2_selection_rules.csv", index=False)

    meta = {
        "resid_corr_vs_seq_gain_spearman": round(float(r_ec_g), 4),
        "resid_corr_vs_seq_gain_perm_P": round(p_ec_perm, 4),
        "train_spatial_fold_coverage": train_spatial_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT / "p0_2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== P0-2 LAYER PROFILES (ALL 12 LAYERS OF 35M) ===", flush=True)
    print(df_prof[["layer", "mil_AP", "fam_mil_AP", "mil_tw80", "mil_3d_med_k", "mil_3d_med_dpp", "mean_3d_med_k"]].to_string(index=False))
    print("\n=== P0-2 SPATIAL DIVERGENCE CORRELATION TESTS (66 PAIRS, 10K LAYER PERMS) ===", flush=True)
    print(df_corr.to_string(index=False))
    print("\n=== P0-2 SELECTION RULES (ORIGINAL C) ===", flush=True)
    print(df_sel.to_string(index=False))


if __name__ == "__main__":
    main()
