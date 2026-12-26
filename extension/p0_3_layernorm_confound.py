"""P0-3: Isolate LayerNorm Confound in Frozen ESM-2 35M via Forward Hooks.

Compares on identical folds, pooling, C=1, seed=42, AND identical 21-pair (6-component) 3D probes:
  1. L7_raw (original hidden_states[7], pre-LN)
  2. L7_unitLN (parameter-free token-wise LayerNorm applied to hidden_states[7])
  3. L7_esmLN (ESM-2's trained emb_layer_norm_after applied to hidden_states[7])
  4. L11_raw, L11_unitLN, L11_esmLN
  5. L12_preLN (forward hook on encoder.layer[-1] BEFORE emb_layer_norm_after!)
  6. L12_unitLN (parameter-free token-wise LayerNorm on L12_preLN)
  7. L12_postLN (official last_hidden_state = emb_layer_norm_after(L12_preLN))

Also measures spectral representation geometry (effective rank, anisotropy / mean pairwise cosine,
singular-value top-1 ratio) so we NEVER assert "representation collapse" without spectral evidence!
"""
import hashlib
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
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from scipy.linalg import svdvals
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[1] / "PUL-GitHub"
RAW_FAA = Path(__file__).resolve().parents[1] / "inputs/research_project/data/raw/r2025/PUL_12112023.faa"
OUT = Path(__import__("os").environ["PUL_EXT"]) / "p0_3"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "experiments/layer_3d_drift"))
sys.path.insert(0, str(REPO / "PUL_scan42"))
from eval_dual_depth_model import eval_twins_exact  # noqa: E402
from compare import draws as boot_draws  # noqa: E402

VARIANTS = [
    "L7_raw", "L7_unitLN", "L7_esmLN",
    "L11_raw", "L11_unitLN", "L11_esmLN",
    "L12_preLN", "L12_unitLN", "L12_postLN",
]


def parse_fasta(path: Path) -> dict[str, str]:
    records = {}
    for item in path.read_text(encoding="utf-8", errors="ignore").split(">")[1:]:
        h, *s = item.splitlines()
        key = h.split(":")[0].strip()
        records[key] = "".join(s).upper().rstrip("*")
    return records


def extract_variants_batch(model, tok, seq_list, hook_buf, esm_ln):
    btok = tok(seq_list, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
    hook_buf.clear()
    out = model(**btok, output_hidden_states=True)
    hs = out.hidden_states
    pre_l12 = hook_buf["last_block_out"]
    post_l12 = out.last_hidden_state

    t7 = hs[7]
    t11 = hs[11]
    d = t7.shape[-1]

    tensors = {
        "L7_raw": t7,
        "L7_unitLN": F.layer_norm(t7, (d,), eps=1e-5),
        "L7_esmLN": esm_ln(t7),
        "L11_raw": t11,
        "L11_unitLN": F.layer_norm(t11, (d,), eps=1e-5),
        "L11_esmLN": esm_ln(t11),
        "L12_preLN": pre_l12,
        "L12_unitLN": F.layer_norm(pre_l12, (d,), eps=1e-5),
        "L12_postLN": post_l12,
    }
    res = []
    for bi, s in enumerate(seq_list):
        L = len(s)
        vecs = torch.stack([tensors[v][bi, 1 : 1 + L].float().mean(dim=0) for v in VARIANTS]).cpu().numpy()
        res.append(vecs.astype(np.float32))
    return res, hs[12], pre_l12, post_l12


def encode_probes_with_all12(model, tok, hook_buf, esm_ln, seq_list, hashes, ln_cache: Path, all12_cache: Path, batch_size: int = 16):
    if ln_cache.exists() and all12_cache.exists():
        z = np.load(ln_cache, allow_pickle=False)
        if list(z["variants"].astype(str)) == VARIANTS and len(z["emb"]) == len(seq_list):
            print(f"  [probes937] Loaded cached {ln_cache.name} & {all12_cache.name}", flush=True)
            return z["emb"].astype(np.float32)

    order = sorted(range(len(seq_list)), key=lambda i: len(seq_list[i]))
    out_ln = np.zeros((len(seq_list), len(VARIANTS), 480), dtype=np.float32)
    out_12 = np.zeros((len(seq_list), 12, 480), dtype=np.float32)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch_seqs = [seq_list[i] for i in idxs]
            btok = tok(batch_seqs, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
            hook_buf.clear()
            mo = model(**btok, output_hidden_states=True)
            hs = mo.hidden_states
            pre_l12 = hook_buf["last_block_out"]
            post_l12 = mo.last_hidden_state
            t7, t11 = hs[7], hs[11]
            d = t7.shape[-1]
            tensors_ln = {
                "L7_raw": t7, "L7_unitLN": F.layer_norm(t7, (d,), eps=1e-5), "L7_esmLN": esm_ln(t7),
                "L11_raw": t11, "L11_unitLN": F.layer_norm(t11, (d,), eps=1e-5), "L11_esmLN": esm_ln(t11),
                "L12_preLN": pre_l12, "L12_unitLN": F.layer_norm(pre_l12, (d,), eps=1e-5), "L12_postLN": post_l12,
            }
            ts_12 = [hs[L] for L in range(1, 12)] + [post_l12]
            for bi, (idx, s) in enumerate(zip(idxs, batch_seqs)):
                L_s = len(s)
                out_ln[idx] = torch.stack([tensors_ln[v][bi, 1 : 1 + L_s].float().mean(dim=0) for v in VARIANTS]).cpu().numpy()
                out_12[idx] = torch.stack([t[bi, 1 : 1 + L_s].float().mean(dim=0) for t in ts_12]).cpu().numpy()
            done = min(start + batch_size, len(order))
            if done % 256 < batch_size or done == len(order):
                print(f"  [probes937+all12] {done}/{len(order)} encoded in {time.perf_counter()-t0:.1f}s", flush=True)
    np.savez_compressed(ln_cache, emb=out_ln, variants=np.array(VARIANTS, dtype=str))
    all12_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(all12_cache, emb=out_12, hashes=np.asarray(hashes, dtype=str))
    return out_ln


def spectral_geometry(X: np.ndarray) -> dict:
    """Measure effective rank, top-1 singular value share, mean pairwise cosine (anisotropy), norm stats."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    s = svdvals(Xc)
    p = (s ** 2) / np.maximum((s ** 2).sum(), 1e-12)
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    top1_var = float((s[0] ** 2) / (s ** 2).sum())
    # Pairwise cosine similarity on raw vectors
    norms = np.linalg.norm(X.astype(np.float64), axis=1, keepdims=True)
    Xn = X.astype(np.float64) / np.maximum(norms, 1e-12)
    G = Xn @ Xn.T
    n = G.shape[0]
    mean_cos = float((G.sum() - np.trace(G)) / (n * (n - 1)))
    return {
        "eff_rank": round(eff_rank, 2),
        "top1_var_frac": round(top1_var, 4),
        "mean_pairwise_cos": round(mean_cos, 4),
        "norm_mean": round(float(norms.mean()), 3),
        "norm_cv": round(float(norms.std() / norms.mean()), 4),
    }


def eval_variant_internal(prot_emb, parent, Y, fit_mask, folds, fam_scores, ids, labels, twins_df):
    n_pul, n_cls = Y.shape
    # Mean-pooled locus embedding
    pul_emb = np.zeros((n_pul, prot_emb.shape[1]), dtype=np.float64)
    counts = np.bincount(parent, minlength=n_pul).astype(np.float64)
    np.add.at(pul_emb, parent, prot_emb.astype(np.float64))
    pul_emb /= counts[:, None]

    oof_mean = np.zeros((n_pul, n_cls), dtype=np.float64)
    oof_mil = np.zeros((n_pul, n_cls), dtype=np.float64)
    base_w = 1.0 / np.maximum(counts[parent], 1.0)

    for f in range(5):
        te = folds == f
        tr = ~te
        tr_idx = np.flatnonzero(tr)
        te_idx = np.flatnonzero(te)
        tr_map = np.full(n_pul, -1, dtype=np.int64); tr_map[tr_idx] = np.arange(len(tr_idx))
        te_map = np.full(n_pul, -1, dtype=np.int64); te_map[te_idx] = np.arange(len(te_idx))
        p_tr_sel = tr_map[parent] >= 0
        p_te_sel = te_map[parent] >= 0
        par_tr = tr_map[parent[p_tr_sel]]
        par_te = te_map[parent[p_te_sel]]

        for j in range(n_cls):
            # Mean LR
            km = tr & fit_mask[:, j]
            sc_m = StandardScaler().fit(pul_emb[km])
            clf_m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
            clf_m.fit(sc_m.transform(pul_emb[km]), Y[km, j])
            oof_mean[te, j] = clf_m.predict_proba(sc_m.transform(pul_emb[te]))[:, 1]

            # MIL-Mix
            keep_pul = fit_mask[tr_idx, j]
            kp = keep_pul[par_tr]
            Xtr = prot_emb[p_tr_sel][kp].astype(np.float64)
            ytr = Y[tr_idx[par_tr[kp]], j]
            wtr = base_w[p_tr_sel][kp]
            sc_p = StandardScaler().fit(Xtr, sample_weight=wtr)
            clf_p = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
            clf_p.fit(sc_p.transform(Xtr), ytr, sample_weight=wtr)
            p_te = clf_p.predict_proba(sc_p.transform(prot_emb[p_te_sel].astype(np.float64)))[:, 1]
            for li in range(len(te_idx)):
                pi = p_te[par_te == li]
                oof_mil[te_idx[li], j] = 0.5 * pi.mean() + 0.5 * pi.max()

    oof_fmil = 0.5 * fam_scores + 0.5 * oof_mil
    res = {}
    for tag, P in [("mean", oof_mean), ("mil", oof_mil), ("fam_mil", oof_fmil)]:
        res[f"{tag}_AP"] = float(average_precision_score(Y, P, average="macro"))
        res[f"{tag}_AUROC"] = float(roc_auc_score(Y, P, average="macro"))
        if twins_df is not None:
            tw = eval_twins_exact(ids, labels, folds, P, twins_df)
            res[f"{tag}_tw80"] = tw["sub80_win"]
            res[f"{tag}_bi37"] = tw["sub37_bidir"]
    return res, oof_mean, oof_mil


def eval_variant_3d(prot_emb, probe_vecs_map, parent, prot_ids, ids, labels, Y, fit_mask, folds, prosp, probe_df, jt_sub):
    """Exact verbatim 21-pair (37-endpoint, 6-component) 3D pocket vs distal audit matching run_layer_3d_audit.py."""
    counts = np.bincount(parent, minlength=len(ids))
    p_index = pd.Index(prot_ids)
    proteins = prot_emb.astype(np.float64)
    means = np.zeros((len(ids), proteins.shape[1]), dtype=np.float64)
    np.add.at(means, parent, proteins)
    means /= counts[:, None]

    probe_hash = {(r.pair_key, r.probe, r.side): r.seq_sha256 for r in probe_df.itertuples(index=False)}
    probe_names = ["le12", "gt20"] + [f"random_far_{i:02d}" for i in range(1, 21)]
    head_cache = {}
    ep_rows = []

    def fit_head_fn(x, y, w=None):
        sc = StandardScaler().fit(x, sample_weight=w)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
        clf.fit(sc.transform(x), y, sample_weight=w)
        return lambda arr: clf.decision_function(sc.transform(arr))

    for r in prosp.itertuples(index=False):
        pk, comp = r.pair_key, r.component
        prot = p_index.get_indexer([r.cid_a, r.cid_b])
        ii = parent[prot]
        wild = proteins[prot]
        recoded = np.stack([probe_vecs_map[probe_hash[(pk, "wild_type", s)]].astype(np.float64) for s in ("a", "b")])
        f = int(folds[ii[0]])
        held = folds == f

        pair_probes = {
            pname: np.stack([probe_vecs_map[probe_hash[(pk, pname, s)]].astype(np.float64) for s in ("a", "b")]) - recoded + wild
            for pname in probe_names
        }
        for ep in jt_sub[jt_sub["pair_key"] == pk].itertuples(index=False):
            label = ep.label
            sign = 1 if ep.record_positive == r.pul_a else -1
            j = list(labels).index(label)
            tr = (~held) & fit_mask[:, j]
            pp = tr[parent]
            for mtype in ("mean", "mil"):
                ck = (f, j, mtype)
                if ck not in head_cache:
                    if mtype == "mean":
                        head_cache[ck] = fit_head_fn(means[tr], Y[tr, j])
                    else:
                        head_cache[ck] = fit_head_fn(proteins[pp], Y[parent[pp], j], 1.0 / counts[parent[pp]])
                head = head_cache[ck]
                is_mean = (mtype == "mean")
                baseline = head(means[ii] if is_mean else wild)
                full_out = head(means[ii] + (wild[::-1] - wild) if is_mean else wild[::-1])
                den = float((sign * np.array([full_out[0] - baseline[0], baseline[1] - full_out[1]])).sum())
                base_gap = float(sign * (baseline[0] - baseline[1]))
                res_p = {}
                for pname, pvec in pair_probes.items():
                    lg = head(means[ii] + (pvec - wild) if is_mean else pvec)
                    res_p[pname] = float((sign * np.array([lg[0] - baseline[0], baseline[1] - lg[1]])).sum())
                pkt_raw = res_p["le12"]
                rand_raws = np.array([res_p[f"random_far_{i:02d}"] for i in range(1, 21)])
                pkt_pct = 100.0 * pkt_raw / den if abs(den) > 1e-10 else np.nan
                rand_pcts = 100.0 * rand_raws / den if abs(den) > 1e-10 else np.full(20, np.nan)
                k_wins = float((pkt_pct > rand_pcts).sum() + 0.5 * (pkt_pct == rand_pcts).sum()) if abs(den) > 1e-10 else np.nan
                ep_rows.append({
                    "component": comp, "pair_key": pk, "label": label, "model": mtype,
                    "base_gap": base_gap, "full_bidir": den,
                    "pkt_raw_logit": pkt_raw, "rand_raw_logit": float(rand_raws.mean()),
                    "delta_pp": float(pkt_pct - rand_pcts.mean()), "k_of_20": k_wins,
                    "robust": (base_gap > 0) and (abs(den) >= 0.05),
                })

    ep_df = pd.DataFrame(ep_rows)
    out = {}
    for mtype in ("mean", "mil"):
        sub = ep_df[ep_df["model"] == mtype]
        comp_df = sub.groupby(["component", "pair_key"])[["delta_pp", "k_of_20", "pkt_raw_logit", "rand_raw_logit"]].mean().groupby(level=0).mean()
        out[mtype] = {
            "median_delta_pp": float(comp_df["delta_pp"].median()),
            "median_k_of_20": float(comp_df["k_of_20"].median()),
            "n_ge15": int((comp_df["k_of_20"] >= 15).sum()),
            "n_le5": int((comp_df["k_of_20"] <= 5).sum()),
            "comp_k": comp_df["k_of_20"].to_dict(),
            "comp_delta": comp_df["delta_pp"].to_dict(),
            "comp_raw_diff": (comp_df["pkt_raw_logit"] - comp_df["rand_raw_logit"]).to_dict(),
        }
    return out, ep_df


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(16)
    print("=== P0-3: Loading ESM-2 35M and verifying LayerNorm forward hook ===", flush=True)
    snap = Path(snapshot_download("facebook/esm2_t12_35M_UR50D", local_files_only=True))
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    model = AutoModel.from_pretrained(snap, local_files_only=True).float().eval()
    esm_ln = model.encoder.emb_layer_norm_after
    assert esm_ln is not None, "Expected emb_layer_norm_after in ESM-2 35M!"

    hook_buf = {}
    def last_block_hook(module, inp, output):
        hook_buf["last_block_out"] = output[0] if isinstance(output, tuple) else output
    h_handle = model.encoder.layer[-1].register_forward_hook(last_block_hook)

    # Diagnostic hook check on 3 real sequences
    frozen = np.load(REPO / "data/replay/frozen_inputs.npz", allow_pickle=False)
    ids = frozen["ids"].astype(str)
    labels = frozen["labels"].astype(str)
    Y = frozen["Y"].astype(np.int64)
    fit_mask = frozen["fit_mask"].astype(bool)
    parent = frozen["parent"].astype(np.int64)
    prot_ids = frozen["protein_ids"].astype(str)
    raw_seqs = parse_fasta(RAW_FAA)
    train_seqs = [raw_seqs[pid][:1020] for pid in prot_ids]

    with torch.inference_mode():
        _, hs12, pre12, post12 = extract_variants_batch(model, tok, train_seqs[:3], hook_buf, esm_ln)
        diff_hs12_vs_post = float((hs12 - post12).abs().max())
        diff_hs12_vs_pre = float((hs12 - pre12).abs().max())
        diff_ln_pre_vs_post = float((esm_ln(pre12) - post12).abs().max())
    hook_audit = {
        "max_abs_diff_hs12_vs_last_hidden_state": diff_hs12_vs_post,
        "max_abs_diff_hs12_vs_hook_preLN": diff_hs12_vs_pre,
        "max_abs_diff_esmLN_applied_to_hook_preLN_vs_last_hidden_state": diff_ln_pre_vs_post,
        "esm_ln_weight_mean_std": [float(esm_ln.weight.mean()), float(esm_ln.weight.std())],
        "esm_ln_bias_mean_std": [float(esm_ln.bias.mean()), float(esm_ln.bias.std())],
    }
    print("  [HOOK AUDIT]", json.dumps(hook_audit, indent=2), flush=True)
    assert diff_ln_pre_vs_post < 1e-6, "Hook pre-LN -> esm_ln did not match last_hidden_state!"

    # Load cached 1,359 internal protein variants (already encoded!)
    z_tr = np.load(OUT / "train35_ln_variants.npz", allow_pickle=False)
    emb_train = z_tr["emb"].astype(np.float32)
    print(f"  [train1359] Loaded cached train35_ln_variants.npz: {emb_train.shape}", flush=True)

    # Verify parity with archived train35.npz (L7=idx6, L11=idx10, L12=idx11)
    arch35 = np.load(REPO / "data/dual/train35.npz", allow_pickle=False)["emb"]
    parity = {
        "L7_raw_vs_arch_max_diff": float(np.abs(emb_train[:, VARIANTS.index("L7_raw"), :] - arch35[:, 6, :]).max()),
        "L11_raw_vs_arch_max_diff": float(np.abs(emb_train[:, VARIANTS.index("L11_raw"), :] - arch35[:, 10, :]).max()),
        "L12_postLN_vs_arch_max_diff": float(np.abs(emb_train[:, VARIANTS.index("L12_postLN"), :] - arch35[:, 11, :]).max()),
        "L12_preLN_vs_arch_max_diff": float(np.abs(emb_train[:, VARIANTS.index("L12_preLN"), :] - arch35[:, 11, :]).max()),
    }
    print("  [PARITY vs train35.npz]", json.dumps(parity, indent=2), flush=True)

    # Reconstruct exact 937 unique prospective 3D probe sequences (redirecting FAA & BRAIN & SCRATCH cleanly!)
    sys.path.insert(0, str(REPO / "audits/structural"))
    import audit_prospective_eligibility as ape  # noqa: E402
    import run_prospective_3d_cohort as r3d  # noqa: E402
    ape.FAA = RAW_FAA
    r3d.BRAIN = Path(__file__).resolve().parents[1] / "inputs/structures"
    r3d.SCRATCH = OUT
    prosp, probe_df, _, uniq_probes = r3d.build_prospective_probes()
    probe_seqs = [s[:1020] for s in uniq_probes["sequence"].tolist()]
    emb_probes = encode_probes_with_all12(
        model, tok, hook_buf, esm_ln, probe_seqs, uniq_probes["seq_sha256"].astype(str).tolist(),
        OUT / "probes35_ln_variants.npz",
        OUT.parent / "p0_2" / "probes35_all12.npz",
        batch_size=16,
    )
    h_handle.remove()

    # Load splits & family scores
    z_j = np.load(REPO / "PUL_scan42/results/35m/joint.npz", allow_pickle=False)
    z_g = np.load(REPO / "PUL_scan42/results/35m/genus.npz", allow_pickle=False)
    folds_j, groups_j, fam_j = z_j["folds"], z_j["groups"], z_j["family"]
    folds_g, groups_g, fam_g = z_g["folds"], z_g["groups"], z_g["family"]
    twins_df = pd.read_csv(REPO / "data/dual/joint_twins_all_86.csv")
    jt_sub = twins_df[twins_df["pair_key"].isin(set(prosp["pair_key"]))].copy()

    print("\n=== Evaluating all 9 normalization variants (Joint, Genus, Spectral Geometry, 3D Audit) ===", flush=True)
    rows = []
    oof_j_mil = {}
    oof_g_mil = {}
    oof_j_mean = {}
    spatial_comp_k = {}

    for vi, vname in enumerate(VARIANTS):
        Xtr_v = emb_train[:, vi, :]
        spec = spectral_geometry(Xtr_v)
        res_j, om_j, omil_j = eval_variant_internal(Xtr_v, parent, Y, fit_mask, folds_j, fam_j, ids, labels, twins_df)
        res_g, _, omil_g = eval_variant_internal(Xtr_v, parent, Y, fit_mask, folds_g, fam_g, ids, labels, None)
        oof_j_mil[vname] = omil_j
        oof_g_mil[vname] = omil_g
        oof_j_mean[vname] = om_j

        pmap = {h: emb_probes[k, vi, :] for k, h in enumerate(uniq_probes["seq_sha256"].astype(str))}
        sp3d, _ = eval_variant_3d(Xtr_v, pmap, parent, prot_ids, ids, labels, Y, fit_mask, folds_j, prosp, probe_df, jt_sub)
        spatial_comp_k[(vname, "mean")] = sp3d["mean"]["comp_k"]
        spatial_comp_k[(vname, "mil")] = sp3d["mil"]["comp_k"]

        row = {
            "variant": vname,
            "joint_mean_AP": round(res_j["mean_AP"], 5),
            "joint_mean_tw80": res_j["mean_tw80"],
            "joint_mil_AP": round(res_j["mil_AP"], 5),
            "joint_mil_tw80": res_j["mil_tw80"],
            "joint_fmil_AP": round(res_j["fam_mil_AP"], 5),
            "joint_fmil_tw80": res_j["fam_mil_tw80"],
            "genus_fmil_AP": round(res_g["fam_mil_AP"], 5),
            "3d_mean_med_k": round(sp3d["mean"]["median_k_of_20"], 2),
            "3d_mean_med_dpp": round(sp3d["mean"]["median_delta_pp"], 2),
            "3d_mil_med_k": round(sp3d["mil"]["median_k_of_20"], 2),
            "3d_mil_med_dpp": round(sp3d["mil"]["median_delta_pp"], 2),
            "3d_mil_ge15": sp3d["mil"]["n_ge15"],
            "3d_mil_le5": sp3d["mil"]["n_le5"],
            **spec,
        }
        rows.append(row)
        print(f"  {vname:12s} | Mean AP={row['joint_mean_AP']:.4f} tw={row['joint_mean_tw80']} | MIL AP={row['joint_mil_AP']:.4f} | "
              f"3D MIL k={row['3d_mil_med_k']:.2f} dpp={row['3d_mil_med_dpp']:+.1f} | effRank={row['eff_rank']} cos={row['mean_pairwise_cos']}", flush=True)

    df_var = pd.DataFrame(rows)
    df_var.to_csv(OUT / "p0_3_layernorm_variants.csv", index=False)

    # Paired 3D component shift tests controlling LayerNorm!
    shift_tests = []
    for label_t, v_mid, v_fin in [
        ("Original (L7_raw vs L12_postLN)", "L7_raw", "L12_postLN"),
        ("Both Pre-LN (L7_raw vs L12_preLN)", "L7_raw", "L12_preLN"),
        ("Both Unit-LN (L7_unitLN vs L12_unitLN)", "L7_unitLN", "L12_unitLN"),
        ("Both ESM-LN (L7_esmLN vs L12_postLN)", "L7_esmLN", "L12_postLN"),
        ("Pure LN Effect on L12 (L12_preLN vs L12_postLN)", "L12_preLN", "L12_postLN"),
        ("Pure LN Effect on L7 (L7_raw vs L7_esmLN)", "L7_raw", "L7_esmLN"),
    ]:
        for mtype in ("mil", "mean"):
            km = spatial_comp_k[(v_mid, mtype)]
            kf = spatial_comp_k[(v_fin, mtype)]
            comps = sorted(km.keys())
            diffs = [km[c] - kf[c] for c in comps]
            n_up = sum(d > 1e-9 for d in diffs)
            n_dn = sum(d < -1e-9 for d in diffs)
            n_nz = n_up + n_dn
            # Exact two-sided sign test P-value
            from math import comb
            p_sign = (2 * sum(comb(n_nz, k) for k in range(min(n_up, n_dn) + 1)) / (2 ** n_nz)) if n_nz > 0 else 1.0
            p_sign = min(1.0, p_sign)
            shift_tests.append({
                "contrast": label_t, "model": mtype,
                "n_up": n_up, "n_down": n_dn, "n_tie": len(comps) - n_nz,
                "median_k_diff": round(float(np.median(diffs)), 3),
                "mean_k_diff": round(float(np.mean(diffs)), 3),
                "exact_sign_P": round(p_sign, 5),
                "per_comp_diff": {c: round(km[c] - kf[c], 2) for c in comps},
            })
    df_shifts = pd.DataFrame(shift_tests)
    df_shifts.to_csv(OUT / "p0_3_layernorm_3d_shifts.csv", index=False)

    # Dual-Depth fusion controlling LayerNorm!
    fusion_specs = [
        ("Original (L7_raw + L12_postLN)", "L7_raw", "L12_postLN"),
        ("Both Pre-LN (L7_raw + L12_preLN)", "L7_raw", "L12_preLN"),
        ("Both Unit-LN (L7_unitLN + L12_unitLN)", "L7_unitLN", "L12_unitLN"),
        ("Both ESM-LN (L7_esmLN + L12_postLN)", "L7_esmLN", "L12_postLN"),
        ("L12 PreLN + PostLN (LN-only ensemble)", "L12_preLN", "L12_postLN"),
    ]
    panels_bs = {}
    for fname, v1, v2 in fusion_specs:
        panels_bs[f"fam_{fname}"] = 0.5 * fam_j + 0.25 * oof_j_mil[v1] + 0.25 * oof_j_mil[v2]
        panels_bs[f"ref_{v2}"] = 0.5 * fam_j + 0.5 * oof_j_mil[v2]
    bs_res = boot_draws(Y, groups_j, panels_bs)

    fusion_rows = []
    for fname, v1, v2 in fusion_specs:
        p_seq = 0.5 * oof_j_mil[v1] + 0.5 * oof_j_mil[v2]
        p_fam = panels_bs[f"fam_{fname}"]
        p_ref = panels_bs[f"ref_{v2}"]
        ap_s = float(average_precision_score(Y, p_seq, average="macro"))
        ap_f = float(average_precision_score(Y, p_fam, average="macro"))
        ap_r = float(average_precision_score(Y, p_ref, average="macro"))
        tw_s = eval_twins_exact(ids, labels, folds_j, p_seq, twins_df)["sub80_win"]
        tw_f = eval_twins_exact(ids, labels, folds_j, p_fam, twins_df)["sub80_win"]
        lo, hi = [float(x) for x in np.quantile(bs_res[f"fam_{fname}"] - bs_res[f"ref_{v2}"], [0.025, 0.975])]
        fusion_rows.append({
            "fusion_regime": fname,
            "seq_AP": round(ap_s, 5), "seq_tw80": tw_s,
            "fam_AP": round(ap_f, 5), "fam_tw80": tw_f,
            "dAP_vs_second_single": round(ap_f - ap_r, 5),
            "CI95": f"[{lo:+.4f}, {hi:+.4f}]",
            "excl0": (lo > 0) or (hi < 0),
        })
    df_fus = pd.DataFrame(fusion_rows)
    df_fus.to_csv(OUT / "p0_3_layernorm_dual_fusion.csv", index=False)

    meta = {"hook_audit": hook_audit, "parity": parity, "elapsed_sec": round(time.perf_counter() - t0, 2)}
    (OUT / "p0_3_audit_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== P0-3 3D SPATIAL SHIFTS (CONTROLLING LAYERNORM) ===", flush=True)
    print(df_shifts[["contrast", "model", "n_up", "n_down", "median_k_diff", "exact_sign_P"]].to_string(index=False))
    print("\n=== P0-3 DUAL-DEPTH FUSION (CONTROLLING LAYERNORM) ===", flush=True)
    print(df_fus.to_string(index=False))


if __name__ == "__main__":
    main()
