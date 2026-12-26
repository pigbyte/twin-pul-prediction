"""
P1-1: Cross-Scale (ESM-2 150M) and Cross-Architecture (ProtT5-base) Validation
==============================================================================
Tests whether three core phenomena generalize beyond ESM-2 35M:
  (1) Mid-depth catalytic-pocket sensitivity vs. final-layer distal-scaffold shift (3D audit)
  (2) Layer-wise Joint/Genus Macro AP and strict twin discrimination profiles
  (3) Dual-Depth fusion gain over single-layer MIL, adjacent pairs, and same-layer bagging

Models evaluated under IDENTICAL splits, MIL-Mix heads, and 2,000-draw group-bootstrap CIs:
  - Part A: ESM-2 150M (30 layers, 640-dim, RoPE + Pre-LN + MLM — within-family scale check)
  - Part B: ProtT5-base (`Rostlab/prot_t5_base_mt_uniref50`, 12 encoder layers, 768-dim,
            T5 relative position bias + RMSNorm + span-denoising — cross-architecture check)

No preset conclusions. All positive, negative, and null outcomes preserved verbatim.
Zero modifications to PUL-GitHub. All outputs written to p0_p1_mechanistic_audit/p1_1/.
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1] / "PUL-GitHub"
RAW_FAA = Path(__file__).resolve().parents[1] / "inputs/research_project/data/raw/r2025/PUL_12112023.faa"
BRAIN = Path(__file__).resolve().parents[1] / "inputs/structures"
OUT = Path(__import__("os").environ["PUL_EXT"]) / "p1_1"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "experiments/layer_3d_drift"))
sys.path.insert(0, str(REPO / "audits/structural"))
sys.path.insert(0, str(REPO / "PUL_scan42"))
import compare as cmp_mod
import audit_prospective_eligibility as ape
import run_prospective_3d_cohort as r3d
from eval_dual_depth_model import eval_twins_exact as eval_twins_orig

ape.FAA = RAW_FAA
r3d.BRAIN = BRAIN
r3d.SCRATCH = OUT
PROTT5_ID = "Rostlab/prot_t5_base_mt_uniref50"


def eval_twins_exact(ids, labels, folds, P, twins_df):
    tw = eval_twins_orig(ids, labels, folds, P, twins_df)
    return {"all86": tw["all86_win"], "sub80": tw["sub80_win"], "bidir37": tw["sub37_bidir"]}


def fit_mil_oof(prot_emb, parent, Y, fit_mask, folds, C=1.0, seed=42, bag_mode=None, n_bags=1, groups=None):
    n_pul, n_cls = Y.shape
    oof = np.zeros((n_pul, n_cls), dtype=np.float64)
    for f in range(5):
        te_mask = folds == f
        tr_idx = np.flatnonzero(~te_mask)
        te_idx = np.flatnonzero(te_mask)
        tr_map = np.full(n_pul, -1, dtype=np.int64); tr_map[tr_idx] = np.arange(len(tr_idx))
        te_map = np.full(n_pul, -1, dtype=np.int64); te_map[te_idx] = np.arange(len(te_idx))
        p_tr_sel = tr_map[parent] >= 0
        p_te_sel = te_map[parent] >= 0
        X_te = prot_emb[p_te_sel]
        par_te = te_map[parent[p_te_sel]]

        def _fit_one(sub_tr_idx, C_use):
            sm = np.full(n_pul, -1, dtype=np.int64); sm[sub_tr_idx] = np.arange(len(sub_tr_idx))
            ps = sm[parent] >= 0
            X_tr = prot_emb[ps]
            par_tr = sm[parent[ps]]
            cnt = np.bincount(par_tr, minlength=len(sub_tr_idx)).astype(float)
            bw = 1.0 / np.maximum(cnt[par_tr], 1.0)
            out = np.zeros((len(te_idx), n_cls), dtype=np.float64)
            y_sub = Y[sub_tr_idx]
            m_sub = fit_mask[sub_tr_idx]
            for j in range(n_cls):
                kp = m_sub[:, j][par_tr]
                Xj = X_tr[kp]; yj = y_sub[par_tr[kp], j]; wj = bw[kp]
                sc = StandardScaler().fit(Xj, sample_weight=wj)
                clf = LogisticRegression(C=C_use, class_weight="balanced", max_iter=1000, random_state=seed, solver="lbfgs")
                clf.fit(sc.transform(Xj), yj, sample_weight=wj)
                pte = clf.predict_proba(sc.transform(X_te))[:, 1]
                for i in range(len(te_idx)):
                    pi = pte[par_te == i]
                    out[i, j] = 0.5 * pi.mean() + 0.5 * pi.max()
            return out

        if bag_mode is None:
            oof[te_idx] = _fit_one(tr_idx, C)
        elif bag_mode == "group_subsample":
            rng = np.random.default_rng(seed + 100 * f)
            tr_g = groups[tr_idx]; ug = np.unique(tr_g)
            acc = np.zeros((len(te_idx), n_cls), dtype=np.float64)
            for b in range(n_bags):
                chosen = tr_idx
                for _ in range(50):
                    gs = rng.choice(ug, size=max(2, int(round(0.8 * len(ug)))), replace=False)
                    loc = tr_idx[np.isin(tr_g, gs)]
                    if all(Y[loc, j][fit_mask[loc, j]].sum() >= 1 and (fit_mask[loc, j].sum() - Y[loc, j][fit_mask[loc, j]].sum()) >= 1 for j in range(n_cls)):
                        chosen = loc; break
                acc += _fit_one(chosen, C)
            oof[te_idx] = acc / n_bags
        elif bag_mode == "reg_diversity":
            oof[te_idx] = 0.5 * _fit_one(tr_idx, 0.5) + 0.5 * _fit_one(tr_idx, 2.0)
    return oof


def fit_mean_oof(prot_emb, parent, Y, fit_mask, folds, C=1.0, seed=42):
    n_pul, n_cls = Y.shape
    dim = prot_emb.shape[1]
    X_pul = np.zeros((n_pul, dim), dtype=np.float64)
    for i in range(n_pul):
        X_pul[i] = prot_emb[parent == i].mean(axis=0)
    oof = np.zeros((n_pul, n_cls), dtype=np.float64)
    for f in range(5):
        te = folds == f; tr = ~te
        for j in range(n_cls):
            ktr = tr & fit_mask[:, j]
            sc = StandardScaler().fit(X_pul[ktr])
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed, solver="lbfgs")
            clf.fit(sc.transform(X_pul[ktr]), Y[ktr, j])
            oof[te, j] = clf.predict_proba(sc.transform(X_pul[te]))[:, 1]
    return oof


def eval_3d_layer_endpoints(tr_emb_L, pr_emb_L, h2idx, parent, prot_ids, Y, fit_mask, folds_j, ids, labels, prosp, probe_df, twins_df):
    """Exact reciprocal prospective 3D pocket-vs-distal evaluation (MIL-Mix & Mean LR), identical to P0-2/P0-3."""
    n_pul, dim = len(ids), tr_emb_L.shape[1]
    counts = np.bincount(parent, minlength=n_pul)
    p_index = pd.Index(prot_ids)
    means = np.zeros((n_pul, dim), dtype=np.float64)
    np.add.at(means, parent, tr_emb_L)
    means /= counts[:, None]

    probe_hash = {(r.pair_key, r.probe, r.side): r.seq_sha256 for r in probe_df.itertuples(index=False)}
    jt_sub = twins_df[twins_df["pair_key"].isin(set(prosp["pair_key"]))].copy()

    def fit_head_fn(x, y, w=None):
        sc = StandardScaler().fit(x, sample_weight=w)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
        clf.fit(sc.transform(x), y, sample_weight=w)
        return lambda arr: clf.decision_function(sc.transform(arr))

    head_cache = {}
    ep_rows = []
    for r in prosp.itertuples(index=False):
        pk, comp = r.pair_key, r.component
        prot = p_index.get_indexer([r.cid_a, r.cid_b])
        ii = parent[prot]
        wild = tr_emb_L[prot]
        recoded = np.stack([pr_emb_L[h2idx[probe_hash[(pk, "wild_type", s)]]] for s in ("a", "b")])
        f = int(folds_j[ii[0]])
        held = folds_j == f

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
                        head_cache[ck] = fit_head_fn(tr_emb_L[pp], Y[parent[pp], j], 1.0 / counts[parent[pp]])
                head = head_cache[ck]
                is_m = (mtype == "mean")
                base = head(means[ii] if is_m else wild)
                full_o = head(means[ii] + (wild[::-1] - wild) / counts[ii][:, None] if is_m else wild[::-1])
                den = float((sign * np.array([full_o[0] - base[0], base[1] - full_o[1]])).sum())

                def eval_p(pname):
                    pv = np.stack([pr_emb_L[h2idx[probe_hash[(pk, pname, s)]]] for s in ("a", "b")]) - recoded + wild
                    lg = head(means[ii] + (pv - wild) / counts[ii][:, None] if is_m else pv)
                    return float((sign * np.array([lg[0] - base[0], base[1] - lg[1]])).sum())

                pkt_raw = eval_p("le12")
                rand_raws = np.array([eval_p(f"random_far_{i:02d}") for i in range(1, 21)])
                if abs(den) > 1e-10:
                    pkt_pct = 100.0 * pkt_raw / den
                    rand_pcts = 100.0 * rand_raws / den
                    k_w = float((pkt_pct > rand_pcts).sum() + 0.5 * (pkt_pct == rand_pcts).sum())
                    dpp = float(pkt_pct - rand_pcts.mean())
                else:
                    k_w = dpp = np.nan
                ep_rows.append({"component": comp, "pair_key": pk, "mode": mtype, "k": k_w, "dpp": dpp})

    ddf = pd.DataFrame(ep_rows)
    out = {}
    for mtype in ("mil", "mean"):
        sub = ddf[ddf["mode"] == mtype].groupby(["component", "pair_key"])[["k", "dpp"]].mean().groupby(level=0).mean()
        out[mtype] = {
            "comp_k": sub["k"].to_dict(),
            "comp_dpp": sub["dpp"].to_dict(),
            "med_k": float(sub["k"].median()),
            "med_dpp": float(sub["dpp"].median()),
        }
    return out


AA1_TO_AA3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    "B": "Asx", "Z": "Glx", "U": "Sec", "O": "Pyl", "X": "Xaa",
}


def encode_prott5(seqs, batch_size=16, max_len=1020):
    """Encode unique protein sequences with frozen ProtT5-base-MT T5EncoderModel across all 12 layers.
    CRITICAL: Rostlab/prot_t5_base_mt_uniref50 uses 3-letter amino-acid SentencePiece tokens (Ala, Arg, ...).
    """
    from transformers import T5EncoderModel, T5Tokenizer

    torch.set_num_threads(16)
    print(f"Loading {PROTT5_ID} (T5EncoderModel, 3-letter AA tokens, FP32 CPU)...", flush=True)
    tok = T5Tokenizer.from_pretrained(PROTT5_ID, legacy=False, local_files_only=True)
    model = T5EncoderModel.from_pretrained(PROTT5_ID, local_files_only=True)
    model.eval()

    # Format sequences using exact 3-letter amino acid tokens matching model vocab (assert 0 <unk>!)
    proc = [" ".join(AA1_TO_AA3.get(ch, "Xaa") for ch in s[:max_len].upper()) for s in seqs]
    # Sanity-check first sequence has zero <unk> (id=2) and exact residue token count
    chk = tok(proc[0])["input_ids"]
    assert 2 not in chk, f"Unexpected <unk> token in ProtT5-base-MT tokenization: {chk[:20]}"
    assert len(chk) == min(len(seqs[0]), max_len) + 1, f"Token length mismatch: {len(chk)} vs {min(len(seqs[0]), max_len)+1}"
    print(f"  [ProtT5-base-MT tokenizer verified] 0 <unk> tokens, exact 1:1 residue mapping!", flush=True)

    n = len(proc)
    n_layers = model.config.num_layers  # 12
    dim = model.config.d_model  # 768
    emb = np.zeros((n, n_layers, dim), dtype=np.float32)

    order = np.argsort([len(s[:max_len]) for s in seqs])
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            batch_txt = [proc[i] for i in idx]
            enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True)
            hs = out.hidden_states  # tuple of 13: [emb, L1..L12]
            attn = enc["attention_mask"]
            lens = attn.sum(dim=1)
            res_mask = attn.clone()
            for bi in range(len(idx)):
                eos_pos = int(lens[bi].item()) - 1
                if eos_pos >= 0:
                    res_mask[bi, eos_pos] = 0
            denom = res_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
            mask_f = res_mask.unsqueeze(-1).float()
            for L in range(n_layers):
                pooled = (hs[L + 1] * mask_f).sum(dim=1) / denom
                emb[idx, L, :] = pooled.cpu().numpy().astype(np.float32)
            done = min(start + batch_size, n)
            if done % 256 < batch_size or done == n:
                print(f"  [ProtT5-base-MT] {done}/{n} in {time.perf_counter() - t0:.1f}s", flush=True)
    return emb


def main():
    t0 = time.perf_counter()
    frozen = np.load(REPO / "data/replay/frozen_inputs.npz", allow_pickle=False)
    ids = frozen["ids"].astype(str)
    labels = frozen["labels"].astype(str)
    Y = frozen["Y"].astype(np.int64)
    fit_mask = frozen["fit_mask"].astype(bool)
    parent = frozen["parent"].astype(np.int64)
    prot_ids = frozen["protein_ids"].astype(str)
    twins_df = pd.read_csv(REPO / "data/dual/joint_twins_all_86.csv")

    zj = np.load(REPO / "PUL_scan42/results/35m/joint.npz", allow_pickle=False)
    zg = np.load(REPO / "PUL_scan42/results/35m/genus.npz", allow_pickle=False)
    folds_j, groups_j, fam_j = zj["folds"], zj["groups"], zj["family"]
    folds_g, groups_g, fam_g = zg["folds"], zg["groups"], zg["family"]

    # Build exact 937 prospective 3D probes
    prosp, probe_df, draw_df, uniq_df = r3d.build_prospective_probes()
    print(f"Prospective 3D probes: {len(prosp)} dirs, {len(uniq_df)} unique sequences", flush=True)

    # ==================================================================
    # PART A: ESM-2 150M (30 layers, cached) — Full Controls & 3D Audit
    # ==================================================================
    print("\n=== PART A: ESM-2 150M (30 layers) Controls & 3D Audit ===", flush=True)
    emb150 = np.concatenate([
        np.load(REPO / f"data/dual/train150_{k}.npz", allow_pickle=False)["emb"]
        for k in range(3)
    ], axis=1).astype(np.float32)  # (1359, 30, 640)
    z150_j_mil = np.load(REPO / "PUL_scan42/results/150m/joint_mil.npz", allow_pickle=False)["scores"]
    z150_g_mil = np.load(REPO / "PUL_scan42/results/150m/genus_mil.npz", allow_pickle=False)["scores"]
    z150_j_mean = np.load(REPO / "PUL_scan42/results/150m/joint.npz", allow_pickle=False)["scores"]

    # 150M same-layer ensemble controls for L10, L15, L18, L30
    print("  Fitting 150M same-layer bagging controls (L10, L15, L18, L30)...", flush=True)
    bag150 = {}
    for L in [10, 15, 18, 30]:
        bag150[L] = fit_mil_oof(emb150[:, L - 1, :], parent, Y, fit_mask, folds_j, bag_mode="group_subsample", n_bags=2, groups=groups_j)

    m150_models = {
        "150M Single L10 MIL (33%)": z150_j_mil[9],
        "150M Single L13 MIL (43%)": z150_j_mil[12],
        "150M Single L15 MIL (50%)": z150_j_mil[14],
        "150M Single L18 MIL (60%)": z150_j_mil[17],
        "150M Single L29 MIL (97%)": z150_j_mil[28],
        "150M Single L30 MIL (100%)": z150_j_mil[29],
        "150M Dual L10+L30 MIL": 0.5 * z150_j_mil[9] + 0.5 * z150_j_mil[29],
        "150M Dual L13+L30 MIL": 0.5 * z150_j_mil[12] + 0.5 * z150_j_mil[29],
        "150M Dual L15+L30 MIL": 0.5 * z150_j_mil[14] + 0.5 * z150_j_mil[29],
        "150M Dual L18+L30 MIL": 0.5 * z150_j_mil[17] + 0.5 * z150_j_mil[29],
        "150M Adj L14+L15 MIL": 0.5 * z150_j_mil[13] + 0.5 * z150_j_mil[14],
        "150M Adj L29+L30 MIL": 0.5 * z150_j_mil[28] + 0.5 * z150_j_mil[29],
        "150M All-30 Prob Avg": z150_j_mil.mean(axis=0),
        "150M Same-Layer L10 Bag-2": bag150[10],
        "150M Same-Layer L15 Bag-2": bag150[15],
        "150M Same-Layer L18 Bag-2": bag150[18],
        "150M Same-Layer L30 Bag-2": bag150[30],
    }
    rows150 = []
    panels150_seq, panels150_fam = {}, {}
    for name, pj in m150_models.items():
        pf = 0.5 * fam_j + 0.5 * pj
        panels150_seq[name] = pj
        panels150_fam[name] = pf
        tw_s = eval_twins_exact(ids, labels, folds_j, pj, twins_df)
        tw_f = eval_twins_exact(ids, labels, folds_j, pf, twins_df)
        rows150.append({
            "model": name,
            "seq_joint_AP": round(float(average_precision_score(Y, pj, average="macro")), 5),
            "seq_tw80": tw_s["sub80"], "seq_bidir37": tw_s["bidir37"],
            "fam_joint_AP": round(float(average_precision_score(Y, pf, average="macro")), 5),
            "fam_tw80": tw_f["sub80"], "fam_bidir37": tw_f["bidir37"],
        })
    df150 = pd.DataFrame(rows150)
    df150.to_csv(OUT / "p1_1_esm2_150m_controls.csv", index=False)

    # 150M paired bootstrap contrasts
    bs150_s = cmp_mod.draws(Y, groups_j, panels150_seq)
    bs150_f = cmp_mod.draws(Y, groups_j, panels150_fam)
    c150_rows = []
    for a, b in [
        ("150M Dual L15+L30 MIL", "150M Single L30 MIL (100%)"),
        ("150M Dual L15+L30 MIL", "150M Single L15 MIL (50%)"),
        ("150M Dual L15+L30 MIL", "150M Adj L29+L30 MIL"),
        ("150M Dual L15+L30 MIL", "150M Same-Layer L15 Bag-2"),
        ("150M Dual L15+L30 MIL", "150M Same-Layer L30 Bag-2"),
        ("150M Dual L18+L30 MIL", "150M Single L30 MIL (100%)"),
        ("150M Dual L18+L30 MIL", "150M Single L18 MIL (60%)"),
        ("150M Dual L18+L30 MIL", "150M Same-Layer L18 Bag-2"),
        ("150M Dual L10+L30 MIL", "150M Single L30 MIL (100%)"),
        ("150M Dual L10+L30 MIL", "150M Single L10 MIL (33%)"),
        ("150M Dual L10+L30 MIL", "150M Same-Layer L10 Bag-2"),
    ]:
        ds = float(average_precision_score(Y, panels150_seq[a], average="macro") - average_precision_score(Y, panels150_seq[b], average="macro"))
        los, his = [float(x) for x in np.quantile(bs150_s[a] - bs150_s[b], [0.025, 0.975])]
        df_ap = float(average_precision_score(Y, panels150_fam[a], average="macro") - average_precision_score(Y, panels150_fam[b], average="macro"))
        lof, hif = [float(x) for x in np.quantile(bs150_f[a] - bs150_f[b], [0.025, 0.975])]
        c150_rows.append({
            "A": a, "B": b,
            "seq_dAP": round(ds, 5), "seq_CI95": f"[{los:+.4f}, {his:+.4f}]", "seq_excl0": (los > 0) or (his < 0),
            "fam_dAP": round(df_ap, 5), "fam_CI95": f"[{lof:+.4f}, {hif:+.4f}]", "fam_excl0": (lof > 0) or (hif < 0),
        })
    pd.DataFrame(c150_rows).to_csv(OUT / "p1_1_esm2_150m_contrasts.csv", index=False)

    # 150M 3D audit on cached probes_150m.npz
    p150 = np.load(REPO / "data/dual/probes_150m.npz", allow_pickle=False)
    p150_layers = [int(x) for x in p150["layers"]]
    h2i_150 = {str(h): i for i, h in enumerate(p150["hashes"].astype(str))}
    p150_3d = {}
    for li, L in enumerate(p150_layers):
        p150_3d[L] = eval_3d_layer_endpoints(emb150[:, L - 1, :].astype(np.float64), p150["vectors"][:, li, :].astype(np.float64), h2i_150,
                                             parent, prot_ids, Y, fit_mask, folds_j, ids, labels, prosp, probe_df, twins_df)
    print("  150M 3D pocket endpoints:", {L: {m: (round(v["med_k"], 2), round(v["med_dpp"], 1)) for m, v in d.items()} for L, d in p150_3d.items()}, flush=True)

    # ==================================================================
    # PART B: ProtT5-base (12 encoder layers, 768-dim) — Cross-Architecture
    # ==================================================================
    print("\n=== PART B: ProtT5-base (Rostlab/prot_t5_base_mt_uniref50) Cross-Architecture ===", flush=True)
    faa_seqs = {}
    cur_h, cur_s = None, []
    for line in RAW_FAA.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(">"):
            if cur_h is not None:
                faa_seqs[cur_h] = "".join(cur_s).rstrip("*")
            cur_h = line[1:].strip().split(":")[0].split()[0]
            cur_s = []
        else:
            cur_s.append(line.strip())
    if cur_h is not None:
        faa_seqs[cur_h] = "".join(cur_s).rstrip("*")

    tr_seqs = [faa_seqs[pid] for pid in prot_ids]

    tr_cache = OUT / "prott5_mt_train12_v2.npz"
    if tr_cache.exists():
        emb_t5_tr = np.load(tr_cache)["emb"]
    else:
        emb_t5_tr = encode_prott5(tr_seqs, batch_size=16)
        np.savez_compressed(tr_cache, emb=emb_t5_tr, prot_ids=prot_ids)

    pr_cache = OUT / "prott5_mt_probes12_v2.npz"
    uniq_hashes = uniq_df["seq_sha256"].astype(str).tolist()
    uniq_seqs = uniq_df["sequence"].astype(str).tolist()
    if pr_cache.exists():
        emb_t5_pr = np.load(pr_cache)["emb"]
    else:
        emb_t5_pr = encode_prott5(uniq_seqs, batch_size=16)
        np.savez_compressed(pr_cache, emb=emb_t5_pr, hashes=np.array(uniq_hashes))
    h2i_t5 = {h: i for i, h in enumerate(uniq_hashes)}

    # Evaluate ALL 12 ProtT5 layers (MIL + Mean on Joint, MIL on Genus, + 3D spatial audit!)
    t5_mil_j = np.zeros((12, len(ids), len(labels)), dtype=np.float64)
    t5_mil_g = np.zeros((12, len(ids), len(labels)), dtype=np.float64)
    t5_mean_j = np.zeros((12, len(ids), len(labels)), dtype=np.float64)
    t5_3d = {}
    layer_rows = []
    for L in range(1, 13):
        print(f"  [ProtT5-base] Evaluating Layer {L}/12 (Joint + Genus + 3D)...", flush=True)
        X_L = emb_t5_tr[:, L - 1, :].astype(np.float64)
        mj = fit_mil_oof(X_L, parent, Y, fit_mask, folds_j)
        mg = fit_mil_oof(X_L, parent, Y, fit_mask, folds_g)
        mnj = fit_mean_oof(X_L, parent, Y, fit_mask, folds_j)
        t5_mil_j[L - 1] = mj; t5_mil_g[L - 1] = mg; t5_mean_j[L - 1] = mnj
        ep3d = eval_3d_layer_endpoints(X_L, emb_t5_pr[:, L - 1, :].astype(np.float64), h2i_t5,
                                       parent, prot_ids, Y, fit_mask, folds_j, ids, labels, prosp, probe_df, twins_df)
        t5_3d[L] = ep3d
        tw_m = eval_twins_exact(ids, labels, folds_j, mj, twins_df)
        tw_mn = eval_twins_exact(ids, labels, folds_j, mnj, twins_df)
        layer_rows.append({
            "layer": L,
            "mean_joint_AP": round(float(average_precision_score(Y, mnj, average="macro")), 5),
            "mean_tw80": tw_mn["sub80"],
            "mil_joint_AP": round(float(average_precision_score(Y, mj, average="macro")), 5),
            "mil_genus_AP": round(float(average_precision_score(Y, mg, average="macro")), 5),
            "fam_mil_joint_AP": round(float(average_precision_score(Y, 0.5 * fam_j + 0.5 * mj, average="macro")), 5),
            "mil_tw80": tw_m["sub80"], "mil_bidir37": tw_m["bidir37"],
            "mil_3d_med_k": round(ep3d["mil"]["med_k"], 3),
            "mil_3d_med_dpp": round(ep3d["mil"]["med_dpp"], 2),
            "mean_3d_med_k": round(ep3d["mean"]["med_k"], 3),
            "mean_3d_med_dpp": round(ep3d["mean"]["med_dpp"], 2),
        })
    t5_layer_df = pd.DataFrame(layer_rows)
    t5_layer_df.to_csv(OUT / "p1_1_prott5_12layers.csv", index=False)

    # Exact component sign-flip tests on ProtT5 3D shift (L6/L7/L8 vs L12)
    t5_3d_shifts = []
    for mid_L in [6, 7, 8, 9]:
        for mode in ["mil", "mean"]:
            ck_m = t5_3d[mid_L][mode]["comp_k"]
            ck_f = t5_3d[12][mode]["comp_k"]
            diffs = [ck_m[c] - ck_f[c] for c in sorted(ck_m)]
            n_up = sum(d > 1e-9 for d in diffs)
            n_dn = sum(d < -1e-9 for d in diffs)
            p_ex = float(binomtest(n_up, n_up + n_dn, 0.5, alternative="greater").pvalue) if (n_up + n_dn) > 0 else 1.0
            t5_3d_shifts.append({
                "comparison": f"L{mid_L} vs L12", "mode": mode,
                "mid_med_k": round(t5_3d[mid_L][mode]["med_k"], 2),
                "final_med_k": round(t5_3d[12][mode]["med_k"], 2),
                "n_up": n_up, "n_down": n_dn, "exact_one_sided_P": round(p_ex, 5),
            })
    pd.DataFrame(t5_3d_shifts).to_csv(OUT / "p1_1_prott5_3d_shifts.csv", index=False)

    # ProtT5 Dual-Depth vs Single, Adjacent, Same-Layer Bagging, All-12
    print("  [ProtT5-base] Fitting same-layer bagging controls (L7 & L12)...", flush=True)
    t5_bag7 = fit_mil_oof(emb_t5_tr[:, 6, :].astype(np.float64), parent, Y, fit_mask, folds_j, bag_mode="group_subsample", n_bags=2, groups=groups_j)
    t5_bag12 = fit_mil_oof(emb_t5_tr[:, 11, :].astype(np.float64), parent, Y, fit_mask, folds_j, bag_mode="group_subsample", n_bags=2, groups=groups_j)

    t5_models = {
        "ProtT5 Single L6 MIL": t5_mil_j[5],
        "ProtT5 Single L7 MIL": t5_mil_j[6],
        "ProtT5 Single L8 MIL": t5_mil_j[7],
        "ProtT5 Single L11 MIL": t5_mil_j[10],
        "ProtT5 Single L12 MIL": t5_mil_j[11],
        "ProtT5 Dual L6+L12 MIL": 0.5 * t5_mil_j[5] + 0.5 * t5_mil_j[11],
        "ProtT5 Dual L7+L12 MIL": 0.5 * t5_mil_j[6] + 0.5 * t5_mil_j[11],
        "ProtT5 Dual L8+L12 MIL": 0.5 * t5_mil_j[7] + 0.5 * t5_mil_j[11],
        "ProtT5 Adj L6+L7 MIL": 0.5 * t5_mil_j[5] + 0.5 * t5_mil_j[6],
        "ProtT5 Adj L11+L12 MIL": 0.5 * t5_mil_j[10] + 0.5 * t5_mil_j[11],
        "ProtT5 All-12 Prob Avg": t5_mil_j.mean(axis=0),
        "ProtT5 Same-Layer L7 Bag-2": t5_bag7,
        "ProtT5 Same-Layer L12 Bag-2": t5_bag12,
    }
    t5_ctrl_rows, t5_p_seq, t5_p_fam = [], {}, {}
    for name, pj in t5_models.items():
        pf = 0.5 * fam_j + 0.5 * pj
        t5_p_seq[name] = pj; t5_p_fam[name] = pf
        tw_s = eval_twins_exact(ids, labels, folds_j, pj, twins_df)
        tw_f = eval_twins_exact(ids, labels, folds_j, pf, twins_df)
        t5_ctrl_rows.append({
            "model": name,
            "seq_joint_AP": round(float(average_precision_score(Y, pj, average="macro")), 5),
            "seq_tw80": tw_s["sub80"], "seq_bidir37": tw_s["bidir37"],
            "fam_joint_AP": round(float(average_precision_score(Y, pf, average="macro")), 5),
            "fam_tw80": tw_f["sub80"], "fam_bidir37": tw_f["bidir37"],
        })
    pd.DataFrame(t5_ctrl_rows).to_csv(OUT / "p1_1_prott5_controls.csv", index=False)

    bs_t5_s = cmp_mod.draws(Y, groups_j, t5_p_seq)
    bs_t5_f = cmp_mod.draws(Y, groups_j, t5_p_fam)
    t5_con = []
    for a, b in [
        ("ProtT5 Dual L7+L12 MIL", "ProtT5 Single L12 MIL"),
        ("ProtT5 Dual L7+L12 MIL", "ProtT5 Single L7 MIL"),
        ("ProtT5 Dual L7+L12 MIL", "ProtT5 Adj L11+L12 MIL"),
        ("ProtT5 Dual L7+L12 MIL", "ProtT5 Same-Layer L7 Bag-2"),
        ("ProtT5 Dual L7+L12 MIL", "ProtT5 Same-Layer L12 Bag-2"),
        ("ProtT5 Dual L6+L12 MIL", "ProtT5 Single L12 MIL"),
        ("ProtT5 Dual L8+L12 MIL", "ProtT5 Single L12 MIL"),
    ]:
        ds = float(average_precision_score(Y, t5_p_seq[a], average="macro") - average_precision_score(Y, t5_p_seq[b], average="macro"))
        los, his = [float(x) for x in np.quantile(bs_t5_s[a] - bs_t5_s[b], [0.025, 0.975])]
        df_ap = float(average_precision_score(Y, t5_p_fam[a], average="macro") - average_precision_score(Y, t5_p_fam[b], average="macro"))
        lof, hif = [float(x) for x in np.quantile(bs_t5_f[a] - bs_t5_f[b], [0.025, 0.975])]
        t5_con.append({
            "A": a, "B": b,
            "seq_dAP": round(ds, 5), "seq_CI95": f"[{los:+.4f}, {his:+.4f}]", "seq_excl0": (los > 0) or (his < 0),
            "fam_dAP": round(df_ap, 5), "fam_CI95": f"[{lof:+.4f}, {hif:+.4f}]", "fam_excl0": (lof > 0) or (hif < 0),
        })
    pd.DataFrame(t5_con).to_csv(OUT / "p1_1_prott5_contrasts.csv", index=False)

    meta = {
        "prott5_model": PROTT5_ID,
        "esm150_3d_layers": p150_layers,
        "esm150_3d_summary": {str(L): {m: {"med_k": round(v["med_k"], 3), "med_dpp": round(v["med_dpp"], 2)} for m, v in d.items()} for L, d in p150_3d.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT / "p1_1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== ESM-2 150M CONTROLS ===")
    print(df150.to_string(index=False))
    print("\n=== PROTT5-BASE 12-LAYER PROFILE (PERFORMANCE + 3D POCKET) ===")
    print(t5_layer_df.to_string(index=False))
    print("\n=== PROTT5-BASE 3D SHIFTS ===")
    print(pd.DataFrame(t5_3d_shifts).to_string(index=False))
    print("\n=== PROTT5-BASE CONTROLS ===")
    print(pd.DataFrame(t5_ctrl_rows).to_string(index=False))
    print("\n=== PROTT5-BASE CONTRASTS ===")
    print(pd.DataFrame(t5_con).to_string(index=False))


if __name__ == "__main__":
    main()
