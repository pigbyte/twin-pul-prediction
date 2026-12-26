"""P0-4: Strengthen 3D Structural Perturbation Fairness & Sensitivity Controls.

Implements:
1. Full structural covariate extraction from local AFDB v6 mmCIFs (no Biopython/DSSP needed):
   - Exact heavy-atom min distance to catalytic anchors
   - BLOSUM62 substitution severity
   - AFDB per-residue pLDDT
   - Burial / inverse solvent-accessibility (heavy-atom contact count within 10 A of residue)
   - Backbone N-O H-bond secondary structure (Helix H / Sheet E / Coil C)
   - Relative sequence position (domain/region proxy) & local 11-aa conservation
2. Covariate balance audit: Pocket (<=12 A) vs Random Distal (>20 A) vs Matched Distal (>20 A)
   (standardized mean differences before & after matching!).
3. 20x Covariate-Matched Distal Controls (>20 A) encoded through frozen ESM-2 35M (L7 & L12).
4. Pocket threshold sensitivity (8, 10, 12, 15 A) and Distal cutoff sensitivity (>15, >20, >25 A).
5. Dual reporting (raw Delta-logit AND normalized % of full swap), small-denominator filtering
   (|full| >= 0.05 & >= 0.10), Leave-One-Component-Out (LOCO), BH-FDR correction across tests,
   and selection-bias audit of mispredicted (WT-incorrect) twins!
"""
import hashlib
import json
import os
import sys
import time
from math import comb
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[1] / "PUL-GitHub"
RAW_FAA = Path(__file__).resolve().parents[1] / "inputs/research_project/data/raw/r2025/PUL_12112023.faa"
BRAIN = Path(__file__).resolve().parents[1] / "inputs/structures"
OUT = Path(__import__("os").environ["PUL_EXT"]) / "p0_4"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "audits/structural"))
sys.path.insert(0, str(REPO / "experiments/layer_3d_drift"))
from structure_and_align import align, blosum62, structure  # noqa: E402
from audit_prospective_eligibility import ANCHOR_SPECS, carboxyl_centroid  # noqa: E402


def parse_fasta_2023() -> dict[str, str]:
    records = {}
    for item in RAW_FAA.read_text(encoding="utf-8", errors="ignore").split(">")[1:]:
        h, *s = item.splitlines()
        records[h.split(":")[0].strip()] = "".join(s).upper().rstrip("*")
    return records


def compute_residue_covariates(polymer: str, xyz: dict, plddt: dict, anchor_idxs: list[int]):
    """Compute exact min heavy-atom distance to catalytic carboxyl_centroids (exact parity with prospective_3d), burial contacts (10 A), backbone H-bond SS (H/E/C), pLDDT, rel_pos."""
    n = len(polymer)
    # Exact catalytic functional-group centroids matching audit_prospective_eligibility.py
    centroids = [carboxyl_centroid(xyz[p], polymer[p - 1]) for p in anchor_idxs]

    # Collect all heavy atoms for fast KD-tree burial proxy
    all_pts = []
    all_res = []
    ca_pts = np.zeros((n, 3), dtype=np.float64)
    n_pts = np.full((n, 3), np.nan, dtype=np.float64)
    o_pts = np.full((n, 3), np.nan, dtype=np.float64)

    for idx in range(1, n + 1):
        atoms = xyz[idx]
        ca_pts[idx - 1] = atoms["CA"]
        if "N" in atoms:
            n_pts[idx - 1] = atoms["N"]
        if "O" in atoms:
            o_pts[idx - 1] = atoms["O"]
        for _, coord in atoms.items():
            all_pts.append(coord)
            all_res.append(idx)

    all_pts = np.asarray(all_pts, dtype=np.float64)
    all_res = np.asarray(all_res, dtype=np.int32)
    all_tree = cKDTree(all_pts)

    # Exact min heavy-atom distance per residue to catalytic centroids (exact parity with run_prospective_3d_cohort.py)
    min_dist = {}
    burial_10a = {}
    for idx in range(1, n + 1):
        atoms = xyz[idx]
        min_dist[idx] = min(float(np.linalg.norm(x - c)) for x in atoms.values() for c in centroids)
        # Burial proxy: count non-self heavy atoms within 10 A of residue CA (inverse RSA)
        nbrs = all_tree.query_ball_point(ca_pts[idx - 1], r=10.0)
        burial_10a[idx] = int(np.sum(all_res[nbrs] != idx))

    # Secondary structure via backbone N-O H-bond geometry (H: i->i+4 or i->i+3; E: non-local |i-j|>=4)
    ss = ["C"] * n
    # Alpha/3_10 helix: O(i) to N(i+4) <= 3.5 A (or i+3 <= 3.4 A)
    for i in range(n - 4):
        if np.isfinite(o_pts[i, 0]) and np.isfinite(n_pts[i + 4, 0]):
            if np.linalg.norm(o_pts[i] - n_pts[i + 4]) <= 3.55:
                for k in range(i, i + 5):
                    ss[k] = "H"
    # Beta sheet: non-local O(i) to N(j) <= 3.5 A with |i-j| >= 4 and not helix
    o_valid = np.flatnonzero(np.isfinite(o_pts[:, 0]))
    n_valid = np.flatnonzero(np.isfinite(n_pts[:, 0]))
    if len(o_valid) and len(n_valid):
        n_tree = cKDTree(n_pts[n_valid])
        hits = n_tree.query_ball_point(o_pts[o_valid], r=3.50)
        sheet_hit = np.zeros(n, dtype=int)
        for oi, nbrs in zip(o_valid, hits):
            for ni_loc in nbrs:
                nj = n_valid[ni_loc]
                if abs(oi - nj) >= 5:
                    sheet_hit[oi] += 1
                    sheet_hit[nj] += 1
        for i in range(n):
            if ss[i] != "H" and sheet_hit[i] >= 1:
                ss[i] = "E"

    return {
        idx: {
            "dist_A": min_dist[idx],
            "plddt": float(plddt[idx]),
            "burial_10a": burial_10a[idx],
            "ss": ss[idx - 1],
            "rel_pos": idx / float(n),
        }
        for idx in range(1, n + 1)
    }


def apply_swap(seq_a: str, seq_b: str, pos_pairs: list[tuple[int, int]]):
    la, lb = list(seq_a), list(seq_b)
    for pa, pb in pos_pairs:
        la[pa - 1], lb[pb - 1] = seq_b[pb - 1], seq_a[pa - 1]
    return "".join(la), "".join(lb)


def match_distal_controls(pkt_df: pd.DataFrame, far_df: pd.DataFrame, n_draws: int = 20, seed: int = 20261214):
    """Generate n_draws size-matched distal sets matched on [blosum62, plddt, burial_10a, ss_H, ss_E, rel_pos, local_id]."""
    k = len(pkt_df)
    if k == 0 or len(far_df) < k:
        return []
    cols = ["blosum62", "plddt", "burial_10a", "ss_H", "ss_E", "rel_pos", "local_id"]
    pool = pd.concat([pkt_df[cols], far_df[cols]], ignore_index=True).to_numpy(dtype=float)
    mu = pool.mean(axis=0)
    sd = np.maximum(pool.std(axis=0), 1e-6)
    Zp = (pkt_df[cols].to_numpy(dtype=float) - mu) / sd
    Zf = (far_df[cols].to_numpy(dtype=float) - mu) / sd
    # Compute full pairwise L2 distance matrix (k x m_far)
    D = np.sqrt(((Zp[:, None, :] - Zf[None, :, :]) ** 2).sum(axis=2))

    rng = np.random.default_rng(seed)
    draws = []
    for d_i in range(n_draws):
        # Greedy matching without replacement with randomized pocket order & small distance jitter (0.15)
        # so draw 0 is exact greedy optimal and draws 1..19 sample the matched neighborhood!
        order = np.arange(k) if d_i == 0 else rng.permutation(k)
        jitter = np.zeros_like(D) if d_i == 0 else rng.normal(0.0, 0.15, size=D.shape)
        D_eff = D + jitter
        used = np.zeros(len(far_df), dtype=bool)
        chosen = []
        for pi in order:
            avail = np.flatnonzero(~used)
            best_local = avail[int(np.argmin(D_eff[pi, avail]))]
            used[best_local] = True
            chosen.append(best_local)
        draws.append(far_df.iloc[sorted(chosen)])
    return draws


def smd(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = np.var(a, ddof=1) if len(a) > 1 else 0.0, np.var(b, ddof=1) if len(b) > 1 else 0.0
    pooled = np.sqrt(0.5 * (va + vb))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 1e-8 else 0.0


def exact_sign_p(diffs):
    n_up = sum(d > 1e-9 for d in diffs)
    n_dn = sum(d < -1e-9 for d in diffs)
    n_nz = n_up + n_dn
    if n_nz == 0:
        return 1.0, n_up, n_dn
    p = min(1.0, 2.0 * sum(comb(n_nz, k) for k in range(min(n_up, n_dn) + 1)) / (2 ** n_nz))
    return float(p), n_up, n_dn


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n)
    out[order] = q
    return out


def main():
    t0 = time.perf_counter()
    print("=== P0-4: Building Matched Distal Controls & Multi-Threshold 3D Probe Suite ===", flush=True)
    seqs_all = parse_fasta_2023()
    b62 = blosum62()
    elig = pd.read_csv(REPO / "experiments/layer_3d_drift/prospective_3d_eligibility_log.csv")
    prosp = elig[(elig["cohort"] == "prospective") & (elig["eligible"].astype(str).str.lower() == "true")].reset_index(drop=True)
    assert len(prosp) == 21

    # Load structures & compute per-substitution covariates across all 21 prospective pairs
    struct_cache = {}
    site_rows = []
    probe_records = []  # (pair_key, probe_name, side, sequence, seq_sha256)
    rng_rand = np.random.default_rng(20261214)

    for r in prosp.itertuples(index=False):
        pk, comp = r.pair_key, r.component
        sa, sb = seqs_all[r.cid_a], seqs_all[r.cid_b]
        u = str(r.ref_uniprot)
        cif_path = BRAIN / u / f"AF-{u}-F1-model_v6.cif"
        assert cif_path.exists(), f"Missing CIF: {cif_path}"
        _, anchors, _ = ANCHOR_SPECS[u]
        cache_key = (u, tuple(anchors))
        if cache_key not in struct_cache:
            poly, xyz, conf = structure(cif_path)
            cov = compute_residue_covariates(poly, xyz, conf, anchors)
            struct_cache[cache_key] = (poly, cov)
        poly, cov = struct_cache[cache_key]
        ref_is_a = (r.ref_cid == r.cid_a)
        assert (sa if ref_is_a else sb) == poly

        cols, _ = align(sa, sb, "blosum62", b62)
        # Precompute alignment identity array for local 11-aa conservation window
        id_arr = np.array([1.0 if (pa and pb and sa[pa - 1] == sb[pb - 1]) else 0.0 for pa, pb in cols])
        sub_list = []
        for ci, (pa, pb) in enumerate(cols):
            if pa and pb and sa[pa - 1] != sb[pb - 1]:
                rpos = pa if ref_is_a else pb
                cinfo = cov[rpos]
                w_lo, w_hi = max(0, ci - 5), min(len(cols), ci + 6)
                loc_id = float(id_arr[w_lo:w_hi].mean())
                row_s = {
                    "pair_key": pk, "component": comp, "cazy_family": r.cazy_family,
                    "pos_a": pa, "pos_b": pb, "ref_pos": rpos,
                    "aa_a": sa[pa - 1], "aa_b": sb[pb - 1],
                    "blosum62": b62[(sa[pa - 1], sb[pb - 1])],
                    "dist_A": cinfo["dist_A"], "plddt": cinfo["plddt"],
                    "burial_10a": cinfo["burial_10a"], "ss": cinfo["ss"],
                    "ss_H": 1.0 if cinfo["ss"] == "H" else 0.0,
                    "ss_E": 1.0 if cinfo["ss"] == "E" else 0.0,
                    "rel_pos": cinfo["rel_pos"], "local_id": loc_id,
                }
                sub_list.append(row_s)
                site_rows.append(row_s)

        df_sub = pd.DataFrame(sub_list)

        def reg_probe(pname, seq_a_m, seq_b_m):
            for side, seq_m in (("a", seq_a_m), ("b", seq_b_m)):
                s_trunc = seq_m[:1020]
                h = hashlib.sha256(s_trunc.encode()).hexdigest()
                probe_records.append((pk, pname, side, s_trunc, h))

        reg_probe("wt", sa, sb)

        # Threshold pockets: 8, 10, 12, 15 A
        far_gt20 = df_sub[df_sub["dist_A"] > 20.0].reset_index(drop=True)
        for thr in (8, 10, 12, 15):
            pkt = df_sub[df_sub["dist_A"] <= float(thr)].reset_index(drop=True)
            if len(pkt) == 0:
                continue
            p_a, p_b = apply_swap(sa, sb, list(zip(pkt["pos_a"], pkt["pos_b"])))
            reg_probe(f"pkt_le{thr}", p_a, p_b)
            # 20 random >20 A controls matched in count for each threshold
            if len(far_gt20) >= len(pkt):
                for d_i in range(20):
                    idxs = np.sort(rng_rand.choice(len(far_gt20), size=len(pkt), replace=False))
                    sub_r = far_gt20.iloc[idxs]
                    ra, rb = apply_swap(sa, sb, list(zip(sub_r["pos_a"], sub_r["pos_b"])))
                    reg_probe(f"rand_le{thr}_gt20_{d_i:02d}", ra, rb)

        # Matched distal controls (>20 A) for primary <=12 A pocket!
        pkt12 = df_sub[df_sub["dist_A"] <= 12.0].reset_index(drop=True)
        assert len(pkt12) == int(r.n_pkt_le12) and len(far_gt20) == int(r.n_far_gt20), (pk, len(pkt12), r.n_pkt_le12, len(far_gt20), r.n_far_gt20)
        matched_draws = match_distal_controls(pkt12, far_gt20, n_draws=20, seed=20261214)
        for d_i, mdf in enumerate(matched_draws):
            ma, mb = apply_swap(sa, sb, list(zip(mdf["pos_a"], mdf["pos_b"])))
            reg_probe(f"matched_le12_gt20_{d_i:02d}", ma, mb)
            if d_i == 0:
                # Record optimal matched covariate rows for balance table
                for rr in mdf.itertuples(index=False):
                    site_rows.append({**rr._asdict(), "is_matched_draw0": True})

        # Distal threshold sensitivity (>15 A and >25 A) for <=12 A pocket
        for d_thr in (15, 25):
            far_d = df_sub[df_sub["dist_A"] > float(d_thr)].reset_index(drop=True)
            if len(far_d) >= len(pkt12) and len(pkt12) > 0:
                for d_i in range(20):
                    idxs = np.sort(rng_rand.choice(len(far_d), size=len(pkt12), replace=False))
                    sub_r = far_d.iloc[idxs]
                    ra, rb = apply_swap(sa, sb, list(zip(sub_r["pos_a"], sub_r["pos_b"])))
                    reg_probe(f"rand_le12_gt{d_thr}_{d_i:02d}", ra, rb)

    # Covariate balance audit (before vs after matching)
    df_sites_all = pd.DataFrame(site_rows)
    df_orig = df_sites_all[df_sites_all.get("is_matched_draw0").isna() if "is_matched_draw0" in df_sites_all else slice(None)]
    df_m0 = df_sites_all[df_sites_all["is_matched_draw0"] == True] if "is_matched_draw0" in df_sites_all else pd.DataFrame()
    df_pkt = df_orig[df_orig["dist_A"] <= 12.0]
    df_far = df_orig[df_orig["dist_A"] > 20.0]

    bal_rows = []
    for col in ["blosum62", "plddt", "burial_10a", "ss_H", "ss_E", "rel_pos", "local_id"]:
        bal_rows.append({
            "covariate": col,
            "pocket_le12_mean": round(float(df_pkt[col].mean()), 3),
            "pocket_le12_sd": round(float(df_pkt[col].std()), 3),
            "random_gt20_mean": round(float(df_far[col].mean()), 3),
            "random_gt20_sd": round(float(df_far[col].std()), 3),
            "SMD_pkt_vs_random": round(smd(df_pkt[col].to_numpy(), df_far[col].to_numpy()), 3),
            "matched_gt20_mean": round(float(df_m0[col].mean()), 3) if len(df_m0) else np.nan,
            "SMD_pkt_vs_matched": round(smd(df_pkt[col].to_numpy(), df_m0[col].to_numpy()), 3) if len(df_m0) else np.nan,
        })
    df_bal = pd.DataFrame(bal_rows)
    df_bal.to_csv(OUT / "p0_4_covariate_balance.csv", index=False)
    print("\n=== Covariate Balance (Pocket <=12 A vs Random >20 A vs Matched >20 A) ===")
    print(df_bal.to_string(index=False), flush=True)

    # Deduplicate & encode all probes at L7 and L12 through frozen ESM-2 35M
    df_pr = pd.DataFrame(probe_records, columns=["pair_key", "probe", "side", "sequence", "seq_sha256"])
    uniq_pr = df_pr[["seq_sha256", "sequence"]].drop_duplicates("seq_sha256").reset_index(drop=True)
    print(f"\nTotal probe records: {len(df_pr)} -> {len(uniq_pr)} unique sequences to encode (35M L7 & L12)", flush=True)

    cache_p = OUT / "p0_4_probes35_L7_L12_v2.npz"
    known = {}
    for old_p, idxs_l in [
        (OUT / "p0_4_probes35_L7_L12.npz", None),
        (OUT.parent / "p0_2" / "probes35_all12.npz", (6, 11)),
        (cache_p, None),
    ]:
        if old_p.exists():
            z = np.load(old_p, allow_pickle=True)
            hs = z["hashes"].astype(str)
            vs = z["vectors"].astype(np.float32) if "vectors" in z.files else z["emb"].astype(np.float32)
            if idxs_l is not None:
                vs = vs[:, list(idxs_l), :]
            for h_k, v_k in zip(hs, vs):
                known[h_k] = v_k

    todo_df = uniq_pr[~uniq_pr["seq_sha256"].isin(known)].reset_index(drop=True)
    print(f"Cache hit: {len(uniq_pr) - len(todo_df)}/{len(uniq_pr)}; encoding {len(todo_df)} remaining sequences...", flush=True)
    if len(todo_df) > 0:
        torch.set_num_threads(16)
        snap = Path(snapshot_download("facebook/esm2_t12_35M_UR50D", local_files_only=True))
        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        model = AutoModel.from_pretrained(snap, local_files_only=True).float().eval()
        seqs = todo_df["sequence"].tolist()
        hashes_todo = todo_df["seq_sha256"].tolist()
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        t_enc = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(order), 16):
                idxs = order[start : start + 16]
                bseqs = [seqs[i] for i in idxs]
                btok = tok(bseqs, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
                mo = model(**btok, output_hidden_states=True)
                t7, t12 = mo.hidden_states[7], mo.last_hidden_state
                for bi, (idx, s) in enumerate(zip(idxs, bseqs)):
                    L_s = len(s)
                    v = np.stack([
                        t7[bi, 1 : 1 + L_s].float().mean(dim=0).cpu().numpy(),
                        t12[bi, 1 : 1 + L_s].float().mean(dim=0).cpu().numpy(),
                    ], axis=0).astype(np.float32)
                    known[hashes_todo[idx]] = v
                done = min(start + 16, len(order))
                if done % 512 < 16 or done == len(order):
                    print(f"  [P0-4 encode] {done}/{len(order)} in {time.perf_counter()-t_enc:.1f}s", flush=True)
    vec_arr = np.stack([known[h] for h in uniq_pr["seq_sha256"].astype(str)], axis=0).astype(np.float32)
    np.savez_compressed(cache_p, hashes=uniq_pr["seq_sha256"].to_numpy(), vectors=vec_arr)

    h2idx = {h: i for i, h in enumerate(uniq_pr["seq_sha256"].astype(str))}
    pr_map = {(r.pair_key, r.probe, r.side): r.seq_sha256 for r in df_pr.itertuples(index=False)}

    # Score all suites across L7 and L12 (MIL and Mean)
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
    folds = np.load(REPO / "PUL_scan42/results/35m/joint.npz", allow_pickle=False)["folds"]
    jt = pd.read_csv(REPO / "data/dual/joint_twins_all_86.csv")
    jt_sub = jt[jt["pair_key"].isin(set(prosp["pair_key"]))].copy()

    def fit_head_fn(x, y, w=None):
        sc = StandardScaler().fit(x, sample_weight=w)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
        clf.fit(sc.transform(x), y, sample_weight=w)
        return lambda arr: clf.decision_function(sc.transform(arr))

    suites = [
        ("Matched_le12_vs_gt20", "pkt_le12", "matched_le12_gt20"),
        ("Random_le12_vs_gt20", "pkt_le12", "rand_le12_gt20"),
        ("Thr_le8_vs_gt20", "pkt_le8", "rand_le8_gt20"),
        ("Thr_le10_vs_gt20", "pkt_le10", "rand_le10_gt20"),
        ("Thr_le15_vs_gt20", "pkt_le15", "rand_le15_gt20"),
        ("Distal_le12_vs_gt15", "pkt_le12", "rand_le12_gt15"),
        ("Distal_le12_vs_gt25", "pkt_le12", "rand_le12_gt25"),
    ]

    all_ep = []
    for l_pos, L_num in ((0, 7), (1, 12)):
        proteins = emb35[:, L_num - 1, :]
        means = np.zeros((len(ids), 480), dtype=np.float64)
        np.add.at(means, parent, proteins)
        means /= counts[:, None]
        head_cache = {}

        for r in prosp.itertuples(index=False):
            pk, comp = r.pair_key, r.component
            prot = p_index.get_indexer([r.cid_a, r.cid_b])
            ii = parent[prot]
            wild = proteins[prot]
            recoded = np.stack([vec_arr[h2idx[pr_map[(pk, "wt", s)]], l_pos].astype(np.float64) for s in ("a", "b")])
            f = int(folds[ii[0]])
            held = folds == f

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
                    base_gap = float(sign * (baseline_diff := (base[0] - base[1])))

                    def eval_p(pname):
                        pv = np.stack([vec_arr[h2idx[pr_map[(pk, pname, s)]], l_pos].astype(np.float64) for s in ("a", "b")]) - recoded + wild
                        lg = head(means[ii] + (pv - wild) if is_m else pv)
                        return float((sign * np.array([lg[0] - base[0], base[1] - lg[1]])).sum())

                    for sname, pkt_key, ctrl_pref in suites:
                        if (pk, pkt_key, "a") not in pr_map or (pk, f"{ctrl_pref}_00", "a") not in pr_map:
                            continue
                        pkt_raw = eval_p(pkt_key)
                        ctrl_raws = np.array([eval_p(f"{ctrl_pref}_{d_i:02d}") for d_i in range(20)])
                        # Positive directed_raw = larger logit shift in the direction of the full swap (den)
                        dir_sign = -1.0 if den < 0 else 1.0
                        pkt_dir = dir_sign * pkt_raw
                        ctrl_dir = dir_sign * ctrl_raws
                        raw_diff = float(pkt_dir - ctrl_dir.mean())
                        if abs(den) > 1e-10:
                            pkt_pct = 100.0 * pkt_raw / den
                            ctrl_pcts = 100.0 * ctrl_raws / den
                            k_w = float((pkt_pct > ctrl_pcts).sum() + 0.5 * (pkt_pct == ctrl_pcts).sum())
                            dpp = float(pkt_pct - ctrl_pcts.mean())
                        else:
                            pkt_pct = dpp = k_w = np.nan
                        all_ep.append({
                            "suite": sname, "layer": L_num, "model": mtype,
                            "component": comp, "pair_key": pk, "label": label,
                            "base_gap": base_gap, "wt_correct": base_gap > 0, "full_den": den,
                            "pkt_raw": pkt_raw, "ctrl_raw_mean": float(ctrl_raws.mean()), "raw_diff": raw_diff,
                            "delta_pp": dpp, "k_of_20": k_w,
                        })

    df_ep = pd.DataFrame(all_ep)
    df_ep.to_csv(OUT / "p0_4_all_sensitivity_endpoints.csv", index=False)

    # Aggregate component-level summaries + L7 vs L12 paired sign-flip tests + BH-FDR
    summary_rows = []
    for sname, _, _ in suites:
        for mtype in ("mil", "mean"):
            for filt_name, filt_fn in [
                ("all_pairs", lambda d: d),
                ("robust_den005", lambda d: d[(d["wt_correct"]) & (d["full_den"].abs() >= 0.05)]),
                ("robust_den010", lambda d: d[(d["wt_correct"]) & (d["full_den"].abs() >= 0.10)]),
            ]:
                sub7 = filt_fn(df_ep[(df_ep["suite"] == sname) & (df_ep["model"] == mtype) & (df_ep["layer"] == 7)])
                sub12 = filt_fn(df_ep[(df_ep["suite"] == sname) & (df_ep["model"] == mtype) & (df_ep["layer"] == 12)])
                c7 = sub7.groupby(["component", "pair_key"])[["k_of_20", "delta_pp", "raw_diff"]].mean().groupby(level=0).mean()
                c12 = sub12.groupby(["component", "pair_key"])[["k_of_20", "delta_pp", "raw_diff"]].mean().groupby(level=0).mean()
                common_c = sorted(set(c7.index) & set(c12.index))
                if len(common_c) == 0:
                    continue
                k_diffs = [float(c7.loc[c, "k_of_20"] - c12.loc[c, "k_of_20"]) for c in common_c]
                raw_diffs = [float(c7.loc[c, "raw_diff"] - c12.loc[c, "raw_diff"]) for c in common_c]
                p_k, n_up_k, n_dn_k = exact_sign_p(k_diffs)
                p_raw, n_up_r, n_dn_r = exact_sign_p(raw_diffs)
                summary_rows.append({
                    "suite": sname, "model": mtype, "filter": filt_name, "n_comp": len(common_c),
                    "L12_med_k": round(float(c12.loc[common_c, "k_of_20"].median()), 2),
                    "L7_med_k": round(float(c7.loc[common_c, "k_of_20"].median()), 2),
                    "shift_up_dn_k": f"{n_up_k}/{len(common_c)} up, {n_dn_k} dn",
                    "p_sign_k": round(p_k, 5),
                    "L12_med_dpp": round(float(c12.loc[common_c, "delta_pp"].median()), 2),
                    "L7_med_dpp": round(float(c7.loc[common_c, "delta_pp"].median()), 2),
                    "L12_med_raw_diff": round(float(c12.loc[common_c, "raw_diff"].median()), 4),
                    "L7_med_raw_diff": round(float(c7.loc[common_c, "raw_diff"].median()), 4),
                    "shift_up_dn_raw": f"{n_up_r}/{len(common_c)} up, {n_dn_r} dn",
                    "p_sign_raw": round(p_raw, 5),
                })

    df_sum = pd.DataFrame(summary_rows)
    # Apply BH-FDR separately within all_pairs primary sensitivity grid
    mask_prim = df_sum["filter"] == "all_pairs"
    df_sum.loc[mask_prim, "q_fdr_k"] = np.round(bh_fdr(df_sum.loc[mask_prim, "p_sign_k"]), 5)
    df_sum.loc[mask_prim, "q_fdr_raw"] = np.round(bh_fdr(df_sum.loc[mask_prim, "p_sign_raw"]), 5)
    df_sum.to_csv(OUT / "p0_4_sensitivity_summary.csv", index=False)

    # Leave-One-Component-Out (LOCO) on Matched & Random <=12 A MIL
    loco_rows = []
    for sname in ("Matched_le12_vs_gt20", "Random_le12_vs_gt20"):
        sub7 = df_ep[(df_ep["suite"] == sname) & (df_ep["model"] == "mil") & (df_ep["layer"] == 7)]
        sub12 = df_ep[(df_ep["suite"] == sname) & (df_ep["model"] == "mil") & (df_ep["layer"] == 12)]
        c7 = sub7.groupby(["component", "pair_key"])[["k_of_20", "delta_pp", "raw_diff"]].mean().groupby(level=0).mean()
        c12 = sub12.groupby(["component", "pair_key"])[["k_of_20", "delta_pp", "raw_diff"]].mean().groupby(level=0).mean()
        for drop_c in sorted(c7.index):
            keep = [c for c in sorted(c7.index) if c != drop_c]
            kd = [float(c7.loc[c, "k_of_20"] - c12.loc[c, "k_of_20"]) for c in keep]
            p_k, u_k, d_k = exact_sign_p(kd)
            loco_rows.append({
                "suite": sname, "dropped_comp": drop_c,
                "L12_med_k": round(float(c12.loc[keep, "k_of_20"].median()), 2),
                "L7_med_k": round(float(c7.loc[keep, "k_of_20"].median()), 2),
                "med_k_shift": round(float(np.median(kd)), 2),
                "up_dn": f"{u_k}/{len(keep)} up, {d_k} dn", "exact_sign_P": round(p_k, 5),
            })
    df_loco = pd.DataFrame(loco_rows)
    df_loco.to_csv(OUT / "p0_4_loco_mil.csv", index=False)

    # Selection-bias audit: WT-correct vs WT-incorrect endpoints inside our 21-pair cohort + overall twin miss census
    sel_rows = []
    for sname in ("Matched_le12_vs_gt20", "Random_le12_vs_gt20"):
        for mtype in ("mil", "mean"):
            for L_num in (7, 12):
                sub = df_ep[(df_ep["suite"] == sname) & (df_ep["model"] == mtype) & (df_ep["layer"] == L_num)]
                for wt_flag in (True, False):
                    ss = sub[sub["wt_correct"] == wt_flag]
                    sel_rows.append({
                        "suite": sname, "model": mtype, "layer": L_num, "wt_correct": wt_flag,
                        "n_endpoints": len(ss), "n_components": int(ss["component"].nunique()),
                        "median_k_ep": round(float(ss["k_of_20"].median()), 2) if len(ss) else np.nan,
                        "median_dpp_ep": round(float(ss["delta_pp"].median()), 2) if len(ss) else np.nan,
                        "median_raw_diff": round(float(ss["raw_diff"].median()), 4) if len(ss) else np.nan,
                    })
    df_sel = pd.DataFrame(sel_rows)
    df_sel.to_csv(OUT / "p0_4_selection_bias_wt_split.csv", index=False)

    # Census of ALL 43 exact-subfamily twin pairs in joint_twins_all_86.csv (how many excluded because mispredicted!)
    sub80 = jt[jt["same_subfamily_counts"].astype(str).str.lower() == "true"]
    z35 = np.load(REPO / "PUL_scan42/results/35m/joint.npz", allow_pickle=False)
    sc35 = z35["scores"][11]
    id2i = {p: i for i, p in enumerate(z35["ids"].astype(str))}
    lb2j = {l: j for j, l in enumerate(z35["labels"].astype(str))}
    pair_status = {}
    for rr in sub80.itertuples(index=False):
        ia, ib = id2i[rr.pul_a], id2i[rr.pul_b]
        j = lb2j[rr.label]
        ok = (sc35[ia, j] - sc35[ib, j] > 0) if rr.record_positive == rr.pul_a else (sc35[ib, j] - sc35[ia, j] > 0)
        pair_status.setdefault(rr.pair_key, []).append(bool(ok))
    census = {
        "total_exact_subfamily_pairs": len(pair_status),
        "all_directions_correct_35m_L12_Mean": sum(all(v) for v in pair_status.values()),
        "partially_correct_1_of_2": sum((any(v) and not all(v)) for v in pair_status.values()),
        "completely_mispredicted_0_correct": sum(not any(v) for v in pair_status.values()),
        "excluded_by_selection_rule_pairs": sum(not all(v) for v in pair_status.values()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT / "p0_4_selection_census.json").write_text(json.dumps(census, indent=2), encoding="utf-8")

    print("\n=== P0-4 SENSITIVITY SUMMARY (all_pairs) ===", flush=True)
    print(df_sum[df_sum["filter"] == "all_pairs"][["suite", "model", "n_comp", "L12_med_k", "L7_med_k", "shift_up_dn_k", "p_sign_k", "q_fdr_k", "shift_up_dn_raw", "p_sign_raw"]].to_string(index=False))
    print("\n=== P0-4 LOCO (MIL) ===", flush=True)
    print(df_loco.to_string(index=False))
    print("\n=== P0-4 WT-CORRECT vs WT-INCORRECT ENDPOINTS ===", flush=True)
    print(df_sel.to_string(index=False))
    print("\n=== P0-4 SELECTION CENSUS ===", json.dumps(census, indent=2))


if __name__ == "__main__":
    main()
