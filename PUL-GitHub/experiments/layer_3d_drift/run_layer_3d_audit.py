"""Controlled Layer-Depth x 3D Active-Pocket vs Distal-Shell Audit (21 prospective pairs, 6 components).

Compares pre-specified intermediate vs final ESM-2 layers:
  - 35M: L7, L11 vs L12 (Mean LR + MIL-Mix target-protein raw logit)
  - 150M: L10, L29 vs L30 (Mean LR)
Reuses exact 937 unique mutant probes from run_prospective_3d_cohort.py and archived 42-layer
1,359-protein embeddings (PUL_scan42/cache/{35m,150m}.npy).
"""
import os
import sys
import time
from pathlib import Path
from study_paths import ROOT, DATA, SCAN42, SOURCE, SCRATCH, BRAIN, ST, FROZEN_NPZ, YOU


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler




sys.path.insert(0, str(ROOT / "audits/structural"))

from audit_inputs import FOLD_FILES, LABELS, MODEL_IDS  # noqa: E402
from run_prospective_3d_cohort import build_prospective_probes  # noqa: E402

TARGET_LAYERS = {
    "35m": [7, 11, 12],
    "150m": [10, 29, 30],
}
DEPTHS = {"35m": 12, "150m": 30}


def encode_layers(scale: str, uniq_df: pd.DataFrame, threads: int = 8, batch_size: int = 8):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    layers = TARGET_LAYERS[scale]
    dep = DEPTHS[scale]
    npz_path = SCRATCH / f"layer_3d_{scale}_vectors.npz"

    known = {}
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as z:
            saved_layers = list(z["layers"])
            if saved_layers == layers:
                for h, v in zip(z["hashes"].astype(str), z["vectors"]):
                    known[h] = v.astype(np.float32)
        print(f"[{scale}] Loaded {len(known)} cached multi-layer vectors from {npz_path.name}", flush=True)

    todo = uniq_df[~uniq_df["seq_sha256"].isin(known)].reset_index(drop=True)
    if len(todo) == 0:
        return known

    torch.set_num_threads(threads)
    snapshot = Path(snapshot_download(MODEL_IDS[scale], local_files_only=True))
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).float().eval()

    def extract_batch_layers(seq_list):
        btok = tok(seq_list, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
        out = model(**btok, output_hidden_states=True)
        hs = out.hidden_states
        assert len(hs) == dep + 1
        # Match encode_all.py line 86 verbatim: layers 1..dep-1 from hidden_states, final dep from last_hidden_state
        selected_tensors = [out.last_hidden_state if L == dep else hs[L] for L in layers]
        res = []
        for bi, s in enumerate(seq_list):
            vecs = torch.stack([t[bi, 1 : 1 + len(s)].float().mean(dim=0) for t in selected_tensors]).cpu().numpy()
            res.append(vecs.astype(np.float32))
        return res

    # Parity check: padded batch vs unpadded single-sequence pass across all target layers
    test_idxs = [0, len(uniq_df) // 2, len(uniq_df) - 1]
    test_seqs = [uniq_df.loc[i, "sequence"] for i in test_idxs]
    with torch.inference_mode():
        singles = [extract_batch_layers([s])[0] for s in test_seqs]
        batched = extract_batch_layers(test_seqs)
        max_diff = max(float(np.abs(a - b).max()) for a, b in zip(singles, batched))
    print(f"[{scale}] Batch-vs-single parity across layers {layers}: max_abs_diff = {max_diff:.2e}", flush=True)
    assert max_diff < 5e-5, f"Batch mismatch {scale}: {max_diff}"

    def save_ckpt():
        hs_arr = np.array(list(known.keys()), dtype=str)
        vs_arr = np.stack([known[h] for h in hs_arr]).astype(np.float32)
        tmp = SCRATCH / f"layer_3d_{scale}_vectors.tmp.npz"
        np.savez(tmp, hashes=hs_arr, vectors=vs_arr, layers=np.array(layers, dtype=np.int32))
        tmp.replace(npz_path)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(todo), batch_size):
            batch = todo.iloc[start : start + batch_size]
            seqs = batch["sequence"].tolist()
            shs = batch["seq_sha256"].tolist()
            vecs_list = extract_batch_layers(seqs)
            for sh, vec in zip(shs, vecs_list):
                known[sh] = vec
            done = start + len(batch)
            if done % 80 < batch_size or done == len(todo):
                save_ckpt()
                el = time.perf_counter() - t0
                rate = done / max(el, 1e-6)
                eta = (len(todo) - done) / max(rate, 1e-6)
                print(f"  [{scale}] {done}/{len(todo)} encoded in {el:.1f}s (ETA {eta:.1f}s)", flush=True)

    return known


def fit_head(x, y, w=None):
    scaler = StandardScaler().fit(x, sample_weight=w)
    clf = LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
    clf.fit(scaler.transform(x), y, sample_weight=w)
    assert clf.n_iter_.max() < 1000
    return lambda z: clf.decision_function(scaler.transform(np.atleast_2d(z)))


def classify_verdict(med_delta: float, ge15: int, le5: int, n_comp: int) -> str:
    if med_delta > 0 and ge15 > n_comp / 2:
        return "Pocket-preferential"
    if med_delta < 0 and le5 > n_comp / 2:
        return "Distal-preferential"
    return "Mixed"


def score_all_layers(prosp, probe_df, vecs_by_scale):
    with np.load(FROZEN_NPZ) as z:
        ids = z["ids"].astype(str)
        y, labels, mask = z["Y"], z["labels"].astype(str), z["fit_mask"].astype(bool)
    lookup = pd.Index(ids)

    with np.load(ROOT / "data/replay/joint_scores.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        folds, groups = z["folds"], z["groups"]

    with np.load(FROZEN_NPZ) as z:
        prot_ids = z["protein_ids"].astype(str)
        parent = z["parent"].astype(int)
        np.testing.assert_array_equal(z["ids"].astype(str), ids)
    counts = np.bincount(parent, minlength=len(ids))
    p_index = pd.Index(prot_ids)

    jt = pd.read_csv(DATA / "joint_twins_all_86.csv")
    jt_sub = jt[jt["pair_key"].isin(set(prosp["pair_key"]))].copy()
    probe_hash = {(r.pair_key, r.probe, r.side): r.seq_sha256 for r in probe_df.itertuples(index=False)}
    probe_names = ["le12", "gt20"] + [f"random_far_{i:02d}" for i in range(1, 21)]

    endpoint_rows = []
    wt_max_err = {}

    for scale in ("35m", "150m"):
        layers = TARGET_LAYERS[scale]
        vec_map = vecs_by_scale[scale]
        # Frozen 42-layer protein representations: shape (1359, depth, dim)
        prot_all = np.load(DATA / ("train35.npz" if scale == "35m" else "train150.npz"))["emb"]
        assert prot_all.shape[0] == len(prot_ids) and prot_all.shape[1] == (12 if scale == "35m" else 3)

        for l_pos, layer_num in enumerate(layers):
            proteins = np.asarray(prot_all[:, layer_num - 1 if scale == "35m" else [10,29,30].index(layer_num), :], dtype=np.float64)
            # Compute PUL means exactly matching probe.py
            means = np.zeros((len(ids), proteins.shape[1]), dtype=np.float64)
            np.add.at(means, parent, proteins)
            means /= counts[:, None]

            max_wt = 0.0
            # Cache fitted heads per (fold, label_idx, model_type)
            head_cache = {}

            for r in prosp.itertuples(index=False):
                pk, comp = r.pair_key, r.component
                ca, cb = r.cid_a, r.cid_b
                prot = p_index.get_indexer([ca, cb])
                assert min(prot) >= 0
                ii = parent[prot]
                assert list(counts[ii]) == [1, 1]

                wild = proteins[prot]
                recoded = np.stack([vec_map[probe_hash[(pk, "wild_type", s)]][l_pos].astype(np.float64) for s in ("a", "b")])
                err = float(np.abs(recoded - wild).max())
                max_wt = max(max_wt, err)
                assert err < 1e-4, f"WT mismatch {scale} L{layer_num} {pk}: {err}"

                f = int(folds[ii[0]])
                assert folds[ii[1]] == f
                held = folds == f
                assert set(groups[held]).isdisjoint(groups[~held])

                pair_probes = {}
                for pname in probe_names:
                    pv = np.stack([vec_map[probe_hash[(pk, pname, s)]][l_pos].astype(np.float64) for s in ("a", "b")]) - recoded + wild
                    pair_probes[pname] = pv

                g_eps = jt_sub[jt_sub["pair_key"] == pk]
                for ep in g_eps.itertuples(index=False):
                    label = ep.label
                    sign = 1 if ep.record_positive == r.pul_a else -1
                    j = list(labels).index(label)
                    tr = (~held) & mask[:, j]
                    truth = y[tr, j]
                    pp = tr[parent]

                    model_types = [f"mean_{scale}"] + (["mil_35m"] if scale == "35m" else [])
                    for mtype in model_types:
                        ck = (f, j, mtype)
                        if ck not in head_cache:
                            if mtype.startswith("mean_"):
                                head_cache[ck] = fit_head(means[tr], truth)
                            else:
                                head_cache[ck] = fit_head(proteins[pp], y[parent[pp], j], 1.0 / counts[parent[pp]])
                        head = head_cache[ck]
                        is_mean = mtype.startswith("mean_")
                        baseline = head(means[ii] if is_mean else wild)
                        full_in = means[ii] + (wild[::-1] - wild) if is_mean else wild[::-1]
                        full_out = head(full_in)
                        full_comp = sign * np.array([full_out[0] - baseline[0], baseline[1] - full_out[1]])
                        base_gap = float(sign * (baseline[0] - baseline[1]))
                        den = float(full_comp.sum())

                        res_by_probe = {}
                        for pname, pvec in pair_probes.items():
                            x_in = means[ii] + (pvec - wild) if is_mean else pvec
                            logits = head(x_in)
                            res_by_probe[pname] = sign * np.array([logits[0] - baseline[0], baseline[1] - logits[1]])

                        pkt_delta = float(res_by_probe["le12"].sum())
                        far_delta = float(res_by_probe["gt20"].sum())
                        if abs(den) > 1e-10:
                            pkt_pct = 100.0 * pkt_delta / den
                            far_pct = 100.0 * far_delta / den
                            rand_pcts = np.array([100.0 * float(res_by_probe[f"random_far_{i:02d}"].sum()) / den for i in range(1, 21)])
                            rand_mean = float(rand_pcts.mean())
                            k_wins = float((pkt_pct > rand_pcts).sum() + 0.5 * (pkt_pct == rand_pcts).sum())
                        else:
                            pkt_pct = far_pct = rand_mean = k_wins = np.nan

                        endpoint_rows.append(dict(
                            scale=scale, layer=layer_num, model=mtype,
                            component=comp, pair_key=pk, cazy_family=r.cazy_family, label=label,
                            n_pocket=int(r.n_pkt_le12), n_far=int(r.n_far_gt20),
                            base_gap=base_gap, wt_correct=bool(base_gap > 0),
                            full_swap_delta=den, robust_eligible=bool(base_gap > 0 and abs(den) >= 0.05),
                            pocket_pct=pkt_pct, far_all_pct=far_pct,
                            random_mean_pct=rand_mean,
                            pocket_minus_random_mean_pct=pkt_pct - rand_mean,
                            k_wins_of_20=k_wins,
                        ))
            wt_max_err[f"{scale}_L{layer_num}"] = max_wt
            print(f"[{scale} L{layer_num}] Scored 37 endpoints; max WT parity diff vs PUL_scan42 cache = {max_wt:.2e}", flush=True)

    return pd.DataFrame(endpoint_rows), wt_max_err


def summarize(ep_df: pd.DataFrame):
    ep_df.to_csv(SCRATCH / "layer_3d_endpoints.csv", index=False)

    # Check final-layer parity vs archived prospective_3d_components.csv
    arch = pd.read_csv(SOURCE / "prospective_3d_components.csv")
    arch_p = arch[arch["scope"] == "prospective_only"].set_index(["component", "model"])

    comp_records = []
    summary_records = []
    shift_records = []

    for mode_name, df_sub in [
        ("all_21_pairs_primary", ep_df),
        ("robust_wt_correct_den005", ep_df[ep_df["robust_eligible"]]),
    ]:
        pair_df = (
            df_sub.groupby(["scale", "layer", "model", "component", "pair_key", "cazy_family"], as_index=False)
            .agg(
                n_endpoints=("label", "count"),
                pocket_pct=("pocket_pct", "mean"),
                far_all_pct=("far_all_pct", "mean"),
                random_mean_pct=("random_mean_pct", "mean"),
                pocket_minus_random_mean_pct=("pocket_minus_random_mean_pct", "mean"),
                k_wins_of_20=("k_wins_of_20", "mean"),
            )
        )
        if mode_name == "all_21_pairs_primary":
            pair_df.to_csv(SCRATCH / "layer_3d_pairs.csv", index=False)

        comp_df = (
            pair_df.groupby(["scale", "layer", "model", "component"], as_index=False)
            .agg(
                n_pairs=("pair_key", "count"),
                cazy_families=("cazy_family", lambda s: ",".join(sorted(set(s)))),
                pocket_pct=("pocket_pct", "mean"),
                far_all_pct=("far_all_pct", "mean"),
                random_mean_pct=("random_mean_pct", "mean"),
                pocket_minus_random_mean_pct=("pocket_minus_random_mean_pct", "mean"),
                k_wins_of_20=("k_wins_of_20", "mean"),
            )
        )
        comp_df["mode"] = mode_name
        comp_records.append(comp_df)

        # Verify L12 / L30 parity against archived prospective_3d_components.csv
        if mode_name == "all_21_pairs_primary":
            for scale, final_L in (("35m", 12), ("150m", 30)):
                sub_f = comp_df[(comp_df["scale"] == scale) & (comp_df["layer"] == final_L)]
                max_d_err = 0.0
                max_k_err = 0.0
                for row in sub_f.itertuples(index=False):
                    ar = arch_p.loc[(row.component, row.model)]
                    max_d_err = max(max_d_err, abs(row.pocket_minus_random_mean_pct - float(ar["pocket_minus_random_mean_pct"])))
                    max_k_err = max(max_k_err, abs(row.k_wins_of_20 - float(ar["k_wins_of_20"])))
                print(f"[PARITY CHECK vs archived prospective_3d_components.csv] {scale} L{final_L}: max |Δ diff| = {max_d_err:.4f} pp, max |k diff| = {max_k_err:.4f}", flush=True)

        # Summary by (scale, layer, model)
        for (scale, layer, model), g in comp_df.groupby(["scale", "layer", "model"]):
            ep_g = ep_df[(ep_df["scale"] == scale) & (ep_df["layer"] == layer) & (ep_df["model"] == model)]
            n_comp = len(g)
            med_d = float(g["pocket_minus_random_mean_pct"].median())
            med_k = float(g["k_wins_of_20"].median())
            pos_d = int((g["pocket_minus_random_mean_pct"] > 0).sum())
            ge15 = int((g["k_wins_of_20"] >= 15.0).sum())
            le5 = int((g["k_wins_of_20"] <= 5.0).sum())
            verdict = classify_verdict(med_d, ge15, le5, n_comp)
            summary_records.append(dict(
                mode=mode_name, scale=scale, layer=layer, model=model,
                n_comp=n_comp, n_pairs=int(g["n_pairs"].sum()),
                wt_correct_eps=int(ep_g["wt_correct"].sum()),
                narrow_den_eps=int((ep_g["full_swap_delta"].abs() < 0.05).sum()),
                robust_eps=int(ep_g["robust_eligible"].sum()),
                median_delta_pp=med_d, median_k_of_20=med_k,
                pos_delta_comps=pos_d, k_ge15_comps=ge15, k_le5_comps=le5,
                verdict=verdict,
            ))

        # Paired component shifts (mid - final)
        for scale, final_L, mid_Ls in (("35m", 12, [7, 11]), ("150m", 30, [10, 29])):
            for model in comp_df[comp_df["scale"] == scale]["model"].unique():
                fin = comp_df[(comp_df["scale"] == scale) & (comp_df["layer"] == final_L) & (comp_df["model"] == model)].set_index("component")
                for mid_L in mid_Ls:
                    mid = comp_df[(comp_df["scale"] == scale) & (comp_df["layer"] == mid_L) & (comp_df["model"] == model)].set_index("component")
                    common = sorted(set(fin.index) & set(mid.index))
                    dk = [float(mid.loc[c, "k_wins_of_20"] - fin.loc[c, "k_wins_of_20"]) for c in common]
                    dd = [float(mid.loc[c, "pocket_minus_random_mean_pct"] - fin.loc[c, "pocket_minus_random_mean_pct"]) for c in common]
                    shift_records.append(dict(
                        mode=mode_name, scale=scale, model=model, comparison=f"L{mid_L}-L{final_L}",
                        n_comp=len(common),
                        median_dk=float(np.median(dk)) if dk else np.nan,
                        mean_dk=float(np.mean(dk)) if dk else np.nan,
                        comps_k_higher=int(sum(x > 0 for x in dk)),
                        comps_k_lower=int(sum(x < 0 for x in dk)),
                        median_ddelta_pp=float(np.median(dd)) if dd else np.nan,
                        per_comp_dk="; ".join(f"{c}:{v:+.1f}" for c, v in zip(common, dk)),
                    ))

    comp_all = pd.concat(comp_records, ignore_index=True)
    sum_df = pd.DataFrame(summary_records)
    shift_df = pd.DataFrame(shift_records)
    comp_all.to_csv(SCRATCH / "layer_3d_components.csv", index=False)
    sum_df.to_csv(SCRATCH / "layer_3d_summary.csv", index=False)
    shift_df.to_csv(SCRATCH / "layer_3d_paired_shifts.csv", index=False)

    print("\n================ LAYER 3D SUMMARY ================")
    print(sum_df.to_string(index=False))
    print("\n================ PAIRED SHIFTS (MID - FINAL) ================")
    print(shift_df.to_string(index=False))
    print("\n================ PER-COMPONENT PRIMARY (ALL 21 PAIRS) ================")
    prim = comp_all[comp_all["mode"] == "all_21_pairs_primary"]
    for (scale, model), g in prim.groupby(["scale", "model"]):
        piv = g.pivot(index="component", columns="layer", values="k_wins_of_20")
        piv_d = g.pivot(index="component", columns="layer", values="pocket_minus_random_mean_pct")
        print(f"\n--- {scale} | {model} : k/20 ---")
        print(piv.round(2).to_string())
        print(f"--- {scale} | {model} : Delta pp ---")
        print(piv_d.round(2).to_string())


def regenerate_from_structures():
    prosp, probe_df, _, uniq_df = build_prospective_probes()
    vecs_by_scale = {}
    for scale in ("35m", "150m"):
        vecs_by_scale[scale] = encode_layers(scale, uniq_df, threads=8, batch_size=8)
    ep_df, _ = score_all_layers(prosp, probe_df, vecs_by_scale)
    summarize(ep_df)


def main():
    eligible = pd.read_csv(SOURCE / "prospective_3d_eligibility_log.csv")
    pairs = eligible.query("cohort == 'prospective' and eligible == True").sort_values("pair_key")
    probes = pd.read_csv(SOURCE / "prospective_probe_manifest.csv")
    assert len(pairs) == 21 and len(probes) == 966 and probes.seq_sha256.nunique() == 937
    vectors = {}
    for scale, layers in TARGET_LAYERS.items():
        with np.load(DATA / f"probes_{scale}.npz") as z:
            np.testing.assert_array_equal(z["layers"], layers)
            vectors[scale] = dict(zip(z["hashes"].astype(str), z["vectors"]))
            assert set(vectors[scale]) == set(probes.seq_sha256)
    endpoints, _ = score_all_layers(pairs, probes, vectors)
    summarize(endpoints)


if __name__ == "__main__":
    main()
