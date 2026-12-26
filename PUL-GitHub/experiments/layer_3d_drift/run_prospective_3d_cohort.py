"""Step 3: Pre-registered prospective 3D active-pocket vs distal-shell cohort audit."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from study_paths import ROOT, DATA, SCAN42, SOURCE, SCRATCH, BRAIN, ST, FROZEN_NPZ, YOU


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


sys.path.insert(0, str(ROOT / "audits/structural"))

from audit_inputs import FOLD_FILES, FROZEN, LABELS, MODEL_IDS, PRIOR, SEED, WORK, digest, swap  # noqa: E402
from structure_and_align import align, blosum62, structure  # noqa: E402
from audit_prospective_eligibility import ANCHOR_SPECS, carboxyl_centroid, load_fasta_and_cazymes  # noqa: E402


def build_prospective_probes():
    elig = pd.read_csv(SOURCE / "prospective_3d_eligibility_log.csv")
    prosp = elig[(elig["cohort"] == "prospective") & (elig["eligible"])].sort_values("pair_key").reset_index(drop=True)
    assert len(prosp) == 21, f"Expected 21 eligible prospective pairs, got {len(prosp)}"

    seqs, _ = load_fasta_and_cazymes()
    matrix = blosum62()

    # Load all required AFDB v6 structures once
    struct_geom = {}
    for acc in sorted(prosp["ref_uniprot"].unique()):
        _, cat_pos, _ = ANCHOR_SPECS[acc]
        cif_path = BRAIN / acc / f"AF-{acc}-F1-model_v6.cif"
        ref_seq, xyz, _ = structure(cif_path)
        centroids = [carboxyl_centroid(xyz[p], ref_seq[p - 1]) for p in cat_pos]
        geom = {
            p: min(float(np.linalg.norm(x - c)) for x in atoms.values() for c in centroids)
            for p, atoms in xyz.items()
        }
        struct_geom[acc] = (ref_seq, geom)

    probe_rows = []
    draw_rows = []
    for pair_idx, r in prosp.iterrows():
        pk = r["pair_key"]
        ca, cb = r["cid_a"], r["cid_b"]
        ref_cid, ref_acc = r["ref_cid"], r["ref_uniprot"]
        sa, sb = seqs[ca], seqs[cb]
        ref_idx = 0 if ref_cid == ca else 1
        ref_seq, geom = struct_geom[ref_acc]
        assert ref_seq == (sa, sb)[ref_idx]

        cols, _ = align(sa, sb, "blosum62", matrix)
        pocket = []
        far = []
        for col_idx, (p, q) in enumerate(cols, 1):
            if p and q and sa[p - 1] != sb[q - 1]:
                rpos = q if ref_idx == 1 else p
                d = geom[rpos]
                item = dict(col=col_idx, pos_a=p, pos_b=q, ref_pos=rpos, distance_A=d)
                if d <= 12.0:
                    pocket.append(item)
                elif d > 20.0:
                    far.append(item)

        assert len(pocket) == int(r["n_pkt_le12"]) and len(far) == int(r["n_far_gt20"])
        assert len(pocket) >= 1 and len(far) >= len(pocket)

        def add_probe(probe_name, rs, swapped=None):
            if swapped is None:
                out_a, out_b = swap(sa, sb, [(x["pos_a"], x["pos_b"]) for x in rs])
            else:
                out_a, out_b = swapped
            for side, seq_val in [("a", out_a), ("b", out_b)]:
                trunc = seq_val[:1020]
                sh = hashlib.sha256(trunc.encode("utf-8")).hexdigest()
                probe_rows.append(dict(
                    pair_idx=pair_idx, pair_key=pk, component=r["component"],
                    probe=probe_name, side=side, n_positions=len(rs),
                    seq_len=len(trunc), seq_sha256=sh, sequence=trunc,
                ))

        add_probe("wild_type", [], (sa, sb))
        add_probe("le12", pocket)
        add_probe("gt20", far)

        rng = np.random.default_rng(np.random.SeedSequence([SEED, pair_idx]))
        for rep in range(1, 21):
            idxs = sorted(rng.choice(len(far), len(pocket), replace=False))
            rs = [far[i] for i in idxs]
            pname = f"random_far_{rep:02d}"
            add_probe(pname, rs)
            draw_rows.append(dict(
                pair_idx=pair_idx, pair_key=pk, component=r["component"],
                replicate=rep, probe=pname, seed=SEED, seed_stream=pair_idx,
                n_pocket=len(pocket), n_far=len(far), n_drawn=len(rs),
                ref_positions="|".join(str(x["ref_pos"]) for x in rs),
                mean_distance_A=float(np.mean([x["distance_A"] for x in rs])),
            ))

    probe_df = pd.DataFrame(probe_rows)
    draw_df = pd.DataFrame(draw_rows)
    probe_df[["pair_idx", "pair_key", "component", "probe", "side", "n_positions", "seq_len", "seq_sha256"]].to_csv(
        SCRATCH / "prospective_probe_manifest.csv", index=False
    )
    draw_df.to_csv(SCRATCH / "prospective_random_draws.csv", index=False)

    uniq_df = probe_df[["seq_sha256", "seq_len", "sequence"]].drop_duplicates("seq_sha256")
    uniq_df = uniq_df.sort_values(["seq_len", "seq_sha256"]).reset_index(drop=True)
    print(f"Prepared {len(probe_df)} probes across {len(prosp)} pairs -> {len(uniq_df)} unique sequences (len {uniq_df['seq_len'].min()}..{uniq_df['seq_len'].max()})")
    return prosp, probe_df, draw_df, uniq_df


def encode_scale(scale, uniq_df, threads=8, batch_size=8, checkpoint_every=40, bench_only=False):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    model_id = MODEL_IDS[scale]
    snapshot = Path(snapshot_download(model_id, local_files_only=True))
    weights_sha = digest(snapshot / "model.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval()

    # Mandatory verification: padded batching vs unpadded single-sequence pass (<1e-5) on 3 varied-length sequences
    test_idxs = [0, len(uniq_df) // 2, len(uniq_df) - 1]
    test_seqs = [uniq_df.loc[i, "sequence"] for i in test_idxs]
    with torch.inference_mode():
        singles = []
        for s in test_seqs:
            tok = tokenizer(s, return_tensors="pt", add_special_tokens=True, truncation=False)
            assert tok["input_ids"].shape == (1, len(s) + 2)
            out = model(**tok).last_hidden_state[0]
            singles.append(out[1 : 1 + len(s)].float().mean(dim=0).cpu().numpy())
        btok = tokenizer(test_seqs, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
        bout = model(**btok).last_hidden_state
        max_diff = 0.0
        for bi, s in enumerate(test_seqs):
            vec = bout[bi, 1 : 1 + len(s)].float().mean(dim=0).cpu().numpy()
            max_diff = max(max_diff, float(np.abs(vec - singles[bi]).max()))
    assert max_diff < 1e-5, f"{scale} batched vs unpadded max_abs_diff={max_diff:.2e} >= 1e-5!"
    print(f"[{scale}] Batched vs unpadded verification passed (3 seqs, len {[len(s) for s in test_seqs]}): max_abs_diff = {max_diff:.2e}", flush=True)

    # Benchmark 8 sequences if requested
    if bench_only:
        sample_seqs = uniq_df.iloc[len(uniq_df) // 2 : len(uniq_df) // 2 + 8]["sequence"].tolist()
        t0 = time.perf_counter()
        with torch.inference_mode():
            btok = tokenizer(sample_seqs, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
            bout = model(**btok).last_hidden_state
            for bi, s in enumerate(sample_seqs):
                _ = bout[bi, 1 : 1 + len(s)].float().mean(dim=0).cpu().numpy()
        dt = time.perf_counter() - t0
        proj_min = (dt / 8.0) * len(uniq_df) / 60.0
        print(f"[{scale} BENCHMARK] 8 sequences in {dt:.2f}s -> projected {len(uniq_df)} unique seqs = {proj_min:.2f} min", flush=True)
        return None, proj_min

    npz_path = SCRATCH / f"prospective_{scale}_vectors.npz"
    known = {}
    if npz_path.exists():
        with np.load(npz_path) as z:
            if str(z["weights_sha256"]) == weights_sha:
                known = dict(zip(z["seq_sha256"].astype(str), z["vector"]))
        print(f"[{scale}] Loaded {len(known)} cached vectors from {npz_path.name}", flush=True)

    todo = uniq_df[~uniq_df["seq_sha256"].isin(known)].reset_index(drop=True)
    print(f"[{scale}] Encoding {len(todo)} remaining / {len(uniq_df)} unique sequences (batch_size={batch_size}, threads={threads})", flush=True)
    t0 = time.perf_counter()
    done_since_save = 0

    def save_ckpt():
        shs = sorted(known.keys())
        vecs = np.stack([known[k] for k in shs]).astype(np.float32)
        np.savez_compressed(npz_path, seq_sha256=np.array(shs), vector=vecs, weights_sha256=weights_sha)

    with torch.inference_mode():
        for start in range(0, len(todo), batch_size):
            batch = todo.iloc[start : start + batch_size]
            bseqs = batch["sequence"].tolist()
            bhashes = batch["seq_sha256"].tolist()
            btok = tokenizer(bseqs, return_tensors="pt", padding=True, add_special_tokens=True, truncation=False)
            bout = model(**btok).last_hidden_state
            for bi, (sh, s) in enumerate(zip(bhashes, bseqs)):
                vec = bout[bi, 1 : 1 + len(s)].float().mean(dim=0).cpu().numpy()
                assert np.isfinite(vec).all()
                known[sh] = vec
            done_since_save += len(batch)
            if done_since_save >= checkpoint_every or (start + batch_size) >= len(todo):
                save_ckpt()
                done_since_save = 0
                done_total = start + len(batch)
                elapsed = time.perf_counter() - t0
                rate = done_total / max(elapsed, 1e-6)
                eta = (len(todo) - done_total) / max(rate, 1e-6)
                print(f"  [{scale}] {done_total}/{len(todo)} encoded in {elapsed:.1f}s (ETA {eta:.1f}s)", flush=True)

    if len(todo) == 0 and not npz_path.exists():
        save_ckpt()
    return known, 0.0


def fit_head(x, y, w=None):
    scaler = StandardScaler().fit(x, sample_weight=w)
    clf = LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
    clf.fit(scaler.transform(x), y, sample_weight=w)
    assert clf.n_iter_.max() < 1000
    return lambda z: clf.decision_function(scaler.transform(np.atleast_2d(z)))


def score_prospective(prosp, probe_df, draw_df, vecs_by_scale):
    with np.load(LABELS) as z:
        ids = z["ids"].astype(str)
        y, labels, mask = z["Y"], z["labels"].astype(str), z["masks"][0].astype(bool)
    lookup = pd.Index(ids)

    with np.load(FOLD_FILES["joint"]) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        folds, groups = z["folds"], z["groups"]
    with np.load(PRIOR / "joint_oof.npz") as z, np.load(WORK / "esm_scales/joint_predictions.npz") as scales:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["folds"], folds)
        ref = {k: z[k] for k in ("labels", "mean", "mil_mix")}
        np.testing.assert_array_equal(scales["ids"], ids)
        np.testing.assert_array_equal(scales["folds"], folds)
        ref["mean150"] = scales["esm150m_lr"][:, pd.Index(scales["labels"]).get_indexer(ref["labels"])]

    jt = pd.read_csv(DATA / "joint_twins_all_86.csv")
    jt_sub = jt[jt["pair_key"].isin(set(prosp["pair_key"]))].copy()

    # Map (pair_key, probe, side) -> seq_sha256
    probe_hash = {(r.pair_key, r.probe, r.side): r.seq_sha256 for r in probe_df.itertuples(index=False)}
    probe_names = ["le12", "gt20"] + [f"random_far_{i:02d}" for i in range(1, 21)]

    endpoint_rows = []
    wt_checks = []
    for scale, vec_map in vecs_by_scale.items():
        with np.load(FROZEN / f"esm2_{scale}_protein_embeddings.npz") as p:
            keys = p["protein_id"].astype(str)
            proteins = p["vector"].astype(float)
        with np.load(FROZEN / f"esm2_{scale}_pul_embeddings.npz") as p:
            pul = p["pul_id"].astype(str)
            means = p["embedding"].astype(float)
        means = means[pd.Index(pul).get_indexer(ids)]
        parent = lookup.get_indexer([k.split("_", 1)[0] for k in keys])
        counts = np.bincount(parent, minlength=len(ids))
        p_index = pd.Index(keys)

        for r in prosp.itertuples(index=False):
            pk, comp = r.pair_key, r.component
            ca, cb = r.cid_a, r.cid_b
            prot = p_index.get_indexer([ca, cb])
            assert min(prot) >= 0, (pk, ca, cb)
            ii = parent[prot]
            assert list(counts[ii]) == [1, 1], (pk, counts[ii])

            wild = proteins[prot]
            recoded = np.stack([vec_map[probe_hash[(pk, "wild_type", s)]].astype(float) for s in ("a", "b")])
            for cid, rv, wv in zip((ca, cb), recoded, wild):
                max_abs = float(np.abs(rv - wv).max())
                assert max_abs < 1e-5, f"WT mismatch {scale} {cid}: {max_abs}"
                wt_checks.append(dict(pair_key=pk, scale=scale, cid=cid, max_abs=max_abs))

            f = int(folds[ii[0]])
            assert folds[ii[1]] == f, (pk, folds[ii])
            held = folds == f
            assert set(groups[held]).isdisjoint(groups[~held])

            # Probe vectors anchored to frozen WT exactly like score_probes.py
            pair_probes = {}
            for pname in probe_names:
                pv = np.stack([vec_map[probe_hash[(pk, pname, s)]].astype(float) for s in ("a", "b")]) - recoded + wild
                pair_probes[pname] = pv

            g_eps = jt_sub[jt_sub["pair_key"] == pk]
            for ep in g_eps.itertuples(index=False):
                label = ep.label
                sign = 1 if ep.record_positive == r.pul_a else -1
                j = list(labels).index(label)
                a_y, b_y = y[ii, j]
                assert (a_y, b_y) == ((1, 0) if sign == 1 else (0, 1)), (pk, label, a_y, b_y)

                tr = (~held) & mask[:, j]
                truth = y[tr, j]
                pp = tr[parent]

                heads = {f"mean_{scale}": fit_head(means[tr], truth)}
                if scale == "35m":
                    heads["mil_35m"] = fit_head(proteins[pp], y[parent[pp], j], 1.0 / counts[parent[pp]])

                for model_name, head in heads.items():
                    is_mean = model_name.startswith("mean_")
                    baseline = head(means[ii] if is_mean else wild)
                    ref_col = list(ref["labels"]).index(label)
                    if scale == "150m":
                        archived = ref["mean150"][ii, ref_col]
                    elif model_name == "mean_35m":
                        archived = ref["mean"][ii, ref_col]
                    else:
                        archived = ref["mil_mix"][ii, ref_col]
                    err = float(np.abs(archived - expit(baseline)).max())
                    assert err < 1e-8, f"Archived OOF mismatch {pk} {label} {model_name}: {err}"

                    full_in = means[ii] + (wild[::-1] - wild) if is_mean else wild[::-1]
                    full_out = head(full_in)
                    full_comp = sign * np.array([full_out[0] - baseline[0], baseline[1] - full_out[1]])
                    base_gap = float(sign * (baseline[0] - baseline[1]))

                    res_by_probe = {}
                    for pname, pvec in pair_probes.items():
                        x_in = means[ii] + (pvec - wild) if is_mean else pvec
                        logits = head(x_in)
                        comp_deltas = sign * np.array([logits[0] - baseline[0], baseline[1] - logits[1]])
                        res_by_probe[pname] = comp_deltas

                    for direction, which in [("reciprocal", [0, 1]), ("a_receiver", [0]), ("b_receiver", [1])]:
                        den = float(full_comp[which].sum())
                        assert abs(den) > 1e-10, (pk, label, model_name, direction, den)
                        pkt_delta = float(res_by_probe["le12"][which].sum())
                        far_delta = float(res_by_probe["gt20"][which].sum())
                        pkt_pct = 100.0 * pkt_delta / den
                        far_pct = 100.0 * far_delta / den
                        rand_pcts = np.array([100.0 * float(res_by_probe[f"random_far_{i:02d}"][which].sum()) / den for i in range(1, 21)])
                        rand_mean = float(rand_pcts.mean())
                        k_wins = float((pkt_pct > rand_pcts).sum() + 0.5 * (pkt_pct == rand_pcts).sum())
                        endpoint_rows.append(dict(
                            cohort="prospective", component=comp, pair_key=pk, cazy_family=r.cazy_family,
                            model=model_name, label=label, direction=direction,
                            n_pocket=int(r.n_pkt_le12), n_far=int(r.n_far_gt20),
                            base_gap=base_gap, full_swap_delta=den,
                            pocket_pct=pkt_pct, far_all_pct=far_pct,
                            random_mean_pct=rand_mean,
                            random_p025_pct=float(np.quantile(rand_pcts, 0.025)),
                            random_p975_pct=float(np.quantile(rand_pcts, 0.975)),
                            pocket_minus_random_mean_pct=pkt_pct - rand_mean,
                            k_wins_of_20=k_wins,
                            reverses_full_pocket=bool(base_gap * (base_gap + pkt_delta) < 0),
                            reverses_full_far=bool(base_gap * (base_gap + far_delta) < 0),
                        ))

    print(f"WT recoding check max_abs across {len(wt_checks)} checks = {max(x['max_abs'] for x in wt_checks):.2e}")
    ep_df = pd.DataFrame(endpoint_rows)
    return ep_df


def load_exploratory_summary():
    """Load untouched archived Exploratory 4-pair results separately from prospective."""
    elig = pd.read_csv(SOURCE / "prospective_3d_eligibility_log.csv")
    expl = elig[elig["cohort"] == "exploratory"].set_index("pair_key")

    sms = pd.read_csv(ST / "size_matched_random_summary.csv")
    sh = pd.read_csv(ST / "shell_swaps.csv")
    pair_map = {2: "PUL0004__PUL0041", 3: "PUL0466__PUL0594", 4: "PUL0195__PUL0531"}
    rows = []

    for pnum, pk in pair_map.items():
        sub = sms[(sms["pair"] == pnum) & (sms["direction"] == "reciprocal")]
        for r in sub.itertuples(index=False):
            # Re-derive exact k with 0.5 tie rule from archived size_matched_random_swaps.csv
            k_wins = float(20 - r.far_at_least_pocket + 0.5 * (r.far_at_least_pocket + r.far_at_most_pocket - 20))
            sh_far = sh[(sh["pair"] == pnum) & (sh["model"] == r.model) & (sh["label"] == r.label) &
                        (sh["direction"] == "reciprocal") & (sh["probe"] == "gt20")].iloc[0]
            rows.append(dict(
                cohort="exploratory", component=expl.loc[pk, "component"], pair_key=pk,
                cazy_family=expl.loc[pk, "cazy_family"], model=r.model, label=r.label,
                direction="reciprocal", n_pocket=int(r.n_pocket), n_far=int(r.n_far),
                base_gap=r.wild_gap, full_swap_delta=r.full_swap_delta,
                pocket_pct=r.pocket_pct, far_all_pct=sh_far.pct_of_full_swap,
                random_mean_pct=r.random_mean_pct, random_p025_pct=r.random_p025_pct,
                random_p975_pct=r.random_p975_pct,
                pocket_minus_random_mean_pct=r.pocket_minus_random_mean_pct,
                k_wins_of_20=k_wins,
                reverses_full_pocket=False, reverses_full_far=False,
            ))

    # Also add Exploratory Pair 1 (PUL0190__PUL0302, Comp_7, joint split, n_pkt=1 vs 52 single distal positions)
    p1_blk = pd.read_csv(ST / "pair1_block_swaps.csv").query("split=='joint' and direction=='reciprocal'")
    p1_sng = pd.read_csv(ST / "pair1_single_mutations.csv").query("split=='joint' and direction=='reciprocal'")
    for model_name in ("mean_35m", "mil_35m"):
        for label in p1_blk["label"].unique():
            pkt_row = p1_blk[(p1_blk["model"] == model_name) & (p1_blk["label"] == label) & (p1_blk["probe"] == "shell_le12")].iloc[0]
            far_row = p1_blk[(p1_blk["model"] == model_name) & (p1_blk["label"] == label) & (p1_blk["probe"] == "shell_gt20")].iloc[0]
            distal_s = p1_sng[(p1_sng["model"] == model_name) & (p1_sng["label"] == label) & (p1_sng["distance_A"] > 20.0)]["pct_of_full_swap"].to_numpy()
            assert len(distal_s) == 52
            pkt_pct = float(pkt_row.pct_of_full_swap)
            rand_mean = float(distal_s.mean())
            # Exact rank across all 52 exhaustive single distal sites, scaled to /20 equivalent
            k_equiv_20 = 20.0 * float((pkt_pct > distal_s).sum() + 0.5 * (pkt_pct == distal_s).sum()) / len(distal_s)
            rows.append(dict(
                cohort="exploratory", component="Comp_7", pair_key="PUL0190__PUL0302",
                cazy_family="GH51_1/2", model=model_name, label=label, direction="reciprocal",
                n_pocket=1, n_far=52, base_gap=float(pkt_row.gap_before), full_swap_delta=float(pkt_row.full_swap_delta),
                pocket_pct=pkt_pct, far_all_pct=float(far_row.pct_of_full_swap),
                random_mean_pct=rand_mean, random_p025_pct=float(np.quantile(distal_s, 0.025)),
                random_p975_pct=float(np.quantile(distal_s, 0.975)),
                pocket_minus_random_mean_pct=pkt_pct - rand_mean,
                k_wins_of_20=k_equiv_20,
                reverses_full_pocket=bool(pkt_row.reverses_ranking), reverses_full_far=bool(far_row.reverses_ranking),
            ))
    return pd.DataFrame(rows)


def apply_decision_rule(comp_df):
    rows = []
    for model_name, g in comp_df.groupby("model"):
        med_delta = float(g["pocket_minus_random_mean_pct"].median())
        n_comp = len(g)
        n_pkt_ge15 = int((g["k_wins_of_20"] >= 15.0).sum())
        n_dist_le5 = int((g["k_wins_of_20"] <= 5.0).sum())
        if med_delta > 0 and (n_pkt_ge15 / n_comp) > 0.5:
            verdict = "Pocket-preferential"
        elif med_delta < 0 and (n_dist_le5 / n_comp) > 0.5:
            verdict = "Distal-preferential"
        else:
            verdict = "Mixed / no consistent spatial preference"
        rows.append(dict(
            model=model_name, n_components=n_comp, median_comp_delta_pct=med_delta,
            n_comp_delta_gt0=int((g["pocket_minus_random_mean_pct"] > 0).sum()),
            n_comp_k_ge15=n_pkt_ge15, n_comp_k_le5=n_dist_le5, verdict=verdict,
        ))
    return pd.DataFrame(rows)


def aggregate_and_save(prosp_ep):
    expl_ep = load_exploratory_summary()
    all_ep = pd.concat([prosp_ep, expl_ep], ignore_index=True)
    all_ep.to_csv(SCRATCH / "prospective_3d_endpoints.csv", index=False)

    # Pair-level average across 1 or 2 endpoints per pair (separately by cohort and combined)
    rec = all_ep[all_ep["direction"] == "reciprocal"].copy()
    pairs_df = rec.groupby(["cohort", "component", "pair_key", "cazy_family", "model"], as_index=False).agg(
        n_endpoints=("label", "count"),
        n_pocket=("n_pocket", "first"),
        n_far=("n_far", "first"),
        pocket_pct=("pocket_pct", "mean"),
        far_all_pct=("far_all_pct", "mean"),
        random_mean_pct=("random_mean_pct", "mean"),
        pocket_minus_random_mean_pct=("pocket_minus_random_mean_pct", "mean"),
        k_wins_of_20=("k_wins_of_20", "mean"),
    )
    pairs_df.to_csv(SCRATCH / "prospective_3d_pairs.csv", index=False)

    # Independent connected-component-level summaries:
    # (A) Prospective Validation Cohort separately, (B) Exploratory separately, (C) Combined Exhaustive Cohort
    comp_parts = []
    for scope, sub in [
        ("prospective_only", pairs_df[pairs_df["cohort"] == "prospective"]),
        ("exploratory_only", pairs_df[pairs_df["cohort"] == "exploratory"]),
        ("combined_exhaustive", pairs_df),
    ]:
        cg = sub.groupby(["component", "model"], as_index=False).agg(
            n_pairs=("pair_key", "nunique"),
            cazy_families=("cazy_family", lambda s: ",".join(sorted(set(s)))),
            pocket_pct=("pocket_pct", "mean"),
            far_all_pct=("far_all_pct", "mean"),
            random_mean_pct=("random_mean_pct", "mean"),
            pocket_minus_random_mean_pct=("pocket_minus_random_mean_pct", "mean"),
            k_wins_of_20=("k_wins_of_20", "mean"),
        )
        cg.insert(0, "scope", scope)
        comp_parts.append(cg)
    comp_df = pd.concat(comp_parts, ignore_index=True)
    comp_df.to_csv(SCRATCH / "prospective_3d_components.csv", index=False)

    print("\n=== PROSPECTIVE VALIDATION COHORT: PAIR-LEVEL (MEAN_35M, RECIPROCAL) ===")
    p35 = pairs_df[(pairs_df["cohort"] == "prospective") & (pairs_df["model"] == "mean_35m")].sort_values(["component", "pair_key"])
    for r in p35.itertuples(index=False):
        print(f"  {r.component} | {r.pair_key:16s} | {r.cazy_family:4s} | n_pkt={r.n_pocket:2d} | pkt={r.pocket_pct:6.1f}% vs rand={r.random_mean_pct:6.1f}% (Delta={r.pocket_minus_random_mean_pct:+6.1f} pp, k={r.k_wins_of_20:4.1f}/20) | far_all={r.far_all_pct:6.1f}%")

    for scope in ("prospective_only", "combined_exhaustive", "exploratory_only"):
        print(f"\n=== COMPONENT-LEVEL SUMMARY ({scope.upper()}) ===")
        sub_c = comp_df[comp_df["scope"] == scope]
        for model_name in sorted(sub_c["model"].unique()):
            print(f"  -- Model: {model_name} --")
            for r in sub_c[sub_c["model"] == model_name].sort_values("component").itertuples(index=False):
                print(f"    {r.component:6s} (pairs={r.n_pairs}, {r.cazy_families:8s}): pkt={r.pocket_pct:6.1f}%, rand={r.random_mean_pct:6.1f}%, Delta={r.pocket_minus_random_mean_pct:+6.1f} pp, k={r.k_wins_of_20:4.1f}/20")
        dec = apply_decision_rule(sub_c)
        print(f"  >> DECISION RULE ({scope}):")
        for r in dec.itertuples(index=False):
            print(f"     {r.model:8s}: N_comp={r.n_components}, median_Delta={r.median_comp_delta_pct:+6.2f} pp, comp(Delta>0)={r.n_comp_delta_gt0}/{r.n_components}, comp(k>=15)={r.n_comp_k_ge15}/{r.n_components}, comp(k<=5)={r.n_comp_k_le5}/{r.n_components} => {r.verdict}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-150m", action="store_true")
    parser.add_argument("--bench-150m-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    prosp, probe_df, draw_df, uniq_df = build_prospective_probes()
    if args.bench_150m_only:
        _, proj = encode_scale("150m", uniq_df, threads=args.threads, batch_size=args.batch_size, bench_only=True)
        return

    with threadpool_limits(limits=1):
        vecs = {}
        vecs["35m"], _ = encode_scale("35m", uniq_df, threads=args.threads, batch_size=args.batch_size)
        if not args.skip_150m:
            _, proj_min = encode_scale("150m", uniq_df, threads=args.threads, batch_size=args.batch_size, bench_only=True)
            if proj_min > 20.0:
                print(f"[WARNING] Projected 150M runtime {proj_min:.2f} min > 20.0 min limit! Scoring 35M now and pausing before 150M.", flush=True)
            else:
                vecs["150m"], _ = encode_scale("150m", uniq_df, threads=args.threads, batch_size=args.batch_size)

        prosp_ep = score_prospective(prosp, probe_df, draw_df, vecs)
        aggregate_and_save(prosp_ep)


if __name__ == "__main__":
    main()
