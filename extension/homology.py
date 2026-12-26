# Adapted from PUL-GitHub/experiments/upstream_controls. Local frozen scores only.
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
import re
import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score, roc_auc_score
_LEGACY = Path(__file__).resolve().parents[1]
SCRATCH = S8 = _LEGACY/'inputs/dbcan'
MIL_DIR = _LEGACY/'PUL-GitHub/data/replay'
ST_DIR = _LEGACY/'PUL-GitHub/data/dual'
RES_PATH = S8/'res.tsv'
df = pd.read_csv(RES_PATH, sep="\t", header=None, names=["q", "t", "pident", "alnlen", "qlen", "tlen"])
# Note pident in MMseqs2 may be 0..1 or 0..100 (row 0 was 100.0, row 1 was 97.9? Or wait let's check max/min!)
print("pident min/max/median:", df["pident"].min(), df["pident"].max(), df["pident"].median())
if df["pident"].max() <= 1.0001:
    df["pident"] = df["pident"] * 100.0
df["qcov"] = df["alnlen"] / df["qlen"].clip(lower=1)
df["tcov"] = df["alnlen"] / df["tlen"].clip(lower=1)
df["pul_q"] = df["q"].str.split("|").str[0]
df["pul_t"] = df["t"].str.split("|").str[0]

j = np.load(MIL_DIR / "joint_scores.npz", allow_pickle=False)
g = np.load(MIL_DIR / "genus_scores.npz", allow_pickle=False)
ids = list(j["ids"])
ix = {p: i for i, p in enumerate(ids)}
folds = j["folds"]
Y = np.load(MIL_DIR/"frozen_inputs.npz")["Y"]
labels = list(j["labels"])
lab_ix = {l: i for i, l in enumerate(labels)}

df_in = df[df["pul_q"].isin(ix) & df["pul_t"].isin(ix) & (df["pul_q"] != df["pul_t"])].copy()

# 1. Exact 50% id / 50% cov + genus component structure
edges50 = []
for gg in np.unique(g["groups"]):
    rows = np.flatnonzero(g["groups"] == gg)
    edges50.extend((int(rows[0]), int(i)) for i in rows[1:])
hh50 = df_in[(df_in["pident"] >= 50.0) & (df_in["qcov"] >= 0.5) & (df_in["tcov"] >= 0.5) & (df_in["alnlen"] >= 50)]
for r in hh50[["pul_q", "pul_t"]].drop_duplicates().itertuples(index=False):
    edges50.append((ix[r.pul_q], ix[r.pul_t]))
rr, cc = zip(*edges50)
n50, grp50 = connected_components(coo_matrix((np.ones(len(edges50)), (rr, cc)), shape=(len(ids), len(ids))), directed=False)
_, cnt50 = np.unique(grp50, return_counts=True)
print(f"\n=== 1. FULL MMSEQS2 50% ID / 50% COV GRAPH ===")
print(f"n_components={n50}, top 5 component sizes={sorted([int(x) for x in cnt50], reverse=True)[:5]} (largest = {cnt50.max()/421*100:.1f}% of cohort!)")

# 2. Best-hit MMseqs2 homology transfer from held-out training folds on Joint Twins!
df_in["fold_q"] = df_in["pul_q"].map(lambda p: folds[ix[p]])
df_in["fold_t"] = df_in["pul_t"].map(lambda p: folds[ix[p]])
cross = df_in[df_in["fold_q"] != df_in["fold_t"]].copy()
cross["sim"] = (cross["pident"] / 100.0) * np.minimum(cross["qcov"], cross["tcov"])

# Three variants of sequence-alignment homology baseline (all strictly from training folds):
# V1 (Top-1 PUL Best-Hit Transfer, dbCAN-seq style): find training PUL with max protein alignment sim; transfer its binary label weighted by sim
best_pul = cross.sort_values("sim", ascending=False).groupby("pul_q").first()
# V2 (Per-protein Best-Hit Average, protein-level homology voting): for each query protein, take its #1 training protein hit's PUL label * sim, averaged over query PUL's proteins
best_prot = cross.sort_values("sim", ascending=False).groupby(["pul_q", "q"]).first().reset_index()
# V3 (Class-specific Nearest Positive Neighbor): for substrate j, max sim to ANY training PUL carrying label j=1
pos_sim = np.zeros((len(ids), len(labels)))
for r in cross.itertuples(index=False):
    qi, ti, s = ix[r.pul_q], ix[r.pul_t], float(r.sim)
    for j_idx in np.flatnonzero(Y[ti] == 1):
        if s > pos_sim[qi, j_idx]:
            pos_sim[qi, j_idx] = s

prot_vote = np.zeros((len(ids), len(labels)))
# count modeled proteins per PUL
prot_counts = Counter()
with np.load(str(_LEGACY / 'PUL-GitHub/data/replay/frozen_inputs.npz')) as fi:
    for p_idx in fi["parent"]:
        prot_counts[ids[int(p_idx)]] += 1
for r in best_prot.itertuples(index=False):
    qi, ti, s = ix[r.pul_q], ix[r.pul_t], float(r.sim)
    m_cnt = max(prot_counts[r.pul_q], 1)
    prot_vote[qi] += (s * Y[ti]) / m_cnt

best_pul_mat = np.zeros((len(ids), len(labels)))
for pq, row in best_pul.iterrows():
    best_pul_mat[ix[pq]] = float(row["sim"]) * Y[ix[row["pul_t"]]]

tw = pd.read_csv(str(_LEGACY / 'PUL-GitHub/data/replay/joint_twins.csv'))
jt = pd.read_csv(ST_DIR / "joint_twins_all_86.csv")

print("\n=== 2. FULL MMSEQS2 (-e 1e-3) HOMOLOGY TRANSFER ON JOINT TWINS ===")
for tier_name, mask_bool in [
    ("All 86 joint comparisons", np.ones(len(jt), dtype=bool)),
    ("Subfamily-count identical (80)", jt["same_subfamily_counts"].to_numpy()),
    ("Clean strict post-hoc (36)", jt["clean_strict"].to_numpy()),
    ("Clean exact-subfamily (34)", (jt["clean_strict"] & jt["same_subfamily_counts"]).to_numpy()),
]:
    sub_jt = jt[mask_bool]
    sub_tw = tw[mask_bool]
    n = len(sub_jt)
    print(f"\n[{tier_name}] (n={n}): ESM-2 35M wins={int((sub_tw['mean_35m']==1).sum())}/{n} ({(sub_tw['mean_35m']==1).mean()*100:.1f}%)")
    for bname, mat in [
        ("V1 Best-Hit PUL Transfer", best_pul_mat),
        ("V2 Per-Protein Best-Hit Vote", prot_vote),
        ("V3 Nearest-Positive Sim", pos_sim),
    ]:
        wins, ties, losses = 0, 0, 0
        win_vec = []
        for idx_r, r in enumerate(sub_jt.itertuples(index=False)):
            j_idx = lab_ix[r.label]
            pos_p = r.pul_a if Y[ix[r.pul_a], j_idx] == 1 else r.pul_b
            neg_p = r.pul_b if pos_p == r.pul_a else r.pul_a
            sa, sb = mat[ix[pos_p], j_idx], mat[ix[neg_p], j_idx]
            if abs(sa - sb) <= 1e-12:
                ties += 1; win_vec.append(0.5)
            elif sa > sb:
                wins += 1; win_vec.append(1.0)
            else:
                losses += 1; win_vec.append(0.0)
        # Component sign-flip test: ESM-2 35M strict win (1/0/0.5 -> strict win indicator? Note reproduce_paper uses mean_35m - baseline)
        parent = {x: x for x in set(sub_tw.group_a) | set(sub_tw.group_b)}
        def root(x):
            while parent[x] != x: x = parent[x]
            return x
        for a, b in zip(sub_tw.group_a, sub_tw.group_b): parent[root(a)] = root(b)
        totals = defaultdict(float)
        strict_win_ind = [1.0 if x == 1.0 else 0.0 for x in win_vec]
        esm_strict = (sub_tw["mean_35m"] == 1.0).astype(float).to_numpy()
        for k_i, r_tw in enumerate(sub_tw.itertuples(index=False)):
            totals[root(r_tw.group_a)] += esm_strict[k_i] - strict_win_ind[k_i]
        eff = list(totals.values())
        obs = abs(sum(eff))
        tail = sum(abs(sum(s * d for s, d in zip(signs, eff))) >= obs - 1e-12 for signs in product((-1, 1), repeat=len(eff)))
        pval = tail / (2 ** len(eff))
        print(f"  {bname:28s}: strict wins={wins}/{n} ({wins/n*100:.1f}%), ties={ties}, losses={losses} | ESM vs Homology comp P={pval:.4f} (n_comp={len(eff)})")
