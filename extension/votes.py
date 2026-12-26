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
fmap = pd.read_csv(SCRATCH / "fam-substrate-mapping.tsv", sep="\t")
fmap.columns = [c.strip() for c in fmap.columns]
print("Official fam-substrate-mapping high-level tokens:", sorted(fmap["Substrate_high_level"].dropna().astype(str).str.strip().unique().tolist()))

# Official dbCAN3 mapping: (Family, EC_Number) -> set of Substrate_high_level (also fallback for CBM where EC_Number is NaN -> Family)
fam_ec_to_sub = defaultdict(set)
cbm_to_sub = defaultdict(set)
for r in fmap.itertuples(index=False):
    sub_raw = str(r.Substrate_high_level).strip()
    fam = str(r.Family).strip()
    ec_raw = "" if pd.isna(r.EC_Number) else str(r.EC_Number).strip()
    for s_tok in re.split(r"[,;/|]", sub_raw):
        s_tok = s_tok.strip().lower()
        if not s_tok or s_tok == "nan":
            continue
        if not ec_raw:
            cbm_to_sub[fam].add(s_tok)
        else:
            for ec in re.split(r"[,;/|\s]+", ec_raw):
                ec = ec.strip()
                if ec:
                    fam_ec_to_sub[(fam, ec)].add(s_tok)

# Map dbCAN high-level substrate names to our 13 standardized dbCAN-PUL labels
LABEL_NORM = {
    "alginate": "alginate",
    "arabinan": "arabinan",
    "beta-glucan": "beta-glucan",
    "cellobiose": "cellobiose",
    "chitin": "chitin",
    "fructan": "fructan",
    "galactomannan": "galactomannan",
    "glycosaminoglycan": "glycosaminoglycan",
    "host glycan": "host glycan",
    "human milk oligosaccharide": "human milk oligosaccharide",
    "human milk polysaccharide": "human milk oligosaccharide",
    "milk oligosaccharide": "human milk oligosaccharide",
    "pectin": "pectin",
    "starch": "starch",
    "xylan": "xylan",
}
# Check exact correspondence
unmapped = set()
for vals in list(fam_ec_to_sub.values()) + list(cbm_to_sub.values()):
    for v in vals:
        if v not in LABEL_NORM:
            unmapped.add(v)
print("Other high-level tokens in fam-substrate-mapping:", sorted(unmapped))

hits = pd.read_csv(S8 / "DBCAN_SUB_HMM_HITS.csv")
# Official dbCAN-sub per-protein rule: best hit per protein (lowest evalue, evalue <= 1e-15 or 1e-5, coverage >= 0.35)
hits_valid = hits[(hits["evalue"] <= 1e-15) & (hits["coverage"] >= 0.35)].sort_values(["protein_id", "evalue", "score"], ascending=[True, True, False])
best_hit = hits_valid.drop_duplicates("protein_id", keep="first")
print(f"Proteins with official dbCAN-sub hit (E<=1e-15, cov>=0.35): {len(best_hit)} / 1359")

j = np.load(MIL_DIR / "joint_scores.npz", allow_pickle=False)
ids = [str(x) for x in j["ids"]]
labels = [str(x) for x in j["labels"]]
Y = np.load(MIL_DIR/"frozen_inputs.npz")["Y"]
ix = {p: i for i, p in enumerate(ids)}
lab_ix = {l: i for i, l in enumerate(labels)}

# Parse model string: e.g. GH51_e12.hmm|GH51:120|3.2.1.55:45|...
ec_pat = re.compile(r"^\d+\.\d+\.\d+\.(?:\d+|-)$")
vote_mat = np.zeros((len(ids), len(labels)))
pul_prot_cnt = Counter()
with np.load(str(_LEGACY / 'PUL-GitHub/data/replay/frozen_inputs.npz')) as fi:
    for p_i in fi["parent"]:
        pul_prot_cnt[ids[int(p_i)]] += 1

mapped_prots = 0
for r in best_hit.itertuples(index=False):
    pul_id = str(r.protein_id).split("_")[0]
    if pul_id not in ix:
        continue
    parts = str(r.model).split("|")
    base_fam = str(r.family).strip()
    fams_in_model = [base_fam]
    ecs_in_model = []
    for seg in parts[1:]:
        tok = seg.split(":")[0].strip()
        if ec_pat.match(tok):
            ecs_in_model.append(tok)
        elif re.match(r"^(GH|PL|CE|CBM|AA|GT)\d+", tok):
            fams_in_model.append(tok.split("_")[0])
    subs = set()
    for fm in set(fams_in_model):
        subs |= cbm_to_sub.get(fm, set())
        for ec in ecs_in_model:
            subs |= fam_ec_to_sub.get((fm, ec), set())
    mapped_labs = set()
    for s in subs:
        if s in LABEL_NORM:
            mapped_labs.add(LABEL_NORM[s])
        else:
            # check substring e.g. chondroitin/heparin/hyaluronan -> glycosaminoglycan if needed
            for k_sub, v_lab in [("heparin", "glycosaminoglycan"), ("chondroitin", "glycosaminoglycan"), ("hyaluron", "glycosaminoglycan"), ("mucin", "host glycan")]:
                if k_sub in s:
                    mapped_labs.add(v_lab)
    if mapped_labs:
        mapped_prots += 1
        for lb in mapped_labs:
            if lb in lab_ix:
                vote_mat[ix[pul_id], lab_ix[lb]] += 1.0

frac_mat = np.array([vote_mat[i] / max(pul_prot_cnt[ids[i]], 1) for i in range(len(ids))])
print(f"Proteins mapped to >=1 of 13 substrates via official (Family, EC) dbCAN-sub rule: {mapped_prots} / 1359")

for vname, mat in [("Official dbCAN3 dbCAN-sub (vote count)", vote_mat), ("Official dbCAN3 dbCAN-sub (vote fraction)", frac_mat)]:
    ap = average_precision_score(Y, mat, average="macro")
    roc = roc_auc_score(Y, mat, average="macro")
    s_mask = Y.sum(axis=1) == 1
    order = np.argsort(-mat[s_mask], axis=1, kind="mergesort")
    yt = np.argmax(Y[s_mask], axis=1)
    top1_strict = np.mean([(mat[s_mask][k, yt[k]] > 0) and (yt[k] == order[k, 0]) for k in range(len(yt))])
    print(f"\n=== {vname} ===")
    print(f"  421 PULs (13 classes): Macro AP = {ap:.4f}, Macro AUROC = {roc:.4f}, 289-PUL strict Top-1 = {top1_strict*100:.1f}%")
    jt = pd.read_csv(ST_DIR / "joint_twins_all_86.csv")
    for tier, sub_df in [
        ("Joint all 86 twins", jt),
        ("Joint exact-subfamily 80 twins", jt[jt["same_subfamily_counts"]]),
        ("Joint clean exact-subfamily 34 twins", jt[jt["clean_strict"] & jt["same_subfamily_counts"]]),
    ]:
        w, t, l = 0, 0, 0
        for r in sub_df.itertuples(index=False):
            ji = lab_ix[r.label]
            pos_p = r.pul_a if Y[ix[r.pul_a], ji] == 1 else r.pul_b
            neg_p = r.pul_b if pos_p == r.pul_a else r.pul_a
            sa, sb = mat[ix[pos_p], ji], mat[ix[neg_p], ji]
            if abs(sa - sb) <= 1e-12: t += 1
            elif sa > sb: w += 1
            else: l += 1
        print(f"  {tier:38s}: wins={w}/{len(sub_df)} ({w/len(sub_df)*100:.1f}%), ties={t}, losses={l}")
