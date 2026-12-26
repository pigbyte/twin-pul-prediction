"""Step 2.3: Strict pre-registered eligibility audit for all 29 universe pairs."""
import json
import re
import sys
from pathlib import Path
from study_paths import ROOT, DATA, SCAN42, SOURCE, SCRATCH, BRAIN, ST, FROZEN_NPZ, YOU

import numpy as np
import pandas as pd


sys.path.insert(0, str(ROOT / "audits/structural"))
from structure_and_align import align, blosum62, structure  # noqa: E402
from audit_inputs import digest, FASTA as FAA  # noqa: E402


def load_fasta_and_cazymes():
    seqs = {}
    pul_to_cids = {}
    cur = None
    with open(FAA, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith(">"):
                parts = ln[1:].strip().split(":")
                cid = parts[0]
                if len(parts) >= 6 and parts[5] == "CAZyme":
                    pul_to_cids.setdefault(parts[1], []).append(cid)
                cur = cid
                seqs[cur] = []
            elif cur:
                seqs[cur].append(ln.strip())
    return {k: "".join(v).upper().rstrip("*") for k, v in seqs.items()}, pul_to_cids


# Mechanism-specific catalytic anchor definitions per downloaded AFDB accession.
# External annotations come strictly from UniProtKB Active site / Binding site + curated CAZy/M-CSA motif rules.
ANCHOR_SPECS = {
    # Exploratory 4
    "Q8AAU6": ("GH51", [377, 463], "UniProt ACT_SITE Proton donor E377 + Nucleophile E463"),
    "Q48409": ("GH1", [172, 361], "UniProt ACT_SITE Proton donor E172 + Nucleophile E361"),
    "P94531": ("GH51", [173, 292], "UniProt ACT_SITE Proton donor E173 + Nucleophile E292"),
    "Q97M15": ("GH1", [163, 374], "UniProt ACT_SITE Proton donor E163 + Nucleophile E374"),
    # Prospective GH1 (both Active sites in UniProt)
    "B1VW56": ("GH1", [180, 388], "UniProt ACT_SITE Proton donor E180 + Nucleophile E388"),
    "G1U9V0": ("GH1", [160, 375], "UniProt ACT_SITE Proton donor E160 + Nucleophile E375"),
    # Prospective GH1 (UniProt Nucleophile ACT_SITE + conserved TFNE acid/base motif verified by <7A cleft geometry)
    "A2RIF0": ("GH1", [175, 376], "UniProt ACT_SITE Nucleophile E376 + conserved TFNE Proton donor E175"),
    "Q8DR89": ("GH1", [176, 375], "UniProt ACT_SITE Nucleophile E375 + conserved TFNE Proton donor E176"),
    "A0A0H2ZM73": ("GH1", [176, 375], "UniProt ACT_SITE Nucleophile E375 + conserved TFNE Proton donor E176"),
    "Q5E796": ("GH1", [163, 374], "UniProt ACT_SITE Nucleophile E374 + conserved TFNE Proton donor E163"),
    # Prospective GH18 (DxDxE catalytic middle Asp + UniProt ACT_SITE Proton donor Glu; D159 excluded as structural scaffold per DxDxE rule vs middle stabilizer D+donor E)
    # Wait: let's check both (middle Asp, Glu) AND verify geometry in DxDxE!
    "Q8A889": ("GH18", [161, 163], "GH18 DxDxE catalytic stabilizer D161 + UniProt ACT_SITE Proton donor E163 (PDB 8U46)"),
    "Q8A1B3": ("GH18", [192, 194], "GH18 DxDxE catalytic stabilizer D192 + UniProt ACT_SITE Proton donor E194"),
    "Q89YM2": ("GH18", [174, 176], "GH18 DxDxE catalytic stabilizer D174 + UniProt ACT_SITE Proton donor E176"),
    # Prospective GH32 (Full catalytic triad)
    "P40714": ("GH32", [39, 161, 215], "GH32 triad: UniProt ACT_SITE Nucleophile D39 (NDPNG) + M-CSA stabilizer D161 (RDP) + UniProt BIND E215 (WECP)"),
}


def carboxyl_centroid(res_atoms, aa):
    if aa == "E":
        atoms = ("CD", "OE1", "OE2")
    elif aa == "D":
        atoms = ("CG", "OD1", "OD2")
    else:
        raise ValueError(f"Unexpected catalytic residue {aa}")
    return np.mean([res_atoms[a] for a in atoms], axis=0)


def connected_components(pairs_df):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    for r in pairs_df.itertuples(index=False):
        union(r.pul_a, r.pul_b)
    comps = {}
    for r in pairs_df.itertuples(index=False):
        root = find(r.pul_a)
        comps.setdefault(root, set()).add(r.pair_key)
    ordered = sorted(comps.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    pair_to_comp = {}
    for idx, (_, pks) in enumerate(ordered, 1):
        for pk in pks:
            pair_to_comp[pk] = f"Comp_{idx}"
    return pair_to_comp


def main():
    seqs, pul_to_cids = load_fasta_and_cazymes()
    mp = json.loads((SOURCE / "uniprot_30_mapping.json").read_text(encoding="utf-8"))
    jt = pd.read_csv(DATA / "joint_twins_all_86.csv")

    elig_rows = []
    for pk, g in jt[jt["same_subfamily_counts"]].groupby("pair_key"):
        if int(g["mean_35m"].sum()) == len(g):
            r0 = g.iloc[0]
            elig_rows.append(dict(
                pair_key=pk,
                pul_a=r0["pul_a"],
                pul_b=r0["pul_b"],
                cazy_a=r0["cazy_a"],
                cazy_b=r0["cazy_b"],
                n_endpoints=len(g),
                labels="|".join(sorted(g["label"].tolist())),
            ))
    uni_df = pd.DataFrame(elig_rows).sort_values("pair_key").reset_index(drop=True)
    assert len(uni_df) == 29, f"Expected 29 universe pairs, got {len(uni_df)}"
    pair_to_comp = connected_components(uni_df)
    uni_df["component"] = uni_df["pair_key"].map(pair_to_comp)

    print(f"Universe: {len(uni_df)} pairs, {uni_df['component'].nunique()} components, {uni_df['n_endpoints'].sum()} endpoints")
    for comp, gc in uni_df.groupby("component"):
        print(f"  {comp}: {len(gc)} pairs ({gc['cazy_a'].iloc[0]}) -> {list(gc['pair_key'])}")

    # Validate all 14 structures & geometry
    struct_cache = {}
    print("\n=== STRUCTURAL & CATALYTIC GEOMETRY VALIDATION (14 AFDB v6 CIFs) ===")
    for acc, (fam, cat_pos, anchor_src) in sorted(ANCHOR_SPECS.items()):
        cif_path = BRAIN / acc / f"AF-{acc}-F1-model_v6.cif"
        meta_path = BRAIN / acc / f"AF-{acc}-F1-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ref_seq, xyz, conf = structure(cif_path)
        assert ref_seq == meta["uniprotSequence"], f"CIF vs AFDB metadata seq mismatch for {acc}"
        aas = [ref_seq[p - 1] for p in cat_pos]
        plddts = [conf[p] for p in cat_pos]
        centroids = [carboxyl_centroid(xyz[p], aa) for p, aa in zip(cat_pos, aas)]
        # Pairwise centroid distances
        cdists = []
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                cdists.append(float(np.linalg.norm(centroids[i] - centroids[j])))
        # Check GH1 alternative NE motifs to verify uniqueness of selected acid/base
        alt_msg = ""
        if fam == "GH1":
            nuc_c = centroids[1]
            ne_hits = [m.start() + 3 for m in re.finditer(r"[A-Z]NE[A-Z]", ref_seq)]
            ne_dists = [(pos, ref_seq[pos - 3 : pos + 3], float(np.linalg.norm(carboxyl_centroid(xyz[pos], "E") - nuc_c))) for pos in ne_hits if pos in xyz]
            alt_msg = f" | All NE->Nuc dists: {[(p, mot, round(d, 2)) for p, mot, d in ne_dists]}"
        if fam == "GH18":
            # Also confirm preceding D (D159/D190/D172) distance
            d1 = cat_pos[0] - 2
            assert ref_seq[d1 - 1] == "D"
            d1_c = carboxyl_centroid(xyz[d1], "D")
            alt_msg = f" | D(n-2)={d1}(pLDDT={conf[d1]:.2f})->D={np.linalg.norm(d1_c - centroids[0]):.2f}A, ->E={np.linalg.norm(d1_c - centroids[1]):.2f}A"
        min_plddt = min(plddts)
        print(
            f"{acc:10s} | {fam:4s} | rev={meta['isUniProtReviewed']} | L={len(ref_seq)} | anchors={list(zip(cat_pos, aas))} | "
            f"pLDDTs={[round(x, 2) for x in plddts]} (min={min_plddt:.2f}) | cleft_dists={[round(d, 2) for d in cdists]}{alt_msg}"
        )
        struct_cache[acc] = dict(
            acc=acc,
            fam=fam,
            reviewed=bool(meta["isUniProtReviewed"]),
            ref_seq=ref_seq,
            xyz=xyz,
            conf=conf,
            cat_pos=cat_pos,
            centroids=centroids,
            plddts=plddts,
            min_plddt=min_plddt,
            anchor_src=anchor_src,
            cif_path=str(cif_path),
            cif_sha256=digest(cif_path),
        )

    matrix = blosum62()
    orig4 = {"PUL0190__PUL0302", "PUL0004__PUL0041", "PUL0466__PUL0594", "PUL0195__PUL0531"}
    log_rows = []

    print("\n=== PAIR-BY-PAIR ELIGIBILITY AUDIT (N=29) ===")
    for r in uni_df.itertuples(index=False):
        pk, comp, pa, pb = r.pair_key, r.component, r.pul_a, r.pul_b
        cohort = "exploratory" if pk in orig4 else "prospective"

        if pk == "PUL0190__PUL0302":
            ca, cb = "PUL0190_14", "PUL0302_21"
        else:
            assert len(pul_to_cids[pa]) == 1 and len(pul_to_cids[pb]) == 1, (pk, pul_to_cids[pa], pul_to_cids[pb])
            ca, cb = pul_to_cids[pa][0], pul_to_cids[pb][0]

        sa, sb = seqs[ca], seqs[cb]

        def eval_side(cid, seq, pul):
            if cid == "PUL0190_14" or cid == "PUL0302_21":
                if cid == "PUL0190_14":
                    return None
                info = struct_cache["Q8AAU6"]
                return (info["reviewed"], 2, float(np.mean(info["plddts"])), pul, "Q8AAU6", cid, seq)
            hits = mp[cid]["hits"]
            cands = []
            for h in hits:
                ua = h["acc"]
                n_as = sum(1 for a in h["acts"] if a["type"] == "Active site")
                if ua in struct_cache:
                    st = struct_cache[ua]
                    if st["ref_seq"] == seq and st["min_plddt"] >= 90.0:
                        cands.append((st["reviewed"], n_as, float(np.mean(st["plddts"])), pul, ua, cid, seq))
            return max(cands) if cands else None

        ca_cand = eval_side(ca, sa, pa)
        cb_cand = eval_side(cb, sb, pb)

        # Deterministic selection: Swiss-Prot > Active site count > mean cat pLDDT > lexicographic PUL (reversed for tiebreak so smaller PUL wins if tied)
        best = None
        if ca_cand and cb_cand:
            key_a = (ca_cand[0], ca_cand[1], ca_cand[2], ca_cand[3] < cb_cand[3])
            key_b = (cb_cand[0], cb_cand[1], cb_cand[2], cb_cand[3] < ca_cand[3])
            best = ca_cand if key_a >= key_b else cb_cand
        elif ca_cand or cb_cand:
            best = ca_cand or cb_cand

        if best is None:
            # Determine exact failure reason
            ha = [h["acc"] for h in mp[ca]["hits"]] if ca in mp else []
            hb = [h["acc"] for h in mp[cb]["hits"]] if cb in mp else []
            reason = f"No 100%-exact UniProtKB/AFDB structure match (UniProt hits A={ha}, B={hb})"
            log_rows.append(dict(
                pair_key=pk, component=comp, cohort=cohort, cazy_family=r.cazy_a,
                pul_a=pa, pul_b=pb, cid_a=ca, cid_b=cb, eligible=False,
                exclusion_reason=reason, ref_pul=None, ref_cid=None, ref_uniprot=None,
                anchor_residues=None, anchor_min_plddt=np.nan, anchor_source=None,
                len_a=len(sa), len_b=len(sb), n_aligned_subs=np.nan, n_pkt_le12=np.nan,
                n_mid_12_20=np.nan, n_far_gt20=np.nan, n_indels=np.nan, labels=r.labels,
            ))
            print(f"  [EXCLUDE] {cohort:11s} | {comp:6s} | {pk} | {reason}")
            continue

        _, _, _, ref_pul, ref_acc, ref_cid, ref_seq_check = best
        ref_idx = 0 if ref_cid == ca else 1
        st = struct_cache[ref_acc]
        assert st["ref_seq"] == (sa, sb)[ref_idx]

        # Global BLOSUM62 alignment identical to structure_and_align.py
        geom = {
            p: min(float(np.linalg.norm(x - c)) for x in atoms.values() for c in st["centroids"])
            for p, atoms in st["xyz"].items()
        }
        cols, aln_score = align(sa, sb, "blosum62", matrix)
        n_sub = n_pkt = n_mid = n_far = n_indel = 0
        for p, q in cols:
            if p and q:
                if sa[p - 1] != sb[q - 1]:
                    n_sub += 1
                    rpos = q if ref_idx == 1 else p
                    d = geom[rpos]
                    if d <= 12.0:
                        n_pkt += 1
                    elif d <= 20.0:
                        n_mid += 1
                    else:
                        n_far += 1
            else:
                n_indel += 1

        eligible = True
        excl = ""
        if st["min_plddt"] < 90.0:
            eligible = False
            excl = f"Catalytic pLDDT {st['min_plddt']:.2f} < 90.0"
        elif n_pkt < 1:
            eligible = False
            excl = f"Zero active-pocket substitutions (n_pkt={n_pkt}, n_mid={n_mid}, n_far={n_far}, n_sub={n_sub})"
        elif n_far < n_pkt:
            eligible = False
            excl = f"Insufficient distal substitutions (n_far={n_far} < n_pkt={n_pkt})"

        anchors_str = ",".join(f"{st['ref_seq'][p-1]}{p}" for p in st["cat_pos"])
        log_rows.append(dict(
            pair_key=pk, component=comp, cohort=cohort, cazy_family=r.cazy_a,
            pul_a=pa, pul_b=pb, cid_a=ca, cid_b=cb, eligible=eligible,
            exclusion_reason=excl if not eligible else "PASS",
            ref_pul=ref_pul, ref_cid=ref_cid, ref_uniprot=ref_acc,
            anchor_residues=anchors_str, anchor_min_plddt=round(st["min_plddt"], 2),
            anchor_source=st["anchor_src"], len_a=len(sa), len_b=len(sb),
            n_aligned_subs=n_sub, n_pkt_le12=n_pkt, n_mid_12_20=n_mid, n_far_gt20=n_far,
            n_indels=n_indel, labels=r.labels,
        ))
        tag = "PASS" if eligible else "EXCLUDE"
        print(
            f"  [{tag:7s}] {cohort:11s} | {comp:6s} | {pk} | ref={ref_cid}({ref_acc}) "
            f"| anchors={anchors_str}(min_pLDDT={st['min_plddt']:.1f}) | sub={n_sub} (pkt={n_pkt}, mid={n_mid}, far={n_far}) {excl}"
        )

    out_df = pd.DataFrame(log_rows)
    out_df.to_csv(SCRATCH / "prospective_3d_eligibility_log.csv", index=False)

    prosp_pass = out_df[(out_df["cohort"] == "prospective") & (out_df["eligible"])]
    expl_pass = out_df[(out_df["cohort"] == "exploratory") & (out_df["eligible"])]
    print(f"\n=== ELIGIBILITY SUMMARY ===")
    print(f"Exploratory: {len(expl_pass)}/4 pairs across {expl_pass['component'].nunique()} components")
    print(f"Prospective: {len(prosp_pass)}/25 pairs across {prosp_pass['component'].nunique()} components ({list(sorted(prosp_pass['component'].unique()))})")
    print(f"Combined:    {len(expl_pass)+len(prosp_pass)}/29 pairs across {out_df[out_df['eligible']]['component'].nunique()} components")


if __name__ == "__main__":
    main()
