"""Post hoc analyses added for the current review. All inputs local and frozen."""
from pathlib import Path
import math
import itertools
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold
from diagnose import A,G,bootstrap
from encode import CFG,ROOT,sha
from cohort import components,validate_groups
import json


def exact8():
    d = pd.read_csv(A/"p0_2/p0_2_66pairs_complementarity.csv").query("L_a>=5")
    i,j = np.triu_indices(8,1)
    assert list(zip(i+5,j+5))==list(zip(d.L_a,d.L_b))
    y = rankdata(d.fam_AP)
    y -= y.mean()
    perms = np.array(list(itertools.permutations(range(8))))
    rows = []
    for x in ["spatial_diff_dpp","spatial_diff_k","depth_gap"]:
        r = rankdata(d[x])
        a = np.zeros((8,8))
        a[i,j] = a[j,i] = r-r.mean()
        cor = (a[perms[:,i],perms[:,j]]@y)/(np.linalg.norm(y)*np.linalg.norm(r-r.mean()))
        extreme = int((abs(cor)>=abs(cor[0])-1e-12).sum())
        rows.append(dict(x=x,outcome="fam_AP",rho=cor[0],extreme=extreme,total=len(cor),p=extreme/len(cor)))
    return pd.DataFrame(rows)


def calibration(out):
    source = out.parent/"refit"/"inner.npz"
    inn = np.load(source if source.is_file() else A/"p0_1/inner_cv_mil_oof_35m.npz")
    print("Calibration input", source.name if source.is_file() else "archive")
    ledger,summary = [],[]
    base = pd.read_csv(G/"data/replay/nested_sets.csv")
    for split in ["joint","genus"]:
        path = G/"PUL_scan42/results/35m"
        z = np.load(path/(split+".npz"))
        mil = np.load(path/(split+"_mil.npz"))["scores"]
        y,fold,ids = z["Y"],z["folds"],z["ids"]
        single = y.sum(1)==1
        for target in CFG["coverage"]:
            for method in ("family","L7","L12","dual"):
                def fuse(f,a,b):
                    return {"family":f,"L7":(f+a)/2,"L12":(f+b)/2,"dual":(2*f+a+b)/4}[method]
                pred = fuse(z["family"],mil[6],mil[11])
                sets = np.zeros_like(y,dtype=bool)
                for k in range(5):
                    tr,te = fold!=k,(fold==k)&single
                    short = split[0]+"_f"+str(k)
                    inner = fuse(inn["fam_"+short],inn["mil_"+short+"_L6"],inn["mil_"+short+"_L11"])
                    cal = 1-inner[single[tr]][y[tr][single[tr]]==1]
                    rank = math.ceil((len(cal)+1)*target)
                    q = np.sort(np.r_[cal,np.inf])[rank-1]
                    sets[te] = (1-pred[te])<=q
                    for l in np.flatnonzero(te):
                        ledger.append([split,target,method,k,ids[l],len(cal),rank,q,
                            int(sets[l].sum()),bool(np.any(sets[l]&y[l])),"|".join(z["labels"][sets[l]])])
                size = sets[single].sum(1)
                hit = (sets[single]*y[single]).sum(1)
                if method=="family":
                    ref = base[(base.split==split)&(base.target==target)&(base.model=="family")].set_index("pul").loc[ids[single]]
                    np.testing.assert_array_equal(ref["size"],size)
                    np.testing.assert_array_equal(ref["covered"],hit)
                comp = base[(base.split==split)&(base.target==target)&(base.model=="sym_triplet")].set_index("pul").loc[ids[single]]
                diff = comp["size"].to_numpy()-size
                cov_change = hit-comp["covered"].astype(int).to_numpy()
                groups = z["groups"][single]
                l,h = bootstrap(diff,groups)
                lc,hc = bootstrap(cov_change,groups)
                diff_family = ref["size"].to_numpy()-size
                lf,hf = bootstrap(diff_family,groups)
                summary.append(dict(split=split,target=target,method=method,n=len(hit),hits=hit.sum(),
                    saved_vs_family=diff_family.mean(),family_lo=lf,family_hi=hf,
                    coverage=hit.mean(),size=size.mean(),total=size.sum(),empty=(size==0).sum(),
                    saved_vs_triplet=diff.mean(),lo=l,hi=h,delta_coverage=cov_change.mean(),cov_lo=lc,cov_hi=hc))
    pd.DataFrame(ledger,columns=["split","target","model","fold","pul","n_cal","rank","q","size","covered","labels"]).to_csv(out/"nested_membership.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"nested_dual.csv",index=False)


def graph(out):
    z = np.load(G/"data/replay/joint_scores.npz")
    gen = np.load(G/"data/replay/genus_scores.npz")["groups"]
    raw = ROOT/"inputs/dbcan"
    meta = json.loads((raw/"homology_cache_provenance.json").read_text())
    assert sha(raw/"res.tsv")==meta["sha256"]
    align = pd.read_csv(raw/"independently_verified_protein_alignments.csv")
    ids = z["ids"]
    prot = set(np.load(G/"data/replay/frozen_inputs.npz")["protein_ids"])
    pairs = set()
    for line in (raw/"res.tsv").read_text().splitlines():
        a,b,p,*_ = line.split("\t")
        a,b = a.split("|")[-1],b.split("|")[-1]
        if a!=b and float(p)>=65 and a in prot and b in prot:
            pairs.add(tuple(sorted([a,b])))
    assert len(pairs)==len(align)==meta["candidate_pairs"]
    assert pairs=={tuple(sorted([r.query,r.target])) for r in align.itertuples()}
    filtered = align.query("pident>=70 and qcov>=.8 and tcov>=.8 and alnlen>=50")
    ix = {p:i for i,p in enumerate(ids)}
    edges = [(ix[r.query.split("_")[0]],ix[r.target.split("_")[0]]) for r in filtered.itertuples()]
    groups = components(gen,edges)
    validate_groups(z["folds"],groups)
    assert len(set(groups))==60
    np.testing.assert_array_equal(np.equal.outer(groups,groups),np.equal.outer(z["groups"],z["groups"]))
    refold = np.full(len(ids),-1)
    for k,(_,te) in enumerate(GroupKFold(5).split(ids,groups=groups)):
        refold[te]=k
    np.testing.assert_array_equal(refold,z["folds"])
    pd.DataFrame(dict(pul=ids,genus=gen,component=groups,reconstructed=refold,archive=z["folds"])).to_csv(out/"joint_folds.csv",index=False)
    return dict(candidate_pairs=len(pairs),passing=len(filtered),components=len(set(groups)),
                cross_fold=sum(int(refold[a]!=refold[b]) for a,b in edges),fold_sizes=np.bincount(refold).tolist())


def mechanism():
    path = ROOT/"inputs/mechanism"
    r = pd.read_csv(path/"removal_attributions.csv")
    for m,suffix in [("lr","logit"),("svm","margin")]:
        np.testing.assert_allclose(r[f"{m}_base_{suffix}"]-r[f"{m}_removed_{suffix}"],r[f"delta_{m}_{suffix}"],atol=1e-10)
    locus = r.groupby(["pul_id","label"])
    corr = [g.delta_lr_logit.corr(g.delta_svm_margin,method="spearman") for _,g in locus if len(g)>=3]
    agree = int((locus.delta_lr_logit.idxmax()==locus.delta_svm_margin.idxmax()).sum())
    sw = pd.read_csv(path/"score_changes.csv")
    unique = sw.drop_duplicates(["scope","pul_a","pul_b","protein_a","protein_b"])
    return dict(lopo_rows=len(r),loci=len(locus),shared_first=agree,n_ge3=len(corr),median_spearman=np.nanmedian(corr),
                swaps=unique.scope.value_counts().to_dict())


if __name__=="__main__":
    dest = Path(sys.argv[1])/"extra"
    dest.mkdir(exist_ok=True,parents=True)
    exact8().to_csv(dest/"exact8.csv",index=False)
    calibration(dest)
    from menus import paired
    paired(dest)
    (dest/"check.json").write_text(json.dumps(dict(graph=graph(dest),mechanism=mechanism()),indent=2))
