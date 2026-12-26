"""Audit Protein-MIL, conformal sets and CAZy resolution with frozen features only."""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
from hashlib import file_digest
import inspect
import json
import os

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, _logistic
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

REPOSITORY = Path(__file__).resolve().parents[2]
parser = ArgumentParser(description=__doc__)
parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("PUL_DATA_ROOT", REPOSITORY)),
                    help="Study workspace or expanded PUL_Research data bundle")
parser.add_argument("--out", type=Path, default=Path(os.environ.get("PUL_MIL_OUTPUT", REPOSITORY / "runs/MIL_CONFORMAL_SUBFAMILY_AUDIT")))
args = parser.parse_args() if __name__ == "__main__" else parser.parse_args([])
ROOT = args.workspace.resolve()
OUT = args.out.resolve()
WORK = ROOT / "work"
PROJECT = ROOT / "research_project"
if not PROJECT.is_dir():
    PROJECT = ROOT / "outputs/PUL_Research/research_project"
TMP = PROJECT / "tmp/r2025"
SEED = 20261101
N_BOOT = 2000
FEATURE = PROJECT / "data/r2025/pul_features_v2.npz"
LABEL = TMP / "stage8c2/T8C2_INTERNAL_PRED.npz"
OFFICIAL = PROJECT / "data/raw/r2025/dbCAN-PUL_Feb-2025.xlsx"
SOURCE = TMP / "stage14_esm150m"
GENUS = WORK / "twins/supplement/genus/predictions.npz"
JOINT = WORK / "twins/supplement/joint/predictions.npz"
PAIRS = WORK / "twins/independent_directions.csv"
EXTERNAL = WORK / "external/temporal/experiment_B/historical_eligible_2023"
NEW = WORK / "external/reencoded_temporal"
OLD = TMP / "stage12"
TRAIN_XLSX = PROJECT / "data/raw/v5/dbCAN-PUL_v5_05-10-2023.xlsx"
ELIG = WORK / "external/temporal/historical_evidence_eligibility.csv"
EXTERNAL_LABELS = OLD / "stage12_new_label_map.csv"
EXTERNAL_MANIFEST = OLD / "stage12_version_manifest.csv"
HOMOLOGY = OLD / "stage12_homology_summary.json"
COHORT = TMP / "stage13_fixed/stage13_cohort_audit.csv"
REF_SCORES = EXTERNAL / "prediction_matrices.npz"
REF_META = EXTERNAL / "predictions_per_pul.csv"
INPUTS = [FEATURE, LABEL, OFFICIAL, GENUS, JOINT, PAIRS, TRAIN_XLSX, ELIG, REF_SCORES, REF_META,
          SOURCE/"esm2_35m_protein_embeddings.npz", SOURCE/"esm2_35m_pul_embeddings.npz",
          SOURCE/"stage14_protein_manifest.csv", NEW/"stage12_new_protein_emb.npz",
          NEW/"stage12_new_pul_emb.npz", OLD/"stage12_new_protein_emb.npz", OLD/"stage12_new_pul_emb.npz",
          WORK/"methods_verification/family_feature_examples.csv",
          WORK/"external/temporal/strict97_cohort.csv", TMP/"stage12/stage12_new_features_meta.csv",
          PROJECT/"data/raw/r2025/PUL_12112023.faa", EXTERNAL_LABELS, EXTERNAL_MANIFEST, HOMOLOGY,
          COHORT, PROJECT/"scripts/label_policy.py", PROJECT/"scripts/s9_build_dataset_2025.py"]

INIT = {"family": "Family LR", "mean": "ESM-2 Mean LR", "mil_max": "MIL-Max",
        "mil_meanprob": "MIL-MeanProb", "mil_mix": "MIL-Mix", "seq_dual": "Mean + MIL-Mix",
        "family_mean": "Family + ESM-2 Mean", "family_mil": "Family + MIL-Mix",
        "family_max": "Family + MIL-Max", "sym_triplet": "0.5 Family + 0.25 Mean + 0.25 MIL-Mix",
        "equal_triplet": "Equal Family + Mean + MIL-Mix"}
CONTRASTS = [("mil_mix", "mean"), ("family_mil", "family_mean"), ("sym_triplet", "family_mean"),
             ("family_mil", "family"), ("sym_triplet", "family")]
WEIGHTS, MEMBERS, SUMMARY = [], [], {}
SUB_MODELS = ("subfamily", "raw_base", "subfamily_fallback")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def align(keys, expected, values):
    index = pd.Index(keys)
    assert index.is_unique
    rows = index.get_indexer(expected)
    assert (rows >= 0).all()
    return values[rows]


def write(name, data):
    pd.DataFrame(data).to_csv(OUT/f"{name}.csv", index=False)


def metric_rows(y, models, label_names, keep):
    npos = y[keep].sum(0)
    columns = np.flatnonzero((npos >= 2) & (keep.sum() - npos >= 2))
    rows = []
    for name, matrix in models.items():
        assert np.isfinite(matrix[keep][:, columns]).all(), name
        for j in columns:
            truth, scores = y[keep, j], matrix[keep, j]
            rows.append(dict(model=name,label=label_names[j],n=int(keep.sum()), positives=int(npos[j]),
                             ap=average_precision_score(truth,scores),auroc=roc_auc_score(truth,scores)))
    return pd.DataFrame(rows)


def grouped_weights(groups):
    _, group_index = np.unique(groups, return_inverse=True)
    count = len(np.unique(group_index))
    return np.random.default_rng(SEED).multinomial(count, np.full(count,1/count),size=N_BOOT)[:,group_index]


def weighted_curves(y, p, weights):
    rank = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[rank])),len(p)-1]
    w = weights[:,rank]
    tp = (w*y[rank]).cumsum(1)[:,ends]
    fp = (w*(1-y[rank])).cumsum(1)[:,ends]
    dp = np.diff(tp,axis=1,prepend=0)
    dn = np.diff(fp,axis=1,prepend=0)
    precision = np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0)
    den = tp[:,-1]*fp[:,-1]
    valid = den>0
    ap = np.divide((precision*dp).sum(1),tp[:,-1],out=np.full(len(w),np.nan),where=valid)
    auc = np.divide((dp*(fp[:,-1,None]-fp+.5*dn)).sum(1),den,out=np.full(len(w),np.nan),where=valid)
    return ap, auc


def model_ci(y, scores, groups, contrasts):
    weights = grouped_weights(groups)
    curves = {}
    for name in dict.fromkeys(k for pair in contrasts for k in pair):
        each = [weighted_curves(y[:,j],scores[name][:,j],weights) for j in range(y.shape[1])]
        curves[name] = np.mean(each, axis=0)
    observed = metric_rows(y, scores, range(y.shape[1]), np.ones(len(y),bool)).groupby("model")[["ap","auroc"]].mean()
    rows = []
    for model, comparator in contrasts:
        for row_idx, metric in enumerate(("ap","auroc")):
            diff = curves[model][row_idx] - curves[comparator][row_idx]
            valid = diff[np.isfinite(diff)]
            lo, hi = np.quantile(valid,[.025,.975])
            rows.append(dict(model=model, comparator=comparator,metric=metric,
                difference=observed.loc[model,metric]-observed.loc[comparator,metric],
                ci_low=lo,ci_high=hi,valid_draws=len(valid),draws=N_BOOT,groups=len(np.unique(groups)),
                excludes_zero=bool(lo>0 or hi<0)))
    return rows


def lr(x_train, y, x_test, weights=None, explicit=False, scale_weights=True, max_iter=1000, tol=1e-4):
    scaler = StandardScaler().fit(x_train, sample_weight=weights if scale_weights else None)
    if explicit:
        totals = np.bincount(y,weights=weights,minlength=2)
        weights = weights*totals.sum()/(2*totals[y])
    estimator = LogisticRegression(C=1.,class_weight=None if explicit else "balanced",
                                   max_iter=max_iter, random_state=42, solver="lbfgs", tol=tol)
    estimator.fit(scaler.transform(x_train),y,sample_weight=weights)
    assert estimator.n_iter_.max() < max_iter
    return estimator.predict_proba(scaler.transform(x_test))[:,1]


def combinations_of_scores(models):
    f,m,maxp,avg = (models[k] for k in ("family","mean","mil_max","mil_meanprob"))
    mix = (maxp+avg)/2
    return dict(family=f,mean=m,mil_max=maxp,mil_meanprob=avg,mil_mix=mix,seq_dual=(m+mix)/2,
        family_mean=(f+m)/2,family_mil=(f+mix)/2,family_max=(f+maxp)/2,
        sym_triplet=.5*f+.25*m+.25*mix,equal_triplet=(f+m+mix)/3)


def check_groups(train, test, groups):
    assert not set(groups[train]) & set(groups[test])


def fit_panel(x, y, fit_mask, vectors, parent, train, x_test, vec_test, par_test, name,
              label_names, membership, min_positive=5, include_sub=False, sensitivities=False):
    outputs = {m:np.full((len(x_test["family"]), y.shape[1]), np.nan) for m in
               ("family","mean","mil_max","mil_meanprob")}
    variants = {v:{m:outputs[m].copy() for m in ("mil_max","mil_meanprob")}
                for v in ("explicit", "unweighted_scaler")} if sensitivities else {}
    if include_sub:
        outputs.update({m:outputs["family"].copy() for m in SUB_MODELS})
    pcount = np.bincount(parent,minlength=len(y))
    test_count = np.bincount(par_test,minlength=len(x_test["family"]))
    assert (test_count>0).all()
    for j,label in enumerate(label_names):
        tr = train & fit_mask[:,j]
        target = y[tr,j]
        pos = target.sum()
        eligible = len(target)>=10 and pos>=min_positive and (len(target)-pos)>=3
        if not eligible:
            continue
        if membership is not None:
            MEMBERS.append(dict(context=name,label=label,n_train=int(tr.sum()),positives=int(pos),
                                 rare_class_relaxation=bool(pos<5),train_folds=membership))
        for model in ("family","mean",*(SUB_MODELS if include_sub else ())):
            outputs[model][:,j] = lr(x[model][tr],target,x_test[model])
        protein_train = tr[parent]
        enc = vectors[protein_train]
        yp = y[parent[protein_train],j]
        weights = 1./pcount[parent[protein_train]]
        native = compute_class_weight("balanced",classes=np.array([0,1]),y=yp,sample_weight=weights)
        weighted_counts = np.bincount(yp,weights=weights,minlength=2)
        np.testing.assert_allclose(weighted_counts,[len(target)-pos,pos],atol=1e-10,rtol=0)
        effective = native*weighted_counts
        legacy = len(yp)*weighted_counts/(2*np.bincount(yp,minlength=2))
        if sensitivities:
            WEIGHTS.append(dict(context=name,label=label,n_train_pul=len(target),n_train_proteins=len(yp),
                pul_weight_neg=weighted_counts[0],pul_weight_pos=weighted_counts[1],
                effective_neg=effective[0],effective_pos=effective[1],
                protein_count_class_weight_neg=legacy[0],protein_count_class_weight_pos=legacy[1]))

        def aggregate(p, sink):
            maxima = np.full(len(test_count),-np.inf)
            np.maximum.at(maxima,par_test,p)
            sink["mil_max"][:,j] = maxima
            sink["mil_meanprob"][:,j] = np.bincount(par_test,weights=p,minlength=len(test_count))/test_count

        main = lr(enc,yp,vec_test,weights=weights)
        aggregate(main,outputs)
        if sensitivities:
            explicit = lr(enc,yp,vec_test,weights=weights,explicit=True)
            WEIGHTS[-1]["max_explicit_score_difference"] = abs(explicit-main).max()
            aggregate(explicit,variants["explicit"])
            aggregate(lr(enc,yp,vec_test,weights=weights,scale_weights=False), variants["unweighted_scaler"])
    models = combinations_of_scores(outputs)
    models.update({m:outputs[m] for m in SUB_MODELS if m in outputs})
    for variant,scores in variants.items():
        vmodels = combinations_of_scores(dict(outputs,**scores))
        models.update({f"{model}_{variant}":p for model,p in vmodels.items() if model not in ("family","mean","family_mean")})
    return models


def evaluate_strata(split, y, label_names, models, counts):
    frame = []
    for name,keep in (("all",counts>0),("single",counts==1),("multi",counts>=2)):
        rows = metric_rows(y,models,label_names,keep)
        frame.append(rows.assign(split=split,stratum=name))
    return pd.concat(frame,ignore_index=True)


def internal_proteins(ids):
    mf = pd.read_csv(SOURCE/"stage14_protein_manifest.csv")
    with np.load(SOURCE/"esm2_35m_protein_embeddings.npz") as file:
        assert str(file["model_id"])=="facebook/esm2_t12_35M_UR50D"
        assert str(file["protein_manifest_sha256"])==digest(SOURCE/"stage14_protein_manifest.csv")
        assert str(file["fasta_sha256"])==digest(PROJECT/"data/raw/r2025/PUL_12112023.faa")
        vec = align(file["protein_id"],mf.protein_id,file["vector"]).astype(float)
    parent = pd.Index(ids).get_indexer(mf.pul_id)
    assert len(vec)==1359 and (parent>=0).all() and np.isfinite(vec).all()
    counts = np.bincount(parent,minlength=len(ids))
    repooled = np.stack([vec[parent==i].mean(0) for i in range(len(ids))]).astype(np.float32).astype(float)
    with np.load(SOURCE/"esm2_35m_pul_embeddings.npz") as file:
        frozen_mean = align(file["pul_id"],ids,file["embedding"]).astype(float)
    np.testing.assert_array_equal(repooled,frozen_mean)
    return vec,parent,counts,repooled


def family_resolutions(ids):
    import re
    src = pd.read_excel(OFFICIAL).fillna("").set_index("ID")
    assert src.index.is_unique
    cells = src.loc[ids,"cazymes_predicted_dbcan"].astype(str)
    tokens = lambda cell: [x.strip() for x in re.split(r"[,|]",cell) if x.strip()]
    bags = [Counter(tokens(s)) for s in cells]
    vocab = sorted(set().union(*(set(bag) for bag in bags)))
    assert len(vocab)==266
    mat = np.array([[int(v in bag) for v in vocab] for bag in bags])
    with np.load(FEATURE,allow_pickle=True) as file:
        keys, vocab_base = file["ids"].astype(str),file["fam_vocab"].astype(str)
        family = align(keys,ids,file["fam_binary"]).astype(float)
        counts = align(keys,ids,file["fam_count"])
        legacy = align(keys,ids,file["esm_caz"]).astype(np.float32).astype(float)
    bases = [Counter(x.split("_")[0] for x in bag.elements()) for bag in bags]
    raw_base = np.array([[int(v in bag) for v in vocab_base] for bag in bases])
    missing = np.flatnonzero(~mat.any(1))
    assert len(missing)==1
    np.testing.assert_array_equal(raw_base[mat.any(1)],family[mat.any(1)])
    # Use header annotations for the empty cell only for the fallback sensitivity.
    fallback_bags = list(bags)
    with (PROJECT/"data/raw/r2025/PUL_12112023.faa").open(encoding="utf-8") as fasta:
        pul = str(ids[missing[0]])
        found = []
        for line in fasta:
            if line.startswith(">"+pul+"_"):
                fields=line.rstrip().split("\t")
                if "CAZyme" in fields:
                    for part in fields[fields.index("CAZyme")+1:fields.index("CAZyme")+2]:
                        found.extend(tokens(part))
        if not found:
            # Fields are parsed by the frozen project parser without writing data.
            import sys
            sys.path.insert(0,str(PROJECT/"scripts"))
            from s9_build_dataset_2025 import parse_faa
            found = [q for protein in parse_faa()[pul] if protein["cat"]=="CAZyme"
                     for q in protein["family"].split("|") if q]
    fallback_bags[missing[0]]=Counter(found)
    fallback_vocab=sorted(set(vocab)|set(found))
    fallback=np.array([[int(v in bag) for v in fallback_vocab] for bag in fallback_bags])
    collapsed_fallback=np.array([[any(t.split("_")[0]==v for t in bag) for v in vocab_base]
                                 for bag in fallback_bags])
    np.testing.assert_array_equal(collapsed_fallback,family)
    SUMMARY["subfamily"]={"raw_dim":len(vocab),"raw_empty_ids":ids[missing].tolist(),
                           "fallback_dim":len(fallback_vocab),"fallback_tokens":found}
    write("subfamily_matrix",pd.DataFrame(mat,index=ids,columns=vocab).rename_axis("pul").reset_index())
    write("subfamily_tokens", [{"pul":p,"raw":s,"counts":json.dumps(dict(b),sort_keys=True)}
                               for p,s,b in zip(ids,cells,bags,strict=True)])
    return family,legacy,dict(subfamily=mat,raw_base=raw_base,subfamily_fallback=fallback),bags


def twin_tables(split, ids, y, labels, models, ref, bags, pairs):
    rows = pairs.loc[pairs.split==split].copy()
    a,b,j = pd.Index(ids).get_indexer(rows.a),pd.Index(ids).get_indexer(rows.b),pd.Index(labels).get_indexer(rows.label)
    assert min(a)>=0 and min(b)>=0 and min(j)>=0
    assert np.array_equal(ref["folds"][a],rows.fold) and np.array_equal(ref["folds"][b],rows.fold)
    rows["same_subfamily_tokens"]=[set(bags[i])==set(bags[k]) for i,k in zip(a,b,strict=True)]
    rows["same_subfamily_counts"]=[bags[i]==bags[k] for i,k in zip(a,b,strict=True)]
    panels = dict(models,aa3=ref["aa3_lr_fixed_c"],aa3_tuned=ref["aa3_lr_tuned"])
    for item,p in panels.items():
        margin=(p[a,j]-p[b,j])*(y[a,j]-y[b,j])
        rows[f"score_{item}"]=np.where(abs(margin)<=1e-10,.5,(margin>0).astype(float))
        rows[f"margin_{item}"]=margin
    results=[]
    for restriction, keep in (("all_base_twins",np.ones(len(rows),bool)),("same_base_counts",rows.count_exact),
                              ("same_subfamily_tokens",rows.same_subfamily_tokens),
                              ("same_subfamily_counts",rows.same_subfamily_counts)):
        for item in panels:
            s=rows.loc[keep,f"score_{item}"]
            results.append(dict(split=split,restriction=restriction,model=item,pairs=len(rows.loc[keep].drop_duplicates(["a","b"])),
                                comparisons=len(s),correct=int((s==1).sum()),ties=int((s==.5).sum()),
                                incorrect=int((s==0).sum())))
    return rows,results


def conformal(split, folds, ids, y, labels, groups, models, nested):
    ok=y.sum(1)==1
    assert ok.sum()==289
    positive=y.argmax(1)
    per_pul, thresh, top=[],[],[]
    for model in INIT:
        p=models[model]
        assert np.isfinite(p).all()
        ranks=np.argsort(-p,axis=1,kind="stable")
        rows=np.flatnonzero(ok)
        for i in rows:
            rank = int(np.flatnonzero(ranks[i]==positive[i])[0])+1
            top.append(dict(split=split,model=model,pul=ids[i],fold=folds[i],group=groups[i],
                            recorded=labels[positive[i]],rank=rank,top1=rank<=1,top2=rank<=2,top3=rank<=3,
                            tied_true_score=int(np.isclose(p[i],p[i,positive[i]],atol=1e-12,rtol=0).sum())>1))
        for f in np.unique(folds):
            candidates=[c for c in np.unique(folds) if c!=f]
            held=rows[folds[rows]==f]
            all_cal=rows[folds[rows]!=f]
            c=(int(f)+1) % len(np.unique(folds))
            assert c in candidates
            nested_cal=np.empty((len(all_cal),len(labels)))
            for other in candidates:
                where=folds[all_cal]==other
                nested_cal[where]=nested[tuple(sorted((f,other)))][model][all_cal[where]]
            single=nested[tuple(sorted((f,c)))][model]
            split_cal=rows[folds[rows]==c]
            methods=[
                ("pooled_outer_oof_leaky",all_cal,p[all_cal],p[held]),
                ("nested_oof",all_cal,nested_cal,p[held]),
                ("heldout_split",split_cal,single[split_cal],single[held])]
            for method,cal,cal_p,test_p in methods:
                check_groups(np.isin(ids,ids[cal]),np.isin(ids,ids[held]),groups)
                r=1-cal_p[np.arange(len(cal)),positive[cal]]
                assert len(r)>0 and np.isfinite(r).all() and np.isfinite(test_p).all()
                for coverage in (.8,.9):
                    k=(int(round(coverage*10))*(len(r)+1)+9)//10
                    q=np.partition(r,k-1)[k-1] if k<=len(r) else np.inf
                    selected=(1-test_p)<=q
                    thresh.append(dict(split=split,method=method,model=model,fold=f,target=coverage,n_cal=len(r),
                                       calibration_rank=k,threshold=1-q,n_test=len(held),
                                       calibration_fold=c if method=="heldout_split" else "four"))
                    for i,sets in zip(held,selected,strict=True):
                        per_pul.append(dict(split=split,method=method,model=model,fold=f,target=coverage,pul=ids[i],
                                            group=groups[i],recorded=labels[positive[i]],covered=bool(sets[positive[i]]),
                                            size=int(sets.sum()),candidate_set="|".join(labels[sets])))
    return per_pul,thresh,top


def set_size_intervals(frame):
    rows=[]
    for (split,method,target),block in frame.groupby(["split","method","target"]):
        for metric in ("size","covered"):
            wide=block.pivot(index=["pul","group"],columns="model",values=metric)
            w=grouped_weights(wide.index.get_level_values("group"))
            for model in ("family_mil","sym_triplet"):
                for baseline in ("family","family_mean"):
                    diff=wide[model].to_numpy(float)-wide[baseline].to_numpy(float)
                    if metric=="size":
                        diff=-diff
                    vals=(w@diff)/w.sum(1)
                    lo,hi=np.quantile(vals,[.025,.975])
                    rows.append(dict(split=split,method=method,target=target,model=model,comparator=baseline,
                        metric="size_reduction" if metric=="size" else "coverage_change",difference=diff.mean(),
                        ci_low=lo,ci_high=hi,excludes_zero=bool(lo>0 or hi<0),draws=N_BOOT,groups=len(np.unique(wide.index.get_level_values("group")))))
    return rows


def run_internal(ids, y_all, mask, labels_all, x, vec, parent, counts, bags):
    prior=pd.read_csv(PAIRS)
    strata, intervals, twins, pair_summaries, all_sets, thresholds, tops = [],[],[],[],[],[],[]
    for split, source in (("genus",GENUS),("joint",JOINT)):
        with np.load(source) as data:
            ref={key:data[key] for key in data.files}
        for key,value in (("ids",ids),("Y",y_all),("labels",labels_all)):
            np.testing.assert_array_equal(ref[key],value)
        folds, groups = ref["folds"], ref["groups"]
        columns = np.flatnonzero(ref["mask"].all(axis=0))
        labels = labels_all[columns]
        y = y_all[:,columns]
        assert len(columns)==13 and y.size==5473 and (labels!="mucin").all()
        fit_mask = mask[:,columns]
        oof = {}
        for f in np.unique(folds):
            held = folds==f
            check_groups(~held,held,groups)
            ii = np.flatnonzero(held)
            par_test=pd.Index(ii).get_indexer(parent)
            test_protein=par_test>=0
            scores=fit_panel(x,y,fit_mask,vec,parent,~held,{k:v[held] for k,v in x.items()},
                             vec[test_protein],par_test[test_protein],f"{split}_outer_{f}",labels,
                             "|".join(map(str,np.unique(folds[~held]))),include_sub=True,sensitivities=True)
            for model,result in scores.items():
                oof.setdefault(model,np.full(y.shape,np.nan))[held]=result
        for current,old in (("family","family_lr"),("mean","esm_lr"),("family_mean","family_esm_equal")):
            np.testing.assert_allclose(oof[current],ref[old][:,columns],rtol=0,atol=1e-8)
        np.savez_compressed(OUT/f"{split}_oof.npz", ids=ids,labels=labels,Y=y,folds=folds,groups=groups,**oof)
        strata.append(evaluate_strata(split,y,labels,oof,counts))
        comparisons=CONTRASTS+[("subfamily", "family"),("subfamily","raw_base"),("subfamily_fallback","family")]
        for variant in ("explicit","unweighted_scaler"):
            comparisons.extend([(f"{m}_{variant}", b if b in ("mean","family","family_mean") else f"{b}_{variant}")
                               for m,b in CONTRASTS])
        intervals.extend(dict(split=split,**r) for r in model_ci(y,oof,groups,comparisons))
        rows,scores=twin_tables(split,ids,y,labels,oof,{k:(v[:,columns] if k in ("aa3_lr_fixed_c","aa3_lr_tuned") else v) for k,v in ref.items()},bags,prior)
        twins.append(rows)
        pair_summaries.extend(scores)
        cache={}
        for f,inner in combinations(np.unique(folds),2):
            train=~np.isin(folds,[f,inner])
            check_groups(train,~train,groups)
            # Some rare labels have 1–4 positives in three folds. This calibration-only
            # sensitivity keeps the 13-label endpoint and retains the identical LR method.
            cache[f,inner]=fit_panel(x,y,fit_mask,vec,parent,train,x,vec,parent,
                f"{split}_excludes_{f}_{inner}",labels,"|".join(map(str,np.unique(folds[train]))),min_positive=1)
        sets, q, top = conformal(split,folds,ids,y,labels,groups,oof,cache)
        all_sets.extend(sets)
        thresholds.extend(q)
        tops.extend(top)
        print(f"{split}: fitted outer and nested scores ({len(np.unique(groups))} groups)",flush=True)
    frame=pd.concat(strata,ignore_index=True)
    write("internal_per_class",frame)
    macro=frame.groupby(["split","stratum","model"],as_index=False).agg(
        n=("n","first"),classes=("label","size"),ap=("ap","mean"),auroc=("auroc","mean"))
    write("internal_macro",macro)
    write("internal_bootstrap",intervals)
    write("twins_per_comparison",pd.concat(twins,ignore_index=True))
    write("twins_summary",pair_summaries)
    t=pd.DataFrame(tops)
    write("topk_per_pul",t)
    write("topk_summary",t.groupby(["split","model"],as_index=False).agg(
        n=("pul","size"),top1=("top1","mean"),top2=("top2","mean"),top3=("top3","mean"),ties=("tied_true_score","sum")))
    sets=pd.DataFrame(all_sets)
    write("conformal_per_pul",sets)
    write("conformal_thresholds",thresholds)
    write("conformal_summary",sets.groupby(["split","method","target","model"],as_index=False).agg(
        n=("pul","size"),coverage=("covered","mean"),mean_size=("size","mean"),empty=("size",lambda c:int((c==0).sum()))))
    write("conformal_paired_bootstrap",set_size_intervals(sets))


def history(ids,x,legacy,vec,parent):
    import re
    import sys
    sys.path.insert(0,str(PROJECT/"scripts"))
    from label_policy import verification_class

    label_tokens=lambda s:set(z.strip().lower() for z in re.split(r"[,;]",str(s)) if z.strip())
    train_data=pd.read_excel(TRAIN_XLSX).fillna("").set_index("PULID")
    elig=pd.read_csv(ELIG).set_index("pul_id")
    train=elig.loc[ids,"historically_eligible"].to_numpy(bool)
    raw_train=train_data.loc[ids]
    training=[]
    for row in raw_train.itertuples():
        evidence=verification_class(str(row.verification_final))
        if evidence=="unknown" and re.search(r"\bq(?:rt)?[- ]?pcr\b",str(row.verification_final).lower()):
            evidence="wetlab_only"
        training.append("degrad" in str(row.degradation_biosynthesis).lower() and
                        evidence in ("wetlab_only","mixed_wet_and_computational"))
    np.testing.assert_array_equal(train,training)
    ref_meta=pd.read_csv(REF_META)
    with np.load(REF_SCORES,allow_pickle=True) as data:
        ref={k:data[k] for k in data.files}
    labels=ref["labels"].astype(str)
    y=np.array([[int(s in label_tokens(record)) for s in labels] for record in train_data.loc[ids,"substrate_final"]])
    test_ids=ref["ids"].astype(str)
    assert len(test_ids)==97 and not set(ids[train])&set(test_ids)
    cohort=pd.read_csv(COHORT)
    test_labels=pd.read_csv(EXTERNAL_LABELS,dtype=str).fillna("").set_index("pul_id")
    homology=json.loads(HOMOLOGY.read_text(encoding="utf-8"))
    assert set(test_ids)==set(cohort.loc[cohort.in_strict97==1,"pul_id"])
    np.testing.assert_array_equal(ref["Y"],[[int(s in label_tokens(r)) for s in labels]
                                           for r in test_labels.loc[test_ids,"exact_labels"]])
    keep=ref["common_mask"].all(1)
    np.testing.assert_array_equal(ref["common_mask"],np.broadcast_to(keep[:,None],ref["Y"].shape))
    assert train.sum()==408 and keep.sum()==93 and len(labels)==6
    test=test_ids[keep]
    group=ref_meta.drop_duplicates("pul_id").set_index("pul_id").loc[test,"genus"].to_numpy(str)
    manifest=pd.read_csv(EXTERNAL_MANIFEST,dtype=str).fillna("").set_index("pul_id")
    np.testing.assert_array_equal(group,[r.split()[0] for r in manifest.loc[test,"organism_name"]])
    # Freeze the original Stage 13 family parsing and 194-column vocabulary.
    with np.load(FEATURE,allow_pickle=True) as f:
        vocab=f["fam_vocab"].astype(str)
    score_meta=pd.read_csv(TMP/"stage12/stage12_new_features_meta.csv").fillna("").set_index("pul_id")
    assert set(test_ids)==set(score_meta.index)-(set(homology["90"]["puls"])|{"PUL0796"})
    ext_family=[]
    for raw in score_meta.loc[test,"families_raw"]:
        families={m.group(1) for token in re.split(r"[,;+|]",str(raw).upper())
                  if (m:=re.match(r"([A-Z]{2,3}\d+)",re.sub(r"\(.*\)$","",token.strip())))}
        ext_family.append([int(v in families) for v in vocab])
    ext_family=np.array(ext_family)
    with np.load(NEW/"stage12_new_protein_emb.npz") as new, np.load(OLD/"stage12_new_protein_emb.npz") as old:
        for key in ("keys","pul","length"):
            np.testing.assert_array_equal(new[key],old[key])
        delta=new["emb"].astype(float)-old["emb"].astype(float)
        onnx_protein_error=float(abs(delta).max())
        vp=new["emb"]
        ep=pd.Index(test).get_indexer(new["pul"])
        assert len(vp)==666
    em_test=np.stack([vp[ep==i].mean(0) for i in range(len(test))]).astype(float)
    with np.load(NEW/"stage12_new_pul_emb.npz") as new, np.load(OLD/"stage12_new_pul_emb.npz") as old:
        np.testing.assert_array_equal(new["pul"],old["pul"])
        onnx_pul_error=float(abs(new["emb"]-old["emb"]).max())
        retry=align(new["pul"],test,new["emb"])
    np.testing.assert_array_equal(em_test,retry)
    ct=np.bincount(ep[ep>=0],minlength=len(test))
    SUMMARY["historical"]=dict(n_train=int(train.sum()),candidates=len(test_ids),scored=len(test),groups=len(np.unique(group)),
        excluded_test_ids=test_ids[~keep].tolist(),archived_protein_rows=len(vp),strict_scored_protein_rows=int((ep>=0).sum()),
        mean_train_max_abs_delta_vs_legacy=float(abs(x["mean"][train]-legacy[train]).max()),
        mean_train_rmse_vs_legacy=float(np.sqrt(np.mean((x["mean"][train]-legacy[train])**2))),
        mean_train_mean_cosine_vs_legacy=float(np.mean(np.sum(x["mean"][train]*legacy[train],axis=1)/
            (np.linalg.norm(x["mean"][train],axis=1)*np.linalg.norm(legacy[train],axis=1)))),
        reencoded_vs_archived_onnx_protein_max_abs=onnx_protein_error,reencoded_vs_archived_onnx_pul_max_abs=onnx_pul_error,
        train_positive_counts=dict(zip(labels,y[train].sum(0).tolist(),strict=True)))
    write("historical_membership",pd.DataFrame({"pul":test,"group":group,"protein_count":ct}))
    p=fit_panel(x,y,np.ones_like(y,bool),vec,parent,train,dict(family=ext_family,mean=em_test),
                vp[ep>=0].astype(float),ep[ep>=0],"historical",labels,"historical_2023",sensitivities=True)
    for original, old_feat in (("archived_legacy_mean", legacy),):
        old=np.column_stack([lr(old_feat[train],y[train,j],em_test,max_iter=3000) for j in range(len(labels))])
        np.testing.assert_allclose(old,ref["esm_lr"][keep],rtol=0,atol=1e-8)
        p[original]=old
    np.testing.assert_allclose(p["family"],ref["family_lr"][keep],rtol=0,atol=1e-8)
    p["archived_family_legacy_mean"]=(p["family"]+p["archived_legacy_mean"])/2
    np.testing.assert_allclose(p["archived_family_legacy_mean"],ref["fusion"][keep],rtol=0,atol=1e-8)
    yt=ref["Y"][keep]
    rows=metric_rows(yt,p,labels,np.ones(len(test),bool))
    write("historical_per_class",rows)
    macro=rows.groupby("model",as_index=False).agg(n=("n","first"),classes=("label","size"),ap=("ap","mean"),auroc=("auroc","mean"))
    write("historical_macro",macro)
    contrasts=[(m,b) for m in INIT for b in ("family","family_mean") if m!=b]
    contrasts.append(("mil_mix","mean"))
    contrasts.extend([("archived_legacy_mean","mean"),("archived_family_legacy_mean","family_mean")])
    for v in ("explicit","unweighted_scaler"):
        contrasts.extend([(f"{m}_{v}",b) for m,b in CONTRASTS])
    write("historical_bootstrap",model_ci(yt,p,group,contrasts))
    write("historical_predictions",pd.DataFrame(dict(pul=np.repeat(test,len(labels)),label=np.tile(labels,len(test)),
        group=np.repeat(group,len(labels)),Y=yt.ravel(),**{k:v.ravel() for k,v in p.items()})))
    print(f"Historical: 408→93; {int((ep>=0).sum())} of 666 frozen external protein vectors",flush=True)


def verify_metric_code():
    y=np.array([0,1,1,0,1])
    p=np.array([.6,.6,.8,.2,.4])
    w=np.array([[2,1,3,2,1],[1,0,1,1,1],[0,1,0,1,0]])
    ap,auc=weighted_curves(y,p,w)
    np.testing.assert_allclose(ap,[average_precision_score(y,p,sample_weight=row) for row in w])
    np.testing.assert_allclose(auc,[roc_auc_score(y,p,sample_weight=row) for row in w])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    initial={path:digest(path) for path in INPUTS}
    verify_metric_code()
    with np.load(LABEL) as data:
        ids,labels,y,mask = data["ids"],data["labels"],data["Y"],data["masks"][0].astype(bool)
    family,legacy,sub,bags=family_resolutions(ids)
    vectors,parent,counts,mean=internal_proteins(ids)
    x=dict(family=family,mean=mean,**sub)
    with threadpool_limits(limits=1):
        run_internal(ids,y,mask,labels,x,vectors,parent,counts,bags)
        history(ids,x,legacy,vectors,parent)
    source=inspect.getsource(_logistic._logistic_regression_path)
    SUMMARY.update(sklearn=sklearn.__version__,seed=SEED,bootstrap_draws=N_BOOT,
                   class_weight_source_passes_sample_weight="y=y, sample_weight=sample_weight" in source,
                   variant="weighted StandardScaler for MIL, PUL-normalized protein samples",
                   protein_strata={"single":int((counts==1).sum()),"multi":int((counts>=2).sum())})
    assert all(digest(file)==digest_before for file,digest_before in initial.items())
    write("input_sha256",[dict(path=str(file.relative_to(ROOT)),sha256=h) for file,h in initial.items()])
    write("mil_class_weights",WEIGHTS)
    write("fit_membership",MEMBERS)
    write("model_key", [dict(key=k, model=v) for k,v in INIT.items()])
    (OUT/"audit_checks.json").write_text(json.dumps(SUMMARY,indent=2),encoding="utf-8")
    print("All primary calculations and input-integrity checks completed.",flush=True)


if __name__=="__main__":
    main()
