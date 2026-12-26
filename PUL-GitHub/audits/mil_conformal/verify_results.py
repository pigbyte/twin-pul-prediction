"""Independent checks of evaluation endpoints and the aggregation-specific contrast."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

from run_audit import SOURCE, OUT, LABEL, INIT, internal_proteins, lr, model_ci

manifest = pd.read_csv(SOURCE/"stage14_protein_manifest.csv")
count_by_pul = manifest.pul_id.value_counts()
all_metrics = pd.read_csv(OUT/"internal_macro.csv")
pairs = pd.read_csv(OUT/"twins_summary.csv")
strata_rows, complete_labels = [], []
for split in ("genus","joint"):
    with np.load(OUT/f"{split}_oof.npz") as data:
        count=count_by_pul.loc[data["ids"]].to_numpy()
        mask_all = np.isfinite(data["family"])
        assert mask_all.sum()==5473
        y,groups = data["Y"],data["groups"]
        for subset,keep in (("all",count>0),("single",count==1),("multi",count>=2)):
            npos=y[keep].sum(0)
            for model in INIT:
                matrix=data[model][keep]
                for j,label in enumerate(data["labels"]):
                    truth=y[keep,j]
                    identifiable=0<npos[j]<len(truth)
                    complete_labels.append(dict(split=split,stratum=subset,model=model,label=label,
                       n=len(truth),positives=int(npos[j]),evaluated=identifiable,
                       ap=average_precision_score(truth,matrix[:,j]) if identifiable else np.nan,
                       auroc=roc_auc_score(truth,matrix[:,j]) if identifiable else np.nan))
            columns=np.flatnonzero((npos>=2)&(keep.sum()-npos>=2))
            names=("mean","mil_max","mil_meanprob","mil_mix","family_mean","family_mil")
            scores={m:data[m][keep][:,columns] for m in names}
            if subset=="single":
                np.testing.assert_array_equal(scores["mil_max"],scores["mil_meanprob"])
                np.testing.assert_array_equal(scores["mil_mix"],scores["mil_meanprob"])
            differences=model_ci(y[keep][:,columns],scores,groups[keep],
                [("mil_mix","mean"),("mil_max","mil_meanprob"),("mil_mix","mil_meanprob"),
                 ("family_mil","family_mean")])
            labels="|".join(data["labels"][~np.isin(np.arange(y.shape[1]),columns)])
            strata_rows.extend(dict(split=split,stratum=subset,n=int(keep.sum()),classes=len(columns),
                                    omitted_labels=labels,**row) for row in differences)
    expected=((55,104),(54,102)) if split=="genus" else ((46,86),(45,84))
    for group,(n_pairs,n_comparisons) in zip(("all_base_twins","same_base_counts"),expected,strict=True):
        r=pairs.query("split == @split and restriction == @group")
        assert (r.pairs==n_pairs).all() and (r.comparisons==n_comparisons).all()
    strict=pairs.query("split == @split and restriction in ['same_subfamily_tokens','same_subfamily_counts'] and model=='subfamily'")
    assert (strict.comparisons==strict.ties).all()
sets=pd.read_csv(OUT/"conformal_per_pul.csv").fillna({"candidate_set":""})
assert sets.groupby(["split","method","target","model"]).size().eq(289).all()
assert (sets.candidate_set.str.split("|").map(lambda x:sum(bool(v) for v in x))==sets["size"]).all()
assert all(rec in labels.split("|") if hit else rec not in labels.split("|")
           for rec,labels,hit in zip(sets.recorded,sets.candidate_set,sets.covered,strict=True))
w=pd.read_csv(OUT/"mil_class_weights.csv")
assert (w.effective_neg-w.effective_pos).abs().max()<1e-8
worst=w.iloc[w.max_explicit_score_difference.argmax()]
split,_,fold=worst.context.split("_")
with np.load(OUT/f"{split}_oof.npz") as data, np.load(LABEL) as source:
    ids=data["ids"]
    j=list(data["labels"]).index(worst.label)
    src_j=list(source["labels"]).index(worst.label)
    held=data["folds"]==int(fold)
    train=~held & source["masks"][0,:,src_j].astype(bool)
    x,parent,cnt,_=internal_proteins(ids)
    yy=data["Y"][parent[train[parent]],j]
    wt=1/cnt[parent[train[parent]]]
    xx, xt=x[train[parent]],x[held[parent]]
    factors=compute_class_weight("balanced",classes=np.array([0,1]),y=yy,sample_weight=wt)
    exact=wt*factors[yy]
    scaler=StandardScaler().fit(xx,sample_weight=wt)
    results=[]
    with threadpool_limits(limits=1):
        for tol in (1e-4,1e-8):
            native=lr(xx,yy,xt,weights=wt,tol=tol)
            explicit=lr(xx,yy,xt,weights=wt,explicit=True,tol=tol)
            fit=LogisticRegression(C=1,class_weight=None,max_iter=1000,random_state=42,solver="lbfgs",tol=tol)
            replay=fit.fit(scaler.transform(xx),yy,sample_weight=exact).predict_proba(scaler.transform(xt))[:,1]
            results.append(dict(context=worst.context,label=worst.label,tol=tol,
                                max_formula_difference=abs(native-explicit).max(),
                                max_exact_weight_difference=abs(native-replay).max()))
    pd.DataFrame(results).to_csv(OUT/"optimizer_precision.csv",index=False)
primary=all_metrics[all_metrics.model.isin(["mil_mix","family_mil","sym_triplet"]) & all_metrics.stratum.eq("all")]
sensitivity=all_metrics[all_metrics.model.isin(["mil_mix_explicit","family_mil_explicit","sym_triplet_explicit"]) & all_metrics.stratum.eq("all")]
compare=primary.merge(sensitivity.assign(model=sensitivity.model.str.removesuffix("_explicit")),on=["split","stratum","model"])
assert (compare.ap_x-compare.ap_y).abs().max()<1e-4
assert (compare.auroc_x-compare.auroc_y).abs().max()<1e-4
pd.DataFrame(strata_rows).to_csv(OUT/"aggregation_stratified_bootstrap.csv",index=False)
full=pd.DataFrame(complete_labels)
full.to_csv(OUT/"strata_all_13_label_slots.csv",index=False)
full.groupby(["split","stratum","model"],as_index=False).agg(n=("n","first"),
    estimable_classes=("evaluated","sum"),ap=("ap","mean"),auroc=("auroc","mean")).to_csv(
    OUT/"strata_at_least_one_positive_macro.csv",index=False)
print("Verified all four twin denominators, strict subfamily ties, conformal membership, and weighting.")
