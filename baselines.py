"""Independent refits from FASTA, old tuning decisions and frozen vectors. No pickle models."""
from pathlib import Path
import sys,json,itertools
import pandas as pd
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import average_precision_score,roc_auc_score
from encode import ROOT
G = ROOT/"PUL-GitHub"
sys.path.insert(0,str(G/"research_project/scripts"))
from pul_aa_study.features import load_counts,AMINO
from pul_aa_study.models import classifier,MIN_DF
from pul_rbf_study.models import pipeline

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    d = np.load(G/"data/replay/frozen_inputs.npz")
    ids,labels,y = d["ids"],d["labels"],d["Y"]
    counts,_,_ = load_counts(ROOT/"inputs/research_project",ids)
    dictionary = dict.fromkeys(map("".join,itertools.product(sorted(AMINO),repeat=3)),1)
    x = DictVectorizer().fit([dictionary]).transform(counts)
    meta = []
    def compare(name,split,p,target):
        err = float(abs(p-target).max())
        meta.append(dict(split=split,method=name,AP=average_precision_score(y,p),
                        AUROC=roc_auc_score(y,p),max_abs_error=err))
        pd.DataFrame(meta).to_csv(out/"metrics.csv",index=False)
        np.testing.assert_allclose(p,target,atol=1e-8,rtol=0)

    for sp in ("joint","genus"):
        db = np.load(G/f"data/replay/{sp}_scores.npz")
        folds = db["folds"]
        pred = np.zeros_like(y,dtype=float)
        for f in range(5):
            tr = folds!=f
            cols = x[tr].getnnz(axis=0)>=MIN_DF
            xx = normalize(x[:,cols])
            for j,lab in enumerate(labels):
                pred[~tr,j] = classifier().fit(xx[tr],y[tr,j]).predict_proba(xx[~tr])[:,1]
        compare("AA3",sp,pred,db["aa3_lr_fixed_c"])
    mech = ROOT/"inputs/mechanism"
    ref = np.load(mech/"prediction_matrices.npz")
    np.testing.assert_array_equal(ids,ref["ids"])
    index = pd.Index(ref["labels"]).get_indexer(labels)
    np.testing.assert_array_equal(y,ref["Y"][:,index])
    ledger = json.loads((mech/"tuning_and_membership.json").read_text())
    models = {}
    p = {k:np.full(y.shape,np.nan) for k in ("esm_lr","esm_svm")}
    xx = d["pul_35m"].astype(float)
    for row in ledger:
        fold,lab = row["fold"],row["label"]
        j = list(labels).index(lab)
        te = folds==fold
        assert set(row["test_ids"])==set(ids[te])
        for kind in p:
            estimator = pipeline(kind[4:])
            if kind=="esm_svm":
                params = row["svm"]["selected_params"].copy()
                weights = params["clf__class_weight"]
                if isinstance(weights,dict):
                    params["clf__class_weight"] = {int(k):v for k,v in weights.items()}
                estimator.set_params(**params)
            estimator.fit(xx[~te],y[~te,j])
            models[fold,lab,kind]=estimator
            p[kind][te,j] = estimator.decision_function(xx[te]) if kind=="esm_svm" else estimator.predict_proba(xx[te])[:,1]
    for k in p:
        compare(k,"genus",p[k],ref[k][:,index])
    # Re-score every archived omission and exchange; the event list itself is conditioned on the archive.
    owner,vec = d["parent"],d["protein_35m"].astype(float)
    pulls,prots = pd.Index(ids),pd.Index(d["protein_ids"])
    n = np.bincount(owner)
    total = np.zeros_like(xx)
    np.add.at(total,owner,vec)
    mean = total/n[:,None]
    r = pd.read_csv(mech/"removal_attributions.csv")
    for (f,lab),block in r.groupby(["fold","label"]):
        i = pulls.get_indexer(block.pul_id)
        q = prots.get_indexer(block.protein_id)
        assert min(q)>=0 and np.all(owner[q]==i) and np.all(folds[i]==f)
        deleted = (total[i]-vec[q])/(n[i,None]-1)
        for m,tag in [("lr","logit"),("svm","margin")]:
            model = models[f,lab,"esm_"+m]
            for action,z in [("base",mean[i]),("removed",deleted)]:
                key = f"{m}_{action}_{tag}"
                r.loc[block.index,key+"_error"] = np.abs(model.decision_function(z)-block[key].to_numpy())
    sw = pd.read_csv(mech/"score_changes.csv")
    for (f,lab,m),block in sw.groupby(["fold","label","model"]):
        model = models[f,lab,m]
        a,b = pulls.get_indexer(block.pul_a),pulls.get_indexer(block.pul_b)
        qa,qb = prots.get_indexer(block.protein_a),prots.get_indexer(block.protein_b)
        assert min(qa)>=0 and min(qb)>=0 and np.all(owner[qa]==a) and np.all(owner[qb]==b)
        assert np.all(folds[a]==f) and np.all(folds[b]==f)
        diff = vec[qb]-vec[qa]
        for side,i,shift in [("a",a,diff),("b",b,-diff)]:
            for action,z in [("base",mean[i]),("after",mean[i]+shift/n[i,None])]:
                key = f"{action}_{side}"
                sw.loc[block.index,key+"_error"] = np.abs(model.decision_function(z)-block[key].to_numpy())
    checks = []
    for title,df in [("lopo",r),("exchange",sw)]:
        err = df.filter(regex="_error$")
        assert err.shape[1]==4 and np.isfinite(err.to_numpy()).all()
        checks.append(dict(test=title,n=len(df),**err.max().to_dict()))
    pd.DataFrame(checks).to_csv(out/"alignment.csv",index=False)
    assert max(v for row in checks for key,v in row.items() if key.endswith("_error"))<1e-8


if __name__=="__main__":
    run(Path(sys.argv[1])/"baselines")
