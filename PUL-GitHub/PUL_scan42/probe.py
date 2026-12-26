"""Frozen mean-vector LR, matched OOF and nested layer choice on the original PUL splits."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
from itertools import combinations,product
from pathlib import Path
import argparse,time,hashlib,json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
DEPTH={"35m":12,"150m":30}

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def load_inputs(base,scale,cache):
    root=base/"data/replay"
    checks=json.loads((root/"checksums.json").read_text())
    for k in ["frozen_inputs.npz","joint_scores.npz","genus_scores.npz","joint_twins.csv"]:
        assert sha(root/k)==checks[k]
    with np.load(root/"frozen_inputs.npz") as z:
        d={k:z[k] for k in ["ids","labels","Y","parent","fit_mask","protein_"+scale,"pul_"+scale]}
    assert d["fit_mask"].all() and d["Y"].shape==(421,13) and d["Y"].sum()==289
    for split in ("joint","genus"):
        with np.load(root/(split+"_scores.npz")) as z:
            for k in ["ids","labels"]: np.testing.assert_array_equal(d[k],z[k])
            d[split]={k:z[k] for k in ("groups","folds","family","mean","esm150m_lr")}
    f=base/"data/dual/independent_directions.csv"
    assert sha(f)=="39757695bcd8388b3c2218a5c504d458c466dedd683cd3232747e2ae9672ce28"
    g=pd.read_csv(f).query("split=='genus'").rename(columns={"a":"pul_a","b":"pul_b"})
    d["genus"]["pairs"]=g[["pul_a","pul_b","label","fold"]].reset_index(drop=True)
    d["joint"]["pairs"]=pd.read_csv(root/"joint_twins.csv")
    if cache == HERE/"cache" and not (cache/(scale+".npy")).exists():
        folder = base/"data/dual"
        if scale == "35m":
            arr = np.load(folder/"train35.npz")["emb"]
        else:
            arr = np.concatenate([np.load(folder/f"train150_{i}.npz")["emb"] for i in range(3)],axis=1)
        assert arr.shape[:2] == (1359, DEPTH[scale])
        assert np.isfinite(arr).all()
        np.testing.assert_allclose(arr[:, -1],d["protein_"+scale],atol=1e-4,rtol=0)
        return d,arr
    path=cache/(scale+".npy")
    assert sha(path)==json.loads(path.with_suffix(".json").read_text())["sha256"]
    arr=np.load(path,mmap_mode="r")
    assert arr.shape[:2]==(1359,DEPTH[scale]) and np.isfinite(arr).all()
    np.testing.assert_allclose(arr[:,-1],d["protein_"+scale],atol=1e-4,rtol=0)
    return d,arr

def pool(x,parent):
    x=x.astype(float)
    cuts=np.flatnonzero(np.diff(parent))+1
    assert np.all(np.diff(parent)>=0) and len(cuts)==420
    return np.stack([v.mean(0) for v in np.split(x,cuts)]).astype(np.float32).astype(float)

def predict(features,y,train,valid,tol=1e-4):
    sc=StandardScaler().fit(features[train])
    x,xt=sc.transform(features[train]),sc.transform(features[valid])
    pred=np.empty((len(xt),y.shape[1]))
    for j in range(y.shape[1]):
        lr=LogisticRegression(C=1.,class_weight="balanced",solver="lbfgs",random_state=42,max_iter=3000,tol=tol)
        lr.fit(x,y[train,j])
        assert lr.n_iter_.max()<3000
        pred[:,j]=lr.predict_proba(xt)[:,1]
    return pred

def grouped_preds(features,y,folds,groups,nest=True,tol=1e-4):
    assert set(folds)==set(range(5))
    oof=np.full(y.shape,np.nan)
    for f in range(5):
        take=folds==f
        assert not set(groups[take])&set(groups[~take])
        assert y[~take].sum(0).min()>=5
        oof[take]=predict(features,y,~take,take,tol)
    assert np.isfinite(oof).all()
    if not nest:return oof,None
    vals=np.full((5,*y.shape),np.nan)
    for a,b in combinations(range(5),2):
        test=(folds==a)|(folds==b)
        assert not set(groups[test])&set(groups[~test])
        assert y[~test].sum(0).min()>=1
        pred=predict(features,y,~test,test,tol)
        for outer,inner in [(a,b),(b,a)]:
            vals[outer,folds==inner]=pred[folds[test]==inner]
    scores=[]
    for outer in range(5):
        tr=folds!=outer
        assert np.isnan(vals[outer,~tr]).all() and np.isfinite(vals[outer,tr]).all()
        scores.append(average_precision_score(y[tr],vals[outer,tr]))
    return oof,np.array(scores)

def twin_eval(d,split,pred):
    t=d[split]["pairs"].copy()
    a,b,j=pd.Index(d["ids"]).get_indexer(t.pul_a),pd.Index(d["ids"]).get_indexer(t.pul_b),pd.Index(d["labels"]).get_indexer(t.label)
    assert min(a)>=0 and min(b)>=0 and min(j)>=0
    for k in [a,b]:np.testing.assert_array_equal(d[split]["folds"][k],t.fold)
    sign=d["Y"][a,j]-d["Y"][b,j]
    assert (abs(sign)==1).all()
    diff=(pred[a,j]-pred[b,j])*sign
    t["margin"]=diff;t["win"]=diff>1e-10;t["tie"]=abs(diff)<=1e-10
    assert len(t)==(86 if split=="joint" else 104)
    t["recorded_for"]=np.where(sign>0,t.pul_a,t.pul_b)
    res=dict(all_wins=int(t.win.sum()),all_total=len(t),all_ties=int(t.tie.sum()))
    if split=="joint":
        exact=t[t.same_subfamily_counts]
        assert len(exact)==80
        two=exact.groupby(["pul_a","pul_b"]).win.agg(["sum","size"])
        assert (two["size"]==2).sum()==37
        omit=exact[(exact.pul_a!="PUL0603")&(exact.pul_b!="PUL0603")]
        res.update(exact_wins=int(exact.win.sum()),exact_ties=int(exact.tie.sum()),
              unflagged_wins=int(exact.loc[exact.clean_strict,"win"].sum()),
              both_won=int((two["sum"]==2).sum()),without_0603=int(omit.win.sum()),
              positive_balanced=exact.groupby(["recorded_for","label"]).win.mean().mean())
    return res,t

def summarize(d,split,pred,key):
    twin,t=twin_eval(d,split,pred)
    y=d["Y"];ap=average_precision_score(y,pred,average=None)
    fam=(pred+d[split]["family"])*.5
    m=y.sum(1)==1
    scores=pred[m]
    target=scores[y[m].astype(bool)]
    rank=1+(scores>target[:,None]).sum(1)
    row={**key,**twin,"macro_ap":ap.mean(),"macro_auroc":roc_auc_score(y,pred),
         "family_mean_ap":average_precision_score(y,fam),"top1":int((rank<=1).sum()),"top3":int((rank<=3).sum())}
    return row,[{**key,"substrate":l,"ap":float(a)} for l,a in zip(d["labels"],ap)],t.assign(**key)

def run(a):
    d,arr=load_inputs(a.base,a.scale,a.cache)
    depth=DEPTH[a.scale]
    out=a.out/a.scale;out.mkdir(exist_ok=True,parents=True)
    scores=[];priors=[];classwise=[];directions=[];selected=[];inner=[]
    start=time.monotonic()
    for split in ("joint","genus"):
        h=d[split];folds=h["folds"];groups=h["groups"]
        archived=h["mean" if a.scale=="35m" else "esm150m_lr"]
        orig=pool(d["protein_"+a.scale],d["parent"])
        np.testing.assert_array_equal(orig,d["pul_"+a.scale])
        rec,_=grouped_preds(orig,d["Y"],folds,groups,False)
        np.testing.assert_allclose(rec,archived,rtol=0,atol=1e-7)
        rr,_,t=summarize(d,split,archived,dict(scale=a.scale,split=split,layer="archived"))
        priors.append(rr)
        print("Archive",split,rr["macro_ap"],rr["all_wins"],flush=True)
        if split=="joint":
            np.testing.assert_array_equal(t["mean_"+a.scale],t.win.astype(float))
        results=[];val=[]
        for l in range(1,depth+1):
            features=pool(arr[:,l-1,:],d["parent"])
            pred,inside=grouped_preds(features,d["Y"],folds,groups)
            key=dict(scale=a.scale,split=split,layer=l)
            results.append(pred);val.append(inside)
            row,cl,dr=summarize(d,split,pred,key)
            scores.append(row);classwise.extend(cl);directions.append(dr)
            inner.extend(dict(**key,outer_fold=f,inner_macro_ap=float(v)) for f,v in enumerate(inside))
            if l%4==0 or l in (1,depth):
                print(split,l,round(row["macro_ap"],5),row["all_wins"],"elapsed",round(time.monotonic()-start,1),flush=True)
        stack=np.stack(results)
        # Highest inner OOF AP, with deeper layers preferred only on an exact tie.
        choose=depth-1-np.argmax(np.array(val)[::-1],axis=0)
        nested=stack[choose[folds],np.arange(len(folds))]
        row,cl,dr=summarize(d,split,nested,dict(scale=a.scale,split=split,layer="nested"))
        row["fold_0_to_4"]=",".join(str(k+1) for k in choose)
        selected.append(row)
        print("Nested",row,flush=True)
        np.savez_compressed(out/(split+".npz"),scores=stack,Y=d["Y"],labels=d["labels"],groups=groups,
                    folds=folds,ids=d["ids"],inner=np.array(val),selected=choose+1,nested=nested,archived=archived,
                    family=h["family"])
        pd.DataFrame(scores).to_csv(out/"layers.csv",index=False)
    pd.concat(directions,ignore_index=True).to_csv(out/"directions.csv",index=False)
    for name,r in [("nested",selected),("archived",priors),("per_substrate",classwise),("inner",inner)]:
        pd.DataFrame(r).to_csv(out/(name+".csv"),index=False)
    print("Finished",a.scale,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=HERE.parent)
    p.add_argument("--scale",choices=list(DEPTH),required=True)
    p.add_argument("--cache",type=Path,default=HERE/"cache")
    p.add_argument("--out",type=Path,default=HERE.parent/"runs/scan")
    with threadpool_limits(limits=1):
        run(p.parse_args())
