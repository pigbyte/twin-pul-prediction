"""Paper's Family + MIL-Mix head, with nested layer choices locked to Mean."""
from probe import *
from compare import draws

def mil_oof(d,v,sp):
    folds=d[sp]["folds"];y=d["Y"];p=d["parent"];v=v.astype(float)
    counts=np.bincount(p)
    oof=np.full(y.shape,np.nan)
    for f in range(5):
        tr=folds[p]!=f;take=folds==f
        yt=y[p[tr]];w=1/counts[p[tr]]
        assert abs(w.sum()-(~take).sum())<1e-8
        sc=StandardScaler().fit(v[tr],sample_weight=w)
        X=sc.transform(v[tr]);test=sc.transform(v[~tr])
        for j in range(y.shape[1]):
            clf=LogisticRegression(C=1,class_weight="balanced",max_iter=1000,random_state=42,solver="lbfgs",tol=1e-4)
            clf.fit(X,yt[:,j],sample_weight=w)
            assert clf.n_iter_.max()<1000
            prob=clf.predict_proba(test)[:,1]
            mx=np.full(len(y),-np.inf);np.maximum.at(mx,p[~tr],prob)
            avg=np.bincount(p[~tr],weights=prob,minlength=len(y))/counts
            oof[take,j]=.5*(avg[take]+mx[take])
    assert np.isfinite(oof).all()
    return oof

def run(a):
    out=a.out/a.scale; depth=DEPTH[a.scale]
    d,v=load_inputs(a.base,a.scale,a.cache)
    y=d["Y"];allrows=[];comp=[]
    for sp in ("joint","genus"):
        h=d[sp];folds=h["folds"]
        if a.scale=="35m":
            archive=mil_oof(d,d["protein_35m"],sp)
            with np.load(a.base/f"data/replay/{sp}_scores.npz") as z:
                np.testing.assert_allclose(archive,z["mil_mix"],atol=1e-8,rtol=0)
        scores=[]
        for k in range(depth):
            scores.append(mil_oof(d,v[:,k],sp))
            if k%5==0: print(sp,k+1,flush=True)
        stack=np.stack(scores)
        deadline=time.monotonic()+900
        while not (out/(sp+".npz")).exists() and time.monotonic()<deadline:time.sleep(3)
        with np.load(out/(sp+".npz")) as z:
            choose=z["selected"]
        nested=stack[choose[folds]-1,np.arange(len(y))]
        np.savez_compressed(out/(sp+"_mil.npz"),scores=stack,nested=nested)
        panels={}
        for key,s in list(enumerate(scores,1))+[("nested",nested)]:
            comb=(h["family"]+s)*.5
            rr,tw=twin_eval(d,sp,s)
            allrows.append(dict(scale=a.scale,split=sp,layer=key,mil_ap=average_precision_score(y,s),
                                family_mil_ap=average_precision_score(y,comb),**rr))
            if key in [depth-1,depth,5*depth//6,"nested"]:panels[key]=comb
        bs=draws(y,h["groups"],panels)
        for key in panels:
            if key==depth:continue
            diffs=bs[key]-bs[depth]
            lo,hi=np.quantile(diffs,[.025,.975])
            ap=average_precision_score(y,panels[key]);ref=average_precision_score(y,panels[depth])
            comp.append(dict(scale=a.scale,split=sp,layer=key,ref=depth,ap=ap,baseline=ref,difference=ap-ref,lo=lo,hi=hi,valid=len(diffs)))
    pd.DataFrame(allrows).to_csv(out/"mil_layers.csv",index=False)
    pd.DataFrame(comp).to_csv(out/"mil_intervals.csv",index=False)
    print(pd.DataFrame(comp).round(4).to_string(index=False))
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=HERE.parent)
    parser.add_argument("--scale",choices=list(DEPTH),required=True)
    parser.add_argument("--cache",type=Path,default=HERE/"cache")
    parser.add_argument("--out",type=Path,default=HERE.parent/"runs/scan")
    with threadpool_limits(limits=1):run(parser.parse_args())
