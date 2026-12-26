"""Paired conditional uncertainty and endpoint comparisons. Does not select layers."""
from probe import *

def draws(y,groups,panels):
    g,ix=np.unique(groups,return_inverse=True)
    w=np.random.default_rng(20261101).multinomial(len(g),np.full(len(g),1/len(g)),size=2000)[:,ix]
    pos=w@y
    valid=np.all((pos>0)&(pos<w.sum(1)[:,None]),axis=1)
    w=w[valid]
    result={}
    for name,s in panels.items():
        each=[]
        for j in range(y.shape[1]):
            order=np.argsort(-s[:,j],kind="stable")
            ends=np.r_[np.flatnonzero(np.diff(s[order,j])),len(order)-1]
            weights=w[:,order]
            tp=(weights*y[order,j]).cumsum(1)[:,ends]
            total=weights.cumsum(1)[:,ends]
            prec=np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total>0)
            each.append((prec*np.diff(tp,axis=1,prepend=0)).sum(1)/tp[:,-1])
        result[name]=np.mean(each,axis=0)
    return result

def paired(t,w0,w1):
    idx={k:k for k in set(t.group_a)|set(t.group_b)}
    def root(g):
        while idx[g]!=g:g=idx[g]
        return g
    for a,b in zip(t.group_a,t.group_b):
        idx[root(a)]=root(b)
    total=pd.Series(w1.astype(int)-w0.astype(int)).groupby(t.group_a.map(root).to_numpy()).sum()
    assert len(total)==6
    fixed=abs(total.sum())
    p=np.mean([abs(np.dot(total.to_numpy(),s))>=fixed for s in product((-1,1),repeat=len(total))])
    return dict(recovered=int((w1&~w0).sum()),lost=int((w0&~w1).sum()),
                group_net=" ".join(str(x) for x in total),two_sided_p=p)

def compare(a):
    path=a.out/a.scale
    depth=DEPTH[a.scale]
    d,arr=load_inputs(a.base,a.scale,a.cache)
    stats=[];pairs=[];check=[]
    for sp in ("joint","genus"):
        with np.load(path/(sp+".npz")) as z:
            scores=z["scores"];y=z["Y"];groups=z["groups"]
            panels={str(k):scores[k-1] for k in [depth,depth-1,depth*5//6]}
            panels["nested"]=z["nested"]
            fam=z["family"]
            for model,models in [("mean",panels),("family_mean",{k:(s+fam)/2 for k,s in panels.items()})]:
                refs=draws(y,groups,models)
                ref=str(depth)
                base=average_precision_score(y,models[ref],average=None)
                for layer,s in models.items():
                    if layer==ref: continue
                    delta=refs[layer]-refs[ref]
                    low,high=np.quantile(delta,[.025,.975])
                    actual=average_precision_score(y,s,average=None)
                    stats.append(dict(scale=a.scale,split=sp,model=model,layer=layer,ref=depth,ap=actual.mean(),
                              baseline=base.mean(),difference=(actual-base).mean(),lo=low,hi=high,valid=len(delta),
                              n_classes_higher=int((actual>base+1e-10).sum()),n_classes_lower=int((actual<base-1e-10).sum())))
            r0,t=twin_eval(d,sp,panels[str(depth)])
            for l,s in panels.items():
                rr,v=twin_eval(d,sp,s)
                if sp=="joint":
                    sel=t.same_subfamily_counts.to_numpy()
                    stats_t=paired(t.loc[sel].reset_index(drop=True),t.win.to_numpy()[sel],v.win.to_numpy()[sel])
                    pairs.append(dict(scale=a.scale,layer=l,**rr,**stats_t))
            if sp=="joint":
                # Secondary check of fixed comparisons at tighter solver tolerance.
                for k in [depth,depth-1,depth*5//6]:
                    p,_=grouped_preds(pool(arr[:,k-1],d["parent"]),y,z["folds"],groups,False,tol=1e-7)
                    rc,_=twin_eval(d,sp,p)
                    check.append(dict(scale=a.scale,layer=k,macro_ap=average_precision_score(y,p),**rc))
    for name,rows in [("intervals",stats),("fixed_twins",pairs),("tight_solver",check)]:
        pd.DataFrame(rows).to_csv(path/(name+".csv"),index=False)
    print(pd.DataFrame(stats).query("model=='mean'").round(4).to_string(index=False))
    print(pd.DataFrame(pairs)[["layer","exact_wins","recovered","lost","group_net","two_sided_p"]].to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=HERE.parent)
    p.add_argument("--scale",choices=list(DEPTH),required=True)
    p.add_argument("--cache",type=Path,default=HERE/"cache")
    p.add_argument("--out",type=Path,default=HERE.parent/"runs/scan")
    with threadpool_limits(limits=1):compare(p.parse_args())
