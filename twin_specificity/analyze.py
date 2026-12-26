"""Pair assignment from frozen out-of-fold scores. No fitting or network calls."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DATA = HERE/"data"
CFG = json.loads((HERE/"settings.json").read_text())
TOL = CFG["tie"]
LAYERS = list(range(1, CFG["depth"]+1))
LEFT, RIGHT = CFG["layers"]
assert (LEFT, RIGHT, CFG["split"], CFG["scale"]) == (7,12,"joint","35m")


def check_sources():
    with (HERE/"sources.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==6
    for row in rows:
        local = DATA/row["file"]
        assert hashlib.sha256(local.read_bytes()).hexdigest() == row["sha256"], local
        upstream = HERE.parent/row["project_path"]
        if upstream.exists():
            assert upstream.read_bytes()==local.read_bytes(), upstream


def components(a,b):
    """Undirected graph on PULs or on their joint-split groups."""
    parent = {x:x for x in set(a)|set(b)}
    def find(x):
        while parent[x]!=x:
            x=parent[x]
        return x
    for x,y in zip(a,b,strict=True):
        u,v = sorted([find(x),find(y)])
        parent[v]=u
    names = {x:i+1 for i,x in enumerate(sorted({find(x) for x in a}))}
    return np.array([names[find(x)] for x in a])


def cohort(z,ep):
    all_t = pd.read_csv(DATA/"joint_twins.csv")
    all_t["pair_key"] = all_t.pul_a+"__"+all_t.pul_b
    assert not all_t.duplicated(["pair_key","label"]).any()
    t=all_t[all_t.same_subfamily_counts].copy()
    assert len(t)==80 and t.pair_key.nunique()==43
    ids = pd.Index(z["ids"])
    labels = pd.Index(z["labels"])
    assert ids.is_unique and labels.is_unique
    ix = [ids.get_indexer(t[c]) for c in ["pul_a","pul_b"]]
    j=labels.get_indexer(t.label)
    assert min(j)>=0 and min(map(min,ix))>=0
    for side,idx in zip(["a","b"],ix):
        np.testing.assert_array_equal(z["folds"][idx],t.fold)
        np.testing.assert_array_equal(z["groups"][idx],t["group_"+side])
    sign = z["Y"][ix[0],j].astype(int)-z["Y"][ix[1],j].astype(int)
    assert (abs(sign)==1).all()
    counts=t.groupby("pair_key").size()
    q = t[t.pair_key.map(counts)==2].drop_duplicates("pair_key").copy()
    q=q[["pair_key","pul_a","pul_b","fold","group_a","group_b"]].sort_values("pair_key").reset_index(drop=True)
    assert len(q)==37 and len(set(q.pul_a)|set(q.pul_b))==40
    q["pul_component"]=components(q.pul_a,q.pul_b)
    q["group_component"]=components(q.group_a,q.group_b)
    q["clean_both"]=q.pair_key.map(t.groupby("pair_key").clean_strict.all())
    assert q.pul_component.nunique()==12 and q.group_component.nunique()==6
    assert (q.groupby("pul_component").fold.nunique()==1).all()
    for side in ["a","b"]:
        y=z["Y"][ids.get_indexer(q["pul_"+side])]
        assert (y.sum(1)==1).all()
        q["substrate_"+side]=labels[y.argmax(1)]
    assert (q.substrate_a!=q.substrate_b).all()
    for row in q.itertuples():
        assert set(t.loc[t.pair_key==row.pair_key,"label"])=={row.substrate_a,row.substrate_b}
    assert ep.pair_key.nunique()==21 and ep.component.nunique()==6
    ep_map=ep[["pair_key","component"]].drop_duplicates().set_index("pair_key").component
    q["structure_component"]=q.pair_key.map(ep_map)
    assert q.structure_component.notna().sum()==16
    audit=all_t.groupby("pair_key",as_index=False).agg(directions=("label","size"),strict=("same_subfamily_counts","all"))
    audit["has_structure"]=audit.pair_key.isin(ep_map.index)
    audit["assignment"]=np.select([~audit.strict,audit.directions!=2],["not_strict","one_direction"],default="included")
    audit["spatial"]=np.where(audit.assignment!="included",audit.assignment,np.where(audit.has_structure,"included","no_structure"))
    return q,audit,(ix[0],ix[1],j,sign)


def margins(p,q,z):
    ids,labels=pd.Index(z["ids"]),pd.Index(z["labels"])
    x,y = (ids.get_indexer(q["pul_"+s]) for s in ["a","b"])
    a,b = (labels.get_indexer(q["substrate_"+s]) for s in ["a","b"])
    aa,ab,ba,bb=p[x,a],p[x,b],p[y,a],p[y,b]
    ma,mb=aa-ba,bb-ab
    d=ma+mb
    np.testing.assert_allclose(d,(aa-ab)-(ba-bb),rtol=0,atol=1e-14)
    return pd.DataFrame(dict(p_xA=aa,p_xB=ab,p_yA=ba,p_yB=bb,margin_A=ma,margin_B=mb,
        D=d,positive=d>TOL,tie=abs(d)<=TOL,both=(ma>TOL)&(mb>TOL),
        both_local=(aa-ab>TOL)&(bb-ba>TOL)))


def score(z,q,directions):
    i,j,c,sign=directions
    records=[]
    summaries=[]
    for method,scores,source in [("MIL",np.load(DATA/"joint_mil.npz")["scores"],"mil_layers.csv"),
                                  ("Mean",z["scores"],"layers.csv")]:
        assert scores.shape==(12,421,13) and np.isfinite(scores).all()
        ref=pd.read_csv(DATA/source,dtype={"layer":str}).query("split=='joint'").set_index("layer")
        dual=(scores[LEFT-1]+scores[RIGHT-1])/2
        variants={f"L{k}":s for k,s in enumerate(scores,1)}
        variants.update(Dual=dual,Family=z["family"],FamilyDual=(dual+z["family"])/2)
        for model,p in variants.items():
            r=margins(p,q,z)
            direction_wins=int((((p[i,c]-p[j,c])*sign)>TOL).sum())
            if model.startswith("L"):
                base=ref.loc[model[1:]]
                assert direction_wins==base.exact_wins and r.both.sum()==base.both_won
            if model=="Family":
                assert r.tie.all() and direction_wins==0
            assert not (r.both & ~r.positive).any()
            records.append(pd.concat([q[["pair_key"]],r],axis=1).assign(method=method,model=model))
            summaries.append(dict(method=method,model=model,n=len(q),positive=r.positive.sum(),tie=r.tie.sum(),
                negative=(r.D < -TOL).sum(),both=r.both.sum(),both_local=r.both_local.sum(),
                wins80=direction_wins,mean_D=r.D.mean(),median_D=r.D.median(),
                mean_component_rate=r.positive.groupby(q.pul_component).mean().mean()))
    long=pd.concat(records,ignore_index=True)
    summary=pd.DataFrame(summaries)
    for _,frame in long.groupby("method"):
        for var in ["D","margin_A","margin_B"]:
            w=frame.pivot(index="pair_key",columns="model",values=var)
            np.testing.assert_allclose(w.Dual,(w.L7+w.L12)/2,rtol=0,atol=1e-14)
            np.testing.assert_allclose(w.FamilyDual,w.Dual/2,rtol=0,atol=1e-14)
    return long,summary


def resample(q,values,by):
    # One row per paired difference. Draw graph components with replacement.
    g,ix=np.unique(q[by],return_inverse=True)
    w=np.random.default_rng(CFG["seed"]).multinomial(len(g),np.full(len(g),1/len(g)),CFG["draws"])[:,ix]
    return np.quantile(w@values/w.sum(1),[.025,.975])


def compare(q,long):
    contrast=[]
    transitions=[]
    leave=[]
    for method,frame in long.groupby("method"):
        for metric in ["positive","both","D"]:
            wide=frame.pivot(index="pair_key",columns="model",values=metric).loc[q.pair_key].reset_index(drop=True)
            if metric!="D":
                t=q.copy()
                t["method"],t["metric"]=method,metric
                t[["L7","L12","Dual"]]=wide[["L7","L12","Dual"]]
                t["category"]=np.select([wide.L7&wide.L12,wide.L7,wide.L12],["both","L7_only","L12_only"],default="neither")
                transitions.append(t)
            for a,b in [("L7","L12"),("Dual","L7"),("Dual","L12")]:
                v=(wide[a].astype(float)-wide[b].astype(float)).to_numpy()
                for by in ["pul_component","group_component"]:
                    lo,hi=resample(q,v,by)
                    contrast.append(dict(method=method,metric=metric,model=a,reference=b,grouping=by,
                        components=q[by].nunique(),gained=(v>TOL).sum(),lost=(v< -TOL).sum(),
                        delta=v.mean(),lo=lo,hi=hi))
                    for group in sorted(q[by].unique()):
                        remainder=v[q[by]!=group]
                        leave.append(dict(method=method,metric=metric,model=a,reference=b,grouping=by,
                            omitted=group,n=len(remainder),delta=remainder.mean()))
    return pd.DataFrame(contrast),pd.concat(transitions,ignore_index=True),pd.DataFrame(leave)


def exact_rho(x,y):
    rx,ry=rankdata(x),rankdata(y)
    u,v=rx-rx.mean(),ry-ry.mean()
    denom=np.linalg.norm(u)*np.linalg.norm(v)
    assert denom>0 and len(u)==6
    perms=np.array(list(itertools.permutations(range(len(u)))))
    r=(u[perms]@v)/denom
    extreme=int((np.abs(r)>=abs(r[0])-1e-12).sum())
    return r[0],extreme,len(r)


def spatial(q,long,ep):
    # Endpoint labels are matched before taking means over the two directions.
    keep=q.dropna(subset=["structure_component"])
    k=["pair_key","fold","label"]
    labels=keep.melt(id_vars=["pair_key","fold"],value_vars=["substrate_a","substrate_b"],value_name="label")
    matched=ep.merge(labels[k],on=k,validate="many_to_one")
    assert not matched.duplicated(k+["layer","model"]).any()
    assert len(matched)==16*2*12*2 and set(matched.layer)==set(LAYERS)
    assert (matched.groupby(["pair_key","layer","model"]).size()==2).all()
    pair=matched.groupby(["pair_key","component","model","layer"],as_index=False)[["k_of_20","delta_pp"]].mean()
    pair=pair.rename(columns={"model":"method"})
    pair["method"]=pair.method.map({"mil":"MIL","mean":"Mean"})
    pair["model"]="L"+pair.layer.astype(str)
    pair=pair.merge(long[["pair_key","method","model","D"]],on=["pair_key","method","model"],validate="one_to_one")
    assert len(pair)==384
    out,tests=[],[]
    for method,block in pair.groupby("method"):
        keys=["component","pair_key"]
        cols=["D","k_of_20","delta_pp"]
        deltas=block[block.layer==LEFT].set_index(keys)[cols]-block[block.layer==RIGHT].set_index(keys)[cols]
        comp=deltas.groupby(level="component").mean()
        comp["pairs"]=deltas.groupby(level="component").size()
        out.append(comp.reset_index().assign(method=method))
        for col in ["k_of_20","delta_pp"]:
            rho,extreme,total=exact_rho(comp[col],comp.D)
            tests.append(dict(method=method,contrast="L7-L12",x=col,y="D",pairs=len(deltas),
                components=len(comp),rho=rho,extreme=extreme,permutations=total,p_two_sided=extreme/total))
    return pair,pd.concat(out,ignore_index=True),pd.DataFrame(tests)


def analyze(out):
    check_sources()
    out.mkdir(exist_ok=True,parents=True)
    z=np.load(DATA/"joint.npz")
    ep=pd.read_csv(DATA/"p0_2_all12_3d_endpoints.csv")
    q,audit,directions=cohort(z,ep)
    long,summary=score(z,q,directions)
    diff,trans,leave=compare(q,long)
    pairs,comp,tests=spatial(q,long,ep)
    cases=q.copy()
    for model in ["L7","L12","Dual"]:
        fields=["margin_A","margin_B","D","positive","both"]
        selected=long[(long.method=="MIL")&(long.model==model)].set_index("pair_key")[fields]
        cases=cases.join(selected.add_prefix(model+"_"),on="pair_key",validate="one_to_one")
    cases["rescued_both"]=~cases.L7_both & ~cases.L12_both & cases.Dual_both
    cases["loss_vs_L7"]=cases.L7_both & ~cases.Dual_both
    # Sensitivity to small probability gaps, with the original denominator fixed.
    thresholds=[]
    for gap in [TOL,.001,.005,.01,.02,.05]:
        win={m:(cases[m+"_margin_A"]>gap)&(cases[m+"_margin_B"]>gap) for m in ["L7","L12","Dual"]}
        thresholds.append(dict(gap=gap,n=len(q),**{m:v.sum() for m,v in win.items()},
            rescued_from_neither=(win["Dual"]&~win["L7"]&~win["L12"]).sum(),
            original_rescues_retained=(cases.rescued_both&win["Dual"]).sum()))
    cuts=[]
    for subset,use in [("full",np.ones(len(q),dtype=bool)),("clean_both",q.clean_both),
                       ("structure",q.structure_component.notna())]:
        c=cases[use]
        for model in ["L7","L12","Dual"]:
            cuts.append(dict(subset=subset,model=model,n=len(c),components=c.pul_component.nunique(),
                positive=c[model+"_positive"].sum(),both=c[model+"_both"].sum()))
    for name,table in dict(cohort=q,eligibility=audit,per_pair=long,summary=summary,contrasts=diff,
            transitions=trans,leave_one_out=leave,structure_by_layer=pairs,
            structure_changes=comp,structure_tests=tests,cases=cases,subsets=pd.DataFrame(cuts),
            margin_sensitivity=pd.DataFrame(thresholds)).items():
        table.to_csv(out/(name+".csv"),index=False)
    print(summary.query("method=='MIL'").to_string(index=False))
    print(diff.query("method=='MIL' and grouping=='pul_component'").round(5).to_string(index=False))
    print(tests.to_string(index=False))
    os.environ.setdefault("MPLCONFIGDIR",str(out/"mpl"))
    from figures import draw
    draw(out,q,long,summary,trans,comp,tests)
    from verify import verify
    verify(out)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"runs"/"trial")
    dest=parser.parse_args().out.resolve()
    if not (dest.is_relative_to(HERE/"runs") or dest==HERE/"results" or
            (dest.is_relative_to(HERE.parent/"runs") and dest.name=="twins")):
        parser.error("Use a folder under twin_specificity/runs")
    analyze(dest)
