"""Independent score replay, conditional nested Rule C sensitivity, and fixed-budget screening."""
import sys
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as AP
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
from encode import CFG, ROOT

G = ROOT/"PUL-GitHub"
A = ROOT/"extension/archive"
PAIRS = list(itertools.combinations(range(12),2))


def twins(z, s, table):
    t = table[table.same_subfamily_counts]
    i = pd.Index(z["ids"])
    a,b = i.get_indexer(t.pul_a),i.get_indexer(t.pul_b)
    j = pd.Index(z["labels"]).get_indexer(t.label)
    assert min(a.min(),b.min(),j.min())>=0
    assert np.all(z["folds"][a]==z["folds"][b])
    sign = z["Y"][a,j]-z["Y"][b,j]
    assert np.all(abs(sign)==1)
    wins = (s[a,j]-s[b,j])*sign>CFG["tie"]
    grouped = pd.Series(wins).groupby(t.pair_key.to_numpy()).sum()
    return int(wins.sum()), int((grouped==2).sum())


def bootstrap(values,groups):
    g,i = np.unique(groups,return_inverse=True)
    w = np.random.default_rng(CFG["seed"]).multinomial(len(g), np.full(len(g),1/len(g)), CFG["bootstrap"])[:,i]
    return np.quantile((w@values)/w.sum(1),[.025,.975])


def budget(z,scores,out):
    # Policy evaluated on a fixed cohort. Reallocate one assay per selected locus within each fold.
    keep = z["Y"].sum(1)==1
    a,b = scores[[6,11]][:,keep]
    fused = (2*z["family"][keep]+a+b)/4
    order = np.argsort(-fused,kind="stable")
    ranks = 1+np.argmax(order==z["Y"][keep].argmax(1)[:,None],axis=1)
    sorted_scores = np.take_along_axis(fused,order,axis=1)
    rows = []
    for name,difficulty in [
        ("fixed3",None),("gap",sorted_scores[:,3]-sorted_scores[:,2]),
        ("layer_disagreement",np.abs(a-b).mean(1))]:
        sizes = np.full(len(ranks),3)
        if difficulty is not None:
            for f in range(5):
                loc = np.flatnonzero(z["folds"][keep]==f)
                ix = loc[np.lexsort((z["ids"][keep][loc],difficulty[loc]))]
                n = len(ix)//4
                if n:
                    sizes[ix[:n]]-=1
                    sizes[ix[-n:]]+=1
        assert sizes.sum()==3*len(ranks)
        delta = (ranks<=sizes).astype(int)-(ranks<=3)
        lo,hi = bootstrap(delta,z["groups"][keep])
        rows.append(dict(rule=name,total=sizes.sum(),hit=(ranks<=sizes).sum(),gained=(delta>0).sum(),
             lost=(delta<0).sum(),delta=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(out/"budget.csv",index=False)


def correct_spatial(y,folds,outer,inputs):
    # Same archived cohort, re-fit each spatial head without outer or inner test loci.
    emb,owner,counts,mask,probes,lookup,endpoints = inputs
    rows,cache = [],{}
    for pk,comp,ii,j in endpoints:
        f = int(folds[owner[ii[0]]])
        assert f==folds[owner[ii[1]]]
        if f==outer:
            continue
        tr = (folds!=outer)&(folds!=f)&mask[:,j]
        pp = tr[owner]
        assert not np.any((folds[owner[pp]]==outer)|(folds[owner[pp]]==f))
        wt = 1/counts[owner[pp]]
        names = ["wild_type","le12"]+["random_far_%02d"%i for i in range(1,21)]
        pairs = np.array([[lookup[pk,n,side] for side in ("a","b")] for n in names])
        for L in range(12):
            key = (f,j,L)
            if key not in cache:
                x = emb[pp,L].astype(float)
                sc = StandardScaler().fit(x,sample_weight=wt)
                lr = LogisticRegression(class_weight="balanced",max_iter=CFG["max_iter"],random_state=42)
                lr.fit(sc.transform(x),y[owner[pp],j],sample_weight=wt)
                cache[key] = lr.coef_[0]/sc.scale_
            v = cache[key]
            a,b = emb[ii,L].astype(float)
            denominator = 2*((b-a)@v)
            assert abs(denominator)>1e-10
            # Intercept, orientation sign and wild-type offset cancel in the ratio.
            probe = probes[pairs,L].astype(float)
            d = (probe[:,0]-probe[:,1])@v
            vals = (d[1:]-d[0])/denominator
            k = (vals[0]>vals[1:]).sum()+.5*(vals[0]==vals[1:]).sum()
            rows.append((outer,f,comp,pk,j,L,k,tr.sum()))
    frame = pd.DataFrame(rows,columns=["outer","inner","component","pair","class","layer0","k","n_fit"])
    return frame


def nested(z,scores,t,out):
    frozen = np.load(G/"data/replay/frozen_inputs.npz")
    np.testing.assert_array_equal(frozen["ids"],z["ids"])
    np.testing.assert_array_equal(frozen["Y"],z["Y"])
    owner = frozen["parent"]
    prot = pd.Index(frozen["protein_ids"])
    emb = np.load(G/"data/dual/train35.npz")["emb"]
    cached = np.load(A/"p0_2/probes35_all12.npz")
    man = pd.read_csv(A/"p0_2/prospective_probe_manifest.csv")
    idx = pd.Index(cached["hashes"])
    assert idx.is_unique and set(man.seq_sha256)==set(idx)
    lookup = {(r.pair_key,r.probe,r.side):idx.get_loc(r.seq_sha256) for r in man.itertuples()}
    elig = pd.read_csv(G/"experiments/layer_3d_drift/prospective_3d_eligibility_log.csv")
    eps = []
    for r in elig.query("eligible and cohort=='prospective'").itertuples():
        ids = prot.get_indexer([r.cid_a,r.cid_b])
        assert min(ids)>=0
        np.testing.assert_array_equal(z["ids"][owner[ids]],[r.pul_a,r.pul_b])
        for label in t[t.pair_key==r.pair_key].label:
            eps.append((r.pair_key,r.component,ids,pd.Index(z["labels"]).get_loc(label)))
    assert len(eps)==37
    args = emb,owner,np.bincount(owner),frozen["fit_mask"].astype(bool),cached["emb"],lookup,eps
    inner = np.load(A/"p0_1/inner_cv_mil_oof_35m.npz")
    ep = pd.read_csv(A/"p0_2/p0_2_all12_3d_endpoints.csv").query("model=='mil'")
    fold,y = z["folds"],z["Y"]
    choices,logs = [],[]
    pred = {name:np.full(y.shape,np.nan) for name in ["A","B","C_original","C_refit"]}
    def standard(x):
        return (x-x.mean())/max(x.std(ddof=1),1e-8)
    for f in range(5):
        test = fold==f
        local = y[~test]
        pt = [inner[f"mil_j_f{f}_L{L}"] for L in range(12)]
        aps = [AP(local,s) for s in pt]
        m = np.array([(aps[i]+aps[j])/2 for i,j in PAIRS])
        res = np.corrcoef(np.stack([(s-local).ravel() for s in pt]))
        rate = [AP(local,(pt[i]+pt[j])/2) for i,j in PAIRS]
        sel = dict(A=rate,B=standard(m)-standard(np.array([res[i,j] for i,j in PAIRS])))
        df = ep[ep.fold!=f].rename(columns={"k_of_20":"k","pair_key":"pair"})
        df = df.assign(layer0=df.layer-1)
        alt = correct_spatial(y,fold,f,args)
        logs.append(alt)
        for name,d in [("C_original",df),("C_refit",alt)]:
            k = d.groupby(["layer0","component","pair"]).k.mean().groupby(level=[0,1]).mean().groupby(level=0).median()
            sel[name] = standard(m)+standard(np.array([abs(k[i]-k[j]) for i,j in PAIRS]))
        for name,u in sel.items():
            i,j = PAIRS[int(np.argmax(u))]
            pred[name][test] = .5*z["family"][test]+.25*(scores[i,test]+scores[j,test])
            choices.append((f,name,i+1,j+1))
    pd.concat(logs).to_csv(out/"spatial_refit.csv",index=False)
    pd.DataFrame(choices,columns=["fold","rule","a","b"]).to_csv(out/"choices.csv",index=False)
    results = []
    for name,s in pred.items():
        wins,bidir = twins(z,s,t)
        results.append(dict(rule=name,ap=AP(y,s),wins=wins,bidir=bidir))
    pd.DataFrame(results).to_csv(out/"selection.csv",index=False)
    np.savez_compressed(out/"selection_scores.npz",ids=z["ids"],labels=z["labels"],**pred)


def permute(out):
    # Exploratory node-label permutation: preserve entire spatial profile and edge dependencies.
    x = pd.read_csv(A/"p0_2/p0_2_66pairs_complementarity.csv")
    rng = np.random.default_rng(CFG["seed"])
    rows = []
    for start in [1,5]:
        d = x[x.L_a>=start]
        n = 13-start
        i,j = np.triu_indices(n,1)
        assert list(zip(i+start,j+start))==list(zip(d.L_a,d.L_b))
        a = np.zeros((n,n))
        a[i,j] = a[j,i] = rankdata(d.spatial_diff_k)
        perms = np.array([rng.permutation(n) for _ in range(CFG["permutations"])])
        xx = np.vstack([a[i,j],a[perms[:,i],perms[:,j]]])
        for col in ["resid_corr_pearson","twin_comp_fix_rate","fam_AP","fam_gain_over_max"]:
            for partial in [False,True]:
                design = np.ones((len(i),1))
                if partial:
                    design = np.column_stack([design,rankdata(d.depth_gap),rankdata(d.mean_single_seq_AP)])
                h = np.eye(len(i))-design@np.linalg.pinv(design)
                vx,vy = xx@h, h@rankdata(d[col])
                r = vx@vy/(np.linalg.norm(vx,axis=1)*np.linalg.norm(vy))
                p = (1+(abs(r[1:])>=abs(r[0])-1e-12).sum())/len(r)
                rows.append(dict(first_layer=start,outcome=col,partial=partial,r=r[0],node_perm_p=p))
    pd.DataFrame(rows).to_csv(out/"permutation.csv",index=False)


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    t = pd.read_csv(G/"data/dual/joint_twins_all_86.csv")
    z = dict(np.load(G/"PUL_scan42/results/35m/joint.npz"))
    scores = np.load(G/"PUL_scan42/results/35m/joint_mil.npz")["scores"]
    rr = []
    for i,j in itertools.combinations_with_replacement(range(12),2):
        s = (scores[i]+scores[j])/2
        blend = (s+z["family"])/2
        wins,bid = twins(z,blend,t)
        rr.append([i+1,j+1,AP(z["Y"],s),AP(z["Y"],blend),wins,bid])
    df = pd.DataFrame(rr,columns=["L_a","L_b","joint_seq_AP","joint_fam_AP","joint_fam_twins80","joint_fam_bidir37"])
    archive = pd.read_csv(A/"p0_1/all_66_layer_pairs_35m.csv")
    assert len(df)==len(archive)==78
    for key in df.columns[2:]:
        idx=["L_a","L_b"]
        np.testing.assert_allclose(df.set_index(idx).sort_index()[key],archive.set_index(idx).sort_index()[key],atol=1e-6,rtol=0)
    df.sort_values("joint_fam_AP",ascending=False).to_csv(out/"pairs.csv",index=False)
    budget(z,scores,out)
    permute(out)
    nested(z,scores,t,out)


if __name__=="__main__":
    main(Path(sys.argv[1])/"diagnose")
