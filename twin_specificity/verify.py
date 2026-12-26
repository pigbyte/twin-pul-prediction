"""Check the saved analysis directly against the two-by-two score matrices."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
DATA=HERE/"data"


def verify(out):
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    z=np.load(DATA/"joint.npz")
    summary=pd.read_csv(out/"summary.csv").set_index(["method","model"])
    results=pd.read_csv(out/"per_pair.csv")
    q=pd.read_csv(out/"cohort.csv")
    assert len(results)==37*15*2 and len(summary)==30 and len(q)==37
    assert not results.duplicated(["method","model","pair_key"]).any()
    ix=dict(zip(z["ids"],range(len(z["ids"]))))
    lab=dict(zip(z["labels"],range(len(z["labels"]))))
    q=q.set_index("pair_key")
    scores={"MIL":np.load(DATA/"joint_mil.npz")["scores"],"Mean":z["scores"]}
    for (method,model),rows in results.groupby(["method","model"]):
        m=scores[method]
        d=(m[6]+m[11])/2
        p={"Dual":d,"Family":z["family"],"FamilyDual":(z["family"]+d)/2}.get(model)
        if p is None:
            p=m[int(model[1:])-1]
        assert len(rows)==37
        for row in rows.itertuples():
            pair=q.loc[row.pair_key]
            x,y=ix[pair.pul_a],ix[pair.pul_b]
            a,b=lab[pair.substrate_a],lab[pair.substrate_b]
            assert z["Y"][x,a]==z["Y"][y,b]==1 and z["Y"][x,b]==z["Y"][y,a]==0
            matrix=p[np.ix_([x,y],[a,b])]
            expected=matrix.trace()-matrix[:,::-1].trace()
            assert abs(expected-row.D)<1e-12
            assert row.positive==(expected>1e-10)
            assert row.both==((matrix[0,0]-matrix[1,0]>1e-10) and (matrix[1,1]-matrix[0,1]>1e-10))
        for field in ["positive","tie","both","both_local"]:
            assert summary.loc[(method,model),field]==rows[field].sum()
    for model,expected in {"L7":[31,30,68],"L12":[24,19,55],"Dual":[31,26,65],"Family":[0,0,0]}.items():
        assert summary.loc[("MIL",model),["positive","both","wins80"]].tolist()==expected
    comp=pd.read_csv(out/"structure_changes.csv")
    for r in pd.read_csv(out/"structure_tests.csv").itertuples():
        s=comp[comp.method==r.method]
        assert len(s)==6 and s.pairs.sum()==16
        assert abs(spearmanr(s[r.x],s.D).statistic-r.rho)<1e-10
        assert r.permutations==720 and abs(r.extreme/720-r.p_two_sided)<1e-10
    cases=pd.read_csv(out/"cases.csv")
    assert set(cases[cases.rescued_both].pair_key)=={"PUL0331__PUL0531","PUL0466__PUL0594"}
    assert cases.loss_vs_L7.sum()==7
    gaps=pd.read_csv(out/"margin_sensitivity.csv")
    assert gaps.original_rescues_retained.tolist()==[2,2,1,0,0,0]
    assert len(pd.read_csv(out/"contrasts.csv"))==36
    assert (out/"twins.pdf").read_bytes().startswith(b"%PDF")
    assert (out/"twins.png").stat().st_size>10000
    print("PASS: 1,110 assignments, 30 summaries, pair rescues, structure correlations and figures")


if __name__=="__main__":
    from analyze import check_sources
    check_sources()
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"results")
