"""Preprint replay from frozen study features. Python 3.14."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys
from datetime import datetime

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONIOENCODING"]="utf-8"
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parent
EXT=ROOT/"experiments/layer_3d_drift"
SCAN=ROOT/"PUL_scan42"
NAME="Fam + 35M Dual MIL (L7+L12)"

def check_files():
    manifest=pd.read_csv(ROOT/"provenance/repository_sha256.csv")
    for row in manifest.itertuples(index=False):
        f=ROOT/row.path
        with f.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=row.sha256:
                raise ValueError(f"Checksum failed: {row.path}")
    print(f"Verified {len(manifest)} files",flush=True)

def quick(out):
    sys.path[:0]=[str(EXT),str(SCAN)]
    from eval_dual_depth_model import eval_twins_exact, eval_topk_and_conformal
    ref=pd.read_csv(EXT/"dual_depth_model_eval.csv").set_index("model").loc[NAME]
    twins=pd.read_csv(ROOT/"data/dual/joint_twins_all_86.csv")
    results=[]
    for scale,depth in (("35m",12),("150m",30)):
        folder=SCAN/"results"/scale
        table=pd.read_csv(folder/"layers.csv")
        for split in ("genus","joint"):
            z=np.load(folder/f"{split}.npz")
            y=z["Y"]
            score=z["scores"]
            assert score.shape==(depth,421,13)
            assert pd.DataFrame({"g":z["groups"],"f":z["folds"]}).groupby("g").f.nunique().max()==1
            for i in range(depth):
                ap=average_precision_score(y,score[i])
                target=table[(table.split==split)&(table.layer==i+1)].macro_ap.item()
                np.testing.assert_allclose(ap,target,rtol=0,atol=1e-10)
                results.append((scale,split,i+1,ap))
            if scale!="35m":
                continue
            mil=np.load(folder/f"{split}_mil.npz")["scores"]
            pred=.5*z["family"]+.25*mil[6]+.25*mil[11]
            ap=average_precision_score(y,pred)
            np.testing.assert_allclose(ap,ref[split+"_AP"],rtol=0,atol=1e-10)
            if split=="joint":
                tw=eval_twins_exact(z["ids"],z["labels"],z["folds"],pred,twins)
                assert tw["sub80_win"]==65 and tw["sub37_bidir"]==26
                _,_,cov,size=eval_topk_and_conformal(y,z["folds"],pred)
                assert f"{cov*100:.1f}% / {size:.2f}"==ref.conf80
            print(f"{split} AP {ap:.6f}",flush=True)
    pd.DataFrame(results,columns=["scale","split","layer","macro_ap"]).to_csv(out/"layers.csv",index=False)
    ep=pd.read_csv(EXT/"layer_3d_endpoints.csv")
    assert len(ep)==333 and ep.pair_key.nunique()==21 and ep.component.nunique()==6
    summary=pd.read_csv(EXT/"layer_3d_summary.csv")
    for t in summary.itertuples():
        a=ep[(ep.model==t.model)&(ep.layer==t.layer)]
        assert len(a)==37
        if t.mode.startswith("robust"):
            a=a[(a.base_gap>0)&(a.full_swap_delta.abs()>=.05)]
        cols=["pocket_minus_random_mean_pct","k_wins_of_20"]
        c=a.groupby(["component","pair_key"])[cols].mean().groupby(level=0).mean()
        np.testing.assert_allclose(c.median(),[t.median_delta_pp,t.median_k_of_20],atol=1e-9)
        assert len(c)==t.n_comp
    print("Verified 84 layer/split APs, 65/80 rankings, 26/37 bidirectional pairs and 18 spatial summaries.")

def compare(out):
    for name in ["dual_depth_model_eval","dual_depth_strict97_eval","layer_3d_endpoints","layer_3d_pairs","layer_3d_components","layer_3d_summary","layer_3d_paired_shifts"]:
        old=pd.read_csv(EXT/(name+".csv"))
        new=pd.read_csv(out/(name+".csv"))
        pd.testing.assert_frame_equal(old,new,check_exact=False,rtol=1e-8,atol=1e-8)
        print("Matched",name,len(new))

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["check","paper","scan","figures"],nargs="?",default="check")
    p.add_argument("--out",type=Path,help="Fresh results directory")
    a=p.parse_args()
    if not __debug__:
        p.error("Use Python without -O so numerical assertions stay enabled.")
    check_files()
    out=(a.out or ROOT/"runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    out.mkdir(exist_ok=False,parents=True)
    os.environ["PUL_RUN"]=str(out)
    os.environ["MPLCONFIGDIR"]=str(out/"mpl")
    def call(script,*args):
        print("Running",script.name,*args,flush=True)
        with (out/(script.stem+".log")).open("a",encoding="utf-8") as log:
            env=os.environ.copy()
            if script.name in ("eval_dual_depth_strict97.py","run_layer_3d_audit.py"):
                env.update(OPENBLAS_NUM_THREADS="20", OMP_NUM_THREADS="20", MKL_NUM_THREADS="20")
            subprocess.run([sys.executable,"-B",str(script),*map(str,args)],cwd=ROOT,stdout=log,check=True,env=env)
    quick(out)
    if a.mode=="paper":
        call(ROOT/"reproduce_paper.py","--refit","--out",out/"baseline")
        for f in ("eval_dual_depth_model","eval_dual_depth_strict97","run_layer_3d_audit"):
            call(EXT/(f+".py"))
        compare(out)
    if a.mode=="scan":
        for sc in ["35m","150m"]:
            for part in ["probe","fusion","compare"]:
                call(SCAN/(part+".py"),"--scale",sc,"--out",out/"refit")
    if a.mode=="figures":
        for f in ["make_figS2_exhaustive_3d","make_figS3_layer_drift_dual_depth"]:
            call(EXT/(f+".py"))
    print("Completed",a.mode,out)

if __name__=="__main__":
    run()

