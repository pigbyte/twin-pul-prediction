"""Compare outputs against separate snapshots; fail on missing outputs or unmatched values."""
import sys
from pathlib import Path
import csv
import json
import numpy as np
import pandas as pd
from encode import ROOT,sha,CFG

G = ROOT/"PUL-GitHub"
A = ROOT/"extension/archive"


def manifests():
    for base,manifest in [(G,G/"provenance/repository_sha256.csv"),(ROOT,ROOT/"manifest.csv")]:
        with manifest.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            file = (base/row["path"]).resolve()
            if not file.is_relative_to(base) or sha(file)!=row["sha256"]:
                raise ValueError(f"Hash mismatch: {file}")
        print(manifest.name,len(rows),"OK")


def verify(out):
    manifests()
    results = []
    def matches(name,df,ref):
        try:
            pd.testing.assert_frame_equal(df,ref,check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-8)
            results.append([name,len(df),"OK",""])
        except AssertionError as e:
            results.append([name,len(df),"DIFF",str(e)[:300]])

    for src in sorted(A.glob("*/*.csv")):
        rel = src.relative_to(A)
        new = pd.read_csv(out/"ext"/rel)
        old = pd.read_csv(src)
        matches(str(rel),new.drop(columns=["fit_sec_joint"],errors="ignore"),
                old.drop(columns=["fit_sec_joint"],errors="ignore"))
    for name in ["dual_depth_model_eval","dual_depth_strict97_eval","layer_3d_endpoints",
                 "layer_3d_pairs","layer_3d_components","layer_3d_summary","layer_3d_paired_shifts"]:
        matches("paper/"+name,pd.read_csv(out/f"paper/{name}.csv"),
                pd.read_csv(G/f"experiments/layer_3d_drift/{name}.csv"))
    pd.DataFrame(results,columns=["table","rows","status","note"]).to_csv(out/"tables_checked.csv",index=False)
    scan = []
    for model in ["35m","150m"]:
        for split in ("genus","joint"):
            for suffix in ("","_mil"):
                path = Path(model)/(split+suffix+".npz")
                new = np.load(out/"scan/refit"/path)
                ref = np.load(G/"PUL_scan42/results"/path)
                for key in ["scores","nested"]:
                    err = abs(new[key]-ref[key]).max()
                    scan.append([str(path),key,len(new[key]),err])
                    np.testing.assert_allclose(new[key],ref[key],atol=1e-8,rtol=0)
                if not suffix:
                    for key in ["folds","groups","ids","labels","Y","selected"]:
                        np.testing.assert_array_equal(new[key],ref[key])
    pd.DataFrame(scan,columns=["file","key","n","max_absolute_error"]).to_csv(out/"scan_checked.csv",index=False)
    orig = pd.read_csv(G/"data/replay/nested_sets.csv")
    now = pd.read_csv(out/"mil/conformal_per_pul.csv").query("method=='nested_oof'")
    keys = ["split","fold","target","pul","model"]
    ledger = now
    now = now[now.model.isin(orig.model.unique())][orig.columns]
    matches("nested_sets",now.sort_values(keys).reset_index(drop=True),orig.sort_values(keys).reset_index(drop=True))
    pd.DataFrame(results,columns=["table","rows","status","note"]).to_csv(out/"tables_checked.csv",index=False)
    assert pd.read_csv(out/"paper/baseline/refit_errors.csv").max_abs_score_error.max()<1e-8
    assert pd.read_csv(out/"refit/errors.csv").max_abs.max()<1e-8
    assert pd.read_csv(out/"baselines/metrics.csv").max_abs_error.max()<1e-8
    assert pd.read_csv(out/"baselines/alignment.csv").filter(regex="_error$").max().max()<1e-8
    assert json.loads((out/"structure/verification.json").read_text())["heldout_head_checks"]==26
    pair = pd.read_csv(out/"diagnose/pairs.csv")
    assert len(pair)==78
    cols = ["L_a","L_b"]
    full = pd.read_csv(out/"ext/p0_1/all_66_layer_pairs_35m.csv")
    pd.testing.assert_frame_equal(pair.sort_values(cols).reset_index(drop=True),
        full[pair.columns].sort_values(cols).reset_index(drop=True),atol=1e-8,rtol=0)
    for s in ("joint","genus"):
        for k in ("sel_mid_with_L12","sel_single","sel_best_pair"):
            path = Path("p0_1/nested_selection_log.json")
            assert json.loads((out/"ext"/path).read_text())[s][k] == json.loads((A/path).read_text())[s][k]
    assert json.loads((out/"extra/check.json").read_text())["graph"]["cross_fold"]==0
    probe = pd.read_csv(out/"sequence/real_probe.csv")
    assert len(probe)==162 and probe.max_abs.max()<1e-3
    assert probe[probe.layer==probe.groupby("model").layer.transform("max")].max_abs.max()<1e-5
    y = np.load(G/"data/replay/frozen_inputs.npz")
    np.testing.assert_array_equal(y["labels"],CFG["labels"])
    np.testing.assert_array_equal(y["Y"].sum(0),CFG["s1_counts"])
    table = pd.read_csv(out/"mil/conformal_summary.csv").query(
        "method=='nested_oof' and model in ['family','family_mean','family_mil','sym_triplet']")
    top = pd.read_csv(out/"mil/topk_summary.csv")
    table = table.merge(top,on=["split","model","n"],validate="many_to_one")
    assert len(table)==16 and (table.n==289).all()
    # Extend the upstream paired intervals to family_mean vs family as in PDF p.7.
    paired = pd.read_csv(out/"mil/conformal_paired_bootstrap.csv")
    intervals = []
    for (split,target),frame in ledger.groupby(["split","target"]):
        wide = frame.pivot(index=["pul","group"],columns="model",values="size")
        groups = wide.index.get_level_values("group")
        # CSV mixed genus names with integer component IDs. Recover numeric sort.
        g,ix = np.unique(groups.astype(int) if split=="joint" else groups,return_inverse=True)
        weights = np.random.default_rng(CFG["seed"]).multinomial(
            len(g),np.full(len(g),1/len(g)),size=CFG["bootstrap"])[:,ix]
        for model in ["family_mean","family_mil","sym_triplet"]:
            d = (wide.family-wide[model]).to_numpy()
            low,high = np.quantile(weights@d/weights.sum(1),[.025,.975])
            if model!="family_mean":
                ref = paired.query("method=='nested_oof' and metric=='size_reduction' and comparator=='family' and model==@model and split==@split and target==@target")
                np.testing.assert_allclose([d.mean(),low,high],ref[["difference","ci_low","ci_high"]].to_numpy()[0],atol=1e-10,rtol=0)
            intervals.append([split,target,model,d.mean(),low,high])
    key = ["split","target","model"]
    table = table.merge(pd.DataFrame(intervals,columns=key+["saved_vs_family","lo","hi"]),on=key,how="left",validate="one_to_one")
    table.to_csv(out/"table2.csv",index=False)
    failed = [r[0] for r in results if r[2]!="OK"]
    print("Table checks",len(results),"Differences",failed)
    if failed:
        raise ValueError("See tables_checked.csv")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Disable -O for validation.")
    if sys.argv[1:] == ["--files"]:
        manifests()
    else:
        out = Path(sys.argv[1]).resolve()
        if out != ROOT/"evidence" and not out.is_relative_to(ROOT/"runs"):
            raise SystemExit("Specify evidence or runs/name")
        verify(out)
