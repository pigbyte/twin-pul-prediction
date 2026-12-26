"""Re-score supplied dbCAN-sub hits and alignment files, no external binaries."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from extension import votes as v, homology as h
from cohort import components, validate_groups

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    sel = v.Y.sum(1)==1
    truth = v.Y[sel].argmax(1)
    rows = []
    for name,z in [("joint",h.j),("genus",h.g)]:
        np.testing.assert_array_equal(z["ids"],v.ids)
        np.testing.assert_array_equal(z["labels"],v.labels)
        s = z["family_mil"]
        hard = np.lexsort((-s,-v.frac_mat),axis=1)[:,0]
        for m,prob in [("votes",v.frac_mat),("base",s),("soft",.8*s+.2*v.frac_mat),
                       ("triple_soft",.8*z["sym_triplet"]+.2*v.frac_mat)]:
            correct = prob[sel].argmax(1)==truth
            if m=="votes":
                correct &= prob[sel].max(1)>0
            rows.append([name,m,average_precision_score(v.Y,prob),
                        roc_auc_score(v.Y,prob),correct.mean(),(hard[sel]==truth).mean()])
    pd.DataFrame(rows,columns=["split","model","ap","auc","top1","hard_family_mil_top1"]).to_csv(out/"metrics.csv",index=False)
    within = h.df_in
    hit = within.query("pident>=70 and qcov>=0.8 and tcov>=0.8 and alnlen>=50")
    group = components(h.g["groups"],[(h.ix[r.pul_q],h.ix[r.pul_t]) for r in hit.itertuples()])
    print("Raw alignment approximate groups and cross-fold hits (before local recheck):",
          len(set(group)),sum(hit.fold_q!=hit.fold_t))
    validate_groups(h.folds,h.g["groups"])
    hit[hit.fold_q!=hit.fold_t].to_csv(out/"raw_crossings.csv",index=False)
    np.savez_compressed(out/"votes.npz",ids=v.j["ids"],labels=v.j["labels"],votes=v.frac_mat)
    print(pd.read_csv(out/"metrics.csv").to_string(index=False))

if __name__=="__main__":
    main(Path(sys.argv[1])/"dbcan")
