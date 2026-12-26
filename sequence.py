"""Identity check against archived raw FASTA and sampling check on three real proteins."""
import sys
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from cohort import fasta
from encode import CFG, ROOT, extract, sha
import json


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    repo = ROOT/"PUL-GitHub/data"
    project = ROOT/"inputs/research_project"
    raw = project/"data/raw/r2025/PUL_12112023.faa"
    mf = project/"tmp/r2025/stage14_esm150m/stage14_protein_manifest.csv"
    frozen = np.load(repo/"replay/frozen_inputs.npz")
    ref = pd.read_csv(mf).set_index("protein_id").loc[frozen["protein_ids"]]
    np.testing.assert_array_equal(ref.pul_id,frozen["ids"][frozen["parent"]])
    seq = fasta(raw,set(ref.pul_id))
    assert len(ref)==len(seq)==1359
    ref["sequence"] = [seq[r.pul_id,r.Index] for r in ref.itertuples()]
    assert all(hashlib.sha256(r.sequence.encode()).hexdigest()==r.seq_sha256 for r in ref.itertuples())
    assert (ref.sequence.str.len().clip(upper=CFG["max_aa"])==ref.used_length).all()
    picks = [ref.index.get_loc(x) for x in ("PUL0190_14","PUL0302_21",ref.length.idxmin())]
    rows = []
    for name in CFG["models"]:
        if name!="t5":
            meta = json.loads((repo/f"dual/{name}_metadata.json").read_text())
            assert sha(raw)==meta["hashes"][raw.name] and sha(mf)==meta["hashes"][mf.name]
        arr, log = extract(name,ref.sequence.iloc[picks])
        if name=="35m":
            target = np.load(repo/"dual/train35.npz")["emb"][picks]
        elif name=="150m":
            target = np.concatenate([np.load(repo/f"dual/train150_{i}.npz")["emb"][picks] for i in range(3)],1)
        else:
            t = np.load(ROOT/"extension/archive/p1_1/prott5_mt_train12_v2.npz")
            np.testing.assert_array_equal(t["prot_ids"],frozen["protein_ids"])
            target = t["emb"][picks]
        if name!="t5":
            assert log["weights_sha256"]==meta["hashes"]["model.safetensors"]
        for L in range(target.shape[1]):
            errors = abs(target[:,L]-arr[f"L{L+1}"]).max(1)
            for i,pid in enumerate(ref.index[picks]):
                rows.append(dict(model=name,layer=L+1,protein_id=pid,max_abs=errors[i],
                        ln_check=log["max_ln_error"],model_sha256=log["weights_sha256"]))
        pd.DataFrame(rows).to_csv(out/"real_probe.csv",index=False)
    print("1359 SHA-256 values aligned")
    print(pd.DataFrame(rows).groupby("model").max_abs.max())


if __name__=="__main__":
    main(Path(sys.argv[1])/"sequence")
