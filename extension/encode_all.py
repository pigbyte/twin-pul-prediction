"""Frozen ESM-2. Persist every layer, one forward pass per distinct truncated sequence."""
from pathlib import Path
import argparse, os, time, csv, sys, hashlib, json, importlib.metadata
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import numpy as np
HERE=Path(__file__).resolve().parent
HASH={"35m":"e35647818e0e064351d4531ed480d225a002567b4b2b93ad3a9246d753150fc0",
      "150m":"c3f1da8aea53bddd32c246c86168c23b9fd72341fb9db9a94436f855f5053566"}

def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def inputs(a):
    project=a.base/"inputs/research_project"
    inp=a.base/"PUL-GitHub/data/replay/frozen_inputs.npz"
    fa=project/"data/raw/r2025/PUL_12112023.faa"
    mf=project/"tmp/r2025/stage14_esm150m/stage14_protein_manifest.csv"
    hashes={q.name:sha(q) for q in [inp,fa,mf,a.snapshot/"model.safetensors",a.snapshot/"config.json",a.snapshot/"vocab.txt"]}
    assert hashes["model.safetensors"]==HASH[a.scale]
    assert hashes[mf.name]=="f049dd4c02d69561430bb2d09f081b5b2917400ffda535ed77520a5d21282784"
    assert hashes[inp.name]=="a030c72a46b69e1d8a56d6369a4a304dc9bb9cfa2993ec175e09b8fc60f016c5"
    records={}
    for item in fa.read_text(encoding="utf8").split(">")[1:]:
        h,*s=item.splitlines();key=h.split(":")[0]
        assert key not in records
        records[key]="".join(s).upper().rstrip("*")
    with mf.open(encoding="utf-8-sig",newline="") as f: byid={r["protein_id"]:r for r in csv.DictReader(f)}
    with np.load(inp) as z:
        ids=z["protein_ids"];ref=z["protein_"+a.scale];parents=z["ids"][z["parent"]]
    assert len(ids)==len(byid)==1359
    seqs=[]
    for p,parent in zip(ids,parents):
        r=byid[p];s=records[p]
        assert r["pul_id"]==parent and int(r["length"])==len(s) and min(1020,len(s))==int(r["used_length"])
        assert hashlib.sha256(s.encode()).hexdigest()==r["seq_sha256"]
        seqs.append(s[:1020])
    return ids,seqs,ref,hashes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.set_defaults(base=HERE.parent)
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--check-only",action="store_true")
    p.add_argument("--scale",choices=list(HASH),required=True)
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--out",type=Path,default=HERE.parent/"runs/raw/cache")
    p.add_argument("--batch",type=int,default=1)
    a=p.parse_args()
    if not __debug__: p.error("Do not use -O")
    if not a.out.resolve().is_relative_to(HERE.parent/"runs"): p.error("Use --out runs/name/cache")
    if a.snapshot is None:
        cfg=json.loads((a.base/"settings.json").read_text())
        hub=Path(os.getenv("HF_HUB_CACHE",Path(os.getenv("HF_HOME",Path.home()/".cache/huggingface"))/"hub"))
        repo=hub/("models--"+cfg["models"][a.scale][0].replace("/","--"))
        a.snapshot=repo/"snapshots"/(repo/"refs/main").read_text().strip()
    a.snapshot=a.snapshot.resolve(strict=True)
    ids,seqs,ref,hashes=inputs(a)
    uniq=list(dict.fromkeys(seqs))
    first={s:i for i,s in reversed(list(enumerate(seqs)))}
    if a.batch>1: uniq.sort(key=lambda s:-len(s))
    print("Checked",a.scale,len(ids),len(uniq),flush=True)
    if a.check_only: return
    a.out.mkdir(exist_ok=True,parents=True)
    if (a.out/(a.scale+".npy")).exists(): p.error("Use a fresh output for completed embeddings")
    import torch
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer,AutoModel
    tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True)
    model=AutoModel.from_pretrained(a.snapshot,local_files_only=True,use_safetensors=True,add_pooling_layer=False).float().eval().to(a.device)
    layers=model.encoder.layer;dep=len(layers)
    assert dep==dict(zip(HASH,(12,30)))[a.scale]
    start=time.monotonic()
    prefix=a.out/a.scale
    part=prefix.with_suffix(".partial.npy")
    state=prefix.with_suffix(".progress.json")
    settings=dict(hashes=hashes,device=a.device,batch=a.batch,threads=a.threads,versions={k:importlib.metadata.version(k) for k in ("torch","transformers","numpy")})
    if state.exists():
        saved=json.loads(state.read_text())
        assert settings==saved["settings"]
        arr=np.load(part,mmap_mode="r+")
        n=saved["n"]
    else:
        arr=np.lib.format.open_memmap(part,mode="w+",dtype="float32",shape=(len(uniq),dep,ref.shape[1]))
        n=0
    which={s:i for i,s in enumerate(uniq)}
    with torch.inference_mode():
        for k in range(n,len(uniq),a.batch):
            b=uniq[k:k+a.batch]
            tokens=tok(b,return_tensors="pt",add_special_tokens=True,truncation=False,padding=True).to(a.device)
            assert tokens["input_ids"].shape==(len(b),max(map(len,b))+2)
            out=model(**tokens,output_hidden_states=True)
            h=out.hidden_states
            assert len(h)==dep+1
            for j,s in enumerate(b):
                vs=torch.stack([layer[j,1:1+len(s)].mean(0) for layer in (*h[1:dep],out.last_hidden_state)]).cpu().numpy()
                err=float(np.abs(vs[-1]-ref[first[s]]).max())
                if err>1e-4 or not np.isfinite(vs).all(): raise ValueError((k,ids[first[s]],err))
                arr[k+j]=vs
            done=k+len(b)
            if k==n or done%25<a.batch or done==len(uniq):
                arr.flush()
                tmp=state.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(settings=settings,n=done)),encoding="utf8")
                tmp.replace(state)
                print(a.scale,done,"of",len(uniq),round(time.monotonic()-start,1),"s",err,flush=True)
            del out,h
    index=[which[s] for s in seqs]
    error=float(np.abs(arr[index,-1]-ref).max())
    vecfile=prefix.with_suffix(".npy")
    np.save(vecfile,arr[index])
    prefix.with_suffix(".json").write_text(json.dumps(dict(**settings,proteins=len(ids),unique=len(uniq),depth=dep,
        max_final_error=error,sha256=sha(vecfile),revision=a.snapshot.name,fp="FP32",layer_index="block 1 through final post-LayerNorm"),indent=2),encoding="utf8")
    print("Finished",a.scale,error,flush=True)
if __name__=="__main__":
    main()
