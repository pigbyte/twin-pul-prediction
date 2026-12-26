"""Canonical input. Missing annotations, unknown folds and zero labels are distinct."""
import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from encode import CFG, signatures, sha

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def read(file, cols):
    x = pd.read_csv(file, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if set(cols)-set(x):
        raise ValueError(f"{file} requires {cols}")
    if x[list(cols)].apply(lambda c:c.str.strip().eq("").any()).any():
        raise ValueError(f"Blank required field in {file}")
    return x


def fasta(file, targets):
    """Stage 14 format. No guessing of the family column."""
    seq = {}
    current = None
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            if line.startswith(">"):
                fields = line[1:].strip().split(":")
                current = None
                if len(fields)<6:
                    raise ValueError(f"Invalid dbCAN header: {line[:75]}")
                if fields[1] in targets and fields[5].strip().lower()=="cazyme":
                    current = (fields[1],fields[0])
                    if current in seq:
                        raise ValueError("Duplicate FASTA record")
                    seq[current] = ""
            elif current:
                seq[current] += line.strip()
    return seq


def tokens(s):
    return set(t.strip() for t in re.split(r"[,|]",s) if t.strip())


def counts(values, owner, n):
    vocab = sorted(set().union(*values))
    idx = {t:i for i,t in enumerate(vocab)}
    x = np.zeros((n,len(idx)),float)
    for tags,p in zip(values,owner,strict=True):
        for tag in tags:
            x[p,idx[tag]] += 1
    return x,vocab


def trimer(s):
    lookup = {c:i for i,c in enumerate(ALPHABET)}
    a = np.array([lookup.get(c,-1) for c in s],int)
    j = (a[:-2]>=0)&(a[1:-1]>=0)&(a[2:]>=0)
    x = np.bincount((400*a[:-2]+20*a[1:-1]+a[2:])[j],minlength=8000)
    return x/max(1,x.sum())


def components(genus, edges):
    parent = list(range(len(genus)))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i,g in enumerate(genus):
        parent[root(first.setdefault(g,i))] = root(i)
    for i,j in edges:
        parent[root(i)] = root(j)
    return np.array([root(i) for i in range(len(genus))])


def get_hits(folder, proteins):
    path = folder/"hits.csv"
    if not path.exists():
        return None
    h = read(path,["query","target","identity","qcov","tcov","length","evalue","bits"])
    for k in ["identity","qcov","tcov","length","evalue","bits"]:
        h[k] = pd.to_numeric(h[k],errors="raise")
        if not np.isfinite(h[k]).all() or (h[k]<0).any():
            raise ValueError(k)
    if (h[["identity","qcov","tcov"]]>1).any().any():
        raise ValueError("identity and coverage must be fractions")
    if (set(h["query"])|set(h.target))-set(proteins.protein_id):
        raise ValueError("Unknown hit protein")
    return h[h.evalue<=1e-3].sort_values("bits",ascending=False,kind="stable")


def validate_groups(f, group):
    if len(np.unique(f))!=CFG["folds"]:
        raise ValueError("Expected five folds")
    if any(len(set(f[group==g]))!=1 for g in np.unique(group)):
        raise ValueError("Group crosses folds")


class Data:
    def __init__(self, folder, labels=None):
        self.path = Path(folder)
        self.labels = CFG["labels"] if labels is None else labels
        self.loci = a = read(self.path/"loci.csv", ["pul_id","genus",*self.labels])
        self.prot = b = read(self.path/"proteins.csv", ["pul_id","protein_id","family"])
        if a.pul_id.duplicated().any() or b.protein_id.duplicated().any() or set(a.pul_id)!=set(b.pul_id):
            raise ValueError("Check unique IDs and PUL coverage")
        if "sequence" not in b:
            seq = fasta(self.path/"proteins.faa", set(a.pul_id))
            pairs = list(zip(b.pul_id,b.protein_id))
            if set(pairs)!=set(seq):
                raise ValueError("FASTA and manifest do not agree")
            b["sequence"] = [seq[k] for k in pairs]
        b.sequence = b.sequence.str.upper().str.removesuffix("*")
        if not b.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWYXBZUO]+").all():
            raise ValueError("Invalid sequence")
        self.ids, self.genus = a.pul_id.to_numpy(str), a.genus.to_numpy(str)
        self.y = a[self.labels].to_numpy(int)
        if not np.isin(self.y,[0,1]).all():
            raise ValueError("Expected 0/1 annotations")
        self.n = len(a)
        self.owner = b.pul_id.map(dict(zip(self.ids,range(self.n)))).to_numpy(int)
        self.m = np.bincount(self.owner)
        self.families = [{t.split("_")[0] for t in tokens(s)} for s in b.family]
        if not all(self.families):
            raise ValueError("Missing family")
        self.count,self.vocab = counts(self.families,self.owner,self.n)
        self.family = (self.count>0).astype(float)
        if "subfamily" not in b:
            raise ValueError("Supply raw subfamily column, even if blank for PUL0034")
        raw = list(map(tokens,b.subfamily))
        self.subcount,self.subvocab = counts(raw,self.owner,self.n)
        self.sub = (self.subcount>0).astype(float)
        self.hits = get_hits(self.path,b)
        self.edges = []
        self.hit_owner = dict(zip(b.protein_id,self.owner))
        if self.hits is not None:
            for r in self.hits.itertuples():
                if r.identity>=.7 and min(r.qcov,r.tcov)>=.8 and r.length>=50:
                    self.edges.append((self.hit_owner[r.query],self.hit_owner[r.target]))
        self.joint = components(self.genus,self.edges)

    def folds(self, kind, make=False):
        if kind=="joint" and self.hits is None and "component" not in self.loci:
            raise ValueError("Need verified hits.csv or archived component column")
        group = self.genus if kind=="genus" else self.joint
        if kind=="joint" and "component" in self.loci:
            group = self.loci.component.to_numpy(str)
            if "" in group:
                raise ValueError("Blank component")
            if any(len(set(group[self.joint==k]))>1 for k in set(self.joint)):
                raise ValueError("Archived components split a genus or homology edge")
        if make:
            target = np.where(self.y.sum(1)>0,self.y.argmax(1),-1)
            cv = StratifiedGroupKFold(5,shuffle=True,random_state=CFG["seed"])
            f = np.full(self.n,-1)
            for k,(_,te) in enumerate(cv.split(self.y,target,group)):
                f[te]=k
        else:
            f = self.loci[kind+"_fold"].to_numpy(int)
        validate_groups(f,group)
        validate_groups(f,self.genus)
        return f,group

    def inspect(self,f,group):
        tr = np.array([self.y[f!=k].sum(0) for k in np.unique(f)])
        return dict(loci=self.n, proteins=len(self.prot), single=int(sum(self.m==1)),
            positive_counts=self.y.sum(0).tolist(),single_label=int(sum(self.y.sum(1)==1)),
            background=int(sum(self.y.sum(1)==0)), families=len(self.vocab),subfamilies=len(self.subvocab),
            groups=len(np.unique(group)), fold_sizes=np.unique(f,return_counts=True)[1].tolist(),
            min_train_pos=tr.min(0).tolist(), empty_test_classes=int(sum((self.y.sum(0)==tr).ravel())),
            verified_supplied_edges=self.hits is not None,
            duplicate_sequences_across_folds=int((self.prot.assign(fold=f[self.owner])
                .groupby("sequence").fold.nunique()>1).sum()))

    def pool(self,x):
        a = np.zeros((self.n,x.shape[1]))
        np.add.at(a,self.owner,x)
        return a/self.m[:,None]

    def kmers(self):
        out = np.zeros((self.n,8000))
        for i,s in zip(self.owner,self.prot.sequence):
            out[i] += trimer(s)
        return out/self.m[:,None]

    def embeddings(self,path,name):
        with np.load(path,allow_pickle=False) as a:
            meta = json.loads(str(a["metadata"]))
            if meta["model"]!=name or meta["max_aa"]!=CFG["max_aa"] or not np.array_equal(a["signature"],signatures(self.prot)):
                raise ValueError("Wrong model, truncation or protein order/sequence")
            out = {k:a[k].astype(float) for k in a if k.startswith("L")}
        for x in out.values():
            if x.shape!=(len(self.prot),CFG["models"][name][2]) or not np.isfinite(x).all():
                raise ValueError("Embedding size or values")
        return out,meta


def enzyme_groups(seqs,threshold=.25):
    sets = [{s[j:j+3] for j in range(len(s)-2)} for s in seqs]
    return components(range(len(sets)), ((i,j) for i,a in enumerate(sets) for j,b in enumerate(sets[:i])
        if len(a&b)/max(1,len(a|b))>=threshold))
