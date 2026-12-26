"""Read the four AFDB structures and construct the shell and random probes."""
import shlex
from collections import defaultdict
from itertools import product
import numpy as np
import pandas as pd

from audit_inputs import CODE, OUT, PAIRS, SEED, SHELLS, STRUCTURES, digest, fasta, pair1_sequences, swap

AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
              'ARNDCQEGHILKMFPSTWYV'))


def cif_loop(lines,prefix):
    start=next(i for i,s in enumerate(lines) if s.startswith(prefix+'.'))
    end=start
    while lines[end].startswith(prefix+'.'):
        end+=1
    keys=[x.split('.')[1] for x in lines[start:end]]
    for line in lines[end:]:
        if line.startswith('#'):
            break
        vals=shlex.split(line,posix=True) if '"' in line or "'" in line else line.split()
        assert len(vals)==len(keys),(prefix,line)
        yield dict(zip(keys,vals))


def structure(path):
    lines=path.read_text(encoding='utf-8').splitlines()
    polymer=''.join(AA[x['mon_id']] for x in cif_loop(lines,'_entity_poly_seq'))
    xyz, confidence, aas=defaultdict(dict),{},{}
    for atom in cif_loop(lines,'_atom_site'):
        assert atom['label_asym_id']=='A' and atom['pdbx_PDB_model_num']=='1'
        if atom['type_symbol'] in ('H','D'):
            continue
        idx=int(atom['label_seq_id'])
        assert idx==int(atom['auth_seq_id'])
        name=atom['label_atom_id']
        assert name not in xyz[idx],(path,idx,name)
        xyz[idx][name]=np.array([float(atom['Cartn_'+k]) for k in 'xyz'])
        aas[idx]=AA[atom['label_comp_id']]
        if name=='CA':
            confidence[idx]=float(atom['B_iso_or_equiv'])
    assert set(aas)==set(confidence)==set(range(1,len(polymer)+1))
    assert ''.join(aas[p] for p in sorted(aas))==polymer
    return polymer,xyz,confidence


def blosum62():
    lines=(CODE/'BLOSUM62.txt').read_text().splitlines()
    return {(row[0],aa):int(n) for line in lines[1:] for row in [line.split()]
            for aa,n in zip(lines[0].split(),row[1:],strict=True)}


def align(a,b,kind,matrix):
    # Global Gotoh with three end states. Gap of length k costs open+(k-1)*extend.
    # Tie order M, gap in B, gap in A. Gap states prefer starting after M on ties.
    opening,extension=(-11,-1) if kind=='blosum62' else (-2,-2)
    n,m=len(a),len(b)
    minus=-10**8
    score=np.full((3,n+1,m+1),minus,dtype=np.int32)
    prev=np.zeros((3,n+1,m+1),dtype=np.int8)
    s,g,h=score
    ps,pg,ph=prev
    s[0,0]=0
    for i in range(1,n+1):
        g[i,0]=opening+(i-1)*extension
        pg[i,0]=1 if i>1 else 0
    for j in range(1,m+1):
        h[0,j]=opening+(j-1)*extension
        ph[0,j]=2 if j>1 else 0
    for i,aa in enumerate(a,1):
        costs=[matrix[aa,bb] if kind=='blosum62' else (2 if aa==bb else -1) for bb in b]
        for j,cost in enumerate(costs,1):
            match,ga,gb=s[i-1,j-1],g[i-1,j-1],h[i-1,j-1]
            best=0 if match>=max(ga,gb) else (1 if ga>=gb else 2)
            ps[i,j]=best
            s[i,j]=max(match,ga,gb)+cost
            xo,xe=s[i-1,j]+opening,g[i-1,j]+extension
            yo,ye=s[i,j-1]+opening,h[i,j-1]+extension
            pg[i,j]=0 if xo>=xe else 1
            ph[i,j]=0 if yo>=ye else 2
            g[i,j]=max(xo,xe)
            h[i,j]=max(yo,ye)
    i,j=n,m
    state=int(np.argmax(score[:,n,m]))
    final=int(score[state,n,m])
    result=[]
    while i or j:
        old=int(prev[state,i,j])
        if state==0:
            result.append((i,j)); i-=1; j-=1
        elif state==1:
            result.append((i,0)); i-=1
        else:
            result.append((0,j)); j-=1
        state=old
    return result[::-1],final


def alignment_rows(number,kind,a,b,columns,ref_idx,geom):
    for i,(p,q) in enumerate(columns,1):
        x,y=a[p-1] if p else '-',b[q-1] if q else '-'
        pos=(p,q)[ref_idx]
        distance,minmid,plddt=geom.get(pos,(np.nan,np.nan,np.nan))
        yield dict(pair=number,alignment=kind,column=i,pos_a=p or None,pos_b=q or None,aa_a=x,aa_b=y,
                   is_substitution=bool(p and q and x!=y),is_indel=not bool(p and q),ref_pos=pos or None,
                   distance_A=distance,distance_pooled_centroid_A=minmid,plddt=plddt)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seqs=fasta()
    matrix=blosum62()
    assert all(matrix[x,y]==matrix[y,x] for x,y in matrix)
    struct_rows, all_rows, align_summary, probes, seq_rows, samples=[],[],[],[],[],[]
    for num,(pa,pb,acc,cat,_) in PAIRS.items():
        a,b=seqs[pa],seqs[pb]
        path=STRUCTURES/acc/f'AF-{acc}-F1-model_v6.cif'
        ref,xyz,confidence=structure(path)
        matches=(ref==a,ref==b)
        assert sum(matches)==1,(num,acc,len(ref),len(a),len(b),matches)
        ref_idx=matches.index(True)
        e1,e2=cat
        assert ref[e1-1]==ref[e2-1]=='E'
        centroids=[np.mean([xyz[p][at] for at in ('CD','OE1','OE2')],axis=0) for p in cat]
        midpoint=np.mean(centroids,axis=0)
        geom={p:(min(float(np.linalg.norm(x-c)) for x in atoms.values() for c in centroids),
                 min(float(np.linalg.norm(x-midpoint)) for x in atoms.values()),confidence[p]) for p,atoms in xyz.items()}
        struct_rows.append(dict(pair=num,reference=(pa,pb)[ref_idx],path=str(path),sha256=digest(path),
            len_a=len(a),len_b=len(b),ref_length=len(ref),match_a=matches[0],match_b=matches[1],
            cat_a=e1,cat_b=e2,motif_a=ref[e1-4:e1+3],motif_b=ref[e2-4:e2+3],
            plddt_a=confidence[e1],plddt_b=confidence[e2],median_plddt=np.median(list(confidence.values())),
            ca_A=np.linalg.norm(xyz[e1]['CA']-xyz[e2]['CA']),centroid_A=np.linalg.norm(centroids[0]-centroids[1]),
            **{f'{x}_{y}_A':np.linalg.norm(xyz[e1][x]-xyz[e2][y]) for x,y in product(('OE1','OE2'),repeat=2)}))
        mapping={}
        for kind in ('blosum62','simple','ungapped') if num==1 else ('blosum62','simple'):
            if kind=='ungapped':
                pair1_sequences(seqs)
                pairs,score=[(p,p) for p in range(1,len(a)+1)],None
            else:
                pairs,score=align(a,b,kind,matrix)
            ar=''.join(a[p-1] if p else '-' for p,q in pairs)
            br=''.join(b[q-1] if q else '-' for p,q in pairs)
            assert ar.replace('-','')==a and br.replace('-','')==b
            (OUT/f'pair{num}_{kind}.aligned.fasta').write_text(f'>{pa}\n{ar}\n>{pb}\n{br}\n',encoding='utf-8')
            rows=list(alignment_rows(num,kind,a,b,pairs,ref_idx,geom))
            all_rows.extend(rows)
            subs=[r for r in rows if r['is_substitution']]
            matches_count=sum(x==y for x,y in zip(ar,br))
            mapped=sum(p>0 and q>0 for p,q in pairs)
            align_summary.append(dict(pair=num,alignment=kind,score=score,columns=len(pairs),paired=mapped,
                matches=matches_count,identity_of_paired=matches_count/mapped,identity_of_all=matches_count/len(pairs),
                substitutions=len(subs),gap_columns=len(pairs)-mapped,ref_gap_columns=sum(r['ref_pos'] is None for r in rows),
                median_sub_distance_A=np.median([r['distance_A'] for r in subs]),
                **{f'n_{n}':sum(lo<r['distance_A']<=hi for r in subs) for n,(lo,hi) in SHELLS.items()}))
            mapping[kind]=set((p,q) for p,q in pairs if p and q)
            if num==1:
                continue

            def add(name, rs, chosen=None):
                pos=[(r['pos_a'],r['pos_b']) for r in rs]
                out_a,out_b=swap(a,b,pos) if chosen is None else chosen
                probes.append(dict(pair=num,probe=name,alignment=kind,n_positions=len(rs),
                    ref_positions='|'.join(str(r['ref_pos']) for r in rs),
                    columns='|'.join(str(r['column']) for r in rs)))
                seq_rows.extend(dict(pair=num,probe=name,side=side,sequence=seq)
                                for side,seq in [('a',out_a),('b',out_b)])

            pref='' if kind=='blosum62' else 'simple_'
            distances={n:[r for r in subs if lo<r['distance_A']<=hi] for n,(lo,hi) in SHELLS.items()}
            for name,values in distances.items():
                add(pref+name,values)
            add(pref+'all_substitutions',subs)
            if kind=='simple':
                continue
            add('full_protein',[r for r in rows if r['is_substitution'] or r['is_indel']],(b,a))
            rng=np.random.default_rng(np.random.SeedSequence([SEED,num]))
            pocket,far=distances['le12'],distances['gt20']
            assert len(far)>=len(pocket)
            for rep in range(1,21):
                rs=[far[i] for i in sorted(rng.choice(len(far),len(pocket),replace=False))]
                name=f'random_far_{rep:02d}'
                add(name,rs)
                samples.append(dict(pair=num,replicate=rep,probe=name,seed=SEED,seed_stream=num,
                                    n_pocket=len(pocket),n_far=len(far),n_drawn=len(rs),
                                    ref_positions='|'.join(str(r['ref_pos']) for r in rs),
                                    mean_distance_A=np.mean([r['distance_A'] for r in rs]) if rs else np.nan))
        primary,other=mapping['blosum62'],mapping['simple']
        for row in align_summary:
            if row['pair']==num:
                row.update(same_pairs_blosum_simple=len(primary&other),blosum_only=len(primary-other),simple_only=len(other-primary))
        print(f'{num}: structure matches {(pa,pb)[ref_idx]}, {len(primary&other)} shared paired columns',flush=True)
    for name,rows in [('structure_validation',struct_rows),('alignment_columns',all_rows),('alignment_summary',align_summary),
                      ('shell_probe_manifest',probes),('probe_sequences',seq_rows),('random_draw_manifest',samples)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)


if __name__=='__main__':
    main()
