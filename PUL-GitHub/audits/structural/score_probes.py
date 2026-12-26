"""Refit held-out linear heads and independently score the structural probes."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_inputs import (BLOCKS, FOLD_FILES, FROZEN, LABELS, OUT, PAIRS, PRIOR, WORK,
                          fasta, pair1_sequences, pair1_shell_positions)


def fit(x,y,w=None):
    scaler=StandardScaler().fit(x,sample_weight=w)
    clf=LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42,solver='lbfgs')
    clf.fit(scaler.transform(x),y,sample_weight=w)
    assert clf.n_iter_.max()<1000
    return lambda z: clf.decision_function(scaler.transform(np.atleast_2d(z)))


def vectors(scale):
    with np.load(FROZEN/f'esm2_{scale}_protein_embeddings.npz') as p:
        keys=p['protein_id'].astype(str)
        proteins=p['vector'].astype(float)
    with np.load(FROZEN/f'esm2_{scale}_pul_embeddings.npz') as p:
        pul=p['pul_id'].astype(str)
        means=p['embedding'].astype(float)
    return keys,proteins,pul,means


def positions(number):
    if number!=1:
        m=pd.read_csv(OUT/'shell_probe_manifest.csv').query('pair == @number')
        return dict(zip(m.probe,m.n_positions))|{'wild_type':0}
    _,_,diffs=pair1_sequences(fasta())
    sizes={name:sum(lo<=p<=hi for p in diffs) for name,(lo,hi) in BLOCKS.items()}
    shell_sizes={name:len(p) for name,p in pair1_shell_positions().items()}
    return {f'position_{p}':1 for p in diffs}|sizes|shell_sizes|{'wild_type':0,'full_protein':66,
            'unassigned_blocks':66-sum(sizes.values()),'mature_22_660':21}


def read_fold(split,ids):
    with np.load(FOLD_FILES[split]) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        folds,groups=z['folds'],z['groups']
    with np.load(PRIOR/f'{split}_oof.npz') as z, np.load(WORK/f'esm_scales/{split}_predictions.npz') as scales:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['folds'],folds)
        ref={k:z[k] for k in ('labels','mean','mil_mix')}
        np.testing.assert_array_equal(scales['ids'],ids)
        np.testing.assert_array_equal(scales['folds'],folds)
        ref['mean150']=scales['esm150m_lr'][:,pd.Index(scales['labels']).get_indexer(ref['labels'])]
    return folds,groups,ref


def score_all():
    rows,validation,fit_check=[],[],[]
    with np.load(LABELS) as z:
        ids=z['ids'].astype(str)
        y,labels,mask=z['Y'],z['labels'].astype(str),z['masks'][0].astype(bool)
    lookup=pd.Index(ids)
    for scale in ('35m','150m'):
        keys,proteins,pul,means=vectors(scale)
        means=means[pd.Index(pul).get_indexer(ids)]
        parent=lookup.get_indexer([k.split('_',1)[0] for k in keys])
        assert len(ids)==421 and len(keys)==1359 and min(parent)>=0
        counts=np.bincount(parent,minlength=len(ids))
        np.testing.assert_array_equal(np.stack([proteins[parent==i].mean(0) for i in range(len(ids))]).astype('float32'),means)
        index=pd.Index(keys)
        with np.load(OUT/f'shells_{scale}_vectors.npz') as z:
            all_probes=dict(zip(z['key'],z['vector'].astype(float)))
        if scale=='35m':
            with np.load(OUT/'pair1_35m_vectors.npz') as z:
                all_probes.update(zip(z['key'],z['vector'].astype(float)))
        for number,(pa,pb,_,_,target_labels) in PAIRS.items():
            if number==1 and scale=='150m':
                continue
            prot=index.get_indexer([pa,pb]); assert min(prot)>=0
            ii=parent[prot]
            assert list(counts[ii])==([6,6] if number==1 else [1,1])
            wild=proteins[prot]
            recoded=np.stack([all_probes[f'{number}|wild_type|{s}'] for s in 'ab'])
            for p,v,w in zip((pa,pb),recoded,wild):
                validation.append(dict(pair=number,scale=scale,protein=p,max_abs=abs(v-w).max(),
                    rmse=np.sqrt(np.mean((v-w)**2)),cosine=v@w/np.linalg.norm(v)/np.linalg.norm(w),
                    within_1e5=abs(v-w).max()<1e-5))
            # Anchor to frozen WT and add the recoded WT-to-probe difference.
            # For the exact whole-protein control, use the frozen partner vector itself.
            probe_sizes=positions(number)
            probes={name:np.stack([all_probes[f'{number}|{name}|{s}'] for s in 'ab'])-recoded+wild
                    for name in probe_sizes if name!='full_protein'}
            probes['full_protein']=wild[::-1]
            for split in ('genus','joint') if number==1 else ('joint',):
                folds,groups,ref=read_fold(split,ids)
                f=int(folds[ii[0]])
                assert folds[ii[1]]==f,(number,split,folds[ii])
                held=folds==f
                assert set(groups[held]).isdisjoint(groups[~held])
                for label,sign in zip(target_labels,(1,-1)):
                    j=list(labels).index(label)
                    a,b=y[ii,j]
                    assert (a,b)==((1,0) if sign==1 else (0,1)),(number,label,a,b)
                    tr=(~held)&mask[:,j]
                    truth=y[tr,j]
                    assert truth.sum()>=5 and (truth==0).sum()>=3
                    pp=tr[parent]
                    heads={f'mean_{scale}':fit(means[tr],truth)}
                    if scale=='35m':
                        heads['mil_35m']=fit(proteins[pp],y[parent[pp],j],1./counts[parent[pp]])
                    lineage=next(iter(heads))
                    for model,head in heads.items():
                        is_mean=model==lineage
                        baseline=head(means[ii] if is_mean else wild)
                        ref_col=list(ref['labels']).index(label)
                        archived=None
                        if scale=='150m':
                            archived=ref['mean150'][ii,ref_col]
                        else:
                            if is_mean:
                                archived=ref['mean'][ii,ref_col]
                            else:
                                mil=[]
                                for i in ii:
                                    scored=expit(head(proteins[parent==i]))
                                    mil.append((scored.max()+scored.mean())/2)
                                archived=ref['mil_mix'][ii,ref_col]
                        actual=expit(baseline) if is_mean else (np.asarray(mil) if archived is not None else None)
                        err=abs(archived-actual).max() if archived is not None else np.nan
                        if archived is not None:
                            assert err<1e-8,(number,split,label,model,err)
                        fit_check.append(dict(pair=number,split=split,fold=f,model=model,label=label,
                            n_train_pul=tr.sum(),positive_train_pul=truth.sum(),n_train_protein=pp.sum(),
                            n_holdout_groups=len(set(groups[held])),heldout_group_overlap=0,archived_max_abs=err,
                            pul_a=ids[ii[0]],pul_b=ids[ii[1]],n_proteins_a=counts[ii[0]],n_proteins_b=counts[ii[1]]))
                        full_input=means[ii]+(wild[::-1]-wild)/counts[ii,None] if is_mean else wild[::-1]
                        full=head(full_input)
                        full_components=sign*np.array([full[0]-baseline[0],baseline[1]-full[1]])
                        for name,value in probes.items():
                            x=means[ii]+(value-wild)/counts[ii,None] if is_mean else value
                            logits=head(x)
                            direct=head(x+(recoded-wild)/counts[ii,None] if is_mean else x+recoded-wild)
                            components=sign*np.array([logits[0]-baseline[0],baseline[1]-logits[1]])
                            base_gap=sign*(baseline[0]-baseline[1])
                            for direction,which in [('a_receiver',[0]),('b_receiver',[1]),('reciprocal',[0,1])]:
                                den=full_components[which].sum()
                                delta=components[which].sum()
                                n=probe_sizes[name]
                                pct=100*delta/den if abs(den)>1e-10 else np.nan
                                rows.append(dict(pair=number,split=split,fold=f,model=model,label=label,probe=name,
                                    direction=direction,n_positions=n,logit_a_wt=baseline[0],logit_b_wt=baseline[1],
                                    logit_a=logits[0] if 0 in which else baseline[0],logit_b=logits[1] if 1 in which else baseline[1],
                                    recoded_anchor_max_logit_shift=abs(direct-logits).max(),
                                    gap_before=base_gap,delta_gap=delta,gap_after=base_gap+delta,
                                    full_swap_delta=den,pct_of_full_swap=pct,pct_per_residue=pct/n if n else np.nan,
                                    reverses_ranking=(base_gap*(base_gap+delta)<0)))
    pd.DataFrame(validation).to_csv(OUT/'wild_type_encoding_check.csv',index=False)
    pd.DataFrame(fit_check).to_csv(OUT/'heldout_fit_checks.csv',index=False)
    return pd.DataFrame(rows)


def summarize_pairs(frame):
    p1=frame[frame.pair==1].copy()
    singles=p1[p1.probe.str.startswith('position_')].copy()
    singles['position']=singles.probe.str.removeprefix('position_').astype(int)
    dist=pd.read_csv(OUT/'alignment_columns.csv').query("pair==1 and alignment=='ungapped' and is_substitution")
    geom=dist[['pos_a','aa_a','aa_b','distance_A','distance_pooled_centroid_A','plddt']].rename(columns={'pos_a':'position'})
    singles=singles.merge(geom,on='position',validate='many_to_one')
    singles.to_csv(OUT/'pair1_single_mutations.csv',index=False)
    p1[~p1.probe.str.startswith('position_')].to_csv(OUT/'pair1_block_swaps.csv',index=False)
    tests=[]
    ranked=[]
    for (split,model,direction),part in singles.groupby(['split','model','direction']):
        part=part.assign(abs_delta=abs(part.delta_gap))
        for label in ['both_equal_weight',*part.label.unique()]:
            sub=part if label=='both_equal_weight' else part[part.label==label]
            summary=sub.groupby('position',as_index=False).agg(sensitivity=('abs_delta','mean'),
               distance_A=('distance_A','first'),plddt=('plddt','first'))
            assert len(summary)==66
            for conf,subset in [('all',summary),('plddt_ge70',summary[summary.plddt>=70])]:
                ordered=subset.sort_values(['sensitivity','position'],ascending=[False,True])
                top=ordered.iloc[:10].distance_A
                rest=ordered.iloc[10:].distance_A
                rho,p=spearmanr(ordered.distance_A,ordered.sensitivity)
                u,pu=mannwhitneyu(top,rest,alternative='two-sided',method='asymptotic')
                if conf=='all':
                    ranked.append(ordered.assign(split=split,model=model,direction=direction,label=label,
                                                 effect_rank=np.arange(1,len(ordered)+1)))
                tests.append(dict(split=split,model=model,direction=direction,label=label,confidence_subset=conf,
                    n=len(ordered),spearman_rho=rho,spearman_p=p,top_n=len(top),other_n=len(rest),
                    top_median_A=top.median(),other_median_A=rest.median(),mann_whitney_u=u,mann_whitney_p=pu,
                    top_positions='|'.join(map(str,ordered.head(10).position))))
    pd.DataFrame(tests).to_csv(OUT/'pair1_distance_tests.csv',index=False)
    pd.concat(ranked).to_csv(OUT/'pair1_sensitivity_ranks.csv',index=False)
    other=frame[frame.pair>1]
    random=other[other.probe.str.startswith('random_far_')].merge(
        pd.read_csv(OUT/'random_draw_manifest.csv'),on=['pair','probe'],validate='many_to_one')
    other[~other.probe.str.startswith('random_far_')].to_csv(OUT/'shell_swaps.csv',index=False)
    random.to_csv(OUT/'size_matched_random_swaps.csv',index=False)
    summaries=[]
    for (pair,model,label,direction),d in random.groupby(['pair','model','label','direction']):
        assert len(d)==20 and (d.n_pocket==d.n_drawn).all() and (d.n_drawn==d.n_positions).all()
        pocket=other.query('pair==@pair and model==@model and label==@label and direction==@direction and probe=="le12"').iloc[0]
        pc=pocket.pct_of_full_swap
        values=d.pct_of_full_swap.to_numpy()
        summaries.append(dict(pair=pair,model=model,label=label,direction=direction,n_pocket=d.n_pocket.iloc[0],
             n_far=d.n_far.iloc[0],n_random=len(d),distinct_draws=d.ref_positions.nunique(),
             pocket_delta=pocket.delta_gap,random_mean_delta=d.delta_gap.mean(),pocket_pct=pc,
             random_mean_pct=values.mean(),random_p025_pct=np.quantile(values,.025),random_p975_pct=np.quantile(values,.975),
             random_min_pct=values.min(),random_max_pct=values.max(),pocket_minus_random_mean_pct=pc-values.mean(),
             far_at_least_pocket=int(sum(values>=pc)),far_at_most_pocket=int(sum(values<=pc)),
             mc_upper_rank=(1+sum(values>=pc))/(len(values)+1),mc_lower_rank=(1+sum(values<=pc))/(len(values)+1),
             wild_gap=pocket.gap_before,full_swap_delta=pocket.full_swap_delta))
    pd.DataFrame(summaries).to_csv(OUT/'size_matched_random_summary.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        frame=score_all()
    summarize_pairs(frame)
    print(f'Scored {len(frame)} perturbation comparisons')
