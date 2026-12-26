"""Recompute paper endpoints and optionally refit the frozen-feature classifiers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from audits.mil_conformal.run_audit import INIT, check_groups, fit_panel, lr

REPO = Path(__file__).resolve().parent


def macro(y, scores):
    if not np.isfinite(scores).all():
        raise ValueError('Missing or nonfinite score in the evaluation panel')
    return float(average_precision_score(y,scores,average='macro')), float(roc_auc_score(y,scores,average='macro'))


def verify_inputs(folder):
    hashes = json.loads((folder/'checksums.json').read_text(encoding='utf-8'))
    for name,expected in hashes.items():
        with (folder/name).open('rb') as stream:
            if file_digest(stream,'sha256').hexdigest()!=expected:
                raise ValueError(f'Input checksum mismatch: {name}')


def refit(inputs, heldout, tolerance):
    y, mask, labels = inputs['Y'], inputs['fit_mask'], inputs['labels']
    parent = inputs['parent']
    vectors = inputs['protein_35m'].astype(float)
    x = {'family':inputs['family'].astype(float), 'mean':inputs['pul_35m'].astype(float)}
    x150 = inputs['pul_150m'].astype(float)
    sub = inputs['subfamily'].astype(float)
    groups, folds = heldout['groups'], heldout['folds']
    max_error = {}
    for fold in np.unique(folds):
        held = folds == fold
        check_groups(~held,held,groups)
        local_parents = pd.Index(np.flatnonzero(held)).get_indexer(parent)
        use = local_parents >= 0
        models = fit_panel(x,y,mask,vectors,parent,~held,{k:v[held] for k,v in x.items()},
                           vectors[use],local_parents[use],str(fold),labels,membership=None)
        for name, features, iterations in [('subfamily',sub,1000), ('esm150m_lr',x150,3000)]:
            panel = np.empty((held.sum(),len(labels)))
            for j in range(len(labels)):
                train = ~held & mask[:,j]
                panel[:,j] = lr(features[train],y[train,j],features[held],max_iter=iterations)
            models[name]=panel
        models['family_plus_150m']=(models['family']+models['esm150m_lr'])/2
        for name, pred in models.items():
            reference=heldout[name][held]
            np.testing.assert_allclose(pred,reference,rtol=0,atol=tolerance,err_msg=f'{name}, fold {fold}')
            max_error[name]=max(max_error.get(name,0.0),float(np.max(np.abs(pred-reference))))
    return max_error


def component_test(rows):
    # Shared groups on either side of a pair must receive the same sign.
    parent = {g:g for g in set(rows.group_a)|set(rows.group_b)}
    def root(g):
        while parent[g] != g:
            g=parent[g]
        return g
    for a,b in zip(rows.group_a,rows.group_b):
        parent[root(a)]=root(b)
    totals=defaultdict(float)
    for row in rows.itertuples(index=False):
        totals[root(row.group_a)]+=row.mean_35m-row.aa3_fixed_c
    effects=list(totals.values())
    observed=abs(sum(effects))
    tail=sum(abs(sum(s*d for s,d in zip(signs,effects)))>=observed-1e-12
             for signs in product((-1,1),repeat=len(effects)))
    return len(effects),tail/2**len(effects)


def paper_tables(folder, fit_again, tolerance):
    tables={}
    metrics, support, new_fits=[],[],[]
    with np.load(folder/'frozen_inputs.npz') as data:
        ids,labels,y=data['ids'],data['labels'],data['Y']
        if y.shape!=(421,13) or Counter(y.sum(1))!={1:289,0:132}:
            raise ValueError('Unexpected locus-by-substrate target matrix')
        for scale in ('35m','150m'):
            vectors=data['protein_'+scale].astype(float)
            parent=data['parent']
            pooled=np.stack([vectors[parent==i].mean(0) for i in range(len(ids))]).astype('float32')
            np.testing.assert_array_equal(pooled,data['pul_'+scale])
        for split in ('genus','joint'):
            with np.load(folder/(split+'_scores.npz')) as heldout:
                np.testing.assert_array_equal(heldout['ids'],ids)
                np.testing.assert_array_equal(heldout['labels'],labels)
                for fold in np.unique(heldout['folds']):
                    held=heldout['folds']==fold
                    check_groups(~held,held,heldout['groups'])
                    for j,name in enumerate(labels):
                        support.append((split,int(fold),name,int(y[held,j].sum())))
                for model in (*INIT,'subfamily','esm150m_lr','family_plus_150m','aa3_lr_fixed_c'):
                    ap,auc=macro(y,heldout[model])
                    metrics.append((split,model,ap,auc))
                if fit_again:
                    for model,err in refit(data,heldout,tolerance).items():
                        new_fits.append((split,model,err))
    tables['internal_macro']=pd.DataFrame(metrics,columns=['split','model','macro_ap','macro_auroc'])
    tables['test_fold_positives']=pd.DataFrame(support,columns=['split','fold','label','n_positive'])
    if fit_again:
        tables['refit_errors']=pd.DataFrame(new_fits,columns=['split','model','max_abs_score_error'])
    hist=pd.read_csv(folder/'historical_scores.csv',float_precision='round_trip')
    if hist.duplicated(['pul','label']).any() or hist.pul.nunique()!=93 or hist.label.nunique()!=6:
        raise ValueError('Incomplete historical evaluation panel')
    external=[]
    for label,g in hist.groupby('label'):
        for model in (*INIT,'archived_legacy_mean','archived_family_legacy_mean'):
            ap,auc=macro(g.Y,g[model])
            external.append((label,model,len(g),int(g.Y.sum()),ap,auc))
    detail=pd.DataFrame(external,columns=['label','model','n','n_positive','ap','auroc'])
    tables['historical_per_label']=detail
    tables['historical_macro']=detail.groupby('model',as_index=False)[['ap','auroc']].mean()
    twins=pd.read_csv(folder/'joint_twins.csv')
    selections={'all':twins,'same_subfamily_counts':twins[twins.same_subfamily_counts],
                'label_audited':twins[twins.clean_strict],
                'label_audited_same_counts':twins[twins.clean_strict & twins.same_subfamily_counts]}
    counts,tests=[],[]
    for name,rows in selections.items():
        n_pairs=len(rows[['pul_a','pul_b']].drop_duplicates())
        for model in ('family','subfamily','mean_35m','mean_150m','mil_mix','aa3_fixed_c'):
            counts.append((name,model,n_pairs,len(rows),int((rows[model]==1).sum()),int((rows[model]==0.5).sum())))
        groups,p=component_test(rows)
        tests.append((name,len(rows),groups,p))
    tables['twin_counts']=pd.DataFrame(counts,columns=['cohort','model','pairs','comparisons','correct','ties'])
    tables['twin_35m_vs_aa3']=pd.DataFrame(tests,columns=['cohort','comparisons','connected_components','two_sided_p'])
    sets=pd.read_csv(folder/'nested_sets.csv')
    group=sets.groupby(['split','model','target'])
    if not group.size().eq(289).all():
        raise ValueError('Unexpected conformal evaluation cohort')
    tables['nested_sets']=group.agg(coverage=('covered','mean'),mean_size=('size','mean')).reset_index()
    controls=pd.read_csv(folder/'structural_controls.csv',float_precision='round_trip')
    comparisons=[]
    for (pair,model,label),g in controls.groupby(['pair','model','label']):
        pocket=g[g.replicate==-1]
        random=g[g.replicate>=0]
        if len(pocket)!=1 or random.replicate.nunique()!=20 or len(random)!=20 or g.n_positions.nunique()!=1:
            raise ValueError('Mismatched pocket and distal controls')
        value=float(pocket.pct_of_full_swap.iloc[0])
        draws=random.pct_of_full_swap
        comparisons.append((pair,model,label,int(pocket.n_positions.iloc[0]),value,draws.mean(),int((draws>value).sum())))
    tables['structural_controls']=pd.DataFrame(comparisons,columns=['pair','model','label','residues','pocket_pct',
                                                                    'mean_distal_pct','n_distal_greater_of_20'])
    return tables


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=REPO/'data/replay')
    p.add_argument('--refit',action='store_true',help='Refit both five-fold panels and compare each held-out probability')
    p.add_argument('--tolerance',type=float,default=1e-8,help='Absolute per-score tolerance for fresh fits')
    p.add_argument('--out',type=Path,help='Write each result table as CSV into a new directory')
    args=p.parse_args()
    if args.tolerance<=0 or not np.isfinite(args.tolerance):
        p.error('tolerance must be positive and finite')
    verify_inputs(args.data)
    with threadpool_limits(limits=1):
        tables=paper_tables(args.data,args.refit,args.tolerance)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        for name,frame in tables.items():
            frame.to_csv(args.out/(name+'.csv'),index=False,lineterminator='\n')
    for key in ('internal_macro','historical_macro','twin_35m_vs_aa3'):
        print('\n'+key+'\n'+tables[key].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    if args.refit:
        print(f"\nLargest absolute held-out probability difference: {tables['refit_errors'].max_abs_score_error.max():.3g}")


if __name__=='__main__':
    main()
