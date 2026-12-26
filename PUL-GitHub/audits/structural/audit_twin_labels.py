"""Apply the same paper/ontology rules to every Joint family-set comparison."""
import json
from collections import Counter
import re
import numpy as np
import pandas as pd

from audit_inputs import ADJUDICATION, LABELS, LITERATURE, OFFICIAL, OUT, PRIOR, WORK

HOST_CHILD={'glycosaminoglycan','mucin','human milk oligosaccharide'}
SCORES={'family':'score_family','subfamily':'score_subfamily','mean_35m':'score_mean',
        'mean_150m':'esm150m_lr','mil_mix':'score_mil_mix','aa3_fixed_c':'score_aa3'}


def tokenize(text):
    return set(filter(None,(x.strip().lower() for x in re.split(r'[,;]',text))))


def main():
    raw=pd.read_excel(OFFICIAL,sheet_name='Add_to_DB',dtype=str).fillna('').set_index('ID')
    lit=(pd.read_csv(LITERATURE/'cohort_literature_evidence.csv',dtype=str).fillna('')
         .groupby('pul_id')[['title','pmid']].agg(lambda values:' | '.join(dict.fromkeys(filter(None,values)))))
    raw_audit=json.loads((LITERATURE/'AUDIT_SUMMARY.json').read_text(encoding='utf-8'))
    assert raw_audit['literature_abstracts']==40
    evidence=pd.read_csv(ADJUDICATION,dtype=str).fillna('').set_index('pul_id')
    assert raw.index.is_unique and evidence.index.is_unique and len(evidence)==8
    evidence['provenance']='archived_eight_record_adjudication'
    evidence.loc['PUL0312']={
        'pmid':'19139238','database_substrate':'starch',
        'paper_evidence':'LsdA uses sucrose to synthesize levan; LsdB exolevanase degrades levan',
        'reason':'Paper documents fructan metabolism without establishing starch as the endpoint',
        'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC2655460/',
        'doi':'10.1128/AEM.01887-08','final_review_scope':'full-text abstract and substrate evidence',
        'adjudication':'flag source-to-database mismatch; preserve annotation','relabel_applied':'False',
        'provenance':'supplemental_primary_source'}
    evidence.loc['PUL0387']={
        'pmid':'20081036','database_substrate':'glycosaminoglycan',
        'paper_evidence':'Study demonstrates N-acetylglucosamine uptake/catabolism, including phosphorylation assays',
        'reason':'GlcNAc monomer utilization does not establish glycosaminoglycan polymer utilization',
        'url':'https://pubmed.ncbi.nlm.nih.gov/20081036/',
        'doi':'10.1128/JB.01418-09','final_review_scope':'source abstract and official locus assignment',
        'adjudication':'flag substrate granularity mismatch; preserve annotation','relabel_applied':'False',
        'provenance':'supplemental_primary_source'}
    for p,r in evidence.iterrows():
        assert r.pmid in re.findall(r'\d+',raw.at[p,'PMID'])
        assert r.database_substrate in tokenize(raw.at[p,'substrate_final'])
    cols=['split','a','b','label','fold']
    full=pd.read_csv(PRIOR/'twins_per_comparison.csv').query('split=="joint"').copy()
    scale=pd.read_csv(WORK/'esm_scales/twin_directions.csv').query('split=="joint"').copy()
    full=full.merge(scale[cols+['esm150m_lr','margin_150m']],on=cols,validate='one_to_one')
    assert len(full)==86 and len(full[['a','b']].drop_duplicates())==46
    with np.load(LABELS) as z:
        target=pd.DataFrame(z['Y'],index=z['ids'].astype(str),columns=z['labels'].astype(str))
    assert (full.score_mean==1).sum()==66
    records=[]
    for r in full.itertuples(index=False):
        a,b=r.a,r.b
        assert target.loc[a,r.label]+target.loc[b,r.label]==1
        positive=a if target.loc[a,r.label] else b
        original_a,original_b=raw.loc[a],raw.loc[b]
        terms_a=tokenize(original_a.substrate_final)
        terms_b=tokenize(original_b.substrate_final)
        assert r.label in (terms_a if positive==a else terms_b),(a,b,r.label)
        source_ids=[p for p in (a,b) if p in evidence.index]
        source_rows=evidence.loc[source_ids]
        kinds=[]
        if source_rows.database_substrate.eq('starch').any():
            kinds.append('starch_source_mismatch')
        if source_rows.database_substrate.eq('human milk oligosaccharide').any():
            kinds.append('hmo_source_mismatch')
        host_overlap=(('host glycan' in terms_a and bool(HOST_CHILD&terms_b)) or
                      ('host glycan' in terms_b and bool(HOST_CHILD&terms_a)))
        pectic_overlap=(('pectin' in terms_a and 'arabinan' in terms_b) or
                        ('pectin' in terms_b and 'arabinan' in terms_a))
        if host_overlap:
            kinds.append('host_parent_vs_related_label')
        if pectic_overlap:
            kinds.append('pectin_component_overlap')
        gag_source_mismatch=bool(source_rows.database_substrate.eq('glycosaminoglycan').any())
        if gag_source_mismatch:
            kinds.append('gag_monomer_source_mismatch')
        special={a,b}=={'PUL0190','PUL0532'}
        if special:
            assert pectic_overlap and not r.count_exact and not r.same_subfamily_counts
        out=dict(pair_key=f'{a}__{b}',pul_a=a,pul_b=b,label=r.label,record_positive=positive,fold=r.fold,
            raw_label_a=original_a.substrate_final,raw_label_b=original_b.substrate_final,
            cazy_a=original_a.cazymes_predicted_dbcan,cazy_b=original_b.cazymes_predicted_dbcan,
            organism_a=original_a.organism_name,organism_b=original_b.organism_name,
            pmid_a=original_a.PMID,pmid_b=original_b.PMID,
            verification_a=original_a.verification_final,verification_b=original_b.verification_final,
            in_forty_pmid_cohort_a=a in lit.index,in_forty_pmid_cohort_b=b in lit.index,
            audited_pmids_a=lit.at[a,'pmid'] if a in lit.index else '',audited_pmids_b=lit.at[b,'pmid'] if b in lit.index else '',
            source_title_a=lit.at[a,'title'] if a in lit.index else '',source_title_b=lit.at[b,'title'] if b in lit.index else '',
            source_flagged_puls='|'.join(source_ids),source_evidence=' | '.join(source_rows.paper_evidence),
            source_urls=' | '.join(source_rows.url),issue='|'.join(kinds) if kinds else 'no_targeted_flag',
            host_overlap=host_overlap,pectin_component_overlap=pectic_overlap,focal_0190_0532=special,
            same_family_counts=bool(r.count_exact),same_subfamily_counts=bool(r.same_subfamily_counts),
            clean_legacy_only=not (len(source_ids) and source_rows.provenance.eq('archived_eight_record_adjudication').any()),
            clean_documented_flags=not source_ids,clean_flags_plus_host=(not source_ids and not host_overlap),
            clean_requested_scope=not (set(kinds)-{'gag_monomer_source_mismatch'}),
            clean_strict=(not kinds),mean_numeric_gap=r.margin_mean,mean150_numeric_gap=r.margin_150m)
        out.update({m:getattr(r,key) for m,key in SCORES.items()})
        records.append(out)
    annotated=pd.DataFrame(records)
    annotated.to_csv(OUT/'joint_twins_all_86.csv',index=False,encoding='utf-8-sig')
    errors=annotated[annotated.mean_35m!=1].sort_values(['issue','pair_key','label'])
    assert len(errors)==20
    errors.to_csv(OUT/'joint_twins_20_misranked.csv',index=False,encoding='utf-8-sig')
    evidence.loc[sorted(set('|'.join(annotated.source_flagged_puls).split('|'))-{''})].to_csv(
        OUT/'joint_twins_source_adjudication.csv',encoding='utf-8-sig')
    summaries=[]
    cohorts={'all':annotated,'archived_eight_only_removed':annotated[annotated.clean_legacy_only],
             'documented_source_flags_removed':annotated[annotated.clean_documented_flags],
             'source_and_host_overlap_removed':annotated[annotated.clean_flags_plus_host],
             'requested_flags_no_gag_monomer_check':annotated[annotated.clean_requested_scope],
             'strict_no_targeted_flags':annotated[annotated.clean_strict],
             'strict_exact_subfamily_counts':annotated[annotated.clean_strict & annotated.same_subfamily_counts]}
    for name,d in cohorts.items():
        for model in SCORES:
            count=Counter(d[model])
            summaries.append(dict(cohort=name,model=model,n_pairs=d.pair_key.nunique(),n_comparisons=len(d),
                correct=count[1],ties=count[.5],wrong=count[0],strict_accuracy=count[1]/len(d)))
            assert set(count)<= {0,.5,1}
    pd.DataFrame(summaries).to_csv(OUT/'joint_twins_clean_summary.csv',index=False)
    (annotated.assign(is_correct=annotated.mean_35m.eq(1)).groupby('issue',as_index=False)
     .agg(n_pairs=('pair_key','nunique'),n_comparisons=('pair_key','size'),correct_35m=('is_correct','sum'))
     .assign(wrong_35m=lambda d:d.n_comparisons-d.correct_35m).to_csv(OUT/'joint_twins_flag_accounting.csv',index=False))
    print(f'{len(annotated)} comparisons from {annotated.pair_key.nunique()} pairs; '
          f'{len(errors)} original misrankings; {annotated.clean_strict.sum()} strict comparisons.',flush=True)


if __name__=='__main__':
    main()
