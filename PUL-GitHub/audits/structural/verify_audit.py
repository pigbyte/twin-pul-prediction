"""Reconcile the deliverables with the frozen inputs and each other."""
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd

from audit_inputs import (ADJUDICATION, CODE, FASTA, FOLD_FILES, FROZEN, LABELS, LITERATURE, OFFICIAL,
                          OUT, PAIRS, PRIOR, ROOT, WORK, digest)


def file_manifest():
    structures=pd.read_csv(OUT/'structure_validation.csv')
    former=pd.read_csv(PRIOR/'input_sha256.csv').set_index('path').sha256
    former.index=former.index.str.replace('\\', '/', regex=False)
    files=[FASTA,OFFICIAL,LABELS,ADJUDICATION,*FOLD_FILES.values(),PRIOR/'input_sha256.csv',
           PRIOR/'twins_per_comparison.csv',WORK/'esm_scales/twin_directions.csv',
           LITERATURE/'cohort_literature_evidence.csv',LITERATURE/'AUDIT_SUMMARY.json']
    files += [FROZEN/f'esm2_{scale}_{unit}_embeddings.npz' for scale in ('35m','150m') for unit in ('protein','pul')]
    files += [FROZEN/'stage14_protein_manifest.csv']
    files += [base/f'{split}_{stem}.npz' for base,stem in [(PRIOR,'oof'),(WORK/'esm_scales','predictions')]
              for split in ('genus','joint')]
    prior_lit=json.loads((LITERATURE/'AUDIT_SUMMARY.json').read_text(encoding='utf-8'))['files_sha256']
    manifest=[]
    for path in files:
        key=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else 'mil_results/'+path.name
        sha=digest(path)
        reference=former.get(key,prior_lit.get(path.name,'') if path.parent==LITERATURE else '')
        if reference:
            assert sha==reference,(path,sha,reference)
        manifest.append(dict(path=key,sha256=sha,reference_match=True if reference else None))
    for r in structures.itertuples(index=False):
        sha=digest(Path(r.path))
        assert sha==r.sha256
        manifest.append(dict(path=r.path,sha256=sha,reference_match=True))
    pd.DataFrame(manifest).to_csv(OUT/'input_sha256.csv',index=False)
    return len(manifest)


def main():
    for f in CODE.glob('*.py'):
        ast.parse(f.read_text(encoding='utf-8'),filename=f.name)
    n_inputs=file_manifest()
    wt=pd.read_csv(OUT/'wild_type_encoding_check.csv')
    assert len(wt)==14 and (wt.max_abs<1e-5).all()
    fit=pd.read_csv(OUT/'heldout_fit_checks.csv')
    assert (fit.heldout_group_overlap==0).all() and fit.archived_max_abs.max()<1e-8
    s=pd.read_csv(OUT/'pair1_single_mutations.csv')
    assert len(s)==66*2*2*2*3 and s.position.nunique()==66
    assert ((s.drop_duplicates('position').distance_A<=10).sum()==0)
    assert s.query('position in [7,15]').drop_duplicates('position')[['aa_a','aa_b']].values.tolist()==[['I','L'],['A','T']]
    rk=s.groupby(['probe','split','model','label']).delta_gap.agg(list)
    for a,b,both in rk:
        assert abs(a+b-both)<1e-10
    for name in ['shell_swaps','size_matched_random_swaps','pair1_block_swaps','pair1_single_mutations']:
        d=pd.read_csv(OUT/f'{name}.csv')
        with np.load(LABELS) as z:
            target=pd.DataFrame(z['Y'],index=z['ids'].astype(str),columns=z['labels'].astype(str))
        signs={(pair,label):int(target.loc[spec[0].split('_')[0],label]-target.loc[spec[1].split('_')[0],label])
               for pair,spec in PAIRS.items() for label in spec[-1]}
        signed=np.array([signs[p,l] for p,l in zip(d.pair,d.label)])
        np.testing.assert_allclose(signed*(d.logit_a-d.logit_b),d.gap_after,atol=1e-10,rtol=0)
        np.testing.assert_allclose(d.gap_before+d.delta_gap,d.gap_after,atol=1e-10,rtol=0)
        np.testing.assert_allclose(100*d.delta_gap/d.full_swap_delta,d.pct_of_full_swap,atol=1e-10,rtol=0)
        assert d.recoded_anchor_max_logit_shift.max()<1e-4
    random=pd.read_csv(OUT/'random_draw_manifest.csv')
    assert random.groupby('pair').replicate.nunique().tolist()==[20,20,20]
    positions=pd.read_csv(OUT/'alignment_columns.csv').query("alignment=='blosum62' and is_substitution")
    for r in random.itertuples(index=False):
        d=positions[positions.pair==r.pair]
        picked=set(map(int,r.ref_positions.split('|')))
        assert len(picked)==r.n_drawn==int((d.distance_A<=12).sum())
        assert picked<=set(d.loc[d.distance_A>20,'ref_pos'].astype(int))
    all_twins=pd.read_csv(OUT/'joint_twins_all_86.csv')
    misranked=pd.read_csv(OUT/'joint_twins_20_misranked.csv')
    clean=all_twins[all_twins.clean_strict]
    assert len(all_twins)==86 and len(misranked)==20 and len(clean)==36
    assert all_twins.mean_35m.sum()==66 and clean.mean_35m.sum()==35
    assert not (clean.issue!='no_targeted_flag').any()
    for pair,d in all_twins.groupby('pair_key'):
        assert d.issue.nunique()==d.clean_strict.nunique()==1,pair
    checks=dict(n_source_hashes=n_inputs,n_wt_vectors=len(wt),max_wt_embedding_delta=float(wt.max_abs.max()),
        max_oof_prob_delta=float(fit.archived_max_abs.max()),heldout_head_checks=len(fit),
        pair1_single_scan_score_rows=len(s),random_draws=len(random),n_twins=len(all_twins),
        original_errors=len(misranked),strict_comparisons=len(clean),strict_correct_35m=int(clean.mean_35m.sum()))
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
