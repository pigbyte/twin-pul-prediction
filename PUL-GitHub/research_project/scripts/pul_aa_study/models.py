from __future__ import annotations

import hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from threadpoolctl import threadpool_limits

from pul_rbf_study.models import SEED, eligible, inner_folds
from .features import FoldVocabulary

C_GRID = (0.1, 1., 10., 100.)
MIN_DF = 5


def classifier(C=1., seed=SEED):
    return LogisticRegression(C=C, class_weight='balanced', solver='liblinear',
                              max_iter=3000, random_state=seed)


def pipeline(C=1., min_df=MIN_DF, seed=SEED):
    return Pipeline([('vocab', FoldVocabulary(min_df)), ('norm', Normalizer(norm='l2')),
                     ('clf', classifier(C, seed))])


def fit_tuned(counts, y, groups, ids, jobs=4, seed=SEED, min_df=MIN_DF):
    counts, y, groups, ids = np.asarray(counts, object), np.asarray(y, int), np.asarray(groups), np.asarray(ids)
    if not eligible(y):
        raise ValueError('Insufficient eligible training targets')
    splits, info = inner_folds(y, groups, seed)
    cached, ledger = [], []
    for tr, va in splits:
        vec = FoldVocabulary(min_df).fit(counts[tr])
        norm = Normalizer(norm='l2')
        Xtr, Xva = norm.fit_transform(vec.transform(counts[tr])), norm.transform(vec.transform(counts[va]))
        cached.append((Xtr, y[tr], Xva, y[va]))
        names = vec.feature_names_
        ledger.append({'train_ids': ids[tr].tolist(), 'validation_ids': ids[va].tolist(),
                       'train_genera': sorted(set(groups[tr])), 'validation_genera': sorted(set(groups[va])),
                       'vocabulary': names, 'vocabulary_size': len(names),
                       'vocabulary_sha256': hashlib.sha256('\n'.join(names).encode()).hexdigest()})

    def evaluate(C):
        values = []
        for Xtr, ytr, Xva, yva in cached:
            model = classifier(C, seed).fit(Xtr, ytr)
            values.append(float(average_precision_score(yva, model.predict_proba(Xva)[:, 1])))
        return {'C': C, 'fold_ap': values, 'mean_ap': float(np.mean(values))}

    with threadpool_limits(limits=1):
        # Windows Python 3.14/liblinear crashed in native heap code under
        # concurrent threaded candidate fits in run01. Fit candidates serially;
        # this changes execution only, not folds, candidates or selection.
        trials = [evaluate(C) for C in C_GRID] if splits else []
        best = max(trials, key=lambda r: r['mean_ap'])['C'] if trials else 1.
        model = pipeline(best, min_df, seed).fit(counts, y)
    info.update(selected_C=best, trials=trials, inner_membership=ledger, fit_ids=ids.tolist(),
                n_training=len(y), n_positive=int(y.sum()), min_df=min_df,
                final_vocabulary_size=len(model.named_steps['vocab'].feature_names_),
                score_type='predict_proba', normalization='row L2 after training-vocabulary projection',
                tuning_metric='mean inner-fold AP', tie_break='first C in ascending declared grid')
    return model, info


def predict_bundle(bundle, counts, family=None, esm=None):
    if bundle.get('purpose') != 'deployment_only':
        raise ValueError('Expected deployment-only model bundle')
    counts = np.asarray(counts, dtype=object)
    n = len(counts)
    if (family is None) != (esm is None):
        raise ValueError('Fusion requires both family and ESM features')
    output = {'aa3mer_lr': np.full((n, len(bundle['labels'])), np.nan)}
    if family is not None:
        family, esm = np.asarray(family, float), np.asarray(esm, float)
        if family.shape != (n, bundle['family_dimension']) or esm.shape != (n, bundle['esm_dimension']):
            raise ValueError('Misaligned fusion feature dimensions')
        if not np.isfinite(family).all() or not np.isfinite(esm).all():
            raise ValueError('Nonfinite fusion features')
        output['fusion3_aa'] = np.full_like(output['aa3mer_lr'], np.nan)
    for j, label in enumerate(bundle['labels']):
        if label not in bundle['pipelines']:
            continue
        models = bundle['pipelines'][label]
        pa = models['aa3mer_lr'].predict_proba(counts)[:, 1]
        output['aa3mer_lr'][:, j] = pa
        if family is not None:
            pf = models['family_lr'].predict_proba(family)[:, 1]
            pe = models['esm_lr'].predict_proba(esm)[:, 1]
            output['fusion3_aa'][:, j] = (pf + pe + pa) / 3.
    return output
