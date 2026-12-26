from __future__ import annotations

import warnings
import numpy as np
from joblib import parallel_backend
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

# sklearn 1.9 warns even for explicit probability=False. Suppress only this
# compatibility notice; convergence, numerical and data warnings remain visible.
warnings.filterwarnings('ignore', message=r'The `probability` parameter was deprecated in 1.9.*', category=FutureWarning, module=r'sklearn\.svm\._base')

SEED = 20261101
GRID = {'clf__C': [0.1, 1., 10., 100.],
        'clf__gamma': ['scale', .0001, .001, .01],
        'clf__class_weight': [None, 'balanced', {0: 1., 1: 10.}]}
LR_GRID = {'clf__C': [0.1, 1., 10., 100.]}
MIN_POS, MIN_NEG, MIN_ROWS = 5, 3, 10


def eligible(y):
    return len(y) >= MIN_ROWS and int(np.sum(y)) >= MIN_POS and int(np.sum(y == 0)) >= MIN_NEG


def pipeline(kind, seed=SEED):
    clf = (SVC(kernel='rbf', probability=False, C=1., gamma='scale', class_weight='balanced',
               random_state=seed, cache_size=128) if kind == 'svm' else
           LogisticRegression(C=1., max_iter=3000, class_weight='balanced', solver='lbfgs', random_state=seed))
    return Pipeline([('scale', StandardScaler()), ('clf', clf)])


def inner_folds(y, groups, seed=SEED):
    """Choose usable genus-disjoint folds solely from the supplied training rows.

    If positives cannot support >=2 validation folds with both classes, do not
    replace genus grouping with a leaking random-PUL split: return explicit fallback.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    for k in (3, 2):
        if len(set(groups)) < k:
            continue
        for attempt in range(16):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                splits = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed + attempt).split(np.zeros(len(y)), y, groups))
            usable = [(tr, va) for tr, va in splits if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2]
            if len(usable) >= 2:
                for tr, va in usable:
                    if set(groups[tr]) & set(groups[va]) or set(tr) & set(va):
                        raise ValueError('Inner-fold leakage')
                return usable, {'status': 'tuned', 'n_splits': len(usable), 'requested_splits': k, 'split_seed': seed + attempt}
    return [], {'status': 'fixed_fallback_no_two_valid_genus_folds', 'n_splits': 0, 'split_seed': None}


def fit_tuned(X, y, groups, ids, kind='svm', seed=SEED, jobs=4):
    X, y, groups, ids = np.asarray(X, float), np.asarray(y, int), np.asarray(groups), np.asarray(ids)
    if not eligible(y) or not np.isfinite(X).all():
        raise ValueError('Invalid or insufficient training data')
    splits, info = inner_folds(y, groups, seed)
    model = pipeline(kind, seed)
    ledger = [{'train_ids': ids[tr].tolist(), 'validation_ids': ids[va].tolist(),
               'train_genera': sorted(set(groups[tr])), 'validation_genera': sorted(set(groups[va]))}
              for tr, va in splits]
    with threadpool_limits(limits=1), parallel_backend('threading', n_jobs=jobs):
        if splits:
            search = GridSearchCV(model, GRID if kind == 'svm' else LR_GRID,
                                  scoring='average_precision', cv=splits, n_jobs=jobs,
                                  refit=True, error_score='raise', return_train_score=False)
            search.fit(X, y)
            model = search.best_estimator_
            params, best_ap = search.best_params_, float(search.best_score_)
            trials = [{'params': p, 'mean_validation_ap': float(s), 'std_validation_ap': float(sd)}
                      for p, s, sd in zip(search.cv_results_['params'], search.cv_results_['mean_test_score'], search.cv_results_['std_test_score'])]
        else:
            model.fit(X, y)
            params = {k: v for k, v in model.get_params().items() if k in (GRID if kind == 'svm' else LR_GRID)}
            best_ap, trials = None, []
    info.update(selected_params=params, inner_mean_ap=best_ap, trials=trials, inner_membership=ledger,
                fit_ids=ids.tolist(), n_training=len(y), n_positive=int(y.sum()), score_type='decision_function' if kind == 'svm' else 'predict_proba')
    return model, info


def fit_lr(X, y, seed=SEED):
    with threadpool_limits(limits=1):
        return pipeline('lr', seed).fit(np.asarray(X, float), y)


def scores(model, X):
    X = np.asarray(X, float)
    if isinstance(model.named_steps['clf'], SVC):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def predict_bundle(bundle, X):
    if bundle.get('purpose') != 'deployment_only':
        raise ValueError('Expected a deployment bundle')
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != bundle['embedding_dimension'] or not np.isfinite(X).all():
        raise ValueError('Expected finite N x embedding_dimension matrix')
    output = np.full((len(X), len(bundle['labels'])), np.nan)
    for j, label in enumerate(bundle['labels']):
        if label in bundle['pipelines']:
            output[:, j] = scores(bundle['pipelines'][label], X)
    return output
