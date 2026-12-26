from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from pul_rbf_study.data import INPUTS, fasta_records, unique_index

AMINO = frozenset('ACDEFGHIKLMNPQRSTVWY')
MANIFEST = 'tmp/r2025/stage14_esm150m/stage14_protein_manifest.csv'
MAX_AA = 1020


def kmer_counts(sequences, max_aa=MAX_AA):
    """Within-protein windows only; unsupported residues break a window."""
    counts = Counter()
    for raw in sequences:
        seq = str(raw).upper().replace(' ', '').rstrip('*')
        if max_aa is not None:
            seq = seq[:max_aa]
        seq = ''.join(c if c in AMINO else 'X' for c in seq)
        for i in range(len(seq) - 2):
            token = seq[i:i + 3]
            if 'X' not in token:
                counts[token] += 1
    return dict(counts)


def vocabulary(counts, min_df=5):
    df = Counter()
    for row in counts:
        if any(len(k) != 3 or not set(k) <= AMINO or v <= 0 for k, v in row.items()):
            raise ValueError('Invalid amino-acid 3-mer count')
        df.update(row.keys())
    return sorted(k for k, n in df.items() if n >= min_df)


class FoldVocabulary(TransformerMixin, BaseEstimator):
    """Learn document frequency only from the records passed to fit."""
    def __init__(self, min_df=5):
        self.min_df = min_df

    def fit(self, X, y=None):
        self.feature_names_ = vocabulary(X, self.min_df)
        if not self.feature_names_:
            raise ValueError('Empty training-fold 3-mer vocabulary')
        self.vocabulary_ = {k: i for i, k in enumerate(self.feature_names_)}
        self.n_fit_rows_ = len(X)
        return self

    def transform(self, X):
        check_is_fitted(self, 'vocabulary_')
        values, columns, pointers = [], [], [0]
        for row in X:
            for k, n in row.items():
                j = self.vocabulary_.get(k)
                if j is not None:
                    values.append(n)
                    columns.append(j)
            pointers.append(len(values))
        return csr_matrix((np.asarray(values, dtype=float), columns, pointers),
                          shape=(len(X), len(self.vocabulary_)), dtype=float)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_')
        return np.asarray(self.feature_names_, dtype=object)


def load_counts(root, ids):
    """Exactly match Stage14 CAZyme membership and verify full sequence hashes."""
    root = Path(root)
    ids = np.asarray(ids).astype(str)
    unique_index(ids)
    wanted = set(ids)
    manifest = pd.read_csv(root / MANIFEST, dtype={'pul_id': str, 'protein_id': str})
    if manifest.duplicated(['pul_id', 'protein_id']).any():
        raise ValueError('Duplicate manifest protein')
    expected = manifest.loc[manifest.pul_id.isin(wanted)]
    if set(expected.pul_id) != wanted:
        raise ValueError('Missing PUL in Stage14 protein manifest')
    by_pair = {(r.pul_id, r.protein_id): r for r in expected.itertuples()}
    seqs, seen, records = {p: [] for p in ids}, set(), []
    for head, raw in fasta_records(root / INPUTS['old_fasta']):
        parts = head.split(':')
        if len(parts) < 6 or parts[1].strip() not in wanted or parts[5].strip().lower() != 'cazyme':
            continue
        pair = (parts[1].strip(), parts[0].strip())
        if pair not in by_pair or pair in seen:
            raise ValueError('CAZyme selection differs from Stage14 manifest')
        seq = raw.upper().replace(' ', '').rstrip('*')
        r = by_pair[pair]
        if (hashlib.sha256(seq.encode()).hexdigest() != r.seq_sha256 or
                len(seq) != int(r.length) or min(MAX_AA, len(seq)) != int(r.used_length)):
            raise ValueError('Sequence identity/length differs from Stage14 manifest')
        seen.add(pair)
        seqs[pair[0]].append(seq)
        records.append({'pul_id': pair[0], 'protein_id': pair[1], 'length': len(seq),
                        'used_length': min(MAX_AA, len(seq)), 'seq_sha256': r.seq_sha256})
    if seen != set(by_pair):
        raise ValueError('Missing manifest proteins in FASTA')
    counts = np.empty(len(ids), dtype=object)
    counts[:] = [kmer_counts(seqs[p]) for p in ids]
    rows = [{'pul_id': p, 'n_proteins': len(seqs[p]),
             'total_residues': sum(len(s) for s in seqs[p]),
             'used_residues': sum(min(MAX_AA, len(s)) for s in seqs[p]),
             'valid_3mer_windows': sum(counts[i].values()), 'distinct_3mers': len(counts[i])}
            for i, p in enumerate(ids)]
    if any(not row for row in counts):
        raise ValueError('An internal PUL has no usable 3-mers')
    return counts, pd.DataFrame(rows), pd.DataFrame(records)
