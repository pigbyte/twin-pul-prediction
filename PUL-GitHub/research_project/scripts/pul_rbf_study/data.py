from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    'metadata_2025': 'data/r2025/pul_dataset_2025.csv',
    'features': 'data/r2025/pul_features_v2.npz',
    'labels': 'tmp/r2025/stage8c2/T8C2_INTERNAL_PRED.npz',
    'folds': 'tmp/r2025/stage11/stage11_outer_predictions.csv',
    'esm35': 'tmp/r2025/stage14_esm150m/esm2_35m_pul_embeddings.npz',
    'test_features': 'tmp/r2025/stage12/stage12_new_features_meta.csv',
    'test_esm': 'tmp/r2025/stage12/stage12_new_pul_emb.npz',
    'test_labels': 'tmp/r2025/stage12/stage12_new_label_map.csv',
    'cohorts': 'tmp/r2025/stage13_fixed/stage13_cohort_audit.csv',
    'test_manifest': 'tmp/r2025/stage12/stage12_version_manifest.csv',
    'historical': 'data/raw/v5/dbCAN-PUL_v5_05-10-2023.xlsx',
    'old_fasta': 'data/raw/r2025/PUL_12112023.faa',
    'hits90': 'tmp/r2025/stage12/stage12_homology_hits_90.csv',
    'hits70': 'tmp/r2025/stage12/stage12_homology_hits_70.csv',
    'homology_summary': 'tmp/r2025/stage12/stage12_homology_summary.json',
}
LABELS6 = ['alginate', 'arabinan', 'beta-glucan', 'human milk oligosaccharide', 'pectin', 'xylan']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def unique_index(ids):
    ids = list(map(str, ids))
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate PUL identifiers')
    return {x: i for i, x in enumerate(ids)}


def align(source_ids, target_ids, values):
    lookup = unique_index(source_ids)
    unique_index(target_ids)
    missing = set(map(str, target_ids)) - lookup.keys()
    if missing:
        raise ValueError(f'Missing feature identifiers: {sorted(missing)}')
    return np.asarray(values)[[lookup[str(x)] for x in target_ids]]


@dataclass
class Dataset:
    ids: np.ndarray
    labels: list[str]
    Y: np.ndarray
    mask: np.ndarray
    family: np.ndarray
    esm: np.ndarray
    groups: np.ndarray
    pmids: np.ndarray

    def subset(self, rows):
        return replace(self, **{k: getattr(self, k)[rows] for k in
                              ['ids', 'Y', 'mask', 'family', 'esm', 'groups', 'pmids']})


def validate(d):
    unique_index(d.ids)
    n = len(d.ids)
    if d.Y.shape != (n, len(d.labels)) or d.mask.shape != d.Y.shape:
        raise ValueError('Label/mask axes are misaligned')
    if len(set(d.labels)) != len(d.labels) or not set(np.unique(d.Y)) <= {0, 1}:
        raise ValueError('Invalid multilabel matrix')
    if any(len(x) != n for x in [d.family, d.esm, d.groups, d.pmids]):
        raise ValueError('Feature/metadata rows are misaligned')
    if np.any(d.family < 0) or not np.isfinite(d.family).all():
        raise ValueError('Invalid family features')
    if any(not str(x).strip() for x in d.groups):
        raise ValueError('Missing genus groups')


def tokens(value):
    return {x.strip().lower() for x in re.split('[,;]', str(value)) if x.strip()}


def load_internal(root=ROOT, embedding='stage14'):
    root = Path(root)
    with np.load(root / INPUTS['labels'], allow_pickle=False) as z:
        ids = z['ids'].astype(str)
        labels = z['labels'].astype(str).tolist()
        Y, mask, groups = z['Y'].astype(int), z['masks'][0].astype(bool), z['genera'].astype(str)
    with np.load(root / INPUTS['features'], allow_pickle=True) as f:
        family = align(f['ids'], ids, f['fam_binary']).astype(float)
        legacy = align(f['ids'], ids, f['esm_caz']).astype(np.float32).astype(float)
        vocab = f['fam_vocab'].astype(str).tolist()
        counts = align(f['ids'], ids, f['fam_count'])
        if not np.array_equal(family, (counts > 0).astype(float)):
            raise ValueError('Family count/presence disagreement')
    if embedding == 'stage14':
        with np.load(root / INPUTS['esm35'], allow_pickle=False) as e:
            esm = align(e['pul_id'], ids, e['embedding']).astype(float)
    elif embedding == 'legacy':
        esm = legacy
    else:
        raise ValueError('Unknown embedding source')
    meta = pd.read_csv(root / 'data/r2025/pul_dataset_2025.csv', dtype=str).fillna('')
    unique_index(meta.pul_id)
    papers = meta.set_index('pul_id').pmid.to_dict()
    d = Dataset(ids, labels, Y, mask, family, esm, groups,
                np.array([papers.get(x, '') or 'UNKNOWN:' + x for x in ids]))
    validate(d)
    return d, vocab


def load_folds(d, root=ROOT):
    raw = pd.read_csv(Path(root) / INPUTS['folds'])
    if raw.groupby('pul').fold.nunique().max() != 1:
        raise ValueError('Conflicting archived outer folds')
    mp = raw.drop_duplicates('pul').set_index('pul').fold.to_dict()
    if set(mp) != set(d.ids):
        raise ValueError('Outer fold identifiers differ from training cohort')
    folds = np.array([mp[x] for x in d.ids], dtype=int)
    if set(folds) != set(range(5)):
        raise ValueError('Original five outer folds are missing')
    for k in range(5):
        assert_disjoint(d.ids[folds != k], d.ids[folds == k], d.groups[folds != k], d.groups[folds == k])
    return folds


def assert_disjoint(train_ids, test_ids, train_groups=None, test_groups=None):
    if set(train_ids) & set(test_ids):
        raise ValueError('PUL ID leakage across train/test boundary')
    if train_groups is not None and set(train_groups) & set(test_groups):
        raise ValueError('Genus leakage across train/test boundary')


def historical_labels(d, root=ROOT):
    frame = pd.read_excel(Path(root) / INPUTS['historical']).fillna('')
    unique_index(frame.PULID)
    by_id = frame.set_index('PULID')
    if set(d.ids) - set(by_id.index):
        raise ValueError('Training PUL absent from historical release')
    raw = by_id.loc[d.ids, 'substrate_final'].astype(str)
    Y = np.array([[int(label in tokens(s)) for label in d.labels] for s in raw])
    return replace(d, Y=Y, mask=np.ones_like(Y, dtype=bool)), raw.to_dict()


def historical_eligibility(d, root=ROOT):
    """Use evidence present at the historical cutoff, never later evidence upgrades."""
    from label_policy import verification_class
    frame = pd.read_excel(Path(root) / INPUTS['historical']).fillna('').set_index('PULID')
    rows = []
    for pul in d.ids:
        raw = str(frame.loc[pul, 'verification_final'])
        category = verification_class(raw)
        # Existing project parser misses this standard wet-lab spelling. This
        # local audit correction does not modify the original evidence policy.
        if category == 'unknown' and re.search(r'\bq(?:rt)?[- ]?pcr\b', raw.lower()):
            category = 'wetlab_only'
        degradation = 'degrad' in str(frame.loc[pul, 'degradation_biosynthesis']).lower()
        eligible = degradation and category in {'wetlab_only', 'mixed_wet_and_computational'}
        rows.append({'pul_id': pul, 'verification_2023': raw, 'evidence_class_2023': category,
                     'degradation_2023': degradation, 'historically_eligible': eligible})
    ledger = pd.DataFrame(rows)
    return ledger.historically_eligible.to_numpy(dtype=bool), ledger


def base_families(value):
    out = []
    for part in re.split(r'[,;+|]', str(value).strip().upper()):
        part = re.sub(r'\(.*\)$', '', part.strip())
        m = re.match(r'([A-Z]{2,3}\d+)', part)
        if m:
            out.append(m.group(1))
    return out


def load_strict97(vocab, labels, root=ROOT):
    root = Path(root)
    cohorts = pd.read_csv(root / INPUTS['cohorts'])
    unique_index(cohorts.pul_id)
    keep = set(cohorts.loc[cohorts.in_strict97 == 1, 'pul_id'])
    meta = pd.read_csv(root / INPUTS['test_features']).fillna('')
    unique_index(meta.pul_id)
    hom = json.loads((root / INPUTS['homology_summary']).read_text())
    expected = set(meta.pul_id) - (set(hom['90']['puls']) | {'PUL0796'})
    if keep != expected or len(keep) != 97:
        raise ValueError('Frozen strict97/no90 membership changed')
    meta = meta.loc[meta.pul_id.isin(keep)].reset_index(drop=True)
    label_map = pd.read_csv(root / INPUTS['test_labels'], dtype=str).fillna('')
    unique_index(label_map.pul_id)
    label_map = label_map.set_index('pul_id').exact_labels.to_dict()
    manifest = pd.read_csv(root / INPUTS['test_manifest'], dtype=str).fillna('')
    unique_index(manifest.pul_id)
    manifest = manifest.set_index('pul_id')
    with np.load(root / INPUTS['test_esm'], allow_pickle=False) as e:
        lookup = unique_index(e['pul'])
        esm = np.array([e['emb'][lookup[x]] if x in lookup else np.full(480, np.nan)
                        for x in meta.pul_id], dtype=float)
    family = np.zeros((len(meta), len(vocab)))
    vi = unique_index(vocab)
    for i, r in enumerate(meta.itertuples()):
        # Same HMMER-family parsing as Stage 13 fixed; never learn vocabulary on test.
        for f in base_families(r.families_raw):
            if f in vi:
                family[i, vi[f]] = 1
    Y = np.array([[int(l in tokens(label_map[x])) for l in labels] for x in meta.pul_id])
    d = Dataset(meta.pul_id.to_numpy(), list(labels), Y, np.ones_like(Y, bool), family, esm,
                np.array([manifest.loc[x, 'organism_name'].split()[0] for x in meta.pul_id]),
                np.array([manifest.loc[x, 'pmid'] or 'UNKNOWN:' + x for x in meta.pul_id]))
    validate(d)
    return d


def fasta_records(path):
    head, seq = None, []
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith('>'):
            if head is not None:
                yield head, ''.join(seq).upper().rstrip('*')
            head, seq = line[1:].strip(), []
        else:
            seq.append(line.strip())
    if head is not None:
        yield head, ''.join(seq).upper().rstrip('*')


def overlap_audit(train, test, root=ROOT):
    root = Path(root)
    old = {}
    for head, seq in fasta_records(root / INPUTS['old_fasta']):
        fields = head.split(':')
        if len(fields) < 6 or fields[1] not in set(train.ids) or not seq:
            continue
        for kind, sequence in [('full_sequence', seq), ('encoder_input', seq[:1020])]:
            if kind == 'encoder_input' and fields[5].lower() != 'cazyme':
                continue
            key = (kind, hashlib.sha256(sequence.encode()).hexdigest())
            old.setdefault(key, set()).add((fields[1], fields[0]))
    cazy = pd.read_csv(root / INPUTS['test_features']).fillna('').set_index('pul_id').cazyme_genes.to_dict()
    sequence_rows, covered = [], set()
    for pul in test.ids:
        path = root / 'data/raw/r2025/new_faa' / (pul + '.faa')
        if not path.exists():
            continue
        covered.add(pul)
        for head, seq in fasta_records(path):
            if not seq:
                continue
            for kind, sequence in [('full_sequence', seq), ('encoder_input', seq[:1020])]:
                if kind == 'encoder_input' and head.split()[0] not in cazy[pul].split(';'):
                    continue
                for target_pul, target_protein in old.get((kind, hashlib.sha256(sequence.encode()).hexdigest()), []):
                    sequence_rows.append({'test_pul': pul, 'train_pul': target_pul,
                                          'test_protein': head.split()[0], 'train_protein': target_protein,
                                          'match': kind, 'query_length': len(seq)})
    seq_df = pd.DataFrame(sequence_rows, columns=['test_pul', 'train_pul', 'test_protein', 'train_protein', 'match', 'query_length'])
    hits = pd.read_csv(root / INPUTS['hits90'])
    hits = hits.loc[hits.pul_new.isin(test.ids) & hits.target_pul.isin(train.ids)].copy()
    if len(hits) and not ((hits.pid >= .90) & (hits.qcov >= .80)).all():
        raise ValueError('Cached 90% homology hits fail the frozen threshold')
    ids_overlap = set(train.ids) & set(test.ids)
    exclude = ids_overlap | set(seq_df.train_pul) | set(hits.target_pul)
    summary = {'training_test_id_overlap': sorted(ids_overlap),
               'sequence_test_puls_covered': len(covered), 'test_puls_missing_fasta': sorted(set(test.ids) - covered),
               'exact_sequence_or_encoder_match_pairs': len(seq_df),
               'cached_90pct_homology_pairs': len(hits), 'excluded_training_ids': sorted(exclude),
               'homology_rule': 'archived MMseqs hits: identity >=0.90 and query coverage >=0.80; exact-sequence and encoder-input hashes additionally checked',
               'scope': 'Available cached alignments and FASTA hashes; not a new exhaustive homology search.'}
    return exclude, summary, seq_df, hits
