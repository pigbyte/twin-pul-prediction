"""Shared paths and predeclared comparisons for the structural audit."""
from pathlib import Path
from hashlib import file_digest
import os

CODE = Path(__file__).resolve().parent
REPOSITORY = CODE.parents[1]
ROOT = Path(os.environ.get('PUL_DATA_ROOT', REPOSITORY)).resolve()
BUNDLE = ROOT if (ROOT / 'research_project').is_dir() else ROOT / 'outputs/PUL_Research'
OUT = Path(os.environ.get('PUL_STRUCTURE_OUTPUT', REPOSITORY / 'runs/STRUCTURAL_3D_POCKET_AUDIT')).resolve()
PROJECT = BUNDLE / 'research_project'
WORK = ROOT / 'work'
TMP = PROJECT / 'tmp/r2025'
RAW = PROJECT / 'data/raw/r2025'
FASTA = RAW / 'PUL_12112023.faa'
OFFICIAL = RAW / 'dbCAN-PUL_Feb-2025.xlsx'
LABELS = TMP / 'stage8c2/T8C2_INTERNAL_PRED.npz'
FROZEN = TMP / 'stage14_esm150m'
PRIOR = Path(os.environ.get('PUL_MIL_OUTPUT', REPOSITORY / 'runs/MIL_CONFORMAL_SUBFAMILY_AUDIT')).resolve()
LITERATURE = BUNDLE / 'archive/01_Paper_inputs_and_archived_results/07_文献核对'
ADJUDICATION = PROJECT/'outputs/PUL_MANUSCRIPT_20261115/tables/eight_records_source_adjudication.csv'
STRUCTURES = Path(os.environ.get('PUL_STRUCTURE_ROOT', ROOT / 'structures')).resolve()
MODEL_IDS = {'35m':'facebook/esm2_t12_35M_UR50D','150m':'facebook/esm2_t30_150M_UR50D'}
FOLD_FILES = {s:WORK / f'twins/supplement/{s}/predictions.npz' for s in ('genus','joint')}
PAIRS = {
    1: ('PUL0190_14', 'PUL0302_21', 'Q8AAU6', (377,463), ('pectin','arabinan')),
    2: ('PUL0004_2', 'PUL0041_3', 'Q48409', (172,361), ('beta-glucan','cellobiose')),
    3: ('PUL0466_1', 'PUL0594_5', 'P94531', (173,292), ('arabinan','xylan')),
    4: ('PUL0195_4', 'PUL0531_3', 'Q97M15', (163,374), ('cellobiose','chitin')),
}
BLOCKS = {'signal_1_21': (1,21), 'PF02018_60_182': (60,182),
          'PF22848_227_454': (227,454), 'PF06964_462_651': (462,651)}
SHELLS = {'le10':(0,10), 'le12':(0,12), 'le15':(0,15), 'gt12_le20':(12,20), 'gt20':(20,float('inf'))}
SEED = 20261101


def digest(path):
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def fasta():
    records = {}
    for item in FASTA.read_text(encoding='utf-8').split('>')[1:]:
        header, *seq = item.splitlines()
        key = header.split(':')[0]
        assert key not in records, key
        records[key] = ''.join(seq).upper().rstrip('*')
    return records


def pair1_sequences(records):
    a, b, *_ = PAIRS[1]
    sa, sb = records[a], records[b]
    assert len(sa)==len(sb)==660
    diffs = [p for p,(x,y) in enumerate(zip(sa,sb),1) if x!=y]
    assert len(diffs)==66
    return sa, sb, diffs


def pair1_shell_positions():
    import pandas as pd
    columns=pd.read_csv(OUT/'alignment_columns.csv')
    d=columns.query("pair==1 and alignment=='ungapped' and is_substitution")
    return {f'shell_{name}':d.loc[d.distance_A.gt(lo)&d.distance_A.le(hi),'pos_a'].astype(int).tolist()
            for name,(lo,hi) in SHELLS.items()}


def swap(sa, sb, columns):
    aa, bb = list(sa), list(sb)
    for p,q in columns:
        aa[p-1], bb[q-1] = bb[q-1], aa[p-1]
    return ''.join(aa), ''.join(bb)
