"""Stage 14 curated *annotation* label rules, separate from confirmed negatives.

No predictive model score is used to choose mappings.  An unreported substrate
is UNKNOWN as a biological phenotype, not experimentally proven negative.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LABELS14 = (
    "alginate", "arabinan", "beta-glucan", "cellobiose", "chitin", "fructan",
    "galactomannan", "glycosaminoglycan", "host glycan",
    "human milk oligosaccharide", "mucin", "pectin", "starch", "xylan",
)

# These are narrow, documented ontology/grouping rules, NOT discovered by model tuning.
# They should be reviewed against the project's exact intended biological endpoint.
ACCEPTED_MAP = {
    "pectic polysaccharide": "pectin",
    "polygalacturonic acid": "pectin",
    "homogalacturonan": "pectin",
    "rhamnogalacturonan": "pectin",
    "inulin": "fructan",
    "hyaluronan": "glycosaminoglycan",
    "arabinoxylan": "xylan",
    "glucuronoarabinoxylan": "xylan",
    "lichenan": "beta-glucan",
}
# Not automatically mapped.  Different chemistry or insufficient context.
REVIEW_MAP = {
    "n-glycan": ("host glycan", "N-glycans need not be proven host-derived"),
    "o-glycan": ("host glycan", "O-glycans need not be proven host-derived"),
    "xylooligosaccharide": ("xylan", "oligosaccharide substrate != polymer phenotype"),
    "fbtps-3": ("pectin", "tea polysaccharide composition needs direct verification"),
    "alpha-glucan": ("starch", "also includes non-starch glucans"),
    "fructo-disaccharide": ("fructan", "degree of polymerization and linkage unclear"),
    "kestose": ("fructan", "oligosaccharide != polymer phenotype"),
    "nystose": ("fructan", "oligosaccharide != polymer phenotype"),
    "chitosan": ("chitin", "deacetylated chitin is chemically distinct"),
    "beta-mannan": ("galactomannan", "mannan does not imply galactose substitution"),
    "sucrose": ("fructan", "sucrose is a disaccharide, not a fructan"),
}

COMP_PATTERNS = (
    r"\bhomology\b", r"\bcomparative genomics\b", r"\bgene[- ]trait matching\b",
    r"\btarget[- ]decoy\b", r"\bin silico\b", r"\bcomputational\b",
    r"\bbioinformatic", r"\bstructural analysis\b", r"\bstrcutural analysis\b",
    r"\bdocking\b", r"\bprediction\b", r"\bpredicted\b",
    r"\bmodel(?:ling|ing)?\b", r"\bsequence similarity\b",
)
WET_PATTERNS = (
    r"\bgrowth (?:assay|experiment|curve|test|on)\b", r"\benzym(?:e|atic) assay\b",
    r"\benzyme activity\b", r"\bsubstrate utili[sz]ation assay\b",
    r"\b(?:gene |targeted )?knockout\b", r"\bdeletion mutant\b",
    r"\bbiochemical assay\b", r"\bculture assay\b", r"\bfermentation assay\b",
    r"\bwet[- ]lab\b", r"\bin vitro assay\b", r"\bexperimental(?:ly)? (?:validated|verified|confirmed)\b",
    # Bench techniques named by method rather than by "assay".
    # Added after auditing 2021/2023/2025 verification strings: RNA-Seq, microarray,
    # qPCR, LC-MS/HPAEC, TLC, ITC and lectin binding are bench experiments; they were
    # previously mis-binned as "unknown", which under-counted experimental evidence.
    r"\brna[- ]?seq\b", r"\bmicroarray\b", r"\bgene chips?\b",
    r"\brt[- ]?qpcr\b", r"\bqpcr\b", r"\brt[- ]?pcr\b",
    r"\btranscriptom", r"\bmetatranscriptom",
    r"\bmass spectrometry\b", r"\blc[- ]?ms\b", r"\bgc[- ]?ms\b",
    r"\bhplc\b", r"\bhpaec\b", r"\bthin layer chromatography\b", r"\btlc\b",
    r"\bisothermal titration calorimetry\b", r"\bitc\b",
    r"\bsurface plasmon resonance\b", r"\baffinity gel electrophoresis\b",
    r"\blectin binding assay\b", r"\bpolysaccharide (?:analysis|assay)\b",
    r"\bfosmid library screen\b", r"\bcosmid library screen\b",
    r"\bheterologous expression\b", r"\brecombinant protein expression\b",
    r"\bclone and expression\b", r"\bexpression of recombinant proteins\b",
)
NEG_PATTERNS = (r"\bnot tested\b", r"\buntested\b", r"\bno evidence\b", r"\bnot verified\b")
EMPTY = {"", "none", "nan", "n/a", "na", "null"}


def tokenize(value):
    if value is None:
        return []
    s = str(value).strip().lower()
    if s in EMPTY:
        return []
    return [x.strip() for x in re.split(r"[;,]", s) if x.strip() and x.strip() not in EMPTY]


@dataclass(frozen=True)
class LabelDecision:
    accepted: frozenset[str]
    proposed: tuple[tuple[str, str, str], ...]
    unknown_tokens: tuple[str, ...]


def decide_labels(raw_substrates):
    accepted: set[str] = set()
    proposed: list[tuple[str, str, str]] = []
    unknown: list[str] = []
    for token in tokenize(raw_substrates):
        if token in LABELS14:
            accepted.add(token)
        elif token in ACCEPTED_MAP:
            accepted.add(ACCEPTED_MAP[token])
        elif token in REVIEW_MAP:
            label, reason = REVIEW_MAP[token]
            proposed.append((token, label, reason))
        elif "fbtps" in token:
            proposed.append((token, "pectin", REVIEW_MAP["fbtps-3"][1]))
        else:
            unknown.append(token)
    return LabelDecision(frozenset(accepted), tuple(proposed), tuple(unknown))


WET_HINT = (
    r"\bassay", r"\bblot\b", r"\bchromatograph", r"\belectrophor", r"\bcalorimetr",
    r"\btitration\b", r"\bmutants?\b", r"\butili[sz]ation\b", r"\bassimilation\b",
    r"\bcoloni[sz]ation\b", r"\bproteomic", r"\btranscriptomic", r"\bsequencing\b",
    r"\bexpression\b", r"\bbinding\b", r"\bculture\b", r"\bfermentation\b",
    r"\bgrowth\b", r"\bhydrolysis\b", r"\bdegradation of\b", r"\benzyme activity\b",
)


def verification_class(value):
    """Only positive experimental evidence is wetlab. Unknown is NOT wetlab."""
    s = str(value).strip().lower() if value is not None else ""
    if s in EMPTY:
        return "empty"
    wet = any(re.search(p, s) for p in WET_PATTERNS) or any(re.search(p, s) for p in WET_HINT)
    comp = any(re.search(p, s) for p in COMP_PATTERNS)
    negative = any(re.search(p, s) for p in NEG_PATTERNS)
    if wet and negative:
        return "unknown"  # contradiction; manual source review needed
    if wet and comp:
        return "mixed_wet_and_computational"
    if wet:
        return "wetlab_only"
    if comp and not negative:
        return "computational_only"
    return "unknown"


def audit_label_map(df):
    """Produce per-PUL mapping ledger and conservative annotation positives.

    `mapped_labels` is a legacy claim to audit, *not* an independent authority.
    A 0 from absence of a positive is merely an annotation task pseudo-negative.
    """
    required = {"pul_id", "raw_tokens", "exact_labels", "mapped_labels"}
    if missing := required - set(df.columns):
        raise ValueError(f"label-map missing {sorted(missing)}")
    if df.pul_id.duplicated().any():
        raise ValueError("duplicate PUL IDs in label map")
    rows = []
    for r in df.itertuples(index=False):
        decision = decide_labels(r.raw_tokens)
        exact = set(tokenize(r.exact_labels)) & set(LABELS14)
        legacy = set(tokenize(r.mapped_labels)) & set(LABELS14)
        if exact - decision.accepted:
            # Exact label not mentioned in raw substrate; needs source reconciliation.
            flag = "EXACT_RAW_MISMATCH"
        else:
            flag = "OK"
        rows.append({
            "pul_id": str(r.pul_id), "raw_tokens": str(r.raw_tokens),
            "legacy_exact": ";".join(sorted(exact)),
            "legacy_mapped": ";".join(sorted(legacy)),
            "accepted_labels": ";".join(sorted(decision.accepted)),
            "proposed_labels": ";".join(f"{src}->{lab} ({why})" for src, lab, why in decision.proposed),
            "unmodelled_tokens": ";".join(decision.unknown_tokens),
            "legacy_only_not_approved": ";".join(sorted(legacy - decision.accepted)),
            "new_accepted_not_in_legacy": ";".join(sorted(decision.accepted - legacy)),
            "raw_exact_status": flag,
            "n_accepted": len(decision.accepted),
        })
    return __import__("pandas").DataFrame(rows)


def correction_long(predictions, ledger):
    """Return old and corrected annotation labels plus strict biological labels.

    y_biological = 1 for documented positives, NaN otherwise, because none of
    these releases supplies experimental per-substrate negatives. No claim of
    confirmed negatives is made.
    """
    import numpy as np
    df = predictions.copy()
    if not {"pul_id", "label", "y"} <= set(df.columns):
        raise ValueError("predictions require pul_id, label, y")
    if df.duplicated(["pul_id", "label"]).any():
        raise ValueError("duplicated PUL x label")
    accepted = {str(r.pul_id): set(tokenize(r.accepted_labels)) for r in ledger.itertuples()}
    if not set(df.pul_id).issubset(accepted):
        raise ValueError("some prediction PUL IDs lack mapping ledger rows")
    df["y_frozen"] = df["y"].astype(float)
    df["y_annotation_corrected"] = [float(lab in accepted[pid]) for pid, lab in zip(df.pul_id, df.label)]
    df["y_biological"] = np.where(df.y_annotation_corrected == 1, 1.0, np.nan)
    df["annotation_negative_not_verified"] = (df.y_annotation_corrected == 0).astype(int)
    return df
