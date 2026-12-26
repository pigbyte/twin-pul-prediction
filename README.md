# Twin PUL prediction

Analysis code for *Functional complementarity across ESM-2 layers enables PUL substrate prediction*.

The study compares whole-locus substrate predictions from CAZy family features and frozen ESM-2 representations. Protein-MIL fits a weighted classifier to proteins and pools the mean and maximum probability for each locus. The fixed dual-depth model combines the family score with the layer 7 and layer 12 MIL scores in proportions 0.50, 0.25 and 0.25.

**This is a source-only release.** The original analysis used a separate local study archive. No raw sequences, structures, labels, fold assignments, embeddings, predictions, experimental outputs, manuscripts or model weights are distributed here. A fresh checkout supports the source check below. Replaying the study requires additional inputs.

[中文说明](README_CN.md) · [Analysis guide and interpretation](TABLES.md) · [Code license](LICENSE)

## Check a fresh checkout

Run from the repository root with Python 3.11 or later. The source check uses only the standard library, reads the release manifests, verifies the published file hashes and compiles the Python files in memory.

```sh
python -B run.py --help
python -B run.py source
```

This verifies the source package only. Run without `-O` because the study uses assertions.

## Environment and inputs

The local reference environment used CPython 3.14.2 on Windows with CPU builds. Use a dedicated environment. The numerical and plotting dependencies are pinned in [requirements.txt](requirements.txt). For stages loading model libraries, use [requirements-models.txt](requirements-models.txt) with a matching PyTorch CPU wheel available in your package source. The version pins describe the reference installation. Availability on other platforms has not been tested.

```sh
python -m pip install -r requirements.txt
# For model-dependent stages
python -m pip install -r requirements-models.txt
```

The runner does not download datasets or checkpoints. It expects an authorized, trusted copy of the frozen inputs. Some historical scripts load NumPy object arrays with pickle enabled. Never supply untrusted archives, caches or model files.

- [manifest.csv](manifest.csv) uses paths relative to the repository root. [The nested manifest](PUL-GitHub/provenance/repository_sha256.csv) uses paths relative to `PUL-GitHub/`. Rows marked `source` cover files in this release. Rows marked `external` give only the expected relative paths, byte counts and SHA-256 fingerprints of separate inputs and reference files.
- For the top-level experiment commands, place all external files at the listed locations, preserving bytes and directory names. Keep the published scripts and manifests. The runner checks the curated archive even when running a single stage. These manifests are scoped to this release and exclude legacy workspaces.
- `PUL-GitHub/data/replay/` holds the cohort, scores and split metadata. `PUL-GitHub/data/dual/` holds layer tensors and the historical panel. `PUL-GitHub/PUL_scan42/results/` and `PUL-GitHub/experiments/layer_3d_drift/` provide reference predictions, tables and structural inputs.
- `inputs/` contains the local workspace extracts, coordinates and alignment records. Only the two required preprocessing modules are included here. The structural comparison also needs the external BLOSUM62 matrix. `extension/archive/` supplies fixed reference tables, intermediate arrays and enzyme screen inputs. The twin module has a separate six-file manifest.
- Checkpoints and tokenizer resources are separate. Model stages use local Hugging Face snapshots for the IDs in [settings.json](settings.json). Some scripts expect the original cache layout or a pinned revision. Numerical comparisons may depend on BLAS and thread count. The launcher selects one thread for most stages and 20 for specific archived refits.

Public upstream resources are listed in [LICENSE](LICENSE). The original databases alone do not recreate the curated folds, historical eligibility decisions, reference tables or intermediate caches. Rights to external resources remain with their providers.

## Replay with a complete local archive

```sh
python -B review.py --files
python -B run.py check --out runs/check01
python -B run.py paper mil --out runs/study01
python -B run.py controls mechanism --out runs/study01
python -B run.py refit extra diagnose stability --out runs/study01
python -B run.py twins --out runs/study01
```

`check` recomputes selected metrics from frozen predictions. `paper`, `mil` and the later stages can fit downstream models. `scan` refits the 42-layer panels. `extended` runs the P0/P1 analyses. `all` schedules the main stages, scan, extensions, plots and final comparisons. Some downstream analyses intentionally read archived scores, even after a refit. The `review` stage expects a complete run. Its 40 numerical comparisons cover 32 extension CSVs, seven primary CSVs and one candidate-set ledger.

Keep outputs under `runs/`. Use a fresh directory per study run and reuse it only for successive stages. The separate matched RBF-SVM script writes to `rbf_svm_joint/runs_out/` and is outside `all`. Avoid importing that script interactively because it starts fitting immediately.

## Run just the twin analysis

For this standalone route only, supply the six verified files listed in [twin_specificity/sources.csv](twin_specificity/sources.csv) under `twin_specificity/data/`, using the names in the `file` column. Install [twin_specificity/requirements.txt](twin_specificity/requirements.txt).

```sh
python -B twin_specificity/analyze.py --out twin_specificity/runs/trial
python -B twin_specificity/verify.py twin_specificity/runs/trial
```

The paired assignment statistic compares the total score under the recorded assignment with the total under the swapped assignment. A positive difference and two correct directional rankings are different outcomes. See [TABLES.md](TABLES.md) for denominators, layer selection and calibration caveats.
