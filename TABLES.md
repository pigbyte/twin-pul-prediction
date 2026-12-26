# Analysis guide

Paths are relative to the repository root. Commands in the middle column are stages of `python -B run.py` unless a separate script is named. These links identify the analysis that supplies each result. Some manuscript rows also depend on archived predictions, decisions or tables.

| Manuscript scope | Stage or script | Relevant implementation |
| --- | --- | --- |
| Table 1 and baseline comparisons | `paper`, `mil`, `baselines`, `dbcan` | [Replay and refits](PUL-GitHub/reproduce_paper.py), [strata and metrics](PUL-GitHub/audits/mil_conformal/run_audit.py), [baselines](baselines.py), [annotation controls](dbcan.py) |
| Table 1 matched RBF-SVM | Separate [RBF-SVM entry](rbf_svm_joint/run_rbf_svm_joint.py) | [Grouped inner tuning](PUL-GitHub/research_project/scripts/pul_rbf_study/models.py). Compare the tuned row separately from the fixed-C control |
| Table 2 | `mil` | [Nested calibration](PUL-GitHub/audits/mil_conformal/run_audit.py) and [verification](PUL-GitHub/audits/mil_conformal/verify_results.py). Use `nested_oof` |
| Table 3 and paired source-label checks | `mil` then `structure` | [Paired evaluation](PUL-GitHub/audits/mil_conformal/run_audit.py), [label audit](PUL-GitHub/audits/structural/audit_twin_labels.py) |
| S1–S4 supporting analyses | `paper`, `mil`, `baselines`, `extra` | [Cohort](cohort.py), [historical scores](PUL-GitHub/reproduce_paper.py), [attribution and swap checks](extra.py). Some controls use archived settings |
| S5–S9 structural analyses and layer scan | `structure`, `paper`, `scan` | [Structural checks](PUL-GitHub/audits/structural/), [layer audit](PUL-GitHub/experiments/layer_3d_drift/run_layer_3d_audit.py), [Mean probes](PUL-GitHub/PUL_scan42/probe.py), [MIL aggregation](PUL-GitHub/PUL_scan42/fusion.py) |
| S10 | `paper` | [Dual-depth fusion](PUL-GitHub/experiments/layer_3d_drift/eval_dual_depth_model.py) and [historical panel](PUL-GitHub/experiments/layer_3d_drift/eval_dual_depth_strict97.py) |
| S11 | `controls` | [P0-1](extension/p0_1_dual_depth_controls.py) evaluates 66 distinct layer pairs, 12 single layers and matched controls |
| S12 | `mechanism`, `diagnose`, `stability`, `extra` | [P0-2](extension/p0_2_complementarity_mechanism.py), [double exclusion](diagnose.py), [rank stability](stability.py), [permutation checks](extra.py) |
| S13–S14 | `norm`, `matched` | [P0-3](extension/p0_3_layernorm_confound.py) and [P0-4](extension/p0_4_matched_3d_controls.py) |
| S15 | `other`, `enzymes`, `overlap`, `history` | [Cross-model](extension/p1_1_cross_plm_validation.py), [enzyme screens](extension/p1_2_cross_task_enzymes.py), [internal overlap](extension/p1_3_strict97_overlap_audit.py), [historical strata](extension/p1_3_stratified_generalization.py) |
| S16 and Figures S12–S13 | `refit` then `extra`, `twins` | [Inner predictions](refit.py), [candidate sets](extra.py), [menus](menus.py), [paired assignment](twin_specificity/analyze.py), [independent checks](twin_specificity/verify.py) |

## Reading the estimates

- The two split schemes reuse 421 loci and 1,359 proteins. They use five folds with 79 genus groups or 60 joint components. Macro AP pools out-of-fold scores by class before averaging over the 13 classes. Unrecorded associations are coded as zero. Their experimental status is unknown.
- The 289 loci with a single recorded target define the candidate-set evaluation. The other 132 loci have no recorded target among these classes. Distinguish the 80 strict twin directions, the 37 pairs with both directions, and the 16 pairs also represented in the paired structural analysis. Shared loci and components make the observations dependent.
- The fixed L7+L12 result comes from a panel examined during model development. S10 selects a layer using inner Mean AP before applying the layer to MIL. S11 also evaluates MIL-based selection with L12 fixed and with both layers free. Use training-only selection estimates when describing the selection procedure. The historical panel has been revisited.
- S10 cross-fold candidate sets are a diagnostic with overlapping fits. Table 2 uses nested calibration for the original models. S16 uses [extra.py](extra.py) for fixed dual-depth scores and reads archived inner predictions if the refit is absent. Empirical coverage pertains to recorded labels.
- Original Rule C in P0-2 excludes test-fold endpoints, but the spatial heads used to produce the retained endpoints can have been fit on that fold. The original identifier is kept for archive compatibility. [C_refit](diagnose.py) excludes both the outer test fold and the scored inner fold when fitting the spatial heads. It is a sensitivity analysis on the same cohort.
- [Bootstrap draws](PUL-GitHub/PUL_scan42/compare.py) drop replicates that lack positives or negatives for any class. Use the `valid` column of [stability.py](stability.py) output as the denominator for `first` and `top5`. The simultaneous band covers the family of layer-pair contrasts conditional on the saved predictors.
- In P1-3 the 421-locus overlap check and the 408-locus historical training set define different reference genera. The historical output retains legacy keys `unseen51` and `seen42` for compatibility. Its JSON `n_loci` counts are 54 and 39 among the 93 scorable records. The 51 and 42 counts apply to the overlap check.

## Release scope

The analysis uses the original scoring rules, split definitions and numeric conventions. The public launcher adds a source check and an archive availability message. The original Rule C is labeled explicitly in the console and plotting code. The historical stratum keys are documented in place. These packaging changes do not change the numerical estimators. The release contains the active research modules, without the older development workspaces, exploratory apps or original publication bundle.
