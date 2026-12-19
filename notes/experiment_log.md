# Experiment Log — `CrystVarPro-DualViewL1` (C2DB STEM Lattice-`a`)

All model development, feature engineering, hyperparameter selection, and ablations were performed on the `2,766` locked `dev_train_ids` (`data/splits/splits_v1.json`). The `389` internal `audit_ids` split and `352` official `test` targets were excluded from Phases 1–3 development and evaluated once each after model freeze.

Dataset: `knc6/microscopygpt-c2db-stem` (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`, `3,155` train / `352` test; official metric `round(MAE, 4)` in `jarvis_leaderboard/rebuild.py`).

---

## Phase 1 — Data Audit, Locked Splits, Baselines, and Initial Hybrid Selector

### Exp 1.1: Split Hygiene, Duplicate Diagnostics, and Prompt Verification
- **Hypothesis**: Near-duplicate polymorph crops or shared reduced formulas across folds would inflate naive random-split CV; pairing representative near-duplicate-grouped CV (`rep_folds`) with formula-grouped CV (`group_folds`) and a held-out internal `audit_ids` split will expose out-of-composition generalization.
- **Experiment**: Constructed `data/splits/splits_v1.json` (`2,766` `dev_train_ids`, `389` `audit_ids`, disjoint union `3,155`; `75` shift-invariant FFT `corr >= 0.85` same-formula clusters kept intact within folds; `1,808` unique dev formulas disjoint across `group_folds`). Verified that all `3,155` training caption targets lie on a `0.01 Å` grid (`"{0:.2f}"`) and that test prompts supply only the chemical formula.
- **Result**: Split audit confirmed zero cross-split ID overlap, zero cross-fold formula overlap in `group_folds`, and zero split near-duplicate clusters.
- **Decision**: Freeze `splits_v1.json` across all subsequent phases.

### Exp 1.2: Paradigm Comparison and Phase 1 Hybrid Error Budget
- **Hypothesis**: Combining multi-estimator lattice-basis candidates with out-of-fold composition and orientation-preserving image features under L1 posterior-median decoding will substantially outperform geometry-only and learning-only baselines.
- **Experiment**: Evaluated strictly out-of-fold on `dev_train_ids` (`n = 2,766`):
  - `BrezelSTEM` geometry baseline: `0.4260 Å` MAE.
  - Phase 1 autocorrelation/FFT/peak solver baseline: `0.3517 Å` MAE (candidate oracle `0.01275 Å`).
  - Scratch orientation-preserving L1 MLP (`comp + img`): `0.0815 Å` (`rep_folds`) / `0.0803 Å` (`group_folds`). Orientation ablation confirmed that preserving image `X` vs. `Y` axes reduces image-only MAE because `Surface([0, 0, 1])` encodes crystal-axis conventions along image rows versus columns.
  - Phase 1 hybrid (`Candidate Selector + Laplace Posterior Median + L1 Cal`): `0.01770 Å` continuous (`0.01658 Å` on `0.01 Å` grid) `rep_folds` / `0.02232 Å` (`0.02114 Å` on `0.01 Å` grid) `group_folds`.
- **Result**: Hybrid selection reduced MAE by `~20x` relative to pure geometry and `~4x` relative to learning alone.
- **Decision**: Decompose remaining `0.0166–0.0211 Å` error before Phase 2. Diagnosis localized four bottlenecks: (1) missing non-primitive/diagonal/`2x`/`sqrt(2)`/broken-C3 candidates (`0.01275 Å` oracle), (2) `30.8%` of total AE from `11` noise-only blank frames (`max < 200`), (3) uncalibrated 2D STEM forward scoring, and (4) `a` vs. `b` anisotropy and supercell multiplicity swaps.

---

## Phase 2 — Sub-Pixel B-Spline Geometry, Crystallographic Descriptors, Calibrated VarPro Solver, and Dual-View Selector

### Exp 2.1: Multi-Estimator Cubic B-Spline Candidate Generator
- **Hypothesis**: Adding zero-phase matched filtering, separable 4-tap analytical cubic B-spline sub-pixel lag refinement, joint `120°` hexagonal estimation, and inverse crystallographic Bravais/unimodular/supercell candidate enumeration will lower the candidate oracle below `0.002 Å`.
- **Experiment**: Implemented `src/geometry/phase2_candidates.py` (`69,003` candidates across `2,766` `dev_train` images, `24.95/img`).
- **Result**: Continuous candidate oracle MAE dropped from `0.01275 Å` to `0.001935 Å` (`0.000907 Å` on the `0.01 Å` grid; `99.35% <= 0.01 Å`).
- **Decision**: Adopt `phase2_candidates.py` as the geometric candidate layer.

### Exp 2.2: Calibrated Forward STEM VarPro/BIC Solver and Selective LM Refinement
- **Hypothesis**: Modeling the calibrated AtomGPT/JARVIS `Z^1.7` STEM PSF and clipped-Gaussian noise (`expected_clipped_gaussian(var=0.02)`, `blur_sigma=1.0`) via linear-separable Variable Projection (single-pass 4-quadrant Cholesky-NNLS) will provide discriminative forward RMSE, cross-half generalization `R^2` (`xpred_r2`), BIC, and weak-`Z` SNR features per unique 2D cell (`8.84` cells/img).
- **Experiment**: Implemented `src/solver/cell_evaluator.py` and `src/solver/phase2_pipeline.py` on `dev_train_ids` (`24.86 s` across 352 images on 32 cores; `0.00e+00` live-vs-cached parity). Evaluated selective trust-region Levenberg-Marquardt refinement on large cells (`>= 5.75 Å`, `n = 303` self-certified): B-spline `cand_a_A` oracle was `0.002240 Å` versus `0.003388 Å` for un-filtered LM coordinates.
- **Result**: Median primary-cell withheld-half `xpred_r2` reached `0.9567` and median `fwd_rmse` reached `8.94 / 255`. Retaining B-spline `cand_a_A` as the primary coordinate while supplying LM diagnostics (`solver_dirD_*`) as scoring features preserved the `0.001935 Å` oracle ceiling.
- **Decision**: Merge full solver and crystallographic features into `phase2_dev_merged.pkl`.

### Exp 2.3: Dual-View Selector, Special-Regime Regressors, and Grid-L1 Decoding
- **Hypothesis**: Combining a Full View (4 scorers) with a Rule-Free View (3 scorers masking 1-shot rule outputs) and a Stage-2 disagreement reranker, paired with fold-strict Ridge covalent-radius scaling for blank/edge-on monoclinic regimes and `0.01 Å` grid posterior-median decoding, will suppress correlated heuristic misfires and blank-frame tail errors.
- **Experiment**: Implemented `src/learning/{mlp_models,special_regimes,phase2_features,phase2_selector,infer_pipeline}.py` strictly out-of-fold on `dev_train_ids`.
- **Result**:
  - `group_folds` MAE dropped from `0.02232 Å` to `0.010947 Å` (`vis = 0.010559 Å`; 2/5 folds `< 0.010 Å`).
  - `rep_folds` MAE dropped from `0.01770 Å` to `0.012397 Å` (`vis = 0.011982 Å`; 3/5 folds `< 0.010 Å`).
  - Blank-frame MAE contribution fell from `0.00545 Å` to `0.00038 Å` (`13x` reduction).
- **Decision**: Do not freeze yet. Error audit showed that `group_folds` (`0.01095 Å`) beat `rep_folds` (`0.01240 Å`) because `rep_folds` used ungrouped inner Stage-0 splits (`grouped_inner=False`), causing Stage-1 to over-weight `aux_learn_blend_a` on unseen-formula supercells (notably `Sn3Sb`, `+4.88 Å` / `+0.00176 Å` global MAE on `rep_fold=3`, vs. `0.00 Å` under `group_folds`), while `~85%` of remaining `group_folds` error fell into four clean physical categories.

---

## Phase 3 — Expanded Crystallographic Descriptors, Rule-Free Formula-Grouped Stage-0, and 10-Model Ensemble

### Exp 3.1: Wallpaper Fourier Extinctions, Steric Floor, Prototype Symmetry, and Packing Capacity
- **Hypothesis**: Adding (a) folded `32 x 32` 2D wallpaper FFT extinction ratios and 1D marginal profile asymmetries (`a` vs. `b` glide axes), (b) a steric covalent-radius floor (`max(2.38 Å, 1.35 * r_cov,max)`), (c) element-order-invariant Group-9 `d^7` `MX2` dimer, `P4/nmm` `ABC` checkerboard, and near-square centered-rhombus indicators, and (d) reduced-formula site-capacity and covalent area packing ratios (`n_atoms_reduced / solver_n_active_cols`) will address the remaining multiplicity and orthorhombic swap errors without material-specific rules.
- **Experiment**: Extended `src/crystallography/motif_and_rules.py` and `src/solver/phase2_pipeline.py` on `dev_train_ids`. An initial diff against Phase 2 caught three edge regressions (`HfZrTe4`, `MnHS2`, `PtS2`) from unclamped `>= p1 - 0.05` and unguarded `rs_c4`; adding general bounds (`p1 < 1.8 * min(s_a_raw, s_b_raw)`, `>= cryst_steric_min_a`, `rs_c4 < 0.960`) eliminated all three regressions.
- **Result**: Standalone zero-ML crystallographic rule MAE dropped from `0.1024 Å` to `0.0571 Å` (`0 / 2,766` regressions `> 0.02 Å` vs. Phase 2, `96` improvements; `0.00e+00` live-vs-cached parity).
- **Decision**: Integrate all 27 new summary columns, 14 new candidate columns, and candidate-axis x wallpaper-asymmetry interactions into `phase3_features.py`.

### Exp 3.2: Stage-0 Rule-Collapse Ablation and Dual-View Independence
- **Hypothesis**: Running Stage-0 with `grouped_inner=True` fixes `Sn3Sb`; however, an initial `rep_folds` probe regressed on `BaI`, `CoS3`, `SnSeBr`, `B`, and `PtS2`.
- **Diagnosis & Ablation**: Measuring correlation showed `corr(aux_learn_hgb_a, cryst_rule_pred_a) = 0.962` (`0.071 Å` MAE to rule): once Phase 3 heuristic rules reached `96.44%` exact accuracy, Stage-0 continuous regressors collapsed onto `cryst_rule_pred_a`, leaking rule predictions into the Rule-Free View via `aux_learn_blend_a`. Excluding `cryst_rule_pred_a` and `stoich_ab_pref` from Stage-0 (`P3_STAGE0_SUM_COLS`, 150 features) immediately reduced `rep_fold=4` error by `53%` (`0.01833 -> 0.00869 Å`, recovering `CoS3`, `PtS2`, `PPb3`) and `rep_fold=1` from `0.01213 -> 0.00854 Å` (recovering `BaI`).
- **Decision**: Lock Rule-Free, Formula-Grouped Stage-0 + explicit `|cryst_rule_pred_a - aux_learn_blend_a|` disagreement features in Full View and Stage-2 + doubly-nested near-duplicate-safe `PolymorphPriorLookup` in `rep_folds` + pure-physics (`poly_lookup=None`) `group_folds`, serialized together as a 10-model (`5 rep + 5 group`) bundle.

### Exp 3.3: Full Phase 3 Evaluation, Model Freeze, and Post-Freeze Verification
- **Dev-Train OOF Results (`n = 2,766`, verified in `notes/verifier/phase3_verification_report.md`)**:
  - `rep_folds`: continuous PostMed+EO `0.009469 Å`; `0.01-Grid + EO` `0.008275 Å`; `0.01-Grid + Cal + EO` `0.008167 Å` (`4dp = 0.0082`, `80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
  - `group_folds` (unseen formulas): continuous PostMed+Cal `0.009745 Å`; `0.01-Grid + EO` `0.008619 Å`; `0.01-Grid + Cal + EO` `0.008525 Å` (`4dp = 0.0085`, `80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
  - Cross-scheme 2-fold held-out OOF (`rep + grp` logit ensemble): `0.008026 Å` (`4dp = 0.0080`, `80.44%` exact `0.00 Å`, `98.12% <= 0.01 Å`).
- **Freeze Decision**: Froze `Phase3Predictor(..., decision_mode="grid_l1_opt", use_calibrated=True, route_edge_on_mxy=True)` with `phase3_model_bundle.pkl` (`SHA256: 968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900`) at scientific commit `988c9e465b0d51157e9288a56e36e93ddd26b5f7` (`v1.0.0-frozen-science`).
- **One-Time Locked Internal Audit (`audit_ids`, `n = 389`)**: `0.006581 Å` (`4dp = 0.0066`, `83.03%` exact `0.00 Å`, `98.46% <= 0.01 Å`, `657.25 s` CPU).
- **Post-Freeze Local Official Evaluator (`jarvis_leaderboard/rebuild.py`, `n = 352`)**: `0.008295 Å` (`4dp = 0.0083`, `2.9200 Å` total AE, `79.83%` exact `0.00 Å`, `98.01% <= 0.01 Å`, `578.05 s` CPU; locally reproduced using the official evaluator, pending maintainer validation on PR #55).

---

## Packaging and Clean-Checkout Verification (`v1.0.0` -> `v1.0.2`)

- **`v1.0.0` / `v1.0.1` (`de7282617df9d0d712dd4ef0a5f0839bd7ff9f50`)**: Published `https://github.com/akp0008/MicroscopyGPT`, uploaded frozen `phase3_model_bundle.pkl` to GitHub Release `v1.0.0`, verified isolated clean-checkout 352-image inference (`591.95 s`, `max_abs_diff = 0.0 Å`, archive SHA256 `a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446`), and opened PR #55 to `atomgptlab/jarvis_leaderboard:develop`.
- **`v1.0.2` (Packaging & Documentation Correction)**: Fixed clean-checkout training-reproduction lineage (`scripts/run_solver_dev_merge.py`, `scripts/reproduce_training.sh`, `scripts/prepare_dataset.py --split train`), verified full 6-stage isolated clean-checkout training reproduction (`1,799.14 s` CPU wall time, `0` derived caches, `0` test files, `max_abs_diff = 0.0 Å` across all `2,766` OOF predictions and `phase3_dev_merged.pkl`, and `0.0 Å` live-inference delta against the frozen bundle on `18` `dev_train` samples; `notes/solver/clean_training_repro_audit.json`), added `notes/code_and_reproduction_notes.md`, and revised repository prose while keeping all 16 frozen `src/` modules, `phase3_model_bundle.pkl`, and `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` unchanged byte-for-byte.
