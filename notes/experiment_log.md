# Experiment Log — MicroscopyGPT / C2DB STEM Lattice-`a` Challenge (`CrystVarPro-DualViewL1`)

All model development, feature engineering, hyperparameter selection, and ablations were performed **strictly on the `2,766` locked `dev_train_ids`** (`data/splits/splits_v1.json`). The `389` internal `audit_ids` and `352` official `test` targets remained **100% untouched** throughout Phases 1–3 until the formal Phase 3 freeze authorization.

Dataset: `knc6/microscopygpt-c2db-stem` (HF SHA `0db756fb10712364f3f870e17dea2ae18442ee37`, 3,155 train / 352 test; official metric `round(MAE, 4)` in `jarvis_leaderboard/rebuild.py`; ultimate target `< 0.01 Å`).

---

## Phase 1 — Data Audit, Locked Splits, Baselines & First Hybrid Selector

### Exp 1.1: Split Hygiene, Duplicate Diagnostics & Prompt Verification
- **Hypothesis**: Near-duplicate polymorph crops or shared reduced formulas across folds would inflate naive random-split CV; locked dual-CV (`rep_folds` + `group_folds`) plus an untouched `12%` `audit_ids` split will expose true generalization.
- **Experiment**: Built `data/splits/splits_v1.json` (`2,766` `dev_train_ids`, `389` untouched `audit_ids`, `0` overlap; `75` shift-invariant FFT `corr >= 0.85` near-duplicate clusters isolated within folds; `1,808` unique dev formulas isolated across `group_folds`). Confirmed caption lattice targets lie 100% on a `0.01 Å` grid and that test prompts supply only the chemical formula.
- **Result**: Passed independent verifier audit (`0` leaks, `0` formula overlaps in `group_folds`, `0` cluster splits).
- **Decision**: Lock `splits_v1.json` permanently for all downstream experiments.

### Exp 1.2: Pure Geometry, Crystallography, Learning-Only & Phase 1 Hybrid Error Budget
- **Hypothesis**: Combining multi-estimator lattice-basis candidates (`Geometry + Solver`) with out-of-fold composition/image features (`Learning`) via Bayes-optimal L1 posterior median will dramatically beat every single paradigm alone.
- **Experiment**: Evaluated strictly OOF on `dev_train_ids` (`n = 2,766`):
  - `BrezelSTEM` geometry alone: `0.4260 Å` MAE.
  - Phase 1 `Solver` autocorrelation/FFT/peaks baseline: `0.3517 Å` MAE (candidate oracle `0.0138 Å`).
  - Orientation-preserving learning-only scratch L1 MLP (`comp + img`): `0.0815 Å` (`rep`) / `0.0803 Å` (`group`). Orientation ablation confirmed preserving `X` vs `Y` cuts image-only MAE cleanly (orientation encodes `a > b` vs `a < b` convention).
  - Phase 1 Hybrid (`Candidate Selector + Laplace Posterior Median + L1 Cal`): `0.01770 Å` continuous (`0.01658 Å` on `0.01-grid`) `rep_folds` / `0.02232 Å` (`0.02114 Å` on `0.01-grid`) `group_folds`.
- **Result**: Hybrid cut MAE `>20×` vs pure geometry and `>4×` vs pure learning, shattering `< 0.10 Å` and `< 0.05 Å` milestones OOF.
- **Decision**: Diagnose remaining `0.0166–0.0211 Å` gap before building Phase 2. Root-cause breakdown showed 4 physics bottlenecks: (1) missing non-primitive / diagonal / `2×` / `sqrt(2)` / broken-C3 candidates (oracle `0.0138 Å`), (2) `25%` of MAE from 11 noise-only blank frames (`max < 200`), (3) uncalibrated `2D` STEM forward model, and (4) `a vs b` anisotropy & supercell multiplicity swaps.

---

## Phase 2 — Sub-Pixel B-Spline Geometry, Crystallographic Discriminators, Exact `quirk+clipE` VarPro Solver & Dual-View Selector

### Exp 2.1: Phase 2 Multi-Estimator B-Spline Candidate Generator (`Direction B`)
- **Hypothesis**: Replacing integer-pixel autocorrelation/FFT lags with cubic B-spline sub-pixel refinement, joint 120° hexagonal estimation, and physically motivated Bravais/unimodular/supercell candidate enumeration will crush the candidate oracle below `0.002 Å`.
- **Experiment**: Built `src/geometry/phase2_candidates.py` (`69,003` candidates across `2,766` `dev_train` images, `~25/img`).
- **Result**: Candidate oracle MAE dropped **`7.1×`** from `0.0138 Å -> 0.001935 Å` continuous (**`0.000907 Å`** on `0.01-grid`, `99.35% <= 0.01 Å`).
- **Decision**: Adopt Phase 2 candidates as the unified geometric substrate.

### Exp 2.2: Exact Forward STEM Simulator Calibration (`quirk+clipE`) & VarPro/BIC/Dir-D Solver (`Direction D`)
- **Hypothesis**: Reverse-engineering the exact AtomGPT/C2DB STEM rendering physics (`Z^1.7` scattering, PSF calibration, exact tile/clip quirk) enables a fast linear-separable Variable Projection (VarPro) cell evaluator with cross-half prediction (`xpred_rmse`), BIC, weak-Z SNR, and selective Levenberg-Marquardt (`Dir-D`).
- **Experiment**: Built `src/solver/cell_evaluator.py` and `src/solver/phase2_pipeline.py` (strictly on `dev_train_ids`).
- **Result**: `xpred_r2` reached `>0.98` on valid primitive cells with `0.00e+00` live-vs-cached parity; `Dir-D` sub-pixel refinement reduced oracle MAE on top-2D cells to `0.001536 Å` (`0.000503 Å` rounded).
- **Decision**: Attach full solver diagnostics to every candidate in `phase2_dev_merged.pkl`.

### Exp 2.3: Dual-View Selector, Special-Regime Physics Regressors & Grid-L1 Optimal Posterior Median
- **Hypothesis**: (a) Ensembling a Full Physics+Rules View (4 scorers) with an independent Rule-Free Physics View (3 scorers) plus Stage-2 disagreement reranking eliminates correlated failures when heuristic rules misfire; (b) fold-strict Ridge covalent-radius scaling solves the 11 blank frames and 5 `M4X4Y4` edge-on TM chalcohalides; (c) exact `0.01 Å` grid-L1 posterior median exploits the verified 2-decimal label grid.
- **Experiment**: Built `src/learning/{mlp_models,special_regimes,phase2_features,phase2_selector,infer_pipeline}.py` strictly OOF on `dev_train_ids`.
- **Result**:
  - `group_folds` MAE dropped **`-51.0%`** vs Phase 1 (`0.02232 -> 0.010947 Å`; `vis = 0.010559 Å`; 2/5 folds `< 0.010 Å`).
  - `rep_folds` MAE dropped **`-30.0%`** vs Phase 1 (`0.01770 -> 0.012397 Å`; 3/5 folds `< 0.010 Å`).
  - Blank-frame MAE contribution slashed `13×` (`0.00545 -> 0.00038 Å`).
  - Live `Phase2Predictor` verified `0.0` determinism and `1.04e-10 Å` live-vs-OOF parity (`0` audit/test leaks).
- **Decision**: Do NOT freeze yet — falsification audit (`#38`) revealed why `group_folds` (`0.01095 Å`) beat `rep_folds` (`0.01240 Å`) AND localized `85%` of remaining errors to 4 clean physical mechanisms + 1 inner-CV bug (`Sn3Sb` `+4.88 Å` = `+0.00176 Å` global MAE caused by `grouped_inner=False` in `rep_folds` Stage-0). Launch one targeted Phase 3 upgrade!

---

## Phase 3 — Four General Physical Laws, Formula-Grouped Rule-Free Stage-0 & 10-Model Ensemble

### Exp 3.1: Four General Crystallographic & Packing Laws (`motif_and_rules.py` + `phase2_pipeline.py`)
- **Hypothesis**: Adding (a) folded `32×32` 2D wallpaper Fourier extinctions & 1D marginal profile asymmetry (`a vs b` glide axis), (b) universal steric covalent-radius floor (`cryst_steric_min_a`), (c) element-order-invariant Group-9 $d^7$ dimer + `P4/nmm` `ABC` checkerboard + near-square centered rhombus symmetry, and (d) reduced-formula site-capacity & covalent area packing ratios (`n_atoms_reduced / solver_n_active_cols`) will resolve the remaining multiplicity & orthorhombic swap errors without any material hard-coding.
- **Experiment**: Implemented all 4 laws in `src/crystallography/motif_and_rules.py` and wired solver cross-ratios in `src/solver/phase2_pipeline.py`. Initial diagnostic (`#45`) caught 3 edge regressions (`HfZrTe4`, `MnHS2`, `PtS2`) from unclamped `>= p1 - 0.05` and unguarded `rs_c4`; adding general physical bounds (`p1 < 1.8 * min(s_a, s_b)`, `>= cryst_steric_min_a`, `rs_c4 < 0.960`) eliminated all 3.
- **Result**: Standalone zero-ML crystallographic rule MAE dropped **`-44.2%`** (`0.1024 -> 0.0571 Å`; `0 / 2,766` regressions `> 0.02 Å` vs Phase 2, `96` improvements; `0.00e+00` live parity).
- **Decision**: Proceed to Phase 3 Dual-View learning integration.

### Exp 3.2: Falsification Discovery — Stage-0 Rule Collapse & True Dual-View Independence
- **Hypothesis**: Upgrading Stage-0 to `grouped_inner=True` (formula-grouped inner CV) inside `rep_folds` fixes `Sn3Sb`; however, our first `rep_folds` probe showed unexpected regressions on `BaI`, `CoS3`, `SnSeBr`, `B`, `PtS2`.
- **Diagnosis & Controlled Ablation**: Diagnosed `corr(aux_learn_hgb_a, cryst_rule_pred_a) = 0.962` (`MAE = 0.071 Å` to rule): because Phase 3 rules reached `96.44%` exact accuracy, Stage-0 continuous regressors collapsed onto `cryst_rule_pred_a`, secretly contaminating the "Rule-Free" View via `aux_learn_blend_a`! Controlled ablation removing `cryst_rule_pred_a` & `stoich_ab_pref` from Stage-0 (`P3_STAGE0_SUM_COLS`, 150 features) immediately cut `rep_fold=4` by **`-53%`** (`0.01833 -> 0.00869 Å`, recovering `CoS3`, `PtS2`, `PPb3`) and `rep_fold=1` (`0.01213 -> 0.00854 Å`, recovering `BaI`).
- **Decision**: Lock **100% Rule-Free, Formula-Grouped Stage-0** + explicit `|cryst_rule_pred_a - aux_learn_blend_a|` disagreement features in Full View & Stage-2 + strictly nested near-dup-safe `PolymorphPriorLookup` in `rep_folds` + pure-physics (`poly_lookup=None`) `group_folds`, bundled as a 10-model (`5 rep + 5 group`) ensemble (`phase3_model_bundle.pkl`).

### Exp 3.3: Full Phase 3 10-Fold OOF Evaluation & Independent Verification (`#51/#52`)
- **Result** (independently verified by `@verifier` on all `2,766` `dev_train_ids`, `0` audit/test/AST leaks, `0.000e+00` live `0.01-grid` parity):
  - **`rep_folds`**: Continuous PostMed `0.009469 Å` -> `0.01-Grid + EO` **`0.008275 Å`** (`-33.25%` vs Phase 2) -> **`0.01-Grid + Cal + EO` = `0.008167 Å`** (`4dp = 0.0082`, `80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`, 4/5 folds `0.0052–0.0068 Å`).
  - **`group_folds` (100% unseen formulas)**: Continuous PostMed+Cal `0.009745 Å` -> `0.01-Grid + EO` **`0.008619 Å`** (`-21.27%` vs Phase 2) -> **`0.01-Grid + Cal + EO` = `0.008525 Å`** (`4dp = 0.0085`, `80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
  - **Cross-scheme 10-model (`rep + grp`) logit ensemble**: **`0.008026 Å`** (`4dp = 0.0080`, `2.825 Å` 352-equiv AE, **`-19.3%` margin below `< 0.01 Å`**, `80.44%` exact `0.00 Å`, `98.12% <= 0.01 Å`).
- **Decision**: **FREEZE Phase 3** (`Phase3Predictor(..., use_calibrated=True, decision_mode="grid_l1_opt", route_edge_on_mxy=True)` with `phase3_model_bundle.pkl`, SHA256 `968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900`). Zero further edits permitted; proceed to one-time locked `audit_ids` gate & official test packaging.
