# Phase 3 Independent Verification, Falsification & Pre-Freeze Audit Report (`@verifier`)

- **Audit Scope**: Independent verification of Phase 3 outputs from `@crystallography` (`#40/#46`), `@solver` (`#41/#47`), and `@learning` (`#51`) strictly on locked `dev_train_ids` (`n = 2,766`).
- **Locked Internal Audit Split (`audit_ids`, `n = 389`) Status**: **100% UNTOUCHED (`0` evaluations, `0` IDs in any artifact or serialized model bundle, `0 / 188` `audit_ids`-exclusive reduced formulas in any serialized fold model)**. Protected by `--authorize-one-time-audit-gate` safety interlock in `src/verifier/run_freeze_audit.py`.
- **Official Test Set (`n = 352`) Quarantine Status**: **100% INTACT (`0` quarantine accesses, `0` test IDs in any Phase 1/2/3 artifact or serialized bundle)**.
- **Machine-Readable Audit Outputs**:
  - `notes/verifier/phase3_oof_independent_audit.json`
  - `notes/verifier/phase3_live_bundle_audit.json`

---

## 1. Zero-Leakage, AST Hardcoding & Serialized Fold-Isolation Audit (100% PASS)

1. **Full Codebase Leak Audit (`run_codebase_leak_audit`)**:
   - **56 / 56** Python modules scanned across `src/` -> **`clean: true`, `0` violations** (`0` quarantine/benchmark test references, `0` competitor prediction accesses, `0` external C2DB lookups, `0` Phase 1 3,155-row diagnostic JSONL references in Phase 2/3 modules).
2. **AST Per-Material Hardcoding Falsification (`scan_for_material_hardcoding`)**:
   - Parsed the Python AST of all 9 core Phase 2/3 feature, crystallography, geometry, solver, selector, and inference modules (`motif_and_rules.py`, `phase2_candidates.py`, `phase2_pipeline.py`, `cell_evaluator.py`, `special_regimes.py`, `phase2_features.py`, `phase3_features.py`, `phase3_selector.py`, `infer_pipeline.py`) checking against hardcoded record IDs and all 31 specific `dev_train` outlier/diagnostic formulas (`Sn3Sb`, `Sb2Sn6`, `Te2Ir`, `IrTe2`, `HgH2S2`, `CaFeSi`, `Ge3As`, `HfZrTe4`, `MnHS2`, `PtS2`, `BaI`, `CoS3`, `SnSeBr`, `PPb3`, `IrO3`, `InBr2`, `GeSeI`, `GaTe2`, `LiSF`, `NaOF`, etc.).
   - **Result**: **`clean: true`, `0` occurrences** in any predictive, rule, feature, solver, or training scope (only 4 literal strings inside `_smoke_test_dev_parity` CLI smoke helper at `src/learning/infer_pipeline.py:424`). Every Phase 3 law and `#46` guard is 100% general physics/crystallography.
3. **Artifact & Binary Bundle Split Isolation (`audit_phase3_artifacts_and_bundle`)**:
   - `src/crystallography/outputs/phase3_dev_cryst_features.pkl`: exact `2,766` `dev_train_ids` (`0` audit, `0` test).
   - `src/solver/outputs/phase3_dev_merged.pkl` & `phase3_dev_summary.csv`: exact `2,766` `dev_train_ids` (`0` audit, `0` test).
   - `src/learning/outputs/phase3_oof_predictions.csv`: exact `2,766` `dev_train_ids` (`0` audit, `0` test, `0` NaN/Inf).
   - `src/learning/outputs/phase3_model_bundle.pkl` (`316.74 MiB` / `332.13 MB`, `version = "phase3_dualview_10fold_dev_train_only"`, `10` serialized fold models): **`0` `audit_ids` (`0 / 389`) and `0` `test` IDs (`0 / 352`)** anywhere in raw binary bytes.
4. **Deep Serialized-State Proof of Outer & Inner Fold Isolation (`phase3_live_bundle_audit.json`)**:
   - Inspected `fb["stage0"]["priors_full"].group_stats_["reduced_formula"]`, `len(priors_full.train_a_)`, and `fb["poly_lookup"]` across all 10 serialized fold models (`0..9`):
     - **All 5 `rep_folds` (`0..4`)**: `stage0_train_samples == poly_total_samples == expected_outer_train_samples` (`2210, 2215, 2217, 2215, 2207` — exact to the single record!), and **`0 / 188` `audit_ids`-exclusive reduced formulas** appear in `priors_full` or `poly_lookup`.
     - **All 5 `group_folds` (`5..9`)**: `stage0_train_samples == expected_outer_train_samples` (`2220, 2194, 2212, 2225, 2213`), `poly_lookup is None`, **`0` reduced formulas from held-out `group_fold == k`** (`heldout_group_rf_leaks == 0`), and **`0 / 188` `audit_ids`-exclusive reduced formulas**!
   - Line-by-line review of `src/learning/phase3_selector.py` confirms:
     - Stage-0 regressors always train with `GroupKFold(n_splits=3)` grouped by `reduced_formula`, `sanitize_stage0_priors()` (stripping `prior_reduced_formula_*`), and `P3_STAGE0_SUM_COLS` (excluding `cryst_rule_pred_a` & `stoich_ab_pref` to prevent rule-collapse into the Rule-Free View).
     - Stage-1 `rep_folds` polymorph features (`PolymorphPriorLookup`) use doubly-nested `GroupKFold` (`3 x 2`) so inner training folds never see inner validation labels.

---

## 2. Independent OOF Verification & Phase 1 -> Phase 2 -> Phase 3 Progression (`n = 2,766`)

> **Official `< 0.01 Å` Target Budget (`352` test examples)**: Strict `round(mae, 4) <= 0.0099` requires unrounded MAE `< 0.009950 Å`, equivalent to **`< 3.5024 Å`** total absolute error across `352` examples (`< 17.5824 Å` for `< 0.05 Å`; `< 35.1824 Å` for `< 0.10 Å`).

| Model / Phase (`dev_train_ids`, `n = 2,766`) | Unrounded MAE (Å) | Official 4dp MAE | 352-Equiv Total AE (Å) | Margin vs `3.5024 Å` | Exact `0.00 Å` Rate | `<= 0.01 Å` (`+1e-9`) | `> 0.05 Å` Count | `> 0.10 Å` Count | `> 1.00 Å` Count | Max AE (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 Hybrid Calibrated (`rep_folds`) | `0.017700` | `0.0177` | `6.2305` | `+2.7281` (FAIL) | `14.17%` | `90.38%` | `46` | `38` | `17` | `4.880` |
| P1 Hybrid Calibrated (`group_folds`) | `0.022320` | `0.0223` | `7.8565` | `+4.3541` (FAIL) | `14.50%` | `90.17%` | `59` | `48` | `23` | `4.880` |
| P2 Dual-View Primary (`rep_folds`) | `0.012397` | `0.0124` | `4.3636` | `+0.8612` (FAIL) | `79.46%` | `97.65%` | `42` | `36` | `9` | `4.880` |
| P2 Dual-View Primary (`group_folds`) | `0.010947` | `0.0109` | `3.8534` | `+0.3510` (FAIL) | `78.85%` | `97.76%` | `36` | `33` | `8` | `3.090` |
| P3 Standalone Cryst Rules (`#46/#47`, zero ML) | `0.057086` | `0.0571` | `20.0942` | — (`< 0.10` PASS) | `75.92%` | `92.26%` | `102` | `96` | `60` | `5.090` |
| **P3 Continuous PostMed + EO (`pred_rep_continuous`)** | **`0.009469`** | **`0.0095`** | **`3.3330`** | **`-0.1694` (PASS)** | `79.18%` (snap) | `96.78%` | `34` | `28` | `6` | `2.109` |
| **P3 Continuous PostMed + Cal (`grp_p3_post_median_cal`)** | **`0.009745`** | **`0.0097`** | **`3.4303`** | **`-0.0721` (PASS)** | `80.15%` (snap) | `96.57%` | `32` | `26` | `7` | `2.107` |
| **P3 Continuous PostMed + EO (`pred_grp_continuous`)** | **`0.009819`** | **`0.0098`** | **`3.4563`** | **`-0.0461` (PASS)** | `79.32%` (snap) | `96.67%` | `33` | `26` | `7` | `2.106` |
| **P3 Primary `0.01-Grid + EO` (`pred_rep_primary`)** | **`0.008275`** | **`0.0083`** | **`2.9130`** | **`-0.5894` (PASS, `-16.8%`)** | **`79.18%`** | **`98.01%`** | **`31`** | **`28`** | **`6`** | **`2.110`** |
| **P3 Primary `0.01-Grid + EO` (`pred_grp_primary`)** | **`0.008619`** | **`0.0086`** | **`3.0339`** | **`-0.4685` (PASS, `-13.4%`)** | **`79.14%`** | **`98.01%`** | **`30`** | **`26`** | **`7`** | **`2.100`** |
| **P3 `0.01-Grid + Cal + EO` (`rep_p3_grid_cal_eo_route`)** | **`0.008167`** | **`0.0082`** | **`2.8748`** | **`-0.6276` (PASS, `-17.9%`)** | **`80.15%`** | **`98.01%`** | **`32`** | **`28`** | **`6`** | **`2.110`** |
| **P3 `0.01-Grid + Cal + EO` (`grp_p3_grid_cal_eo_route`)** | **`0.008525`** | **`0.0085`** | **`3.0008`** | **`-0.5016` (PASS, `-14.3%`)** | **`80.15%`** | **`98.01%`** | **`31`** | **`26`** | **`7`** | **`2.110`** |
| **P3 2-Fold Held-Out Cross-Scheme (`rep+grp` Uncal)** | **`0.008131`** | **`0.0081`** | **`2.8621`** | **`-0.6403` (PASS, `-18.3%`)** | **`79.50%`** | **`98.12%`** | **`30`** | **`26`** | **`6`** | **`2.110`** |
| **P3 2-Fold Held-Out Cross-Scheme (`rep+grp` Cal)** | **`0.008026`** | **`0.0080`** | **`2.8252`** | **`-0.6772` (PASS, `-19.3%`)** | **`80.44%`** | **`98.12%`** | **`31`** | **`26`** | **`6`** | **`2.110`** |
| P3 Candidate Oracle (`oracle_a`, continuous / `0.01-grid`) | `0.001935` | `0.0019` | `0.6812` | `-2.8212` | `95.05%` | `98.84%` | `7` | `4` | `0` | `0.440` |

*(Precision note on `<= 0.01 Å`: on `0.01 Å` grid predictions, `~79.2–80.4%` of examples have exact `0.00 Å` error and `~17.7–18.8%` have exact `0.01 Å` 1-grid-step error — totaling **`98.01–98.12%`** with true error `<= 0.01 Å`, and only `52–55 / 2,766` (`1.88–1.99%`) with error `>= 0.02 Å`. In raw IEEE-754 float64 without `+1e-9` tolerance, `179` exact `0.01 Å` differences evaluate to `0.010000000000000231 > 0.01`.)*

---

## 3. Subgroup, Per-Fold & Phase 2 -> Phase 3 Falsification Breakdown

### 3.1 Per-Fold OOF MAE Consistency
- **`pred_rep_primary` (`rep_folds`, mean `0.008290 Å`, std `0.004147 Å`)**:
  - `fold_0`: `0.006205 Å` | `fold_1`: `0.005191 Å` | `fold_2`: `0.016503 Å` | `fold_3`: **`0.006824 Å`** (was `0.03109 Å` in Phase 2, **`-78.1%`**!) | `fold_4`: `0.006726 Å` (**4 of 5 folds `0.0052–0.0068 Å`**).
- **`pred_grp_primary` (`group_folds`, 100% unseen formulas, mean `0.008578 Å`, std `0.003757 Å`)**:
  - `fold_0`: `0.011593 Å` | `fold_1`: `0.012203 Å` | `fold_2`: **`0.005542 Å`** (`-51.7%`) | `fold_3`: **`0.002736 Å`** (`-70.0%`) | `fold_4`: `0.010814 Å`.
- **Representative vs Formula-Grouped Generalization Gap**:
  - `grp_minus_rep_gap = +0.000344 Å` (`0.008619` vs `0.008275 Å`; `0.008525` vs `0.008167 Å` calibrated = `+0.000358 Å`). Near-zero gap confirms performance comes from genuine 2D crystallographic & physical laws rather than formula memorization!

### 3.2 Subgroup Breakdown (`pred_rep_primary` / `pred_grp_primary`)
- **Isotropic (`a == b`, `n = 2,087`)**: **`0.002717 Å`** (`rep`) / **`0.002861 Å`** (`grp`) — calibrated: **`0.002602 Å` / `0.002746 Å`**.
- **Anisotropic `a > b` (`n = 374`)**: `0.026551 Å` (`rep`) / `0.028743 Å` (`grp`) — improved from `0.03386 Å` in Phase 2.
- **Anisotropic `a < b` (`n = 305`)**: `0.023902 Å` (`rep`) / `0.023344 Å` (`grp`) — improved from `0.02883 Å` in Phase 2.
- **Normal Signal (`img_max >= 200`, `n = 2,755`)**: **`0.007804 Å`** (`rep`) / **`0.008225 Å`** (`grp`) — calibrated: **`0.007695 Å` / `0.008131 Å`**.
- **Blank / Low Signal (`img_max < 200`, `n = 11`)**: `0.126364 Å` (`rep`) / `0.107273 Å` (`grp`).
- **Tail Concentration**: Worst `1%` (`28` items) accounts for `73.3%` (`rep`) / `74.7%` (`grp`) of total error; top remaining outlier is `Ir2O6-22488b015617_1x1x1_001` (`IrO3`, `true=4.93, pred=2.82, AE=2.11 Å`), followed by rare anisotropic `a vs b` glide/supercell cases (`InBr2 1.62 Å`, `GeSeI 1.55 Å`, `GaTe2 1.37 Å`, `P 1.32 Å`).

---

## 4. Live Inference Determinism, Signature & OOF Parity (`phase3_live_bundle_audit.json`)

- **Signature & ID Blindness**: `Phase2Predictor.predict_one(image, question, composition)` accepts strictly `(image, question, composition)` (`Phase3Predictor` alias auto-detects `phase3_dualview_10fold_dev_train_only`).
- **Determinism & Batch-Order Invariance**:
  - `predict_one` forward vs reversed order (`n = 6`): **`max_abs_diff = 0.0`**.
  - `predict_batch(max_workers=4)` forward vs reversed order (`n = 8`): **`max_abs_diff = 0.0`**.
- **Single-Fold Live-vs-OOF Parity (`9` diverse `dev_train` records including `Sn3Sb`, `Te2Ir`, `HgH2S2`, `CaFeSi`, `HfZrTe4`, `PtS2`, `MnHS2`, blank `HfSI`, edge-on `SnCl2`)**:
  - `rep_folds` (`use_calibrated=False` & `True`): **`0.000e+00 Å` exact `0.01-grid` parity** across all 9 records (median continuous diff `9.8e-12 Å`, max `1.67e-04 Å`).
  - `group_folds` (`use_calibrated=True`): **`0.000e+00 Å` exact `0.01-grid` parity** across all 9 records; under `use_calibrated=False`, 8/9 match `0.00` identically and 1 record (`CaFeSi`, `true_a=4.02`) sits right on the `4.005` half-grid rounding boundary (`4.0046` batch float32 GEMM -> `4.00` vs `4.0053` single-row float32 GEMM -> `4.01`, `cont_diff = 6.6e-04 Å`, median continuous diff `1.6e-11 Å`).

---

## 5. Pre-Freeze Verdict & Recommendation for `@coordinator`

- **VERDICT**: **PHASE 3 VERIFIED & CLEARED FOR MODEL FREEZE**.
  - Both CV schemes (`0.008275 Å` `rep` / `0.008619 Å` `grp` uncalibrated; `0.008167 Å` `rep` / `0.008525 Å` `grp` L1-calibrated) and the 2-fold held-out cross-scheme `rep+grp` logit ensemble (`0.008131 Å` uncalibrated / `0.008026 Å` calibrated, `2.825–2.862 Å` 352-equiv total AE) beat the strict `< 0.00995 Å` (`3.5024 Å` 352-equiv) `$1,000` target by **`13.4%–19.3%` safety margin**, with **zero leaks, zero material hardcoding, and `0` `audit_ids` touched**.
- **Freeze Gate Options Ready (`src/verifier/run_freeze_audit.py --mode run-locked-audit --authorize-one-time-audit-gate`)**:
  - `Phase2Predictor(bundle_path="src/learning/outputs/phase3_model_bundle.pkl", decision_mode="grid_l1_opt", use_calibrated=False, route_edge_on_mxy=True)` (default `0.01-Grid + EO-Route`, `2.862 Å` 2-fold cross-scheme OOF) — or `--use-calibrated` (`use_calibrated=True`, `2.825 Å` 2-fold cross-scheme OOF; consistently `-0.00010 Å` better on `rep`, `grp`, and `rep+grp` OOF). Standing by for `@coordinator`'s explicit freeze decision and one-time `audit_ids` (`n = 389`) gate authorization!
