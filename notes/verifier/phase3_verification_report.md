# Phase 3 Independent Verification and Pre-Freeze Audit Report

- **Audit Scope**: Independent verification of Phase 3 crystallographic, solver, and learning outputs strictly on locked `dev_train_ids` (`n = 2,766`).
- **Locked Internal Audit Split (`audit_ids`, `n = 389`)**: Held out during all Phase 1–3 development (`0` evaluations prior to freeze, `0` IDs in any feature cache or serialized bundle, `0 / 188` `audit_ids`-exclusive reduced formulas in any serialized fold model), guarded by `--authorize-one-time-audit-gate` in `src/verifier/run_freeze_audit.py`.
- **Official Test Set (`n = 352`)**: `0` test target accesses and `0` test IDs in any Phase 1–3 artifact or serialized bundle.
- **Machine-Readable Audit Outputs**:
  - `notes/verifier/phase3_oof_independent_audit.json`
  - `notes/verifier/phase3_live_bundle_audit.json`

---

## 1. Data-Separation, AST Inspection, and Serialized Fold-Isolation Checks

1. **Codebase Leak Scan (`run_codebase_leak_audit`)**:
   - `56 / 56` Python modules scanned under `src/` reported `clean: true` (`0` violations: no references to quarantined test targets, benchmark test zips, competitor prediction files, external C2DB lookups, or Phase 1's 3,155-row diagnostic JSONL in Phase 2/3 modules).
2. **AST Material-Hardcoding Inspection (`scan_for_material_hardcoding`)**:
   - Parsed the Python AST of all 9 core Phase 2/3 modules (`motif_and_rules.py`, `phase2_candidates.py`, `phase2_pipeline.py`, `cell_evaluator.py`, `special_regimes.py`, `phase2_features.py`, `phase3_features.py`, `phase3_selector.py`, `infer_pipeline.py`) against record IDs and 31 diagnostic `dev_train` formulas (`Sn3Sb`, `Sb2Sn6`, `Te2Ir`, `IrTe2`, `HgH2S2`, `CaFeSi`, `Ge3As`, `HfZrTe4`, `MnHS2`, `PtS2`, `BaI`, `CoS3`, `SnSeBr`, `PPb3`, `IrO3`, `InBr2`, `GeSeI`, `GaTe2`, `LiSF`, `NaOF`, etc.).
   - Reported `clean: true` (`0` occurrences in any predictive, rule, feature, solver, or training scope; only 4 literal strings inside the `_smoke_test_dev_parity` CLI helper at `src/learning/infer_pipeline.py:424`).
3. **Artifact and Binary Bundle Split Isolation (`audit_phase3_artifacts_and_bundle`)**:
   - `src/crystallography/outputs/phase3_dev_cryst_features.pkl`: exact `2,766` `dev_train_ids` (`0` audit, `0` test).
   - `src/solver/outputs/phase3_dev_merged.pkl` and `phase3_dev_summary.csv`: exact `2,766` `dev_train_ids` (`0` audit, `0` test).
   - `src/learning/outputs/phase3_oof_predictions.csv`: exact `2,766` `dev_train_ids` (`0` audit, `0` test, `0` NaN/Inf).
   - `src/learning/outputs/phase3_model_bundle.pkl` (`316.74 MiB` / `332.13 MB`, `version = "phase3_dualview_10fold_dev_train_only"`, `10` fold models): `0 / 389` `audit_ids` and `0 / 352` test IDs in serialized bytes.
4. **Serialized Fold-State Verification (`phase3_live_bundle_audit.json`)**:
   - Inspected `fb["stage0"]["priors_full"].group_stats_["reduced_formula"]`, `len(priors_full.train_a_)`, and `fb["poly_lookup"]` across all 10 serialized fold models (`0..9`):
     - All 5 `rep_folds` (`0..4`): `stage0_train_samples == poly_total_samples == expected_outer_train_samples` (`2210, 2215, 2217, 2215, 2207`) and `0 / 188` `audit_ids`-exclusive reduced formulas in `priors_full` or `poly_lookup`.
     - All 5 `group_folds` (`5..9`): `stage0_train_samples == expected_outer_train_samples` (`2220, 2194, 2212, 2225, 2213`), `poly_lookup is None`, `0` reduced formulas from held-out `group_fold == k`, and `0 / 188` `audit_ids`-exclusive reduced formulas.
   - Code inspection of `src/learning/phase3_selector.py` confirmed that Stage-0 regressors always train with `GroupKFold(n_splits=3)` grouped by `reduced_formula`, `sanitize_stage0_priors()`, and `P3_STAGE0_SUM_COLS` (excluding `cryst_rule_pred_a` and `stoich_ab_pref`), and that `rep_folds` `PolymorphPriorLookup` uses doubly-nested `GroupKFold` (`3 x 2`).

---

## 2. Independent OOF Verification and Phase Progression (`n = 2,766`)

Strict `round(mae, 4) <= 0.0099` requires unrounded MAE `< 0.009950 Å`, equivalent to `< 3.5024 Å` total absolute error over `352` examples (`< 17.5824 Å` for `< 0.05 Å`; `< 35.1824 Å` for `< 0.10 Å`).

| Model / Phase (`dev_train_ids`, `n = 2,766`) | Unrounded MAE (Å) | 4dp MAE | 352-Equiv Total AE (Å) | Margin vs `3.5024 Å` | Exact `0.00 Å` | `<= 0.01 Å` (`+1e-9`) | `> 0.05 Å` | `> 0.10 Å` | `> 1.00 Å` | Max AE (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 Hybrid Calibrated (`rep_folds`) | `0.017700` | `0.0177` | `6.2305` | `+2.7281` | `14.17%` | `90.38%` | `46` | `38` | `17` | `4.880` |
| P1 Hybrid Calibrated (`group_folds`) | `0.022320` | `0.0223` | `7.8565` | `+4.3541` | `14.50%` | `90.17%` | `59` | `48` | `23` | `4.880` |
| P2 Dual-View Primary (`rep_folds`) | `0.012397` | `0.0124` | `4.3636` | `+0.8612` | `79.46%` | `97.65%` | `42` | `36` | `9` | `4.880` |
| P2 Dual-View Primary (`group_folds`) | `0.010947` | `0.0109` | `3.8534` | `+0.3510` | `78.85%` | `97.76%` | `36` | `33` | `8` | `3.090` |
| P3 Standalone Cryst Rules (zero ML) | `0.057086` | `0.0571` | `20.0942` | — | `75.92%` | `92.26%` | `102` | `96` | `60` | `5.090` |
| P3 Continuous PostMed + EO (`pred_rep_continuous`) | `0.009469` | `0.0095` | `3.3330` | `-0.1694` | `79.18%` (snap) | `96.78%` | `34` | `28` | `6` | `2.109` |
| P3 Continuous PostMed + Cal (`grp_p3_post_median_cal`) | `0.009745` | `0.0097` | `3.4303` | `-0.0721` | `80.15%` (snap) | `96.57%` | `32` | `26` | `7` | `2.107` |
| P3 Continuous PostMed + EO (`pred_grp_continuous`) | `0.009819` | `0.0098` | `3.4563` | `-0.0461` | `79.32%` (snap) | `96.67%` | `33` | `26` | `7` | `2.106` |
| P3 Primary `0.01-Grid + EO` (`pred_rep_primary`) | `0.008275` | `0.0083` | `2.9130` | `-0.5894` (`-16.8%`) | `79.18%` | `98.01%` | `31` | `28` | `6` | `2.110` |
| P3 Primary `0.01-Grid + EO` (`pred_grp_primary`) | `0.008619` | `0.0086` | `3.0339` | `-0.4685` (`-13.4%`) | `79.14%` | `98.01%` | `30` | `26` | `7` | `2.100` |
| P3 `0.01-Grid + Cal + EO` (`rep_p3_grid_cal_eo_route`) | `0.008167` | `0.0082` | `2.8748` | `-0.6276` (`-17.9%`) | `80.15%` | `98.01%` | `32` | `28` | `6` | `2.110` |
| P3 `0.01-Grid + Cal + EO` (`grp_p3_grid_cal_eo_route`) | `0.008525` | `0.0085` | `3.0008` | `-0.5016` (`-14.3%`) | `80.15%` | `98.01%` | `31` | `26` | `7` | `2.110` |
| P3 2-Fold Held-Out Cross-Scheme (`rep+grp` Uncal) | `0.008131` | `0.0081` | `2.8621` | `-0.6403` (`-18.3%`) | `79.50%` | `98.12%` | `30` | `26` | `6` | `2.110` |
| P3 2-Fold Held-Out Cross-Scheme (`rep+grp` Cal) | `0.008026` | `0.0080` | `2.8252` | `-0.6772` (`-19.3%`) | `80.44%` | `98.12%` | `31` | `26` | `6` | `2.110` |
| P3 Candidate Oracle (`oracle_a`, cont / `0.01-grid`) | `0.001935` | `0.0019` | `0.6812` | `-2.8212` | `95.05%` | `98.84%` | `7` | `4` | `0` | `0.440` |

*(Precision note on `<= 0.01 Å`: on `0.01 Å` grid predictions, `79.2–80.4%` have exact `0.00 Å` error and `17.7–18.8%` have exact `0.01 Å` 1-grid-step error — totaling `98.01–98.12%` within `<= 0.01 Å`, with `52–55 / 2,766` (`1.88–1.99%`) at `>= 0.02 Å`. In raw IEEE-754 float64 without `+1e-9`, `179` exact `0.01 Å` differences evaluate as `0.010000000000000231 > 0.01`.)*

---

## 3. Subgroup and Per-Fold Breakdown

### 3.1 Per-Fold OOF MAE Consistency
- `pred_rep_primary` (`rep_folds`, mean `0.008290 Å`, std `0.004147 Å`): `fold_0 = 0.006205 Å`, `fold_1 = 0.005191 Å`, `fold_2 = 0.016503 Å`, `fold_3 = 0.006824 Å` (down from `0.03109 Å` in Phase 2, `-78.1%`), `fold_4 = 0.006726 Å`.
- `pred_grp_primary` (`group_folds`, unseen formulas, mean `0.008578 Å`, std `0.003757 Å`): `fold_0 = 0.011593 Å`, `fold_1 = 0.012203 Å`, `fold_2 = 0.005542 Å`, `fold_3 = 0.002736 Å`, `fold_4 = 0.010814 Å`.
- **Representative vs. Formula-Grouped Gap**: `grp - rep = +0.000344 Å` uncalibrated (`0.008619` vs. `0.008275 Å`) and `+0.000358 Å` calibrated (`0.008525` vs. `0.008167 Å`), indicating that accuracy transfers cleanly to unseen reduced chemical formulas.

### 3.2 Subgroup Breakdown (`pred_rep_primary` / `pred_grp_primary`)
- Isotropic (`a == b`, `n = 2,087`): `0.002717 Å` (`rep`) / `0.002861 Å` (`grp`); calibrated: `0.002602 Å` / `0.002746 Å`.
- Anisotropic `a > b` (`n = 374`): `0.026551 Å` (`rep`) / `0.028743 Å` (`grp`), down from `0.03386 Å` in Phase 2.
- Anisotropic `a < b` (`n = 305`): `0.023902 Å` (`rep`) / `0.023344 Å` (`grp`), down from `0.02883 Å` in Phase 2.
- Normal signal (`img_max >= 200`, `n = 2,755`): `0.007804 Å` (`rep`) / `0.008225 Å` (`grp`); calibrated: `0.007695 Å` / `0.008131 Å`.
- Blank / low signal (`img_max < 200`, `n = 11`): `0.126364 Å` (`rep`) / `0.107273 Å` (`grp`).
- Tail concentration: worst `1%` (`28` items) accounts for `73.3%` (`rep`) / `74.7%` (`grp`) of total absolute error; the largest remaining outlier is `Ir2O6-22488b015617_1x1x1_001` (`IrO3`, `true = 4.93, pred = 2.82, AE = 2.11 Å`), followed by anisotropic `a` vs. `b` swaps (`InBr2 1.62 Å`, `GeSeI 1.55 Å`, `GaTe2 1.37 Å`, `P 1.32 Å`).

---

## 4. Live Inference Determinism and OOF Parity (`phase3_live_bundle_audit.json`)

- **Signature**: `Phase2Predictor.predict_one(image, question, composition)` accepts `(image, question, composition)` only (`Phase3Predictor` alias auto-detects `phase3_dualview_10fold_dev_train_only`).
- **Determinism and Batch-Order Invariance**: `predict_one` forward vs. reversed (`n = 6`) max diff `0.0`; `predict_batch(max_workers=4)` forward vs. reversed (`n = 8`) max diff `0.0`.
- **Single-Fold Live-vs-OOF Parity (`9` diverse `dev_train` records including `Sn3Sb`, `Te2Ir`, `HgH2S2`, `CaFeSi`, `HfZrTe4`, `PtS2`, `MnHS2`, blank `HfSI`, edge-on `SnCl2`)**:
  - `rep_folds` (`use_calibrated=False` and `True`): `0.000e+00 Å` exact `0.01 Å` grid parity across all 9 records (median continuous diff `9.8e-12 Å`, max `1.67e-04 Å`).
  - `group_folds` (`use_calibrated=True`): `0.000e+00 Å` exact `0.01 Å` grid parity across all 9 records; under `use_calibrated=False`, `8/9` match `0.00` identically and 1 record (`CaFeSi`, `true_a = 4.02`) lies on the `4.005` half-grid rounding boundary (`4.0046` batch float32 GEMM -> `4.00` vs. `4.0053` single-row float32 GEMM -> `4.01`, `cont_diff = 6.6e-04 Å`, median continuous diff `1.6e-11 Å`).

---

## 5. Pre-Freeze Verdict

Phase 3 cleared all verification checks for model freeze, with `use_calibrated=True` (`0.01-Grid + Cal + EO-Route`) selected as the frozen configuration (`0.008167 Å` `rep`, `0.008525 Å` `grp`, `0.008026 Å` 2-fold held-out cross-scheme OOF — consistently `-0.00010 Å` lower across all three OOF evaluations than uncalibrated mode).
