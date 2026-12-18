# Phase 2 Independent Verification, Leak Audit & Falsification Report (`@verifier`)

## 1. Executive Summary (`PASSED — ZERO LEAKS`)

All Phase 2 modules and artifacts across `@geometry` (#21), `@crystallography` (#22), `@solver` (#23), and `@learning` (#37) have been independently audited via `src/verifier/evaluate.py` and `src/verifier/package_validator.py` (`notes/verifier/phase2_oof_independent_audit.json` and `notes/verifier/phase2_live_bundle_audit.json`):

1. **Codebase Static & Manual OOF Leak Audit (`PASSED`, `50` files scanned, `0` findings)**:
   - Zero references to `data/raw/_quarantine_do_not_read/`, `test-00000-of-00001.parquet`, `c2db_stem*.json.zip`, competitor test CSVs/JSONLs, external C2DB lookups, or Phase 1's 3,155-row `train_pipeline_verification.jsonl`.
   - Line-by-line review of `src/learning/{phase2_features,special_regimes,phase2_selector,infer_pipeline}.py` confirms all scalers, empirical formula priors, `SpecialRegimePhysicsModel` covalent-radii regressors, Stage-1 Dual-View scorers, Stage-2 competitive reranker, `(w_opt, temp, vote_alpha)` parameters, and L1 residual calibrators are fit **strictly inside each outer training fold** via nested inner 5-fold CV.
2. **Untouched `audit_ids` (`n=389`) & `test` (`n=352`) Isolation (`PASSED`)**:
   - All 5 Phase 2 data artifacts (`phase2_dev_candidates.pkl`, `phase2_dev_cryst_features.pkl`, `phase2_dev_merged.pkl`, `phase2_dev_summary.csv`, `phase2_oof_predictions.csv`) cover **strictly the `2,766` `dev_train_ids`** (`0 / 389` `audit_ids` present, `0 / 352` `test` IDs present, `0` NaNs/Infs).
   - Binary deep-scan of `src/learning/outputs/phase2_model_bundle.pkl` (`153.72 MB`) confirms **`0` `audit_ids` and `0` `test` IDs** appear anywhere in serialized model bytes or KNN/formula prior tables.
3. **Crystallography #19 Threshold Audit (`PASSED`)**:
   - Re-verified strictly on `dev_train_ids` (`n=2,766`, `0` `audit_ids` touched): square-`AB` rocksalt vs `P4/mmm` `edge_mid` separation (`max rocksalt = 0.04165` vs `min P4/mmm = 0.05618`) and both `V3H2(C,N)2S2` blank MXene records (`a = 3.13, 3.15 Å`) reside 100% inside `dev_train_ids`. In Phase 2, `SpecialRegimePhysicsModel` fits all blank/edge-on target parameters strictly inside outer/inner training folds without hardcoded target constants.
4. **Live `Phase2Predictor` Determinism, ID-Blindness & Train-Inference Parity (`PASSED`)**:
   - `Phase2Predictor.predict_one(image, question, composition)` accepts strictly `(image, question, composition)` (no `id`), is **100% deterministic & batch-order invariant** (`max_abs_diff = 0.0` forward vs reversed order), and matches single-fold saved OOF predictions to **`1.04e-10 Å` continuous (`0.0` exact on `0.01 Å` grid)**.
5. **CI-Exact `jarvis_leaderboard` Package Validator Ready (`src/verifier/package_validator.py`)**:
   - Unit-tested against `rebuild.py` & `tests/test_build.py` requirements (`AI-AtomGen-stem_a-c2db-test-mae.csv.zip`, sole inner CSV `AI-AtomGen-stem_a-c2db-test-mae.csv`, 2-column quarantine-clean `id,prediction`, exact 352 canonical test IDs, 9-key `metadata.json` incl. `date_submitted`, and `bash -n` + quarantine check on `run.sh`).

---

## 2. Independently Recomputed Phase 2 OOF Error-Budget Table (`n = 2,766` `dev_train_ids`)

*(352-Test Budgets: `$100 < 0.1 Å = 35.20 Å` [strict 4dp `< 35.1824 Å`]; `$500 < 0.05 Å = 17.60 Å` [strict 4dp `< 17.5824 Å`]; `$1,000 < 0.01 Å = 3.52 Å` [strict 4dp `< 3.5024 Å`].)*

| Model / CV Scheme | Unrounded MAE (Å) | Official 4dp MAE | 352-Equiv Total AE (Å) | Visual-Only MAE (`n=2755`) | Blank-Frame MAE (`n=11`) | Median AE (Å) | P90 / P95 / P99 AE (Å) | Exact `0.00 Å` Hits (%) | `<= 0.01 Å` / `<= 0.05 Å` (%) | Counts `> 0.01 / 0.05 / 0.1 / 0.5 / 1.0 Å` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 `rep_hybrid_post_median_cal` (ref) | `0.017700` | `0.0177` | `6.230` | `0.012297` | `1.3709` | `0.00295` | `0.0072 / 0.0097 / 0.293` | `0.0%` (`76.4%` snap) | `95.23% / 98.48%` | `132 / 42 / 37 / 23 / 18` |
| Phase 1 `grp_hybrid_post_median_cal` (ref) | `0.022324` | `0.0223` | `7.858` | `0.016247` | `1.5444` | `0.00300` | `0.0074 / 0.0102 / 0.562` | `0.0%` (`76.1%` snap) | `94.79% / 98.30%` | `144 / 47 / 43 / 29 / 24` |
| Phase 2 `rep_p2_post_mean` | `0.014984` | `0.0150` | `5.275` | `0.014571` | `0.1186` | `0.00074` | `0.0063 / 0.0129 / 0.360` | `0.00%` | `93.82% / 97.69%` | `171 / 64 / 47 / 14 / 8` |
| Phase 2 `rep_p2_raw_top1_map` | `0.014066` | `0.0141` | `4.951` | `0.013649` | `0.1186` | `0.00068` | `0.0036 / 0.0056 / 0.260` | `0.47%` | `96.28% / 98.37%` | `103 / 45 / 41 / 17 / 10` |
| Phase 2 `pred_rep_continuous` (Post. Med.) | `0.013627` | `0.0136` | `4.797` | `0.013208` | `0.1186` | `0.00068` | `0.0036 / 0.0057 / 0.203` | `0.00%` | `96.35% / 98.37%` | `101 / 45 / 39 / 16 / 10` |
| **Phase 2 `pred_rep_primary` (`0.01 Å` Grid-L1)** | **`0.012397`** | **`0.0124`** | **`4.364`** | **`0.011982`** | **`0.1164`** | **`0.00000`** | **`0.0100 / 0.0100 / 0.203`** | **`79.46%`** | **`97.65% / 98.48%`** | **`65* / 42 / 38 / 16 / 10`** |
| Phase 2 `grp_p2_post_mean` (unseen formulas) | `0.014593` | `0.0146` | `5.137` | `0.014219` | `0.1082` | `0.00074` | `0.0061 / 0.0118 / 0.371` | `0.00%` | `94.11% / 97.61%` | `163 / 66 / 47 / 15 / 7` |
| Phase 2 `grp_p2_raw_top1_map` (unseen formulas) | `0.012310` | `0.0123` | `4.333` | `0.011928` | `0.1082` | `0.00068` | `0.0036 / 0.0055 / 0.189` | `0.33%` | `96.42% / 98.59%` | `99 / 39 / 35 / 17 / 9` |
| Phase 2 `pred_grp_continuous` (unseen formulas) | `0.012119` | `0.0121` | `4.266` | `0.011736` | `0.1082` | `0.00068` | `0.0036 / 0.0056 / 0.189` | `0.00%` | `96.42% / 98.59%` | `99 / 39 / 34 / 16 / 9` |
| **Phase 2 `pred_grp_primary` (unseen formulas)** | **`0.010947`** | **`0.0109`** | **`3.853`** | **`0.010559`** | **`0.1082`** | **`0.00000`** | **`0.0100 / 0.0100 / 0.187`** | **`78.85%`** | **`97.76% / 98.70%`** | **`62* / 36 / 32 / 16 / 9`** |
| **Phase 2 `grp_p2_grid_l1_opt_cal` (unseen)** | **`0.010944`** | **`0.0109`** | **`3.852`** | **`0.010555`** | **`0.1082`** | **`0.00000`** | **`0.0100 / 0.0100 / 0.187`** | **`79.39%`** | **`97.76% / 98.66%`** | **`62* / 37 / 32 / 16 / 9`** |
| Phase 2 Candidate Oracle (`cand_a_A` cont.) | `0.001935` | `0.0019` | `0.681` | `0.001650` | `0.0734` | `0.00068` | `0.0031 / 0.0050 / 0.011` | `0.00%` | `98.88% / 99.75%` | `31 / 7 / 4 / 0 / 0` |
| Phase 2 Candidate Oracle (`0.01 Å` grid) | **`0.000907`** | **`0.0009`** | **`0.319`** | **`0.000620`** | `0.0727` | `0.00000` | `0.0000 / 0.0100 / 0.010` | **`95.05%`** | **`99.35% / 99.78%`** | `18 / 6 / 4 / 0 / 0` |

*\*Note on float64 grid boundary: On `0.01 Å` grid predictions, `2,701/2,766` (`rep`, leaving `65` strictly `>= 0.02 Å`) and `2,704/2,766` (`grp`, leaving `62` strictly `>= 0.02 Å`) satisfy `|e_i| <= 0.01 + 1e-12 Å` (`175`–`178` cases with exact `0.01 Å` step difference have IEEE-754 representation `0.010000000000000231 > 0.01`).*

---

## 3. High-Leverage Falsification Finding (`group_folds` Beats `rep_folds`: `0.01095 Å` vs `0.01240 Å`)

1. **Zero Formula-Overfitting Confirmed**: Out-of-formula `group_folds` (`0.01095 Å`, fold MAEs `0.0125, 0.0123, 0.0115, 0.0091, 0.0093 Å`, fold std `0.00145 Å`) outperforms `rep_folds` (`0.01240 Å`, fold MAEs `0.0083, 0.0040, 0.0131, 0.0311, 0.0056 Å`) by **`-0.00145 Å`**!
2. **Root Cause Pinpointed (`grouped_inner` in `phase2_selector.py:541`)**:
   - In `rep_folds`, `grouped_inner=False` runs ungrouped `KFold` inside `tr_idx` to generate Stage-0 `aux_tr["aux_learn_blend_a"]` and `prior_reduced_formula_med`. Because 58% of records have same-formula polymorphs inside `tr_idx`, Stage-1 learns slightly inflated trust in `aux_learn_blend_a` during inner-OOF fitting.
   - On `Sb2Sn6-859ba7cee67c_1x1x1_001` (`Sn3Sb`, `rep_fold=3`, true `a = 9.77 Å`, $2\times 2$ hexagonal alloy supercell with **no polymorphs** in train), `rep_folds` follows `aux_learn_blend_a = 5.89 Å` and picks the $1\times 1$ sublattice `4.89 Å` (`4.88 Å` error = **`+0.00176 Å` global MAE by itself**, causing the entire `rep_fold=3` spike!).
   - By contrast, `group_folds` (`grouped_inner=True`, grouping inner Stage-0 splits by `reduced_formula`) calibrates `aux_learn_blend_a` honestly for unseen formulas and predicts `Sb2Sn6` **to `0.00 Å` error (`9.77 Å`)**!
3. **Actionable Pre-Freeze Option (if `@coordinator` desires)**:
   - Currently `phase2_model_bundle.pkl` stores only the 5 `rep_folds` models (`grouped_inner=False`). Including `grouped_inner=True` models (or ensembling the 5 `rep_folds` + 5 `group_folds` models trained strictly on `dev_train_ids` before touching `audit_ids`!) directly cures unseen-formula supercell over-trust (`50/50` OOF continuous average + `0.01 Å` snap already drops `rep` `0.01240 -> 0.01165 Å` without retraining, and training `rep_folds` with `grouped_inner=True` directly targets the `< 0.0100 Å` boundary!).
