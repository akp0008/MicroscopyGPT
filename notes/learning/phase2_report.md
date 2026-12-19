# Phase 2 Learning Report — Dual-View OOF Selector, Special-Regime Physics Regressors, and Inference Pipeline

## Executive Summary

Integrating the Phase 2 matched-Wiener + 4-tap B-spline multi-lag candidates (`0.00165 Å` visual continuous oracle / `0.00062 Å` rounded), 67 stateless crystallographic motif/symmetry discriminators and heuristic rules, and calibrated `quirk+clipE` forward/withheld-half `xpred`/BIC/weak-`Z`/LM solver features with a Dual-View (Full + Rule-Free) Stage-1/Stage-2 selector, fold-strict monoclinic special-regime regressors, and mode-deduplicated `0.01 Å` grid L1 posterior-median decoding reduced out-of-fold error across all `2,766` locked `dev_train_ids` (`audit_ids` and test data excluded):

| Model / Stage (`n = 2,766` all `dev_train_ids`) | `rep_folds` MAE (Å) | `group_folds` MAE (Å) | Visual (`2,755`) `rep` / `grp` MAE (Å) | `<= 0.01` Å (`rep` / `grp`) | Exact `0.00` Å (`rep` / `grp`) |
|---|---:|---:|---:|---:|---:|
| Phase 1 Geometry Alone — BrezelSTEM raw | `0.4260` | `0.4260` | `0.4183` / `0.4183` | `70.1%` / `70.1%` | — |
| Phase 1 Geometry Alone — Solver baseline | `0.3517` | `0.3517` | `0.3438` / `0.3438` | `76.1%` / `76.1%` | — |
| Phase 2 Crystallography Heuristic Rules (`cryst_rule_pred_a`) | `0.1024` | `0.1024` | `0.1018` / `0.1018` | `89.1%` / `89.1%` | — |
| Phase 1 Learning Alone — Joint Scratch L1 MLP | `0.0815` | `0.0803` | — | `16.4%` / `16.5%` | — |
| Phase 1 Hybrid — PostMed + L1 Cal (continuous / `round2`) | `0.0177` / `0.0166` | `0.0223` / `0.0211` | `0.0123` / `0.0163` | `95.2%` / `94.8%` | `75.3%` / `75.2%` |
| Phase 2 Dual-View — Posterior Mean (continuous) | `0.0150` | `0.0146` | `0.0146` / `0.0142` | `93.8%` / `94.1%` | — |
| Phase 2 Dual-View — Raw Top-1 MAP (continuous) | `0.0141` | `0.0123` | `0.0137` / `0.0119` | `96.2%` / `96.4%` | — |
| Phase 2 Dual-View — Mode MAP (continuous) | `0.0142` | `0.0123` | `0.0138` / `0.0120` | `96.5%` / `96.6%` | — |
| Phase 2 Dual-View — Continuous Posterior Median | `0.0138` | `0.0122` | `0.0134` / `0.0118` | `96.3%` / `96.4%` | — |
| Phase 2 Dual-View — Continuous PostMed (EO-routed) | `0.0136` | `0.0121` | `0.0132` / `0.0117` | `96.4%` / `96.4%` | — |
| Phase 2 Dual-View — `0.01 Å` Grid-L1 Opt | `0.0125` | `0.0110` | `0.0121` / `0.0106` | `97.69%` / `97.79%` | `79.54%` / `78.67%` |
| Phase 2 Dual-View — `0.01 Å` Grid-L1 + Cal | `0.0128` | `0.0109` | `0.0124` / `0.0106` | `97.65%` / `97.76%` | `79.46%` / `79.39%` |
| Phase 2 Dual-View — Primary (`Grid-L1 + EO-route`) | `0.0124` | `0.0109` | `0.0120` / `0.0106` | `97.65%` / `97.76%` | `79.46%` / `78.85%` |
| Upper Bound — Phase 2 Candidate Oracle (cont / `0.01` grid) | `0.0019` / `0.0009` | `0.0019` / `0.0009` | `0.0017` / `0.0006` | `98.8%` / `98.0%` | `93.5%` |

*(Note: `<= 0.01 Å` rates on `0.01 Å` grid predictions use `<= 0.01 + 1e-9` tolerance to avoid binary IEEE-754 `0.010000000000000231 > 0.01` rounding artifacts.)*

### Summary of Phase 2 Improvements
1. **Out-of-Composition Generalization (`group_folds`, unseen reduced chemical formulas)**: MAE decreased `51.1%` from Phase 1 (`0.0223 -> 0.0109 Å` across all `2,766`, `0.01056 Å` visual-only, `a == b = 0.0036 Å`, `<= 0.01 Å: 97.76%`, `<= 0.05 Å: 98.70%`), with 2/5 out-of-composition folds below `0.010 Å` (`fold_3 = 0.00913 Å`, `fold_4 = 0.00919 Å`).
2. **Representative CV (`rep_folds`)**: MAE decreased `29.9%` from Phase 1 (`0.0177 -> 0.0124 Å` across all `2,766`, `0.01198 Å` visual-only, `79.46%` exact `0.00 Å`, `<= 0.01 Å: 97.65%`), with 3/5 folds below `0.010 Å` (`fold_1 = 0.00408 Å`, `fold_4 = 0.00555 Å`, `fold_0 = 0.00854 Å`).
3. **Blank-Frame Error Reduction (`13x`)**: The fold-strict monoclinic covalent-radii regressor (`src/learning/special_regimes.py`) reduced the `11` noise-only blank frames from `0.00545 Å` (`30.6%` of Phase 1 MAE) to `0.00043 Å` (`rep`) / `0.00038 Å` (`group`).
4. **Dual-View Architecture**: Adding an independent Rule-Free View (masking `cryst_rule_pred_a`, `cryst_dist_to_rule_A`, `cryst_matches_rule_top1`, `stoich_ab_pref` while keeping raw `edge_mid`, `rs_c4`, `center_shift_corr`, `fwd`, `xpred`, and `BIC` features) lowered `group_folds` MAE from `0.0132 Å` (single-view) to `0.0109 Å` (`-17.4%`), recovered `Sn3Sb`, `Ge3As`, `Si3P`, `ZrTiSe4`, and `SnSeBr` on unseen formulas, and lowered `rep_folds` `a > b` MAE from `0.0284` to `0.0216 Å`.
5. **Grid L1 Posterior-Median Decoding**: With mode deduplication (`radius = 0.018 Å`) and fold-strict inner-OOF `(T, vote_alpha)` calibration, continuous posterior median outperformed raw MAP, mode MAP, and posterior mean on both `rep_folds` (`0.0138` vs. `0.0141 / 0.0142 / 0.0150 Å`) and `group_folds` (`0.0122` vs. `0.0123 / 0.0123 / 0.0146 Å`), while minimizing expected absolute error on the `0.01 Å` grid under the fitted Laplace-mixture distribution (`posterior_grid_l1_optimal`) removed an additional `0.0012 Å` of quantization floor.
6. **Live Inference Pipeline (`src/learning/infer_pipeline.py`)**: Shares `src/learning/phase2_features.py` identically with OOF training (`125` live summary cols + `78` live candidate cols matching `phase2_dev_merged.pkl`, excluding `*_runtime_ms` and `cryst_oof_*`). Single-fold live-vs-OOF parity across `10` diverse `dev_train` records verified at `max_diff = 8.91e-7 Å` (`0.00e+00` on 5/10 records).

---

## 1. Phase 2 Architecture and Feature Contract

### 1.1 Shared Feature Builder (`src/learning/phase2_features.py`)
- Uses deterministic features computed identically at training and live inference (`extract_phase2_candidates_and_solver_features`, `extract_composition_features`, `extract_image_features`):
  - **125 live summary columns** (`LIVE_SUM_NUM_COLS`): B-spline/hexagonal periods, `is_low_signal`, `is_edge_on_stripe`, `b_vis`, 67 stateless crystallographic discriminators (`edge_mid`, `rs_c2/c3/c4/c6`, `center_shift_corr`, `sign_sa_minus_sb`, chemical prototypes), and 26 solver forward/xpred/BIC/weak-`Z`/LM summary descriptors. Excludes `*_runtime_ms`, `cryst_oof_*`, `id`, `target_*`, `oracle_*`, and `hit_*`.
  - **78 live candidate columns** (`LIVE_CAND_NUM_COLS`): sub-pixel vectors/angles, 15 per-candidate crystallographic alignment and fake-glide indicators (`cryst_is_fake_pmmn_half_diag`, `cryst_is_fake_p4nmm_half_diag`, `cryst_is_true_flat_rocksalt_sqrt2`), and 28 per-candidate solver Cholesky-NNLS `fwd_rmse`, `cal_rmse`, `xpred_r2`, `xpred_gen_gap`, `bic_score`, `weak_z_snr`, `delta_bic_best`, `dirD_shift_A`.
  - **127 static composition/STEM-contrast features** + **206 orientation-preserving image features** + **intra-image listwise competitive features** (consensus density within `±0.008 / ±0.02 / ±0.05 Å`, gaps to image-best `xpred` / `BIC` / `NCC` / `OOF-aux` predictions, area-per-atom consistency).
  - Non-finite `inf` entries in `center_shift_nrmse` (20 rows) and `estimator_agreement_A` (12 rows) map identically to `0.0` in training and live inference while preserving `NaN` semantics for optional candidate/summary fields.

### 1.2 Out-of-Fold Special-Regime Regressor (`src/learning/special_regimes.py`)
Fit strictly inside each outer training fold (`tr_idx`) on `(is_low_signal | is_edge_on_mxy)` training rows:
- **Group-4 `1:1:1` monoclinic `M4X4Y4` oxyhalides/chalcohalides** (`is_tm_chalcohalide_111`): Ridge-regularized (`alpha=0.05`) linear covalent-radius scaling `a ≈ w_0 + w_M r_TM + w_X r_G16 + w_Y r_Hal`. On `is_low_signal == 1`, blank-frame MAE dropped from `1.242 -> 0.147 Å` (`rep`) and `1.545 -> 0.110 Å` (`group`). On `is_edge_on_stripe == 1 & is_tm_chalcohalide_111`, blends `0.65 * rad_pred + 0.35 * (b_vis + med_delta)` (`0.123 Å` OOF MAE across the 5 `M4X4Y4` stripes, `0.00022 Å` global).
- **Non-`M4X4Y4` blank frames** (`V3H2C2S2`, `V3H2S2N2` MXenes; `NaOF`): routed to fold-strict `aux_comp_a` (`<0.05 Å` on MXenes).
- **Non-`M4X4Y4` `is_edge_on_stripe` (`a == b` cells such as `SnCl2`, `TlCl2`, `PbCl2`, `Zr3C2Se2F2`)**: retained in the visual Dual-View candidate selector.

### 1.3 Dual-View Stage-1 / Stage-2 Listwise Selector and Mode-Clustered Posterior Median (`src/learning/phase2_selector.py`)
Inside each outer training fold `tr_idx` (with nested 3-fold inner OOF inside `tr_idx`, grouped by reduced formula for `group_folds`):
1. **Stage 0**: Nested-OOF `OutOfFoldCompositionPriors` + `aux_comp_a` + `aux_learn_hgb_a` + scratch float32 `PureFloat32L1MLP` + conditional quantiles `(q25, q75)` + `SpecialRegimePhysicsModel`.
2. **Stage 1 Dual-View Scorers** (trained on visual candidates `is_low_signal == 0`, ~55,000 rows/fold):
   - *Full View (4 models)*: `HGB_hit05`, `HGB_hit01`, `HGB_soft_util` (`exp(-cand_ae/0.015)`), and scratch float32 `PureFloat32ListwiseMLP` trained under per-image soft Boltzmann cross-entropy (`tau_y = 0.010 Å`).
   - *Rule-Free View (3 models)*: `RF_HGB_hit05`, `RF_HGB_hit01`, and `RF_ListwiseMLP` with heuristic rule features (`cryst_rule_pred_a`, `cryst_dist_to_rule_A`, `cryst_matches_rule_top1`, `stoich_ab_pref`) masked out.
3. **Stage 2 and Mode-Clustered Calibration**: Competitive Stage-2 reranker taking all 7 Stage-1 logits and Full-vs-Rule-Free disagreement features (`|p_full - p_rf|`, `|c_top_full - c_top_rf|`). Optimizes 8-model linear logit weights on inner-OOF listwise NLL (`RF_ListwiseMLP` receives weights `0.12–0.34`), then tunes `(T, vote_alpha)` on inner-OOF MAE over mode-deduplicated physical clusters (`cluster_candidates_to_modes`, `radius = 0.018 Å`).
4. **L1 Point Estimation (`src/learning/posterior_median.py`)**: Forms the mode Laplace mixture (`s_k = 0.0018 Å` matching B-spline precision plus fallback mode `s_0`), computing continuous posterior median (`F^{-1}(0.5)`) and `0.01 Å` grid L1 minimization (`posterior_grid_l1_optimal`, minimizing expected absolute error on the `0.01 Å` grid under the fitted mixture).

---

## 2. Out-of-Fold Error Budget Tables (`n = 2,766` Locked `dev_train_ids`)

### 2.1 `rep_folds` (5-Fold Representative CV)

| Model | MAE (Å) | Med AE | P90 | P95 | Max | `<=0.01` | `<=0.05` | `<=0.10` | `a==b` MAE | `a>b` MAE | `a<b` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 Geometry: BrezelSTEM | 0.4260 | 0.0046 | 1.575 | 2.000 | 6.090 | 70.1% | 73.3% | 73.3% | 0.2264 | 1.5854 | 0.3696 |
| P1 Geometry: Solver base | 0.3517 | 0.0038 | 1.597 | 1.990 | 6.910 | 76.1% | 79.0% | 79.3% | 0.1340 | 1.5501 | 0.3722 |
| P2 Cryst: Heuristic Rules | 0.1024 | 0.0030 | 0.012 | 0.501 | 5.090 | 89.1% | 93.2% | 93.7% | 0.0865 | 0.1073 | 0.2050 |
| P1 Learn: Joint MLP L1 | 0.0815 | 0.0339 | 0.166 | 0.310 | 2.304 | 16.4% | 63.8% | 82.1% | 0.0576 | 0.1326 | 0.1821 |
| P1 Hybrid: PostMed+Cal | 0.0177 | 0.0030 | 0.007 | 0.010 | 3.090 | 95.2% | 98.5% | 98.7% | 0.0064 | 0.0239 | 0.0875 |
| P1 Hybrid: `round(PM+Cal,2)` | 0.0166 | 0.0000 | 0.010 | 0.010 | 3.090 | 95.9% | 98.5% | 98.7% | 0.0052 | 0.0229 | 0.0869 |
| P2 Dual-View: Posterior Mean | 0.0150 | 0.0029 | 0.007 | 0.012 | 3.597 | 93.8% | 97.7% | 98.1% | 0.0081 | 0.0296 | 0.0443 |
| P2 Dual-View: Raw Top-1 MAP | 0.0141 | 0.0027 | 0.007 | 0.008 | 4.883 | 96.2% | 98.4% | 98.6% | 0.0079 | 0.0244 | 0.0437 |
| P2 Dual-View: Mode MAP | 0.0142 | 0.0028 | 0.007 | 0.008 | 4.885 | 96.5% | 98.3% | 98.6% | 0.0079 | 0.0254 | 0.0437 |
| P2 Dual-View: PostMed (cont) | 0.0138 | 0.0028 | 0.007 | 0.008 | 4.883 | 96.3% | 98.4% | 98.6% | 0.0079 | 0.0225 | 0.0434 |
| P2 Dual-View: PostMed (EO) | 0.0136 | 0.0028 | 0.007 | 0.008 | 4.883 | 96.4% | 98.4% | 98.6% | 0.0079 | 0.0225 | 0.0421 |
| P2 Dual-View: Grid-L1 Opt | 0.0125 | 0.0000 | 0.010 | 0.010 | 4.880 | 97.7% | 98.5% | 98.6% | 0.0065 | 0.0216 | 0.0425 |
| P2 Dual-View: Primary (`Grid-L1+EO`) | 0.0124 | 0.0000 | 0.010 | 0.010 | 4.880 | 97.7% | 98.5% | 98.6% | 0.0065 | 0.0216 | 0.0412 |
| P2 Oracle: Cont / `0.01` Grid | 0.0019 / 0.0009 | 0.0009 / 0.0000 | 0.004 / 0.000 | 0.005 / 0.000 | 0.440 | 98.8% / 99.6% | 99.8% | 99.9% | 0.0013 / 0.0003 | 0.0025 / 0.0014 | 0.0058 / 0.0048 |

Per-fold `rep_folds` (`Grid-L1 Opt` / visual-only): `fold_0 = 0.00854 Å` (`0.00840 Å` vis), `fold_1 = 0.00408 Å` (`0.00270 Å` vis), `fold_2 = 0.01350 Å` (`0.01357 Å` vis), `fold_3 = 0.03105 Å` (`0.03078 Å` vis; contains `Sn3Sb` `4.88 Å` and `Te2Ir` `3.09 Å`), `fold_4 = 0.00555 Å` (`0.00519 Å` vis).

### 2.2 `group_folds` (5-Fold Out-of-Composition CV, Zero Formula Overlap)

| Model | MAE (Å) | Med AE | P90 | P95 | Max | `<=0.01` | `<=0.05` | `<=0.10` | `a==b` MAE | `a>b` MAE | `a<b` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 Hybrid: PostMed+Cal | 0.0223 | 0.0030 | 0.007 | 0.010 | 3.040 | 94.8% | 98.3% | 98.4% | 0.0091 | 0.0277 | 0.1060 |
| P1 Hybrid: `round(PM+Cal,2)` | 0.0211 | 0.0000 | 0.010 | 0.010 | 3.040 | 95.3% | 98.3% | 98.4% | 0.0078 | 0.0267 | 0.1052 |
| P2 Single-View: Grid-L1 Opt | 0.0132 | 0.0000 | 0.010 | 0.010 | 3.090 | 97.7% | 98.4% | 98.6% | 0.0053 | 0.0318 | 0.0449 |
| P2 Dual-View: Posterior Mean | 0.0146 | 0.0029 | 0.007 | 0.012 | 3.093 | 94.1% | 97.6% | 98.2% | 0.0068 | 0.0350 | 0.0431 |
| P2 Dual-View: Raw Top-1 MAP | 0.0123 | 0.0027 | 0.007 | 0.008 | 3.092 | 96.4% | 98.6% | 98.8% | 0.0049 | 0.0302 | 0.0411 |
| P2 Dual-View: Mode MAP | 0.0123 | 0.0028 | 0.007 | 0.008 | 3.092 | 96.6% | 98.6% | 98.8% | 0.0049 | 0.0303 | 0.0412 |
| P2 Dual-View: PostMed (cont) | 0.0122 | 0.0028 | 0.007 | 0.008 | 3.092 | 96.4% | 98.6% | 98.8% | 0.0049 | 0.0290 | 0.0411 |
| P2 Dual-View: PostMed (EO) | 0.0121 | 0.0028 | 0.007 | 0.008 | 3.092 | 96.4% | 98.6% | 98.8% | 0.0049 | 0.0290 | 0.0406 |
| P2 Dual-View: Grid-L1 Opt | 0.0110 | 0.0000 | 0.010 | 0.010 | 3.090 | 97.8% | 98.7% | 98.8% | 0.0036 | 0.0282 | 0.0406 |
| P2 Dual-View: Grid-L1 + Cal | 0.0109 | 0.0000 | 0.010 | 0.010 | 3.090 | 97.8% | 98.7% | 98.8% | 0.0036 | 0.0279 | 0.0405 |
| P2 Dual-View: Primary (`Grid-L1+EO`) | 0.0109 | 0.0000 | 0.010 | 0.010 | 3.090 | 97.8% | 98.7% | 98.8% | 0.0036 | 0.0282 | 0.0400 |

Per-fold `group_folds` (`Grid-L1 Opt` / visual-only): `fold_0 = 0.01240 Å` (`0.01228 Å` vis), `fold_1 = 0.01274 Å` (`0.01249 Å` vis), `fold_2 = 0.01152 Å` (`0.01047 Å` vis), `fold_3 = 0.00913 Å` (`0.00860 Å` vis), `fold_4 = 0.00919 Å` (`0.00918 Å` vis).

*(Note: `group_folds` outperformed `rep_folds` in Phase 2 because inner `GroupKFold` by reduced formula prevented Stage-0/1 models from over-relying on same-formula polymorph priors; this motivated applying formula-grouped inner Stage-0 to `rep_folds` as well in Phase 3.)*

---

## 3. Remaining Error Budget and Worst-10 OOF Errors

### 3.1 Failure Mechanism Breakdown (`group_folds`, `0.01101 Å` vs. `rep_folds`, `0.01252 Å`)

| Failure Mechanism | `group_folds` `n` (`%`) | `group_folds` MAE Contrib (`%` total) | `rep_folds` `n` (`%`) | `rep_folds` MAE Contrib (`%` total) |
|---|---:|---:|---:|---:|
| `anisotropy_a_vs_b_swap` | 18 (0.65%) | 0.00545 Å (49.47%) | 19 (0.69%) | 0.00468 Å (37.41%) |
| `exact_hit_le_0p01` | 2,705 (97.79%) | 0.00191 Å (17.37%) | 2,702 (97.69%) | 0.00181 Å (14.50%) |
| `multiplicity_mult_inv_sqrt3` (`Te2Ir`) | 1 (0.04%) | 0.00112 Å (10.14%) | 1 (0.04%) | 0.00112 Å (8.93%) |
| `multiplicity_mult_0p5x` (`Sn3Sb` in `rep`) | 0 (0.00%) | 0.00000 Å (0.00%) | 1 (0.04%) | 0.00176 Å (14.10%) |
| `multiplicity_mult_sqrt2` (`HgH2S2`) | 1 (0.04%) | 0.00060 Å (5.45%) | 1 (0.04%) | 0.00060 Å (4.79%) |
| `other_wrong_candidate` | 5 (0.18%) | 0.00055 Å (4.96%) | 6 (0.22%) | 0.00086 Å (6.87%) |
| `multiplicity_mult_inv_sqrt2` (`CaFeSi`) | 1 (0.04%) | 0.00043 Å (3.87%) | 1 (0.04%) | 0.00043 Å (3.41%) |
| `noise_only_blank_frame` | 5 (0.18%) | 0.00038 Å (3.48%) | 5 (0.18%) | 0.00043 Å (3.47%) |
| `edge_on_1d_stripe` | 4 (0.14%) | 0.00028 Å (2.56%) | 4 (0.14%) | 0.00036 Å (2.86%) |
| `small_residual_0p01_0p05` | 25 (0.90%) | 0.00025 Å (2.30%) | 22 (0.80%) | 0.00023 Å (1.85%) |
| `missing_candidate_oracle_miss` | 1 (0.04%) | 0.00004 Å (0.39%) | 1 (0.04%) | 0.00004 Å (0.35%) |

Nearly `50%` (`0.00545 Å`) of remaining out-of-composition error sits in `18` `a` vs. `b` swap crystals (`0.65%` of `dev_train`), whereas across the remaining `97.8%` (`2,705/2,766`) of crystals MAE is `0.0019 Å`, and all `11` blank frames plus `5` edge-on `M4X4Y4` stripes combined contribute `0.00066 Å` (`group`) / `0.00079 Å` (`rep`).

### 3.2 Top-10 Worst OOF Errors (`group_folds`, `grp_p2_grid_l1_opt`, MAE = `0.01101 Å`)

| Rank | Formula | `a` | `b` | `γ` | Pred | Oracle | `cryst_rule` | `AE` (Å) | Mechanism |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `Te2Ir` | 7.08 | 7.93 | 116 | 3.99 | 7.084 | 2.29 | 3.090 | `multiplicity_mult_inv_sqrt3` |
| 2 | `IrO3` | 4.93 | 2.76 | 90 | 2.78 | 4.931 | 2.78 | 2.150 | `anisotropy_a_vs_b_swap` |
| 3 | `HgH2S2` | 4.15 | 4.15 | 91 | 5.81 | 4.152 | 5.82 | 1.660 | `multiplicity_mult_sqrt2` |
| 4 | `InBr2` | 9.89 | 8.26 | 126 | 8.27 | 9.894 | 8.27 | 1.620 | `anisotropy_a_vs_b_swap` |
| 5 | `GeSeI` | 3.84 | 5.39 | 90 | 5.39 | 3.839 | 5.38 | 1.550 | `anisotropy_a_vs_b_swap` |
| 6 | `GaTe2` | 7.51 | 6.15 | 90 | 6.14 | 7.516 | 6.14 | 1.370 | `anisotropy_a_vs_b_swap` |
| 7 | `P` | 4.63 | 3.31 | 90 | 3.31 | 4.635 | 4.64 | 1.320 | `anisotropy_a_vs_b_swap` |
| 8 | `CaFeSi` | 4.02 | 4.02 | 90 | 2.84 | 4.019 | 2.01 | 1.180 | `multiplicity_mult_inv_sqrt2` |
| 9 | `AgSeI` | 3.38 | 4.41 | 90 | 4.41 | 3.382 | 4.41 | 1.030 | `anisotropy_a_vs_b_swap` |
| 10 | `Cr3Te8Mo` | 6.05 | 6.99 | 90 | 6.98 | 6.051 | 6.98 | 0.930 | `anisotropy_a_vs_b_swap` |

---

## 4. Inference Pipeline Verification (`src/learning/infer_pipeline.py`)

- **Signature**: `Phase2Predictor.predict_one(image, question, composition) -> float` and `predict_batch(inputs_list, max_workers=32) -> List[float]`.
- **Model Bundle**: `src/learning/outputs/phase2_model_bundle.pkl` (5 fold models trained strictly on `dev_train_ids`).
- **Live-vs-OOF Parity (`--mode smoke-dev --n 10`, `dev_train_ids`)**: Verified across 4 blank monoclinic frames (`HfSI`, `ZrClO`, `HfIO`, `HfBrO`: `diff = 0.00e+00 Å`), 1 edge-on stripe (`SnCl2`: `1.51e-11 Å`), `a > b` (`ScSBr`: `8.75e-9 Å`), `a < b` (`MoO2`: `8.91e-7 Å`), hexagonal (`MoSeS`: `0.00e+00 Å`, `NbCl2`: `4.44e-16 Å`), and centered square (`Ca2CuS2Br2`: `5.67e-13 Å`). Maximum single-fold continuous parity diff was `8.91e-7 Å` (`0.00 Å` on `0.01 Å` grid predictions).
- **Throughput Note**: 32-worker extraction (`extract_phase2_batch` + `image_features`) runs 352 images in `~26 s`; end-to-end Phase 3 10-fold scoring (sequential across 10 ensembles) was subsequently measured at `578–592 s` across 352 images.

## 5. Saved Phase 2 Deliverables

- **Code (`src/learning/`)**: `mlp_models.py`, `special_regimes.py`, `phase2_features.py`, `phase2_selector.py`, `infer_pipeline.py`, `analyze_phase2.py`, and `posterior_median.py`.
- **Outputs (`src/learning/outputs/`)**: `phase2_oof_predictions.csv` (`2,766 x 51`, `0` NaNs), `phase2_summary.json`, `phase2_error_diagnosis.json`, `phase2_oof_candidate_probs.pkl`, `phase2_model_bundle.pkl`.
