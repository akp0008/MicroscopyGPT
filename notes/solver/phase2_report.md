# Phase 2 Solver Report: Unified Forward-Model Scoring and Inference Pipeline

**Modules:** `src/solver/cell_evaluator.py`, `src/solver/phase2_pipeline.py`  
**Data Separation:** Operated strictly on `dev_train_ids` (`n = 2,766`; `audit_ids` and official test targets excluded). The live entry point `extract_phase2_candidates_and_solver_features(image, composition)` accepts `(image, composition)` only, excluding record identifiers.

---

## 1. Integration Architecture

`src/solver/phase2_pipeline.py` combines three physical stages into a single deterministic inference and feature-extraction pipeline:

1. **Sub-Pixel Geometry (`src/geometry/phase2_candidates.py`)**:
   - Zero-phase `sigma=2.0` px matched Wiener pre-filter with separable 4-tap analytical cubic B-spline multi-lag refinement.
   - Produces deduplicated (`2.5e-4 Å`) geometric and inverse crystallographic candidates (`24.95/img`, `69,003` total across `2,766` `dev_train_ids`), each carrying exact `(row, col)` pixel basis vectors `(v1_row_px, v1_col_px, v2_row_px, v2_col_px)` compatible with `FastSTEMRenderer`.
2. **Crystallographic Motif and Rule Descriptors (`src/crystallography/motif_and_rules.py`)**:
   - Computes image-level real-space symmetry, folded `32 x 32` unit-cell (`edge_mid`, `center_shift_corr`, `rs_c2/c3/c4/c6`, mirrors), `sign(s_a - s_b)` branch, and chemical prototype descriptors (`4.81 ms/img`).
   - Attaches per-candidate crystallographic rule alignment and fake-glide indicators (`annotate_candidates_with_cryst_rules`).
3. **Calibrated `quirk+clipE` Forward-Model Cell Evaluator (`src/solver/cell_evaluator.py`)**:
   - **Per-Image 2D Cell Deduplication**: Deduplicates candidates sharing the same Lagrange-Gauss reduced 2D lattice (`2.5%` length / `0.04` cos-angle tolerance), reducing `24.95` candidates/image to `8.84` unique 2D cells/image (`max_unique_cells = 18`, complete coverage without fallback approximation).
   - **Single-Pass 4-Quadrant Gram-Matrix Cholesky-NNLS**: Partitions the interior `[12:244, 12:244]` into 4 disjoint quadrants (`TL, TR, BL, BR`), accumulates `(K+1) x (K+1)` normal equations `G_q = B_q B_q^T` and `r_q = B_q y_q` in one pass, and solves `full`, `left->right`, and `top->bottom` Cholesky-NNLS (`~25 µs` each) with exact withheld-half SSE evaluation from `G_right` and `G_bot`.
   - **Forward and Discriminative Features** (28 per-candidate + 26 per-image columns):
     - `solver_fwd_rmse`, `solver_fwd_r2`, `solver_cal_rmse`, `solver_cal_r2` (`expected_clipped_gaussian(var=0.02)` + `blur_sigma=1.0`)
     - `solver_xpred_lr_rmse`, `solver_xpred_tb_rmse`, `solver_xpred_mean_rmse`, `solver_xpred_r2`, `solver_xpred_gen_gap` (`xpred_mean_rmse - fwd_rmse`)
     - `solver_bic_score`, `solver_n_cols`, `solver_n_active_cols`, `solver_col_w_ratio`, `solver_cell_area_A2`
     - `solver_weak_z_snr`, `solver_weak_z_val` (stride-2 torus-folded residual weak-`Z` discovery peak)
     - Relative within-image discriminators: `solver_delta_{fwd_rmse,xpred_rmse,cal_rmse,bic}_prim`, `solver_delta_{bic,xpred}_best`, `solver_is_best_bic_cell`, `solver_is_prim_cell`.
   - **Selective Self-Certified Trust-Region LM (`>= 5.75 Å`, `max_cols = 8`)**: Runs analytical Fourier-Kaufman Variable-Projection LM on large/low-repeat cells, gated by `xpred_r2 >= 0.91` and `xpred_mean_rmse <= prim_xpred_rmse + 0.0025`, exposing `solver_dirD_a_A`, `solver_dirD_shift_A`, `solver_dirD_certified`, `solver_dirD_xpred_r2`, and `solver_dirD_cal_rmse`.
   - **Short-Circuit on Degenerate Frames**: Skips 2D cell rendering on `is_low_signal` (`n=11`) and `is_edge_on_stripe` (`n=9`) frames (`< 0.1 ms`).

---

## 2. Locked Dev-Train Benchmark Results (`n = 2,766`)

| Metric | Phase 1 Solver | Phase 2 Unified | Change |
|---|---:|---:|---:|
| Total `dev_train` candidates | `39,228` (`14.18/img`) | `69,003` (`24.95/img`) | `+76%` coverage |
| Summary / Candidate table shape | `(2766, 62)` / `(39228, 41)` | `(2766, 151)` / `(69003, 92)` | Combined feature set |
| All `2,766` Continuous Oracle MAE | `0.01275 Å` | `0.001935 Å` | `6.59x` lower |
| All `2,766` `0.01 Å` Grid Oracle MAE | — | `0.000907 Å` | Sub-mÅ ceiling |
| All `2,766` Recall `<= 0.10 / 0.05 / 0.01 / 0.005 Å` | `99.46% / 99.42% / 97.98% / 81.96%` | `99.86% / 99.75% / 98.84% / 95.05%` | `+13.1%` at `<= 0.005 Å` |
| Visual (`n = 2,755`) Oracle MAE (cont / round2d) | `0.003447 Å` / — | `0.001649 Å` / `0.000617 Å` | `2.09x` lower |
| Top-View 2D (`n = 2,746`) Oracle MAE (cont / round2d) | `0.003160 Å` / — | `0.001536 Å` / `0.000503 Å` | `2.06x` lower |
| Median Primary `fwd_rmse` / `cal_rmse` (top-view 2D) | — | `8.94 / 9.20` (out of 255) | Near MC noise floor (`~8.5`) |
| Median Primary Withheld-Half `xpred_r2` (top-view 2D) | — | `0.9567` | `95.7%` out-of-half variance |

### Selective Large-Cell LM Ablation (`n = 328` ran, `303` self-certified)
- On the `303` self-certified large-cell (`>= 5.75 Å`) `dev_train` images:
  - Matched-filtered cubic B-spline `cand_a_A` oracle MAE: `0.002240 Å`.
  - Un-Wiener-filtered LM `solver_dirD_a_A` oracle MAE: `0.003388 Å`.
- **Conclusion**: Because zero-phase `sigma=2.0` px matched filtering plus 4-tap analytical B-spline refinement already reaches the `~0.0022 Å` caption-rounding floor on large cells, un-filtered LM adds `~1 mÅ` noise jitter if used to overwrite `cand_a_A`. Retaining `cand_a_A` as the primary coordinate while providing `solver_dirD_*`, `solver_fwd_*`, `solver_cal_*`, `solver_xpred_*`, `solver_bic_*`, and `solver_weak_z_snr` as scoring and calibration features preserves the `0.001935 Å` oracle ceiling and supplies forward-model verification features to the candidate selector.

---

## 3. Parity, Runtime, and Saved Artifacts

1. **Train-Inference Parity (`0.00e+00`)**:
   - Verified `extract_phase2_candidates_and_solver_features(image, composition)` live on 8 diverse `dev_train` records (hexagonal, square, `a > b` orthorhombic, `is_low_signal`, `is_edge_on_stripe`, `solver_dirD_certified = 1`): `max_diff(cand_a_A) = 0.00e+00`, `max_diff(solver_fwd_rmse) = 0.00e+00`, `max_diff(cryst_rule_pred_a) = 0.00e+00`.
2. **352-Image Feature-Extraction Benchmark**:
   - `extract_phase2_batch` (`generate_phase2_candidates` + `extract_crystallographic_features` + `evaluate_all_candidates_forward` + selective LM) on `352` `dev_train` images across 32 CPU cores (`OPENBLAS_NUM_THREADS=1`): `24.86 s` (note that end-to-end 10-fold ensemble inference including sequential candidate scoring takes `~578–592 s`).
   - Full `2,766`-image `dev_train` forward scoring wall time: `65.85 s` (`mean 682.4 ms/img`, `median 463.1 ms/img` single-core); merge time `16.86 s`.
3. **Saved Artifacts (`src/solver/outputs/`)**:
   - `phase2_dev_merged.pkl` (`52 MB`), `phase2_dev_summary.csv` (`4.9 MB`), `phase2_dev_candidates.csv.gz` (`16 MB`), `phase2_dev_metrics.json` (`7.2 KB`).
