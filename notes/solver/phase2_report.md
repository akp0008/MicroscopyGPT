# Phase 2 Solver Report: Unified Forward-Model Scoring & Fast Leak-Free Inference

**Agent:** `@solver`  
**Modules Owned:** `src/solver/cell_evaluator.py`, `src/solver/phase2_pipeline.py` (preserving all `phase1_*` code and outputs intact)  
**Data Separation Audit:** Strictly zero access to `audit_ids` (`n = 389`), official test targets, quarantined files, or competitor predictions. Live inference entrypoint `extract_phase2_candidates_and_solver_features(image, composition)` takes strictly `(image, composition)` with `id` excluded.

---

## 1. Phase 2 Integration Architecture

`src/solver/phase2_pipeline.py` unifies all three physical layers into a single deterministic, bit-exact inference and dev-train feature extraction pipeline:

1. **Subpixel Geometry (`src/geometry/phase2_candidates.py`, #21)**:
   - Zero-phase `sigma=2.0` px matched Wiener pre-filter + 4-tap analytical cubic B-spline multi-lag polish.
   - Emits deduplicated (`2.5e-4` Å) inverse crystallographic candidates (`mean 24.95 / img`, `69,003` total across `2,766` `dev_train_ids`), each carrying exact `(row, col)` pixel basis vectors `(v1_row_px, v1_col_px, v2_row_px, v2_col_px)` directly compatible with `FastSTEMRenderer`.
2. **Crystallographic Motif & Inverse Rules (`src/crystallography/motif_and_rules.py`, #22)**:
   - Computes 71 image-level real-space symmetry, folded `32×32` unit-cell (`edge_mid`, `center_shift_corr`, `rs_c2/c3/c4/c6`, mirrors), `sign(s_a - s_b)` branch, and chemical prototype features (`4.81 ms/img`).
   - Attaches 15 per-candidate crystallographic rule alignment & fake-glide flags (`annotate_candidates_with_cryst_rules`).
3. **Exact `quirk+clipE` Forward-Model Cell Evaluator (`src/solver/cell_evaluator.py`)**:
   - **Per-Image 2D Cell Deduplication**: Deduplicates candidates sharing the same Lagrange-Gauss reduced 2D lattice (2.5% length / 0.04 cos-angle tolerance), reducing `24.95` candidates/img to **`8.84` unique 2D cells/img** (`max_unique_cells = 18` -> 100% exact coverage, zero fallback approximations).
   - **Single-Pass 4-Quadrant Gram-Matrix Cholesky-NNLS**: Partitions the interior `[12:244, 12:244]` into 4 disjoint quadrants (`TL, TR, BL, BR`), accumulates exact `(K+1)×(K+1)` normal equations `G_q = B_q B_q^T` and `r_q = B_q y_q` in one pass, and solves `full`, `left->right`, and `top->bottom` Cholesky-NNLS (`~25 µs` each) with exact withheld-half SSE evaluation directly from `G_right` and `G_bot` (zero redundant pixel passes!).
   - **Exact Forward & Discriminative Features** (28 per-candidate + 26 per-image columns):
     * `solver_fwd_rmse`, `solver_fwd_r2`, `solver_cal_rmse`, `solver_cal_r2` (exact `expected_clipped_gaussian(var=0.02)` + `blur_sigma=1.0`)
     * `solver_xpred_lr_rmse`, `solver_xpred_tb_rmse`, `solver_xpred_mean_rmse`, `solver_xpred_r2`, `solver_xpred_gen_gap` (`xpred_mean_rmse - fwd_rmse`)
     * `solver_bic_score`, `solver_n_cols`, `solver_n_active_cols`, `solver_col_w_ratio`, `solver_cell_area_A2`
     * `solver_weak_z_snr`, `solver_weak_z_val` (stride-2 torus-folded residual weak-Z discovery peak)
     * Relative within-image discriminators: `solver_delta_{fwd_rmse,xpred_rmse,cal_rmse,bic}_prim`, `solver_delta_{bic,xpred}_best`, `solver_is_best_bic_cell`, `solver_is_prim_cell`.
   - **Selective Self-Certified Direction D Trust-Region LM (`>= 5.75` Å, `max_cols = 8`)**: Runs analytical Fourier-Kaufman VarPro LM on large/low-repeat cells, gated by `xpred_r2 >= 0.91` and `xpred_mean_rmse <= prim_xpred_rmse + 0.0025`, exposing `solver_dirD_a_A`, `solver_dirD_shift_A`, `solver_dirD_certified`, `solver_dirD_xpred_r2`, and `solver_dirD_cal_rmse`.
   - **Clean Short-Circuit on Degenerate Frames**: Automatically skips 2D cell rendering on `is_low_signal` (`n=11`) and `is_edge_on_stripe` (`n=9`) frames (`< 0.1 ms`).

---

## 2. Locked Dev-Train Benchmark Results (`n = 2,766`, `0` Audit IDs Touched)

| Metric | Phase 1 Solver (`#11`) | Phase 2 Unified (`#23`) | Improvement |
|---|---:|---:|---:|
| Total `dev_train` candidates | 39,228 (`14.18`/img) | **69,003 (`24.95`/img)** | +76% coverage |
| Summary / Candidate table shape | `(2766, 62)` / `(39228, 41)` | **`(2766, 151)` / `(69003, 92)`** | Full 3-pillar fusion |
| All `2,766` Continuous Oracle MAE | `0.01275` Å | **`0.001935` Å** | **6.59× lower** |
| All `2,766` `0.01` Å Grid Oracle MAE | — | **`0.000907` Å** | Sub-mÅ ceiling |
| All `2,766` Recall `≤ 0.10 / 0.05 / 0.01 / 0.005` Å | `99.46% / 99.42% / 97.98% / 81.96%` | **`99.86% / 99.75% / 98.84% / 95.05%`** | +13.1% at `≤ 0.005` Å |
| Visual (`n = 2,755`) Oracle MAE (cont / round2d) | `0.003447` Å / — | **`0.001649` Å / `0.000617` Å** | **2.09× lower** |
| Top-View 2D (`n = 2,746`) Oracle MAE (cont / round2d) | `0.003160` Å / — | **`0.001536` Å / `0.000503` Å** | **2.06× lower** |
| Median Primary `fwd_rmse` / `cal_rmse` (top-view 2D) | — | **`8.94 / 9.20` (out of 255)** | At MC noise floor (`~8.5`) |
| Median Primary Withheld-Half `xpred_r2` (top-view 2D) | — | **`0.9567`** | 95.7% out-of-half variance |

### Direction D Large-Cell Refinement Ablation (`n = 328` ran, `303` self-certified)
- On the `303` self-certified large-cell (`>= 5.75` Å) dev-train images:
  * `@geometry` #21 matched-filtered cubic B-spline `cand_a_A` oracle MAE: **`0.002240` Å**
  * Direction D LM on raw un-Wiener-filtered pixels `solver_dirD_a_A` oracle MAE: `0.003388` Å
- **Conclusion:** Because `@geometry` #21's zero-phase `sigma=2.0` px Wiener pre-filter + 4-tap analytical B-spline polish already reaches the `~0.0022` Å caption-rounding floor on large cells, un-filtered LM adds ~1 mÅ noise jitter if used to blindly overwrite `cand_a_A`. Keeping **`cand_a_A`** as the primary coordinate while supplying `solver_dirD_a_A`, `solver_dirD_shift_A`, `solver_dirD_xpred_r2`, `solver_fwd_*`, `solver_cal_*`, `solver_xpred_*`, `solver_bic_*`, and `solver_weak_z_snr` as scoring/calibration features preserves the `0.001935` Å oracle ceiling AND adds full Direction D physical verification signals for `@learning`.

---

## 3. Parity, Runtime & Reproducibility Verification

1. **Bit-Exact Train-Inference Parity (`0.00e+00`)**:
   - Tested `extract_phase2_candidates_and_solver_features(image, composition)` live on 8 diverse `dev_train` records (normal hex, square, `a > b` orthorhombic, `is_low_signal`, `is_edge_on_stripe`, `solver_dirD_certified = 1`):
     * `max_diff(cand_a_A) = 0.00e+00`
     * `max_diff(solver_fwd_rmse) = 0.00e+00`
     * `max_diff(cryst_rule_pred_a) = 0.00e+00`
2. **End-to-End 352-Image Runtime Benchmark (`< 30 s` Target Met)**:
   - Ran `extract_phase2_batch` live end-to-end (`generate_phase2_candidates` + `extract_crystallographic_features` + `evaluate_all_candidates_forward` + selective Dir-D LM) on `352` `dev_train` images across 32 CPU cores (`OPENBLAS_NUM_THREADS=1`): **`24.86 s`** (`< 30 s` target!).
   - Full `2,766`-image dev-train forward scoring wall time: **`65.85 s`** (`mean 682.4 ms/img`, `median 463.1 ms/img` single-core); merge time **`16.86 s`**.
3. **Artifacts Saved (`src/solver/outputs/`)**:
   - `phase2_dev_merged.pkl` (52 MB), `phase2_dev_summary.csv` (4.9 MB), `phase2_dev_candidates.csv.gz` (16 MB), `phase2_dev_metrics.json` (7.2 KB).
   - All Phase 1 files (`phase1_dev_*`, `phase1_benchmark_results.json`) remain untouched on disk.
