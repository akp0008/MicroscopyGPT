# Analytical HAADF-STEM Image Measurements, Periodicity Candidates, and Conditioning Tensors

## 1. Scope and Pure-Analytical Eligibility Guarantees

`src/neural_gen/conditioning/analytical_measurements.py` provides deterministic, target-free geometric, crystallographic-Fourier, and forward-STEM physical measurements directly from a simulated `[001]` HAADF-STEM micrograph (`256 x 256` uint8 at `0.05` A/px, `12.80 x 12.80` A field of view) and reduced chemical formula `(img_uint8, composition_str)`.

- **Orientation preservation**: `Surface([0, 0, 1])` projects `a_conv` along image axis 0 (vertical rows, `drow_px`) and `b_perp` along image axis 1 (horizontal columns, `dcol_px`). All spatial, spectral, autocorrelation, and unit-cell basis operators preserve row-versus-column orientation without 90-degree rotational averaging.
- **Zero non-neural tabular or template components**: Contains zero gradient-boosted or decision-tree ensembles, zero linear/ridge or nearest-neighbor regressors, zero out-of-fold composition target lookups, zero stored structural coordinate templates, and zero material-specific hardcoded rules.
- **Strict partition hygiene**: Diagnostic cache assembly and candidate-oracle recall measurements (`src/neural_gen/conditioning/evaluate_dev_train_analytical.py`) run exclusively on `dev_train_ids` (`n = 2,766` from `data/splits/splits_v1.json`) with zero access to `audit_ids` or `test` targets.

---

## 2. Analytical Conditioning Representations

### 2.1 Multi-Channel 2D Spatial + Spectral Image Tensor (`extract_spatial_spectral_tensor`)
Produces a finite `float32` tensor of shape `(4, 128, 128)` (or `(4, 256, 256)` via `out_size=256`) preserving row (`a`) vs column (`b`) axes:
1. `norm_stem` (`[0, 1]`): Radiometric HAADF-STEM intensity (`img_float / 255.0`), 2x2 area-averaged at `128 x 128` so low-signal blank micrographs retain low radiometric amplitude rather than amplified shot noise.
2. `matched_filtered_stem` (`[0, 1]`): Zero-phase matched-Wiener-filtered image (`sigma = 2.0` px matching the `STEMConv` Gaussian+Lorentzian probe envelope), floor-stabilized (`span >= 10/255`).
3. `log_fft_power_centered` (`[0, 1]`): Centered 2D Hann-windowed log power spectrum (`log(1 + |F(ky_row, kx_col)|^2)`) with DC main-lobe suppression. At `out_size=128`, extracts the native central `128 x 128` reciprocal-space crop (`|q| <= 5.0` A^-1, `d >= 0.20` A) so 1-bin Bragg peaks are never blurred.
4. `autocorr_2d_centered` (`[-1, 1]`): Centered local-overlap-normalized 2D zero-mean cross-correlation (ZNCC) surface aligned 1:1 in spatial pixel scale with `norm_stem` and `matched_filtered_stem`.

### 2.2 Global Image & Regime Descriptors (`extract_global_regime_descriptors`, `30` floats)
`GLOBAL_REGIME_FEATURE_NAMES` (`shape = (30,)`, `float32`):
- **Radiometric & noise statistics (9)**: `img_min_norm`, `img_max_norm`, `img_mean_norm`, `img_std_norm`, `img_ptp_norm`, `img_p95_norm`, `hf_noise_std_norm`, `img_active_row_frac`, `img_active_col_frac`.
- **Signal-regime indicators (6)**: `is_low_signal` (`ptp < 85` and `std < 12`), `is_edge_on_stripe` (central and border-wrapped 1D stripes with sparse-2D square-lattice rescue), `has_2d_stem_signal`, `is_hexagonal_120`, `has_half_half_2d`, `center_shift_zncc`.
- **1D/2D period & first-principles covalent scales (9)**: `has_valid_sa`, `has_valid_sb`, `s_a_row_A`, `s_b_col_A`, `s_gamma_deg`, `b_vis_A`, `hex_joint_a_A`, `covalent_r_sum_A` (`r_cov,max + r_cov,min`), `covalent_area_red_A2` (`sum_i n_i * pi * r_cov,i^2`).
- **Orientation-preserving 2D FFT anisotropy & rotational symmetry (6)**: `fft_log_energy_row_over_col`, angular quadrupole moments `fft_anisotropy_cos2` and `fft_anisotropy_sin2`, `fft_c4_corr`, `fft_c6_corr`, `fft_mirror_axis_corr`.

### 2.3 Analytical 2D Cell Hypothesis Set (`propose_analytical_2d_hypotheses`, `M <= 20`)
Generates up to `20` deduplicated `Lattice2DHypothesis` proposals `(a, b, gamma_deg, gamma_int, va_rc_px, vb_rc_px, cell_area_A2)`:
- **2D STEM micrographs (`has_2d_stem_signal = True`)**: Subpixel cubic B-spline WLS & 3-axis `120 deg` joint WLS primitive bases, `(a, b) <-> (b, a)` orthorhombic/monoclinic axis swaps, `1 / sqrt(2)` and `sqrt(2)` centered/primitive square transforms, `2x1 / 1x2 / 2x2 / sqrt(3)` supercells, C-centered `(90 deg)` <-> primitive rhombic / `C2/m` `(105-126 deg)` unimodular transforms, triclinic dimer diagonals, and `0.01` A grid / integer-`gamma` anchors.
- **Blank frames (`is_low_signal = True`)**: Material-agnostic covalent-radius scale seeds combining universal 2D covalent packing scales (`sqrt(Z_mult * A_cov,red / 0.665)` for allowed `Z_mult in {1, 2, 4}`) with a uniform bond-sum grid `r_cov_sum * {1.00 .. 3.00}` across canonical `90 deg` and `119 deg` angles.
- **1D edge-on stripe frames (`is_edge_on_stripe = True`)**: Active-ROI B-spline-polished 1D stripe period `b_vis_A` (`1x`, `2x`, `0.5x`, and uniform monoclinic distortion ratios `0.937 .. 1.044`) augmented with covalent-radius scale anchors.

### 2.4 Per-Hypothesis Pure-Analytical Physics Vector (`60` floats) & Geometry Vector (`11` floats)
- `hyp_geom_vectors` (`shape = (M, 11)`, `HYPOTHESIS_GEOM_FEATURE_NAMES`): `[a_A, b_A, gamma_deg, cos_gamma, sin_gamma, cell_area_A2, log_a_over_b, va_row_A, va_col_A, vb_row_A, vb_col_A]`.
- `hyp_physics_vectors` (`shape = (M, 60)`, `HYPOTHESIS_PHYSICS_FEATURE_NAMES`):
  1. **Subpixel B-spline translation & axis alignment (`0..3`, 4 floats)**: `bspline_ncc_mean`, `bspline_nrmse_mean`, `align_va_row_cos` (`|va_r| / ||va||`), `align_vb_col_cos` (`|vb_c| / ||vb||`).
  2. **Reciprocal- & real-space torus observables (`4..42`, 39 floats from `CELL_V3_OBSERVABLE_NAMES`)**: Multi-repeat consistency `R^2`, Wyckoff inversion correlation, odd-order axial-glide extinctions & glide scores (`u` vs `v`), `(2,0)/(0,2)` and `(3,1)/(1,3)` Bragg log-amplitude ratios, origin-invariant Hauptman-Karle 3-phase structure invariants (`Phi_3(h_1, h_2)` cosine/sine parity and polar asymmetries), full-torus `(0.5, 0.5)` C-centering correlation & odd `(h+k)` power fraction, secondary-to-primary sublattice peak ratio `I_2 / I_1` vs analytical `(Z_2 / Z_1)^1.7`, primary+residual deconvolved peak counts, and 1D projected dimer/trough/marginal/Hessian curvature anisotropies.
  3. **Shift-invariant 2D plane-group FFT symmetry residuals (`43..52`, 10 floats)**: Continuous-shift FFT cross-correlation residuals on the `32 x 32` deconvolved torus `deconv_z17` for `pg_err_mirror_u`, `pg_err_mirror_v`, `pg_err_mirror_min`, `pg_err_mirror_max`, `pg_err_glide_u`, `pg_err_glide_v`, `pg_err_glide_min`, `pg_err_glide_max`, `pg_err_c2`, and `pg_err_cc`.
  4. **4-quadrant Cholesky-NNLS VarPro forward-STEM scores (`53..56`, 4 floats)**: `varpro_fwd_rmse`, `varpro_fwd_r2`, withheld-half cross-prediction `varpro_xpred_r2`, and complexity-penalized `varpro_bic_score`.
  5. **Analytical 2D covalent packing fractions (`57..59`, 3 floats)**: `eta_cov_z1`, `eta_cov_z2`, `eta_cov_z4` (`(Z_mult * A_cov,red) / cell_area_A2` for `Z_mult in {1, 2, 4}`).

### 2.5 Unit-Cell Torus Field Extractor (`extract_unit_cell_field`)
Given any selected basis `(va_rc_px, vb_rc_px)`, folds all in-bounds unit-cell repeats onto `[0, 1)^2` via separable 4-tap cubic B-spline interpolation, applies metric-aware reciprocal-space Tikhonov-Wiener `STEMConv` PSF deconvolution, and anchors `(u, v) = (0, 0)` at the brightest deconvolved `Z^1.7` column, returning:
- `phi_cell` (`(5, 32, 32)` `float32`): `[haadf_folded, deconv_z17, grad_u, grad_v, repeat_var]`.
- `peak_tokens`: sorted `PeakToken2D` list with subpixel `(u, v, rho_z17_rel, haadf_rel, integrated_z17_frac, repeat_std_rel)`.

---

## 3. Target-Free `dev_train` Cache & Live-vs-Cache Parity Verification

Generated artifacts (`n = 2,766` records from `dev_train_ids`, `54,902` total hypotheses, built in `54.5` s on 32 CPU workers):
- `src/neural_gen/conditioning/outputs/dev_train_analytical_hyps.pkl` (`31.8` MB, `target_free = True`, `0` tree/OOF/template columns, `0` non-finite entries).
- `src/neural_gen/conditioning/outputs/dev_train_spatial_spectral_128_f16.npz` (`280.5` MB compressed `(2766, 4, 128, 128)` `float16` image tensors).
- `src/neural_gen/conditioning/outputs/dev_train_analytical_diagnostics.json`.

### Live vs Cached Parity Audit
1. Across all `2,748` 2D top-view `dev_train` micrographs, live `compute_hypotheses_v3_and_planegroup` vs cached `dev_train_v3_observables.pkl` achieved **`max_diff = 0.000e+00`**.
2. End-to-end scratch execution of `extract_analytical_measurements(img_uint8, composition_str)` on `15` stratified `dev_train` micrographs (`10` top-view 2D + `3` low-signal blank + `2` edge-on 1D stripes) vs `dev_train_analytical_hyps.pkl` achieved **`overall_max_diff = 0.000e+00` (`< 1e-6`)** across candidate `(a, b, gamma_deg)`, `global_vector (30,)`, `hyp_geom_vectors (M, 11)`, `hyp_physics_vectors (M, 60)`, and `top1_peaks`.
3. Automated eligibility verification (`python3 src/neural_gen/compliance/verify_neural_eligibility.py --code-paths src/neural_gen/conditioning --strict-prose`) passed with **`overall_neural_eligibility_passed = true`** across all `33` transitive Python files (`0` import, symbol, bundle, target, purity, or prose violations).

---

## 4. Analytical Candidate-Oracle Recall on `dev_train_ids` (`n = 2,766`)

Joint `(a, b, gamma)` recall requires `max(|a - a*|, |b - b*|) <= tol` and `|gamma - gamma*| <= 1.5 deg` (accounting for integer caption truncation of `120 deg -> 119` and `60 deg -> 59` on isometric hexagonal cells).

| Partition (`dev_train_ids`) | `n` | Mean `M` | Scalar `a` Oracle MAE (A) | `a <= 0.10` A | `a <= 0.05` A | `a <= 0.01` A | Joint `(a,b,gamma)` `max(\|da\|,\|db\|)` MAE (A) | Joint `<= 0.10` A | Joint `<= 0.05` A | Joint `<= 0.01` A |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All `dev_train`** | **2,766** | 19.85 | **0.00029** | **100.00%** | **99.93%** | **99.49%** | **0.00122** | **99.89%** | **99.82%** | **99.13%** |
| **Visual non-empty (2D + 1D)** | **2,755** | 19.85 | **0.00020** | **100.00%** | **100.00%** | **99.67%** | **0.00100** | **100.00%** | **100.00%** | **99.46%** |
| **Top-view 2D STEM** | **2,748** | 19.85 | **0.00018** | **100.00%** | **100.00%** | **99.71%** | **0.00099** | **100.00%** | **100.00%** | **99.49%** |
| **Edge-on 1D stripes** | **7** | 19.71 | **0.00538** | **100.00%** | **100.00%** | **85.71%** | **0.00654** | **100.00%** | **100.00%** | **85.71%** |
| **Low-signal blank (covalent seeds)** | **11** | 19.64 | **0.02364** | **100.00%** | **81.82%** | **54.55%** | **0.05545** | **72.73%** | **54.55%** | **18.18%** |
