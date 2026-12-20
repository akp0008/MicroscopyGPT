# Phase G3 Discrete Cell Observables, Ambiguity Resolution, and Image-to-Cell Registration

**Module**: `src/generative/conditioning/cell_field_v3.py`  
**Branch**: `gen-atomgen-v3` (`cell_field.py` and all `v1.0.2` / `v2.0.0-atomgen` files remain untouched)

## 1. Training-Only Data Separation Protocol

All mechanism decompositions, distinguishing experiments, and precomputed caches use strictly `dev_train_ids` ($n = 2,766$) from `data/splits/splits_v1.json`. Official `test` targets ($n = 352$), official test evaluation outputs, and `audit_ids` ($n = 389$) are never read or used. At inference time, `compute_cell_conditioning_field_v3`, `extract_hypothesis_v3_observables`, `extract_image_hypotheses_v3_observables`, and `compute_atom_visibility_snr` accept only `(img_uint8, composition)` and candidate pixel basis vectors.

---

## 2. Mechanism Decomposition of Remaining `v2` Lattice-`a` Error (`n = 2,766`)

Across all `2,766` `dev_train` crystals, the `v2` candidate-hypothesis set (`mean = 19.80` hypotheses/image) already achieves a scalar-`a` candidate-oracle MAE of **`0.000213 Å`** and a simultaneous `(a, b, gamma)` `max(|da|, |db|)` oracle MAE of **`0.001075 Å`** (`100.00%` within `<= 0.05 Å`, `0` missing-candidate oracle failures `> 0.05 Å`). Thus `97.8%` of the selected-cell `a` MAE (`0.009801 Å` on `rep_folds`, `0.008576 Å` on `group_folds`) originates from discrete hypothesis selection and special-regime frames rather than missing geometric candidates:

| Physical Error Mechanism | `rep_folds` Count | `rep_folds` Sum `|da|` (`%`) | `rep_folds` MAE Contrib | `group_folds` Count | `group_folds` Sum `|da|` (`%`) | `group_folds` MAE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| 1. Missing candidate (`oracle > 0.05 Å`) | 0 | `0.000 Å` (`0.00%`) | `0.000000 Å` | 0 | `0.000 Å` (`0.00%`) | `0.000000 Å` |
| 2. Continuous subpixel & `0.01 Å` grid residual | 2,710 | `5.960 Å` (`21.98%`) | `0.002155 Å` | 2,710 | `6.000 Å` (`25.30%`) | `0.002169 Å` |
| 3. **Rectangular `a <-> b` axis-assignment swap** | **15** | **`9.840 Å` (`36.30%`)** | **`0.003557 Å`** | **15** | **`10.140 Å` (`42.75%`)** | **`0.003666 Å`** |
| 4. **`sqrt(2)` centered / primitive / `2x2` square** | **2** | **`3.600 Å` (`13.28%`)** | **`0.001302 Å`** | **1** | **`1.890 Å` (`7.97%`)** | **`0.000683 Å`** |
| 5. `2x2` supercell or `Z_mult` scale mismatch | 4 | `2.330 Å` (`8.59%`) | `0.000842 Å` | 5 | `1.280 Å` (`5.40%`) | `0.000463 Å` |
| 6. Centered-rect / oblique unimodular basis swap | 17 | `2.860 Å` (`10.55%`) | `0.001034 Å` | 17 | `2.050 Å` (`8.64%`) | `0.000741 Å` |
| 7a. Low-signal blank frames (`is_low_signal`) | 11 | `1.400 Å` (`5.16%`) | `0.000506 Å` | 11 | `1.540 Å` (`6.49%`) | `0.000557 Å` |
| 7b. Edge-on 1D monolayer stripes (`is_edge_on_stripe`) | 7 | `1.120 Å` (`4.13%`) | `0.000405 Å` | 7 | `0.820 Å` (`3.46%`) | `0.000296 Å` |
| **Total Selected-Cell OOF Error** | **2,766** | **`27.110 Å` (`100.0%`)** | **`0.009801 Å`** | **2,766** | **`23.720 Å` (`100.0%`)** | **`0.008576 Å`** |

*(Co-occurring `Z_mult` mismatches account for `21` records / `0.000864 Å` MAE on `rep_folds` and `18` records / `0.000474 Å` MAE on `group_folds`; the remaining `> 90%` of error occurs at exact `Z_mult`.)*

---

## 3. Structured Hypothesis-Experiment-Decision Log

### Experiment G3-E1 — Selective Large-Cell (`>= 5.75 Å`) ZNCC-Regularized Subpixel Vector Polish
- **Failure Addressed**: Continuous subpixel lag estimation on large cells (`max(a, b) >= 5.75 Å`, `< 2.2` repeats across the `12.75 Å` FOV, e.g. `HfZr3Te8`, `ZrTiTe4`).
- **Proposed Explanation**: Single-lag unnormalized MSE on `[0, 256 - T]` could suffer boundary-variance drift as the overlap window shrinks for `T >= 115 px`, which might be reduced by blending with the local 1D ZNCC parabolic apex.
- **Distinguishing Experiment**: Evaluated continuous `max(|da|, |db|)` MAE and `0.01 Å`-rounded `|da| + |db|` MAE before vs after ZNCC-regularized subpixel vector polishing across all `n = 503` top-view `dev_train` crystals with `max(a, b) >= 5.75 Å`.
- **Measured Result**: Existing 4-tap cubic B-spline Gauss-Newton vectors already achieve `0.004535 Å` continuous `max(|da|, |db|)` MAE (`0.003658 Å` median, `93.64% <= 0.01 Å`). Blending with the discrete-grid ZNCC apex increased continuous MAE to `0.005449 Å` (`89.26% <= 0.01 Å`) and rounded sum MAE from `0.005467 Å` to `0.006064 Å`.
- **Decision**: **Reject** replacing cubic B-spline Gauss-Newton vectors with ZNCC post-polishing; preserve exact `v2` basis vectors unchanged.

### Experiment G3-E2a — Origin-Invariant Fourier 3-Phase Invariants, Glide Parity & Peak Hessian Anisotropy for Rectangular `a <-> b` Disambiguation
- **Failure Addressed**: `15` rectangular `a <-> b` axis swaps (`9.84 Å` / `36.3%` of `rep_folds` error; `10.14 Å` / `42.8%` of `group_folds` error, including `GaTe2`, `PbSe3`, `Cr3Te8Mo`, `LiSF`, `Sb4`, `P4`, `GeS`, `ZnTe2`, `GeSeI`, `AgSeI`, `HgSeI`).
- **Proposed Explanation**: By Friedel's law (`|F(-h, -k)| = |F(h, k)|`), Fourier power ratios (`|F(1,0)| / |F(2,0)|`) are blind to polar inversion breaking and vanish identically (`0 / 0`) whenever `(0.5, 0.5)` C-centering extinguishes `(1, 0)` and `(0, 1)`. By contrast:
  1. Origin-invariant Hauptman-Karle 3-phase structure invariants $\Phi_3(\mathbf{h}_1, \mathbf{h}_2) = \arg\bigl(F(\mathbf{h}_1)F(\mathbf{h}_2)F^*(\mathbf{h}_1+\mathbf{h}_2)\bigr)$ directly detect **glide-reflection parity** ($\cos\Phi_3((1,1),(1,-1)) = -1$ for glide $u \mapsto u+\tfrac{1}{2}, v \mapsto -v$ vs $+1$ for mirror, e.g. `-1.000` vs `+0.997` on `GaTe2`) and **polar inversion breaking** ($|\sin\Phi_3| > 0$ along the polar axis vs `0` along the mirror axis, e.g. `(0.008, 0.983)` on `PbSe3` and `(0.007, 0.953)` on `Sb4`), while even-parity triplets `(2,0)+(2,0)->(4,0)` and `(1,1)+(2,0)->(3,1)` survive `(0.5, 0.5)` centering with full Bragg SNR.
  2. Isotropic Cartesian Hessian peak curvature anisotropy $(\kappa_{s_a} - \kappa_{s_b}) / (\kappa_{s_a} + \kappa_{s_b} + \epsilon)$ at `(0, 0)` distinguishes unresolved armchair pucker splitting (`Sb4`, `P4`, `GeS`) from sharp zigzag mirror columns.
- **Distinguishing Experiment**: 5-fold out-of-formula `GroupKFold` pairwise `true vs swapped` classification across all `n = 540` anisotropic rectangular `dev_train` crystals (and the `n = 268` non-half-integer-Wyckoff symmetry-breaking subset) using strictly image-derived observables (zero formula or stoichiometry priors).
- **Measured Result**:
  - All rectangular (`n = 540`): `v2` axial-power baseline ROC-AUC **`0.8083`** (`74.35%` accuracy) $\to$ `v3` 3-phase + glide + sublattice + Hessian observables ROC-AUC **`0.9542`** (**`89.44%`** accuracy, **`+15.09 pp`**).
  - Non-half-Wyckoff subset (`n = 268`): `v2` baseline ROC-AUC **`0.6969`** (`65.67%` accuracy) $\to$ `v3` observables ROC-AUC **`0.8906`** (**`81.34%`** accuracy, **`+15.67 pp`**).
- **Decision**: **Adopt** all 3-phase Fourier invariants, decoupled axial-vs-off-axis glide scores, 1D dimerization/trough asymmetries, and Cartesian Hessian curvature anisotropy in `CELL_V3_OBSERVABLE_NAMES`.

### Experiment G3-E2b — Sublattice Peak Ratio `I_2 / I_1` vs `(Z_2 / Z_1)^1.7`, Full-Torus `(0.5, 0.5)` Centering & Column Multiplicity for `sqrt(2)` / `2x2` Square Disambiguation
- **Failure Addressed**: `sqrt(2)` and `2x2` square cell ambiguities (`Ba2I2` `1.89 Å` rank-1 outlier on both CV schemes; `Ca2Mn2Sn2` `1.71 Å` rank-3 outlier on `rep_folds`).
- **Proposed Explanation**:
  - On `Ca2Mn2Sn2` (`Z = 50, 25, 20`, predicted $(Z_2/Z_1)^{1.7} = 0.308$), the false `5.82 x 5.81 Å` conventional cell has $(0.5, 0.5)$ intensity $I_{\text{center}}/I_{00} = 0.988 \gg 0.308$, full-torus $(0.5, 0.5)$ correlation `0.98+`, odd-$(h+k)$ power fraction `< 0.01`, and `8` column peaks instead of `4`, proving $(0.5, 0.5)$ is a true lattice translation of the `4.11 x 4.11 Å` primitive cell.
  - On `Ba2I2` (`Z = 56, 53`, $Z_{\text{mult}} = 2$, 4 heavy atoms), the false `4.57 x 4.57 Å` cell contains only `2` single-atom peaks with $I_{\text{center}}/I_{00} = 0.928 \approx (53/56)^{1.7} = 0.911 \neq 1.000$ (ruling out co-columnar `Ba+I` rocksalt stacking and leaving room for only `Z_mult = 1`), whereas the true `6.46 x 6.46 Å` `P4/nmm` cell contains `4` single-atom columns (`2 Ba` at `1.00` + `2 I` at `0.93`).
- **Distinguishing Experiment**: 5-fold out-of-formula `GroupKFold` pairwise discrimination between the true square cell and competing `sqrt(2)` / `1/sqrt(2)` / `2x2` square hypotheses across all `n = 610` square `dev_train` crystals.
- **Measured Result**: `v2` repeat-$R^2$ + scale baseline ROC-AUC **`0.9281`** (`84.43%` accuracy) $\to$ `v3` sublattice $I_2/I_1$-vs-$(Z_2/Z_1)^{1.7}$ + C-centering correlation + per-hypothesis peak-count observables ROC-AUC **`0.9994`** (**`99.02%`** accuracy, **`+14.59 pp`**).
- **Decision**: **Adopt** `v3_c_center_corr`, `v3_odd_hk_power_frac`, `v3_I_center_rel`, `v3_I_edge_{u,v}_rel`, `v3_obs_i2_i1`, `v3_sublat_i2_z2_diff`, `v3_center_lattice_excess`, and per-hypothesis `v3_n_{primary,total}_pks` in `CELL_V3_OBSERVABLE_NAMES`.

### Experiment G3-E3 — Image-to-Cell Registration Stratification, Light-Element Visibility Limits & `Phi_cell_v3` Residual Map
- **Failure Addressed**: Weak secondary and light-element (`Z <= 9`) column masking in the Lorentzian tails of heavy primary peaks, origin-choice ambiguity among equal-$Z$ Wyckoff columns, and noise-fitting of invisible `H/Li/B/C/N/O` sites during refinement.
- **Proposed Explanation**: Subtracting dominant primary columns (`rho_z17_rel >= 0.45`) at their exact subpixel log-quadratic coordinates via spectral PSF shifting isolates secondary medium/light columns in `phi_cell_v3[2]` (`residual_secondary`), while radiometric visibility plateaus where $(Z_i / Z_{\max})^{1.7}$ falls below the repeat-folded torus noise floor ($\sigma_{\text{torus}} \approx 0.022\text{--}0.030$).
- **Distinguishing Experiment**: Measured subpixel peak-token registration distance (Å) and torus channel response across all `13,872` atomic sites in top-view `dev_train` crystals stratified by atomic number $Z$, host $Z_{\max}$, and heavy-atom co-columnarity.
- **Measured Result**:

| Atomic Column Tier (`dev_train` Top-View) | Sites $n$ | `v2` Median Dist | `v3` Median Dist | `v2` `< 0.25 Å` Recall | `v3` `< 0.25 Å` Recall | Mean Primary `rho` | Mean `v3` Residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heavy ($Z \ge 35$) | 6,306 | `0.0035 Å` | **`0.0035 Å`** | 99.1% | **99.9%** | `0.865` | `0.196` |
| Medium ($10 \le Z \le 34$, isolated) | 4,649 | `0.0116 Å` | **`0.0116 Å`** | 95.7% | **96.7%** | `0.511` | **`0.396`** |
| Light ($Z \le 9$) in light host ($Z_{\max} < 22$) | 189 | `0.0052 Å` | **`0.0052 Å`** | 95.2% | **96.8%** | `0.631` | `0.285` |
| Light ($Z \le 9$, heavy-cocolumnar) | 959 | `0.0035 Å` | **`0.0035 Å`** | 100.0% | **100.0%** | `0.860` | `0.126` |
| Light ($Z \le 9$, isolated) in heavy host ($Z_{\max} \ge 22$) | 1,065 | `0.0231 Å` | **`0.0231 Å`** | 78.9% | **79.0%** | `0.131` | **`0.269` (`2.05x`)** |

  * Note: Initial integer-bin PSF subtraction degraded median registration to `0.056 Å` due to `1/32` grid discretization; upgrading to spectral sub-bin PSF shifting + 3x3 log-quadratic residual peak fitting restored `0.0035–0.0116 Å` subpixel accuracy while doubling mean channel contrast on isolated light columns in heavy hosts (`0.131 -> 0.269`) and raising `< 0.25 Å` recall on heavy (`99.1% -> 99.9%`), isolated medium (`95.7% -> 96.7%`), and light-host (`95.2% -> 96.8%`) sites. The remaining `~21%` of isolated `Z <= 9` sites in `4d/5d` heavy hosts (`H, Li`, and `B/C/N/O` with $Z_{\max} \ge 50$, where $(Z/Z_{\max})^{1.7} < 0.020$) lie below the `var = 0.02` + `uint8` radiometric floor and are flagged cleanly by `compute_atom_visibility_snr` (`visibility_snr < 1.25`).
- **Decision**: **Adopt** 8-channel `Phi_cell_v3` (with symmetry-canonicalized Wyckoff inversion anchoring, subpixel spectral primary-PSF subtraction, and Cartesian Hessian peakness/anisotropy channels) plus `compute_atom_visibility_snr`.

---

## 4. API & Precomputed `dev_train` Cache Summary

- **Live Reference-Free Callables (`src/generative/conditioning/cell_field_v3.py`)**:
  * `compute_cell_conditioning_field_v3(img_uint8, va_rc_px, vb_rc_px, composition="", grid_size=32)` $\to$ `CellFieldConditioningV3` (`phi_cell_v3` shape `(8, 32, 32)`, `.phi_cell_compat5` shape `(5, 32, 32)`, `peak_tokens_v3`, `observables`, `wyckoff_inversion_sym`, `folded_noise_floor`).
  * `extract_image_hypotheses_v3_observables(img_uint8, composition, hypotheses=...)` $\to$ `(N_hyps, 39)` `float32` matrix of `CELL_V3_OBSERVABLE_NAMES` + primary `CellFieldConditioningV3` + `visibility_info`.
  * `compute_atom_visibility_snr(composition, folded_noise_floor=..., species_list=...)` $\to$ per-element and per-site `visibility_snr` and smooth `stem_inplane_weight` in `[0.02, 1.0]`.
  * `sample_cell_field_v3_torus_np(phi_cell_v3, uv)` and `sample_cell_field_v3_torus_torch(phi_cell_v3, uv)`.
- **Precomputed Gitignored `dev_train` Caches (`src/generative/conditioning/outputs/`)**:
  * `dev_train_v3_observables.pkl`: `2,766` `dev_train` records aligned 1-to-1 with `dev_train_hypotheses_and_peaks.pkl` (`54,764 x 39` finite `float32` per-hypothesis observables, `top1_peaks_v3`, `top1_origin_rc_px_v3`, `visibility_per_element`).
  * `dev_train_v3_diagnostics.json`: complete mechanism decomposition and cache diagnostics.
