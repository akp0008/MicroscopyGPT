# Phase 1 Solver Report: Exact Forward Renderer, Geometric Baseline & Direction D Refinement

**Agent:** `@solver`  
**Workspace:** `/home/ayush/MicHack2026/MicroscopyGPT`  
**Data Separation Audit:** Strictly zero access to official test targets, quarantined test files, competitor test predictions, external C2DB lookups, or `audit_ids` (`389` untouched records in `data/splits/splits_v1.json`). All predictive routines take strictly `(image, question, composition)` with `id` excluded.

---

## 1. Exact Fast Forward Renderer (`src/solver/forward_model.py` — Direction D)

### 1.1 Code-Verified Physics Pipeline (`vision_dataset.py` + `stemconv.py` + `surface.py`)
Reading `external/atomgpt/atomgpt/inverse_models/vision_dataset.py` (lines 33–443), `external/atomgpt/atomgpt/scripts/stemconv.py`, `external/jarvis/jarvis/analysis/defects/surface.py`, and `external/jarvis/jarvis/core/atoms.py` (`crop_square`) established the exact forward generator chain:

1. **Structure Standardization & Surface Construction**:
   - `atoms -> cvn_atoms = atoms.get_conventional_atoms -> Surface(cvn_atoms, [0,0,1], layers=1, vacuum=18).make_surface().center_around_origin()`.
   - Ground-truth caption `a` is formatted from the **original** `atoms` (`{0:.2f}` for lengths, `int(x)` for angles, `{0:.3f}` for fractional coordinates), **before** `get_conventional_atoms`.
   - `Surface.make_surface()` aligns `a1` of `cvn_atoms` along Cartesian X `(||a1||, 0, 0)` and `a2` in the XY plane. `crop_square(..., csize=50)` performs an axis-aligned crop with zero rotation.
2. **Exact Pixel Scale & Image Orientation**:
   - `STEMConv(output_size=[256, 256], power_factor=1.7, gaussian_width=0.5, lorentzian_width=0.5, intensity_ratio=0.5, nbins=100)` with **`px_scale = 0.05` Å/px exact** (`view_size = 0.05 * 255 = 12.75` Å, `atom_px = pos / 0.05`, `eps = 0.6` Å).
   - `STEMConv.superpose_deltas` maps `pos[:, 0]` (Cartesian X = `a_conv`) directly to `rows` (image axis 0, vertical) and `pos[:, 1]` to `cols` (image axis 1, horizontal), saved directly via `Image.fromarray(final_image).convert("L")` with no transpose or flip.
3. **Buffered Splatting Quirk on Vertically Stacked Same-Z Columns**:
   - In `STEMConv.superpose_deltas`, NumPy fancy indexing `array[0, rows, cols] += ...` is executed per species (`for number in np.unique(atomic_numbers)`). Because NumPy buffered `+=` does **not** accumulate duplicate `(row, col)` indices within a single call, vertically stacked atoms of the **same** element at identical `(x, y)` (e.g., the two `Cl` in 2H-`NbCl2`, two `Te` in `Te2Zr2`, two `Br` in `RuBr2`) receive `1 * Z^1.7` rather than `2 * Z^1.7`.
4. **Exact Artifact & Quantization Chain**:
   - Min-max normalization + `uint8` truncation: `(255 * (array - min) / (max - min)).astype("uint8")`.
   - Clipped Gaussian noise: `random_noise(mode="gaussian", var=0.02)` (`sigma = 0.14142` on `[0, 1]`, clipped to `[0, 1]`, cast to `uint8`).
   - Post-noise Gaussian blur: `scipy.ndimage.gaussian_filter(noisy_image, sigma=1)` (preserving `uint8`).
   - Exact noise-free pixel expectation (implemented in `expected_clipped_gaussian` + `apply_expected_artifacts`):
     $$\mathbb{E}[\operatorname{clip}(u + Z, 0, 1)] = u(\Phi(b)-\Phi(a)) + \sigma(\phi(a)-\phi(b)) + (1 - \Phi(b)), \quad a = -\frac{u}{\sigma},\; b = \frac{1-u}{\sigma}$$
     followed by `gaussian_filter(..., sigma=1.0)`. At `u = 0` this lifts the background mean to `14.4/255`, and at `u = 1` pulls the peak down to `~240-246/255`.

### 1.2 Forward Renderer Verification Results (`src/solver/outputs/phase1_benchmark_results.json`)

#### A. Bit/Float Exactness vs. JARVIS `STEMConv` (Synthetic Unrounded Crystals)
| Structure | JARVIS `STEMConv` (ms) | `FastSTEMRenderer` (ms) | Speedup | Max Rel Float Diff | Max `uint8` Diff |
|---|---:|---:|---:|---:|---:|
| `2H_MoS2_stacked` (3 atoms, hex) | 515.37 | 63.86 | 8.1× | `1.94e-6`* | 1* |
| `Oblique_WTe2Se` (4 atoms, 103.5°) | 277.81 | 59.02 | 4.7× | `1.66e-6`* | 1* |
| `Large_Rect_8A` (4 atoms, 7.85×8.43 Å) | 79.30 | 13.01 | 6.1× | **`6.72e-15`** | **`0`** |

*\*The `~1.7e-6` relative float difference on trigonal/oblique cells arises solely from JARVIS `Atoms.make_supercell_matrix` rounding internal lattice vectors to 6 decimals; on exact rectangular coordinates, `FastSTEMRenderer` with minimal exact FFT padding (`368x368`) matches `STEMConv` (`margin=100`, `456x456`) to IEEE-754 machine precision (`6.72e-15`).*

#### B. Separating True Renderer Physics vs. Splatting Quirk vs. Caption Rounding on Dev-Train PNGs
Pixel RMSE (`[0..255]` gray levels, interior `[16:-16, 16:-16]`) against actual released `dev_train` PNGs:

| Dev-Train ID | Comp | Caption `a` (Å) | `quirk+clipE` RMSE | `add.at+clipE` RMSE | `quirk+plain` RMSE | Free-`a` RMSE | Inferred `a` (Å) | `Δa` (Å) | MC Noise Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MoSSe-de7ac5fc6945` | MoSeS | 3.25 | **9.12** | 9.12 | 10.05 | 9.11 | 3.25241 | +0.00241 | 9.26 |
| `NbCl2-89b4b6ddbab0` | NbCl2 | 3.19 | **8.50** | 15.45 | 9.85 | 8.50 | 3.18960 | -0.00040 | 8.77 |
| `Cl2Hf2-048380adb48d` | HfCl | 4.00 | **8.66** | 8.66 | 9.75 | 8.63 | 4.00645 | +0.00645 | 8.58 |
| `Te2Zr2-34bcb1b30929` | ZrTe | 4.32 | **8.63** | 18.11 | 10.17 | 8.62 | 4.32275 | +0.00275 | 8.61 |
| `STeTi-be00293bffd6` | TiTeS | 3.55 | **8.19** | 8.19 | 10.23 | 8.17 | 3.55583 | +0.00583 | 8.13 |
| `Au2O2-20aad787dc25` | AuO | 3.62 | **7.77** | 7.77 | 11.35 | 7.75 | 3.61493 | -0.00507 | 7.81 |
| `Au2Te2-aafa8f843d5b` | TeAu | 4.68 | **7.57** | 7.57 | 11.59 | 7.57 | 4.68001 | +0.00001 | 7.63 |
| `Cl2In2-9669b3269d2d` | InCl | 6.04 | **7.48** | 7.48 | 11.46 | 7.47 | 6.03594 | -0.00406 | 7.51 |
| `O2Ta2-857d4f03ddfc` | TaO | 3.74 | **7.98** | 7.98 | 10.87 | 7.98 | 3.73804 | -0.00196 | 8.18 |
| `GeSe-211bcb7f05d6` | GeSe | 3.67 | **8.93** | 8.93 | 10.20 | 8.93 | 3.66954 | -0.00046 | 8.96 |

**Key conclusions:**
- On all 10 structures, `FastSTEMRenderer(replicate_buffered_splat_quirk=True)` + `apply_expected_artifacts(var=0.02, blur_sigma=1.0)` matches the observed PNG pixels right down to the **irreducible Monte Carlo noise floor (`7.5 - 9.1 / 255`)**.
- Omitting the buffered splat quirk (`add.at`) inflates RMSE from `8.50 -> 15.45` on `NbCl2` and `8.63 -> 18.11` on `Te2Zr2` (and `8.88 -> 24.33` on `RuBr2`), confirming the exact `STEMConv` splatting semantics in the released dataset.
- Omitting clipped-Gaussian expectation (`plain`) inflates RMSE by `1.0 - 4.0` gray levels (`7.57 -> 11.59` on `Au2Te2`).
- Allowing unrounded `a` to float recovers `Δa` strictly inside the `±0.006` Å 2-decimal caption-rounding interval (e.g., `YBr2`: `3.87 -> 3.87312` Å drops fixed-grid RMSE from `13.76` to `8.48/255` vs MC floor `8.58/255`).

---

## 2. Phase 1 Geometric Baseline & Multi-Hypothesis Candidate Table (`src/solver/baseline.py`)

### 2.1 Method Summary (`src/solver/periodicity.py` + `src/solver/baseline.py`)
1. **BrezelSTEM Diagnostic Reproduction (`brezelstem_autocorr_lattice`)**: Faithful reproduction of `external/mic-hackathon_brezelstem/features.py` (`MIN_OVERLAP=0.30, ABS_THR=0.70, REL_THR=0.99`, 1D parabolic peak refinement, Lagrange-Gauss reduction) scaled by exact `0.05` Å/px.
2. **Extended Multi-Hypothesis Periodicity Engine (`extract_refined_bases`)**:
   - Overlap-normalized 2D autocorrelation down to `min_overlap=0.10`, `abs_thr=0.42`, with full 6-parameter 2D quadratic peak refinement and multi-multiple weighted lattice regression across all matching integer lags `(m, n)`.
   - Multi-threshold hypothesis seeding (`rel_thr = 0.992, 0.96, 0.82`, top-NCC pair, strictly axis-aligned `(vert, horiz)` pair, and 2× zero-padded Hann-windowed 2D FFT backup).
   - **Exact Real Block-Diagonal Dirichlet Variable Projection (`varpro_refine_basis`)**: Fits truncated 2D Fourier series (`f_max = 0.095` cyc/px, up to 28 half-plane harmonics) directly on the finite centered pixel rectangle using exact closed-form real Dirichlet Gram matrices `G_cos`, `G_sin` (zero finite-FOV spectral leakage, zero FFT grid discretization) with analytical gradients + `L-BFGS-B` (~13 ms/basis on 1 thread) for cells `<= 115 px` (`5.75` Å), seamlessly falling back to unbiased multi-multiple 2D-quadratic NCC for larger cells (`> 5.75` Å).
   - Strict vertical (`dx ~ 0`) and horizontal (`dy ~ 0`) NCC peak extraction + fast 1-shot NNLS compact-motif forward-fit score (`FastSTEMRenderer(bake_blur_into_probe=True)`).
3. **Structured Candidate Generator (`_build_candidates_from_analysis`)**:
   - Preserves full 2D vector geometry (`vec_dy_A, vec_dx_A, angle_to_vert_deg, vert_align, horiz_align`) and generates labeled candidates across top 3 bases: primitive reduced (`prim_short`, `prim_long`), diagonals (`sum_u_plus_v`, `diff_u_minus_v`), half-diagonals (`half_sum`, `half_diff`), unimodular combinations (`2u±v`, `u±2v`), superlattice/sublattice & trigonal/square conversions (`2x, 0.5x, √3x, 1/√3x, √2x, 1/√2x, 3x, 1/3x`), and direct vertical/horizontal NCC peaks (`axis_vert_*`, `axis_horiz_*`).
   - Deduplicated within `0.008` Å (mean **`14.18`** candidates/image across `dev_train`).

### 2.2 Locked Dev-Train Benchmark Results (`n = 2,766`, `audit_ids` strictly untouched)
Total wall-clock time: **`118.15 s`** across 32 CPU cores (`mean 1.32 s / img` single-core CPU time including BrezelSTEM + VarPro + forward NNLS + all per-candidate NCC scores).  
Saved artifacts: `src/solver/outputs/phase1_dev_candidates.csv.gz` (`39,228 × 41`), `phase1_dev_summary.csv` (`2,766 × 62`), `phase1_dev_candidates.pkl`, `phase1_dev_metrics.json`.

#### A. Overall Performance (`n = 2,766` all / `n = 2,755` visual-only / `n = 2,750` top-view 2D)
| Method / Evaluation Subset | N | MAE (Å) | Median AE (Å) | P90 (Å) | P95 (Å) | P99 (Å) | Max (Å) | ≤ 0.10 Å | ≤ 0.05 Å | ≤ 0.01 Å | ≤ 0.005 Å |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BrezelSTEM raw (`0.05` Å/px) | 2,766 | 0.4260 | 0.00460 | 1.5752 | 1.9999 | 3.3152 | 6.0900 | 73.32% | 73.28% | 70.07% | 53.15% |
| VarPro `prim_short` (zero-learning) | 2,766 | 0.4350 | 0.00426 | 1.5627 | 1.9749 | 3.4021 | 6.9100 | 72.81% | 72.78% | 69.88% | 56.29% |
| `geom_baseline` (45° centered-sq rule) | 2,766 | 0.3517 | 0.00375 | 1.5966 | 1.9905 | 3.4675 | 6.9100 | 79.28% | 79.03% | 76.07% | 62.00% |
| `vert_aligned_diag` (`a_conv` vertical) | 2,766 | **0.3384** | 0.00385 | 1.4819 | 1.9970 | 3.3424 | 6.3605 | 77.15% | 77.04% | 74.22% | 60.77% |
| **Candidate Oracle (all `dev_train`)** | 2,766 | **0.01275** | 0.00279 | 0.00615 | 0.00791 | 0.01299 | 3.4000 | **99.46%** | **99.42%** | **97.98%** | **81.96%** |
| **Candidate Oracle (visual-only)** | 2,755 | **0.00345** | 0.00278 | 0.00609 | 0.00765 | 0.01162 | 0.4088 | **99.85%** | **99.82%** | **98.37%** | **82.29%** |
| **Candidate Oracle (top-view 2D)** | 2,750 | **0.00316** | 0.00278 | 0.00606 | 0.00753 | 0.01122 | 0.0306 | **100.00%** | **100.00%** | **98.55%** | **82.44%** |

*(Note: The `11` excluded low-signal frames are blank noise-only images with `max ≤ 56, std ≈ 5.9`; the `5` excluded edge-on stripes are monoclinic `gamma=117°–121°` frames where `Spacegroup3D` rotated `a` parallel to the beam `z` so only `b` is visible vertically.)*

#### B. Breakdown by Anisotropy Class (`n = 2,766`)
| Class | N | Brezel MAE | `prim_short` MAE | `vert_aligned` MAE | `geom_baseline` MAE | Oracle MAE | Oracle ≤ 0.05 Å | Oracle ≤ 0.01 Å |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `a == b` | 2,087 | 0.2264 | 0.2206 | **0.1329** | 0.1340 | **0.00335** | 99.95% | 99.33% |
| `a > b` | 374 | 1.5854 | 1.6697 | **0.9975** | 1.5501 | **0.00392** | 99.73% | 96.26% |
| `a < b` | 305 | 0.3696 | 0.3881 | 0.9358 | 0.3722 | 0.08788* | 95.41%* | 90.82%* |

*\*All 11 blank noise-only images and 4 of 5 edge-on stripes fall in `a < b`, accounting for almost the entire `0.08788` Å oracle MAE on `a < b`.*

#### C. Fold Consistency across Locked `rep_folds` and `group_folds`
| Fold | `rep_folds` N | `rep` Brezel | `rep` Baseline | `rep` Oracle | `group_folds` N | `group` Brezel | `group` Baseline | `group` Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 556 | 0.4208 | 0.3785 | 0.00924 | 546 | 0.4159 | 0.3677 | 0.00982 |
| 1 | 551 | 0.4267 | 0.3210 | 0.00952 | 572 | 0.4672 | 0.3889 | 0.00921 |
| 2 | 549 | 0.4531 | 0.3908 | 0.02379 | 554 | 0.3754 | 0.2774 | 0.01033 |
| 3 | 551 | 0.4205 | 0.3558 | 0.00724 | 541 | 0.4214 | 0.3639 | 0.02599 |
| 4 | 559 | 0.4091 | 0.3131 | 0.01401 | 553 | 0.4484 | 0.3602 | 0.00878 |

---

## 3. Direction D: Joint Lattice + Compact Motif Forward Refinement (`src/solver/refinement.py`)

### 3.1 Architecture
- **Fast Cholesky-NNLS Variable Projection**: Reduces `(N_pix, K+1)` NNLS (`w_k >= 0, b >= 0`) to an exact `(K+1) × (K+1)` Cholesky-NNLS solve (`~30 µs`), embedded inside outer nonlinear Trust-Region Reflective Levenberg-Marquardt (`scipy.optimize.least_squares`).
- **Analytical Fourier-Kaufman VarPro Jacobian**: Computes exact spatial derivatives w.r.t. `(v1_y, v1_x, v2_y, v2_x, orig_y, orig_x, blur_sigma, motif_u_1..u_{K-1})` in Fourier space using `float32` batched `rfft2`/`irfft2` + QR projection orthogonal to `[Phi_1..Phi_K, 1]` (~45 ms/Jacobian, **35× faster** than finite differences; ~0.5–1.5 s/image end-to-end on 1 CPU core).
- **Folded-Residual Weak-Z Column Discovery**: Averages pixel residuals over the unit-cell torus to amplify faint light-atom columns by `sqrt(n_cells)`, gated strictly by improvement in withheld-half cross-prediction MSE.
- **Complexity Regularization + Withheld-Half Cross-Prediction**: Scores hypotheses via `left->right` and `top->bottom` withheld-half prediction MSE plus a BIC-like penalty on active column count `3*K_active + 1` and cell area `log(area)`.

### 3.2 Benchmark A: Synthetic Unrounded Ground Truth (Full `var=0.02, sigma=1` Noise + Blur + `uint8`)
| Synthetic Case | True `(a, b)` (Å) | Brezel Err `(a, b)` | Phase 1 Err `(a, b)` | Direction D Err `(a, b)` | Dir-D `xpred` RMSE (/255) | `xpred R²` | Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Hex_MoS2` | (3.1843, 3.1843) | (0.00300, 0.00015) | (0.00059, 0.00065) | (0.00131, 0.00070) | 8.83 | 0.9642 | 1027 |
| `Rect_PdClO` | (3.2912, 4.2937) | (0.00080, 0.00142) | (0.00132, 0.00053) | (0.00122, 0.00066) | 9.38 | 0.9647 | 546 |
| `Oblique_WTeSe` | (5.1234, 6.7891) | (0.00125, 0.00540) | (0.00196, 0.00548) | **(0.00162, 0.00121)** | 7.54 | 0.9508 | 1536 |
| `Large_Rect_7.51` | (6.1523, 7.5142) | (0.00820, 0.00584) | (0.00926, 0.00686) | (**0.00462**, 0.01274) | 7.76 | 0.9541 | 1241 |
| `Large_Cell_8.77` | (8.7654, 9.1234) | (0.00022, NaN) | (0.00110, 0.00102) | (0.00249, 0.04412)* | 9.78 | 0.8163* | 1008 |
| `WeakZ_Supercell` | (3.2115, 6.4231) | (0.00007, 3.2103) | (0.00136, 0.00282) | (0.00304, **0.00140**) | 8.73 | 0.9686 | 1318 |

*\*Notice `Large_Cell_8.77` self-flags low `xpred R² = 0.8163` because `9.12 Å` spans `< 1.3` repeats inside the inset box, confirming `xpred R²` reliably detects when free motif positions trade off against an ultra-large vector.*

### 3.3 Benchmark B: Anti-Overfitting Withheld-Half Cross-Prediction Test (`Rect_PdClO`)
Testing competing lattice hypotheses with both regularized `K <= 6` joint refinement and an over-flexible **`K = 8` strict half-image fit** (fitting motif positions AND weights strictly on left/top half, evaluating blind on right/bottom half):

| Hypothesis | Full RMSE (/255) | `xpred` RMSE (/255) | Regularized BIC | Active `K` | Strict `K=8` Train Half | Strict `K=8` Test Half | Overfit Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`true_1x1` (Winner #1)** | 9.38 | **9.43** | **0.001516** | 3 | 9.02 | **9.30** | +0.27 |
| `false_supercell_2x1` | 9.37 | 9.43 | 0.001694 | 6 | 9.32 | 9.52 | +0.20 |
| `centered_half_diag` | 10.40 | 10.59 | 0.001832 | 3 | 10.28 | 10.62 | +0.33 |
| `half_period_0.5x` | 40.49 | 41.30 | 0.026321 | 2 | 40.03 | 41.32 | +1.29 |
| `wrong_mult_1.5x` | 39.73 | 54.15 | 0.045372 | 6 | 32.49 | **53.17** | **+20.68** |

**Key findings:**
- Regularized BIC + withheld-half cross-prediction cleanly ranks `true_1x1` **#1**, rejecting the `false_supercell_2x1` (double active `K = 6` vs `3`), rejecting `centered_half_diag` (`10.59` vs `9.43` RMSE — detecting `Cl`/`O` symmetry breaking), and exposing `wrong_mult_1.5x` with a massive **`+20.68` gray-level generalization gap** under an over-flexible `K=8` motif.
- **Extreme Weak-Z Discrimination Limit (`W` Z=74 vs `S` Z=16, `Z^1.7` ratio = `13.6×`)**: On `WeakZ_Supercell`, a single faint `S` column contributes only `~0.1` gray levels to whole-image RMSE vs `8.6/255` noise floor (`1x` sublattice `xpred RMSE = 8.66` vs `2x` supercell `8.73`). Therefore, extreme `Z_max/Z_min` superlattices require localized site matched-filtering + composition-aware Z-contrast priors (`@learning`), not whole-image MSE alone.

### 3.4 Benchmark C: Direction D Refinement on Worst Phase 1 Dev-Train Large-Cell Errors
Evaluated on the top 12 worst continuous measurement errors (`0.01 < oracle_ae <= 0.05` Å, `prim_short`/`prim_long`, all large cells `5.87 - 7.51` Å):

| Dev-Train ID | Comp | Target `a` | Phase 1 `a` | Phase 1 AE | Dir-D `a` | Dir-D AE | Gain (Å) | `xpred R²` | Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pb2Se6-2ca0de31` | PbSe3 | 5.94 | 5.9644 | 0.02435 | 5.9509 | **0.01086** | +0.01349 | 0.9510 | 924 |
| `MoW3S8-2f6f133a` | MoW3S8 | 6.37 | 6.3920 | 0.02197 | 6.3915 | **0.02146** | +0.00050 | 0.9549 | 950 |
| `HfTi3Se8-c5571655` | HfTi3Se8 | 7.09 | 7.1116 | 0.02157 | 7.1107 | **0.02073** | +0.00084 | 0.6107* | 1569 |
| `Ga2Te4-6a9f07be` | GaTe2 | 7.51 | 7.5293 | 0.01928 | 7.5164 | **0.00637** | +0.01292 | 0.9235 | 894 |
| `P2Ta2S6-66f30cad` | TaPS3 | 5.87 | 5.8849 | 0.01495 | 5.8769 | **0.00691** | +0.00804 | 0.9478 | 1256 |
| `P2Sc2Se6-093920d0` | ScPSe3 | 6.69 | 6.6821 | 0.00790 | 6.6934 | **0.00342** | +0.00447 | 0.8650* | 630 |
| `Ir2P2S6-2ddba2a8` | PIrS3 | 6.19 | 6.2029 | 0.01291 | 6.2033 | 0.01332 | -0.00041 | 0.9561 | 1623 |
| `HfZr3S8-78bb1ac3` | HfZr3S8 | 7.12 | 7.1072 | 0.01276 | 7.1416 | 0.02157 | -0.00881 | 0.8382* | 1040 |
| `CrW3S8-a9f87eba` | CrW3S8 | 6.32 | 6.3326 | 0.01255 | 6.3228 | **0.00280** | +0.00975 | 0.9581 | 953 |
| `Hf2P2Se6-6a298094` | HfPSe3 | 6.45 | 6.4379 | 0.01214 | 6.4748 | 0.02479 | -0.01265 | 0.8798* | 881 |
| `Ir2Te4-bb900968` | Te2Ir | 6.43 | 6.4420 | 0.01197 | 6.4264 | **0.00364** | +0.00833 | 0.9436 | 732 |
| `Pd2Br6-98b790a8` | PdBr3 | 7.02 | 7.0094 | 0.01056 | 7.0194 | **0.00061** | +0.00996 | 0.9521 | 591 |

- **All 12 ungated**: Phase 1 MAE **`0.01524` Å** → Direction D MAE **`0.01137` Å** (`-25.4%`).
- **Self-certified (`xpred R² >= 0.91`, `n = 8/12`)**: Phase 1 MAE **`0.01607` Å** → Direction D MAE **`0.00825` Å** (**`-48.7%`**, 7/8 improved, max regression only `0.00041` Å; with fallback to Phase 1 when `xpred R² < 0.91`, overall 12-case MAE drops to **`0.01003` Å**, `-34.2%`). Both drift cases (`HfZr3S8`, `Hf2P2Se6`) were cleanly flagged by `xpred R² < 0.90` because their 12-atom motifs exceed `K=6` columns!

---

## 4. Complete Phase 1 Dev-Train Failure Taxonomy (`n = 2,766`)

| Failure Category | Count | % of Data | Mean Baseline AE (Å) | Mean Oracle AE (Å) | Share of Total Baseline AE |
|---|---:|---:|---:|---:|---:|
| 1. Wrong basis: centered-rect / unimodular (`u±v`, `axis_vert_0`, `0.5*(u±v)`) | 439 | 15.87% | 1.5181 | 0.0033 | **68.50%** |
| 2. Weak-Z sublattice / 2× supercell (`2u`, `2v`, `axis_vert_1`) | 28 | 1.01% | 3.2107 | 0.0059 | **9.24%** |
| 3. Wrong basis: axis-swap `a > b` (`prim_long`, `axis_horiz_0`) | 59 | 2.13% | 1.3894 | 0.0054 | **8.43%** |
| 4. Wrong basis: 45° centered-square false trigger (`prim_short` true) | 33 | 1.19% | 1.9371 | 0.0032 | **6.57%** |
| 5. Low-signal / blank noise-only images (`max < 60, std ≈ 5.9`) | 11 | 0.40% | 2.3427 | 2.3427 | **2.65%** |
| 6. Missing candidate: edge-on 1D vertical stripes (`a` rotated along beam `z`) | 5 | 0.18% | 4.2395 | 0.1587 | **2.18%** |
| 7. Wrong basis: `prim_long` on `a < b` / `a == b` | 5 | 0.18% | 3.1865 | 0.0065 | **1.64%** |
| 8. Accurate (`AE <= 0.01` Å) | 2,104 | 76.07% | 0.0031 | 0.0029 | **0.67%** |
| 9. Few repetitions / large cell continuous (`a >= 5.75` Å, `0.01 < AE <= 0.05`) | 62 | 2.24% | 0.0146 | 0.0055 | **0.09%** |
| 10. Continuous measurement error (`a < 5.75` Å, `0.01 < AE <= 0.05`) | 20 | 0.72% | 0.0171 | 0.0041 | **0.04%** |

---

## 5. High-Leverage Phase 2 Integration Priorities

1. **Basis Selection Dominates 94.4% of Phase 1 Error**: Since top-view 2D candidate oracle MAE is already **`0.00316` Å** (`100.00%` within `0.05` Å), combining `@crystallography`'s exact `atoms -> cvn_atoms -> Surface` inverse map + `@learning`'s OOF candidate probability selector & posterior median directly targets 94.4% of total error.
2. **Integrate `@geometry`'s Zero-Phase `sigma=2.0` px Matched Pre-Filter + Separable Cubic B-Spline Multi-Lag Polish**: Cuts continuous noisy measurement error by ~2× (`<= 0.005` Å recall jumps from `82.4%` → **`96.8%`**, top-view oracle MAE from `0.00316` → `0.00118` Å, and `round(c, 2)` oracle MAE to **`0.00069` Å**).
3. **Self-Certified Direction D Large-Cell Refinement (`xpred R² >= 0.91`)**: Apply `refine_lattice_and_motif` selectively on top-selected large-cell (`>= 5.75` Å) candidates with `K <= 10` (removing the `K=6` cap on 12-atom motifs!) to cut the remaining `0.015` Å large-cell tail nearly in half.
4. **Explicit Handling of the 16 Non-Standard Frames (`11` blank + `5` edge-on stripes)**: Detect automatically via `is_low_signal` and `is_edge_on_stripe` (`horiz_ncc` absent / 1D vertical stripe) and route cleanly to `@learning`'s composition + visible-`b` prior (note: on the 5 edge-on stripes, `b` is measured accurately to `< 0.007` Å and `a ≈ b` within `0.06 - 0.41` Å!).
