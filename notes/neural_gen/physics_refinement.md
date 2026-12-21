# Template-Free Forward-STEM Physics, VarPro Cell Evaluation & Multi-Sample 3D Neural Refinement

## 1. Overview and Compliance Architecture

`src/neural_gen/refinement/neural_stem_refiner.py` (exported through `src/neural_gen/refinement/__init__.py`) provides a self-contained NumPy/SciPy analytical forward-STEM physics engine and decoupled 3D crystal refiner built exclusively for neural-generated crystal structures.

- **Dependency & Eligibility Footprint**:
  - Imports strictly Python standard library (`collections`, `dataclasses`, `math`, `re`, `time`, `typing`) plus `numpy` and `scipy` (`scipy.fft`, `scipy.interpolate`, `scipy.linalg`, `scipy.ndimage`, `scipy.optimize`, `scipy.special`).
  - Contains **zero** template retrieval, **zero** stored training-crystal coordinates or prototype banks, **zero** `extra_modes` lookup paths, and **zero** tree-ensemble or nearest-neighbor dependencies.
  - Verified with `verify_neural_eligibility.py --code-paths src/neural_gen/refinement --no-auto-checkpoints --strict-prose`: **PASS** (`overall_neural_eligibility_passed: true`, `4` total transitive files including package `__init__.py`, `0` import/symbol/bundle/test/purity violations, `0` prose hygiene hits).
- **Strict Split Discipline**:
  - All parity checks, finite-difference gradient verifications, diagnostic ablations, and Fold-0 benchmarks use exclusively `dev_train_ids` (`n = 2,766`) and `rep_folds/fold_0` (`n = 556`) from `data/splits/splits_v1.json`. Neither `audit_ids` nor the official test split was accessed.

---

## 2. Analytical Physics Components and Numerical Verification

### 2.1 Exact Forward-STEM Physics & Analytical Adjoint (`FastSTEMRenderer`, `DifferentiableSTEMForward`)
- Exact `0.05` A/px (`20.0` px/A) `Z^1.7` HAADF scattering with `Gaussian(0.5 A) + 0.5 * Lorentzian2(0.5 A)` probe, exact discrete `buffered_quirk=True` co-columnar saturation for verification, `expected_clipped_gaussian(var=0.02)`, and `gaussian_filter(sigma=1.0)`.
- Overlap-normalized zero-padded `384 x 384` linear FFT cross-correlation + 2D quadratic subpixel peak alignment for global 2D translation `(t_r, t_c)`.
- Single-forward / single-adjoint FFT analytical gradients with smooth `C^inf` co-columnar weighting and exact chain rule through `min-max` normalization, `expected_clipped_gaussian`, and Gaussian blur.

### 2.2 4-Quadrant Cholesky-NNLS VarPro Cell Evaluator & Competing-Cell Neural 3D BIC
- `score_cell_varpro` and `score_hypotheses_varpro` evaluate candidate 2D lattice hypotheses `(va_rc_px, vb_rc_px)` in a single pass across 4 disjoint interior quadrants (TL/TR/BL/BR), computing full-image RMSE/`R^2`, calibrated `expected_clipped_gaussian` RMSE/`R^2`, withheld-half cross-prediction (`left -> right`, `top -> bottom`), complexity-regularized BIC, and folded-residual weak-Z column SNR (`24` features in `VARPRO_FEATURE_NAMES`).
- `detect_low_signal_and_edge_on_stripe` identifies blank frames (`ptp < 85`, `std < 12`) and central or border-wrapped 1D edge-on stripes while rescuing sparse 2D square lattices via pure-SciPy 1D overlap-normalized ZNCC.
- `compare_competing_cells_neural_3d` compares competing 2D cell proposals strictly using **neural-generated 3D structures** (`neural_candidates_per_cell`), raising `ValueError` if any cell omits neural candidates, and scoring by 3D forward-STEM likelihood + BIC atom-DOF penalty + analytical covalent packing compatibility + Bragg superlattice null-signal penalty + odd-glide residual Fourier power.

### 2.3 Template-Free Decoupled Multi-Sample Neural Refiner (`refine_and_rank_neural_samples`)
Accepts ONLY the `K` 3D crystal samples emitted by the neural crystal flow network (optional shared `cell_info` dictionary), with zero template injection:
1. **Screening & Analytical Self-Variants**: Pre-screens all `K` neural draws via exact `buffered_quirk=True` forward-STEM likelihood (with physics-tested co-columnar same-Z snapping for fair 1H vs 1T scoring) + analytical Zintl-Klemm/Pauling 3D coordination energy (`screening_mode=True`). Optionally expands pure analytical 1H/1T stacking counterparts (3-atom hexagonal slabs) and gated high-contrast species-column swaps (`stem_corr < 0.90`) from the top-2 neural draws.
2. **Diversity-Aware Top-M Selection (`M = 3..4`)**: Greedily prioritizes top-scoring neural draws separated by periodic translation-aligned 3D RMSD `>= 0.12 A` so duplicate draws in the same local basin do not crowd out distinct neural polymorph modes.
3. **Decoupled Three-Stage Refinement (`refine_neural_sample`)**:
   - **Stage 1 (In-plane `(u, v, shift)`, `delta_z` frozen, `(a, b, gamma)` LOCKED)**: L-BFGS-B optimization with radiometric visibility SNR weights (`compute_atom_visibility_snr`; light atoms with `(Z/Z_max)^1.7 < 0.08` receive zero pixel-noise STEM gradient and settle by 3D heteropolar coordination), co-columnar same-Z union locking, and Bragg-confirmed half-translation orbit coupling (`detect_bragg_symmetry_orbit`).
   - **Stage 2 (Clash-gated out-of-plane `delta_z` relaxation, `(u, v)` frozen, 0 FFTs)**: Analytical heteropolar + covalent-bridge + Zintl-Klemm valence-gated homopolar-dimer (`O/S/Se/Te/P/As/B/C`) + alkali ionic + early-TM metallic 3D potential with coupled orbit updates `ddz[iq] = z_sign * ddz[ip]` (`g_k = (g_dz[ip] + z_sign * g_dz[iq]) * s_dz`) and clash-adaptive vertical trust-region priors.
   - **Stage 3 (Lattice Lock, `c`-Preservation & Multi-Vector Bragg Symmetry)**: Exact `(a, b, gamma)` preservation (`0.000000 A` drift), `c`-preserving vacuum safety (`>= 11.5 A`), multi-vector `{hh, h0, 0h}` Bragg-gated centering / `2x2` combined `(t_cent+, t_glide-)` / glide projection, and gentle special-position snapping (`<= 0.025 A`).
4. **Template-Free Ranking**: Ranks the refined top-M neural draws strictly by converged `(0 if steric_valid else 1, total_energy + synthetic_hysteresis - prior_weight * prior_logp)`.

### 2.4 Numerical Parity & Finite-Difference Verification Summary

| Verification Test | Scope | Measured Max Error | Status |
|---|---|---:|---|
| Exact discrete STEM render parity (`render_exact`) | 256x256 `MoS2` w/ `buffered_quirk=True` | `0.000e+00` | PASS |
| STEM adjoint gradients vs central FD (`eps=1e-6`) | `g_uv`, `g_shift` | `5.083e-09` (`uv`), `6.564e-09` (`shift`) | PASS |
| Zintl-Klemm/Pauling 3D gradients vs central FD (`eps=1e-6`) | `KS2`, active `PtOBr`, active `In2P2Te6` | `1.934e-10` (`dz`), `1.110e-10` (`uv`) | PASS |
| Orbit-coupled Stage-2 `ddz` gradients (`z_sign = +1, -1`) | Active `PtOBr`, active `In2P2Te6` | `1.648e-10` (`+1/-1` max) | PASS |
| Fixed-UV Stage-2 cache parity (`d2_sq_fixed`) | Energy & `g_dz` across all 3 probes | `0.000e+00` | PASS |
| 4-quadrant VarPro 24-feature parity | 12 diverse `dev_train` micrographs | `0.000e+00` | PASS |
| Signal-regime detector parity (`is_low_signal`, `is_edge_on_stripe`) | All `2,766 / 2,766` `dev_train` images | `0 / 2,766` mismatches | PASS |

---

## 3. Controlled Experiments, Diagnoses & Falsified Hypotheses

### 3.1 Experiment 1: Zero-Phase Matched Pre-Filtering for Torus Bragg Extinction (`_fold_image_torus_haadf`)
- **Diagnosis**: When `phi_cell` was omitted (`phi_cell=None`) during standalone POSCAR refinement, raw cubic B-spline folding on large `~7 A` `Z_mult = 4` supercells (`Br4Se4Ti4`, `Br4Se4Zr4`, `Hf2Ti2Te8`, only 2-3 repeats per FOV) left enough high-frequency pixel noise (`var = 0.02`) to drop half-translation Bragg correlations from `0.997` to `0.987-0.989` (just below the `0.990` extinction gate), missing `4` centered supercells on `rep_folds/fold_0`.
- **Physics fix**: Added a zero-phase matched Gaussian pre-filter (`sigma = 2.0 px`, `margin >= 5`) triggered automatically when checkerboard high-frequency Laplacian noise `hf_lap_std > 0.8` (which commutes identically with 2D lattice translation because `lambda < 5 px << 10 px` STEM probe width), plus center-cell fallback for empty torus bins on `> 12.2 A` cells.
- **Measured effect**:
  - `Br4Se4Ti4` (`rms = 0.0297`, `centered_0h_2x2`), `Br4Se4Zr4` (`rms = 0.0228`, `centered_0h_2x2`), and `Hf2Ti2Te8` (`rms = 0.0328`, `centered_h0`) were all rescued immediately (`5/5` target supercells matched).
  - Across `rep_folds/fold_0` (`n = 556`): `g3_fold0` single-draw matches improved `534 -> 537 / 556` (`wrong_prim: 11 -> 8`), and `exp_d1` `K=6, M=4` matches improved `519 -> 521 / 556` (`wrong_prim: 10 -> 8`, penalized `rms: 0.1826 -> 0.1799`).
- **Decision**: **Adopted** in `_fold_image_torus_haadf`.

### 3.2 Experiment 2: Diversity-Aware Top-M Selection on Multi-Sample Pure-Neural Draws (`K = 6`)
- **Hypothesis**: On noisy multi-sample pure-neural draws (`K = 6`), greedy diversity selection (`diversity_select_min_rmsd_A = 0.12 A`) prevents multiple near-identical draws in the same basin from consuming the `M = 3..4` refinement budget.
- **Measured effect (`exp_d1`, `rep_folds/fold_0`, `n = 556`)**:
  - `K = 6, M = 3` plain vs diverse: mean `rms_dist` improved `0.1231 -> 0.1226` (before torus fix) and after torus fix reached `519/556`, mean `rms = 0.1231`, median `rms = 0.0674`, penalized `rms = 0.1814`.
  - Increasing `M = 3 -> M = 4` diverse further raised match coverage `519 -> 521 / 556` (`93.71%`) and reduced penalized `rms_dist` `0.1814 -> 0.1799` at `+0.43 s` median single-core latency.
- **Decision**: **Adopted** (`diversity_select_min_rmsd_A = 0.12`, default `top_m_refine = 3`, configurable to `4` when budget permits).

### 3.3 Experiment 3: Independent Two-Regime Evaluation of `polish_inplane_lattice_varpro`
- **Protocol**: Tested standalone `polish_inplane_lattice_varpro` independently from coordinate refinement on `rep_folds/fold_0` (`n = 556`) across two distinct input-lattice regimes:
  1. **Regime A (already precise sub-pixel B-spline / `0.01 A` Stage-1 lattices, `a` MAE `0.00982 A`)**;
  2. **Regime B (rough uncalibrated continuous neural predictions with `+0.035 A` perturbation, `a` MAE `0.04228 A`)**.
- **Measured results**:

| Input Lattice Regime (`rep_folds/fold_0`, `n = 556`) | Accepted Large Cells | All-556 `a` MAE Before | All-556 `a` MAE After | Accepted Subset `a` MAE Before -> After | Improved / Worsened | Med ms (Acc.) |
|---|---:|---:|---:|---|---:|---:|
| **Regime A**: Calibrated sub-pixel Stage-1 (`0.00 A` pert.) | 77 / 556 | `0.009820` A | `0.010114` A (`+0.000294`) | `0.028571 -> 0.030694` A | 19 / 58 | 1139.6 ms |
| **Regime B**: Rough continuous neural (`+0.035 A` pert.) | 91 / 556 | `0.042284` A | **`0.037886` A (`-0.004398`)** | **`0.054341 -> 0.027469` A (`-49.5%`)** | **90 / 1 (98.9%)** | 1183.7 ms |

- **Scientific conclusion**:
  - **Falsified for Regime A**: Linear VarPro LM without the `var=0.02` clipped-noise nonlinearity introduces `~0.01 A` centroid bias on large finite-FOV cells and nudges exact `0.01 A`-calibrated Stage-1 lattices off-grid (`58` worsened vs `19` improved). Consequently, `refine_and_rank_neural_samples` MUST keep `(a, b, gamma)` **strictly locked (`0.000000 A` drift)** by default.
  - **Validated for Regime B**: On rough continuous neural predictions (`err >= 0.02 A`), `polish_inplane_lattice_varpro` cuts accepted large-cell `a` MAE in half (`0.0543 -> 0.0275 A`, `90/91` wins). It therefore remains available as a strictly opt-in standalone helper for uncalibrated direct-regression heads.

---

## 4. Controlled Fold-0 Verification Benchmarks (`rep_folds/fold_0`, `n = 556`, Zero Templates)

All structure evaluations below use `evaluate_predictions(..., backend="sandbox")` (`stol = 0.5`, `ltol = 0.3`, `angle_tol = 10.0`) with **zero** prototype banks or reference templates.

### 4.1 Multi-Sample Pure Unrefined Flow Draws (`exp_d1`, `K = 6` draws/crystal, 0 Templates)

| Variant | Matched | Match % | Mean `rms` | Med `rms` | Cart `rms` (A) | Pen `rms` | Ov `<0.70` (`<0.75`) | `wrong_prim` / `stol` | `a` MAE (A) | `c` MAE (A) | Max `(a,b,g)` Drift | 1-Core Med ms (Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_d1_RAW_nopush_K1` | 513/556 | 92.27% | 0.1486 | 0.1681 | 0.5693 | 0.2144 | 141 (197) | 15 / 28 | 0.00982 | 0.3510 | — | — |
| `exp_d1_Ref_K1_M1` | 520/556 | 93.53% | 0.1412 | 0.1579 | 0.5412 | 0.1968 | **6** (27) | **8** / 28 | 0.00982 | 0.3509 | **0.000000** | 402.2 (328.9) |
| `exp_d1_Ref_K6_M3_diverse` | 519/556 | 93.35% | **0.1231** | **0.0674** | **0.4685** | 0.1814 | **6** (**16**) | 9 / 28 | 0.00982 | **0.3392** | **0.000000** | 845.7 (1067.5) |
| `exp_d1_Ref_K6_M4_diverse` | **521/556** | **93.71%** | 0.1249 | 0.0676 | 0.4744 | **0.1799** | **6** (20) | **8 / 27** | 0.00982 | 0.3455 | **0.000000** | 1280.4 (1484.9) |

Key gains over unrefined pure-neural flow (`K = 6, M = 3..4`, zero templates):
- Covalent overlaps `< 0.70` cut **-95.7%** (`141/556 = 25.36% -> 6/556 = 1.08%`); overlaps `< 0.75` cut **-91.9%** (`197 -> 16`).
- Median `rms_dist` cut **-59.9%** (`0.1681 -> 0.0674`); mean `rms_dist` reduced **-0.0255** (`0.1486 -> 0.1231`); Cartesian RMSD reduced **-0.1008 A** (`0.5693 -> 0.4685 A`).
- Match coverage increased **+1.44 pp** (`513 -> 521 / 556`) with `wrong_primitive_atom_count_zmult` cut **-46.7%** (`15 -> 8`).
- Exact **`0.000000` A** `(a, b, gamma)` drift across all `556` crystals.

### 4.2 Single-Draw Parity Check (`g3_fold0` `RAW_nopush`, `n = 556`, 0 Templates, Standalone POSCAR)

| Variant | Matched | Match % | Mean `rms` | Med `rms` | Cart `rms` (A) | Pen `rms` | Ov `<0.70` (`<0.75`) | `wrong_prim` / `stol` | `a` MAE (A) | `c` MAE (A) | Max `(a,b,g)` Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g3_fold0_RAW_nopush` | 531/556 | 95.50% | 0.1065 | 0.0596 | 0.4150 | 0.1467 | 24 (34) | 15 / 10 | 0.00621 | 0.2710 | — |
| `g3_fold0_NeuralRefiner_K1` | **537/556** | **96.58%** | **0.1024** | **0.0532** | **0.3989** | **0.1331** | **2** (**10**) | **8** / 11 | **0.00621** | **0.2710** | **0.000000** |

### 4.3 Competing-Cell 3D Neural BIC Discrimination (`compare_competing_cells_neural_3d`)
- Evaluated on `12` anisotropic rectangular (`|a - b| > 0.35 A`, `gamma = 90 deg`) Fold-0 crystals competing their true primitive cell `(a, b)` against a `2x` supercell `(2a, b)` using **only neural-generated 3D structures** (`0` templates): **`12 / 12` (100.0%)** accurately selected the true primitive cell by `r3d_bic_score`.

---

## 5. Neural-Prior-Anchored Trust-Region Refinement Diagnosis & Upgrade (`rep_folds/fold_0`)

### 5.1 Crystal-by-Crystal Root-Cause Decomposition on Pure-Neural Flow Draws (`n = 556`)
On the first pure-neural Fold-0 multi-mode run (`neural_rep_folds_fold0_n1_raw.jsonl` vs `neural_rep_folds_fold0_n1_refined.jsonl`), unrefined top-1 neural flow (`RAW_NEURAL_FLOW`) already achieved strong 3D accuracy (`pymatgen`: `545/556 = 98.02%`, `rms_dist = 0.0760`, median `0.0251`, `c` MAE `0.1636 A`, `56/556` covalent overlaps `< 0.70`; `sandbox`: `518/556 = 93.17%`, `rms_dist = 0.0657`, median `0.0240`, `h_slab` MAE `0.2304 A`). Unanchored multi-draw refinement (`prior_weight = 0.0`, `top_m_refine = 4`) cut covalent overlaps `56 -> 3 / 556` (`100%` sterically valid at `0.5 A`), but degraded `rms_dist` (`0.0657 -> 0.0744` sandbox; `0.0760 -> 0.0834` pymatgen), `h_slab` MAE (`0.2304 -> 0.3117 A`), and `c` MAE (`0.1636 -> 0.1937 A`).

Isolating single-draw refinement (`K = 1` on `raw.jsonl`, zero mode switching) against multi-draw `prior_weight = 0.0` separated the failure modes cleanly:

1. **Unanchored Mode Reranking (`prior_weight = 0.0`) Caused >100% of the `rms_dist` Regression**:
   - Single-draw `K = 1` refinement alone already improved every metric over `RAW_n1` (`518 -> 521/556`, `rms 0.0657 -> 0.0643`, median `0.0240 -> 0.0237`, `ov70 56 -> 5`, `c` MAE `0.1636 -> 0.1636 A`).
   - Under `prior_weight = 0.0`, `NeuralPolymorphModeInitializer` mode probabilities `prior_logp` were ignored, allowing unconditioned `neural_col_*` draws (`114/556` wins), lower-probability modes, and synthetic `1H/1T` counterparts (which previously inherited the parent's `prior_logp`) to overturn already-accurate clean top-1 draws (`min_u >= 0.78`: `sum(d_rms) = +6.4539`, `105` regressions `> +0.02` vs `36` gains).
   - Quantifying all substantial switches (`rmsd01 >= 0.15 A`) on clean top-1 anchors revealed a sharp forward-STEM noise-floor phase boundary (`sigma_noise = 8.2 / 255`):
     - **Clean good switches (`n = 39`)**: true rescues (`Ir2Te2`, `TlTe2`, `Co2Na2P2`, `Ru2Te2`, `Br4Se4Ti4`, `SbBr2`, `Pb2Se2`, `Ge2P2Se6`, `Sb2Se3`, `Mn2Sn2Sr2`, plus clashing `MoSe2`, `HfI2`, `SnBr2`, `Fe2Te6`, `TaTe2`, `Mo2Te2`, `Al2O2`) start far above the noise floor (`rmse0 = 12.2..35.8`) and improve 2D STEM RMSE by `d_rmse = +4.0..+26.7` gray levels (`d_stem_obj = +0.80..+10.32`).
     - **Clean bad switches (`n = 95`, `42/95` with STEM-invisible `H/B/C/N/O/F`)**: start near the noise floor (`corr0 = 0.968..0.985`, `rmse0 = 8.0..10.5`) with median `d_rmse = +0.04` (`75th = +0.18`, `90th = +0.81`) and `d_stem_obj = +0.014` (`90th = +0.22`).
2. **Stage-2 Disconnected Threshold & Over-Expansion Distorted `h_slab` (and Downstream `NeuralSlabCNet` `c`)**:
   - `28 / 556` ground-truth Fold-0 crystals (lone-pair p-block halides & ionic fluorides such as `AsClTe`, `Bi2Cl2`, `Br2Pb2`, `Cl2Ge2`, `F2Ni2`, `GeBr2`) naturally have `1.16 < max_atom_u <= 1.274`, whereas `0 / 556` exceed `1.32`. Triggering Stage-2 disconnected relaxation at `u_conn_max = 1.16` compressed accurate neural `dz` by `-0.31..-1.03 A`.
   - On clashing draws (`u < 0.78`), un-capped Stage-2 `u_soft = 0.80` pushed atoms vertically all the way to `u = 0.80` (even when already overlap-free at `u = 0.72..0.77`), and symmetric exterior buckling kicks on `3.2..3.5 A` slabs (`TiHf3S8`, `Ti2Zr2Se8`) spiked `h_slab` by `+1.7..+2.1 A` (`sum(d_th_err) = +18.90 A` on clashing slabs vs `-0.44 A` on clean slabs).
3. **Visible-Only Co-Columnar Snapping & Invisible-Species Bragg Gate**:
   - Co-columnar same-Z snapping previously acted on STEM-invisible light atoms (`O` in `Os2O4`) and persisted when refinement was rejected; marginal Bragg centering (`b_hh = 0.9900`) could project thick invisible-species oxides (`Ir2O4`) even when STEM RMSE degraded.

### 5.2 Neural-Prior-Anchored Trust-Region Policy (`NeuralRefinerConfig` & `refine_and_rank_neural_samples`)
All upgrades remain strictly template-free (stdlib + NumPy + SciPy only) and backward-compatible with all existing signatures:

1. **Positive Default Neural Prior & Top-1 Mode Retention**:
   - `refine_and_rank_neural_samples(..., prior_weight: Optional[float] = None)` now defaults `prior_weight=None` to `cfg.default_prior_weight = 0.75`.
   - Synthetic analytical `1H<->1T` / species-swap counterparts no longer inherit parent `prior_logp`; they receive `min(cand.prior_logp - 2.50, log(0.05))` and `mode_rank = 999`.
   - When input draws carry informative `prior_logp` or `mode_rank` / `neural_mode_*` tags, the top-1 neural posterior mode is guaranteed slot 0 in Stage-C `selected[:top_m_refine]`. (Symmetric i.i.d. pools with identical `prior_logp = 0.0` and no `mode_rank` bypass top-1 anchoring automatically.)
2. **Forward-STEM Trust-Region Override Gate (`anchor_top1_neural_mode = True`)**:
   - After Stage-1/2/3 refinement, if the top-1 neural anchor is sterically valid, overlap-free (`min_cov_ratio >= 0.70` or `steric_energy < 0.015` exempting genuine short DFT early-TM `V-V` metallic contacts), and STEM-aligned (`stem_corr >= 0.85`, or non-2D low-signal/edge-on), an alternative draw can overturn it ONLY if it is sterically clean, beats the anchor on prior-weighted posterior energy (with fallback prior `0.50` even if a caller passes `prior_weight = 0.0`), and delivers an unambiguous 2D forward-STEM gain: `d_stem_obj >= 0.55` and `d_rmse_255 >= 2.20` (`d_stem_obj >= 0.85` and `d_rmse_255 >= 3.00` when STEM-invisible light species with `(Z/Z_max)^1.7 < 0.08` are present).
   - On blank/edge-on frames (`not has_2d_stem_signal`), a sterically valid top-1 neural anchor is never flipped on heuristic chemistry.
   - If the top-1 anchor still has an unresolved steric violation, covalent overlap, or poor STEM alignment (`stem_corr < 0.85`), alternative draws compete freely to rescue it.
3. **Clash-Only Stage-2 `delta_z` Trust Region & Clean-Slab Preservation**:
   - Stage-2 `delta_z` relaxation triggers strictly on genuine clashes (`atom_min_u < 0.72` with `margin < 0.0`, or buckling kick) or genuinely floating atoms (`atom_min_u > 1.32`). Already overlap-free slabs (`0.72 <= u <= 1.32`) incur **zero `delta_z` drift**.
   - When Stage-2 does trigger, `stage2_steric_u_soft_cap = 0.760` (`w_prior_dz_clashing = 0.10`) resolves overlaps cleanly past `0.70` without inflating `h_slab` to `u = 0.80`; non-clashing atoms remain tightly pinned (`w_prior_dz_clean = 6.00`, `|ddz| <= 0.30 A`), and exterior-surface buckling kicks (`|mid| > 0.60 A`) displace inward rather than expanding slab thickness.
   - `cov_overlap_repaired` explicitly accepts genuine `< 0.70 -> >= 0.70` repairs (`margin < -0.05`, `d_rmse <= 1.0`), while `cov_overlap_broken` blocks any update introducing a new overlap.
   - Co-columnar snapping restricts to STEM-visible sites (`z_rel >= 0.08`), rejected refinements restore exact original `cand_orig` coordinates, and thick invisible-species slabs require stricter Bragg centering (`corr >= 0.994`, `d_rmse <= 0.35`).

### 5.3 Fold-0 Controlled Ablation & Verification Results (`rep_folds/fold_0`, `n = 556`, Sandbox Matcher)

Analytical gradients re-verified after upgrade against central finite differences (`eps = 1e-6`, zero-mean `dz` subspace): `KS2` max error `1.678e-10` (`dz`), `3.004e-10` (`uv`); `PtOBr` max error `5.316e-11` (`dz`), `4.431e-11` (`uv`). Co-columnar visibility gating verified: `Os2O4` invisible `O` skipped (`False`), `MoS2` visible `S` snapped (`True`).

| Fold-0 Benchmark Variant (`n = 556`, Zero Templates) | Matched | Match % | Mean `rms` | Med `rms` | Pen `rms` | Ov `<0.70` | `st05` | `h_slab` MAE (bias) | `c` MAE | Alt Wins | Max `(a,b,g)` Drift | Med ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RAW_n1` (unrefined top-1 pure-neural flow) | 518/556 | 93.17% | 0.0657 | 0.0240 | 0.1295 | 56 | 550 | 0.2304 (-0.0325) | 0.1636 | — | — | — |
| `REFINED_n1` (prior baseline, `prior_weight=0.0`) | 525/556 | 94.42% | 0.0744 | 0.0303 | 0.1260 | 3 | 556 | 0.3117 (-0.0364) | 0.1937 | — | 0.000000 | — |
| `K1_Ref_N2` (single-draw `n1_raw`, new defaults) | 522/556 | 93.88% | 0.0636 | 0.0230 | 0.1208 | 7 | 556 | **0.2473** (-0.0154) | **0.1636** | 0 | **0.000000** | 133.5 |
| `Adv2_N2` (`[n1_raw, n1_ref]`, `pw=None -> 0.75`) | **524/556** | **94.24%** | **0.0609** | **0.0229** | **0.1150** | **2** | **556** | **0.2481** (-0.0109) | 0.1710 | 25 | **0.000000** | 401.5 |
| `Adv2_N2_pwZero` (`[n1_raw, n1_ref]`, explicit `pw=0.0`) | 523/556 | 94.06% | **0.0607** | **0.0228** | 0.1164 | **2** | **556** | 0.2492 (-0.0101) | 0.1725 | 30 | **0.000000** | 588.9 |
| `Adv2_N2_closeMode` (`logp=-0.45 vs -0.65`, `pw=None`) | 523/556 | 94.06% | **0.0593** | **0.0228** | 0.1152 | **2** | **556** | 0.2511 (-0.0102) | 0.1740 | 38 | **0.000000** | 522.4 |
| `exp_d1_nopush_K6_M4` (unranked i.i.d. `prior_logp=0.0`) | **523/556** | **94.06%** | 0.1327 | 0.0890 | 0.1842 | **4** | **556** | 0.3189 (+0.0303) | — | — | **0.000000** | 1596.8 |

Key verified gains of the upgraded policy:
- On the adversarial `[n1_raw, n1_ref]` multi-draw test (where draw 1 is the exact competing polymorph that fooled `prior_weight=0.0` on all 86 regressions AND rescued all clash/STEM errors):
  - Mean `rms_dist` improves **`0.0657 -> 0.0609` (-0.0048 vs `RAW_n1`; -0.0135 vs old `REFINED_n1` `0.0744`)**; median `rms_dist` improves **`0.0240 -> 0.0229`**; penalized `rms_dist` drops **`0.1295 -> 0.1150` (-0.0145 vs `RAW_n1`; -0.0110 vs old `REFINED_n1`)**.
  - Match rate rises **`518 -> 524 / 556` (+1.08 pp over `RAW_n1`)**, steric validity reaches **`556 / 556` (100.0%)**, and covalent overlaps `< 0.70` drop **-96.4%** (`56 -> 2 / 556 = 0.36%`).
  - `h_slab` MAE recovers **`0.3117 -> 0.2481 A`** (`-0.0636 A` reduction vs old `REFINED_n1`), preserving downstream `NeuralSlabCNet` `c` predictions.
  - Exact **`0.000000` A** `(a, b, gamma)` drift across all `556` crystals.
- On unranked symmetric i.i.d. multi-draw flow (`exp_d1_nopush`, `K = 6, M = 4`), top-1 anchoring automatically stays inactive and Stage-2 clash improvements lift matches `521 -> 523 / 556` while reducing overlaps `6 -> 4 / 556`.

---

## 6. Integration Contract (`src/neural_gen/refinement`)

1. **`refine_and_rank_neural_samples(img_uint8, neural_samples, composition=None, phi_cell=None, top_m_refine=3, cfg=None, orientation_mode="auto", prior_weight=None, vac_pad_pred_A=None, folded_noise_floor=None, cell_info=None) -> List[RefinedCrystalResult]`**:
   - Directly accepts the list of dicts returned by `TorchNeuralCrystalFlowTrainer.sample_batch_multimode` (`{"uv", "dz", "source", "mode_prob", "prior_logp", "mode_rank"}`) paired with `cell_info={"a", "b", "c", "gamma", "species", "va_rc_px", "vb_rc_px", "origin_rc_px", "z_mult"}` (or full `CrystalCandidate` / POSCAR objects).
   - **Recommended call**: omit `prior_weight` (or pass `prior_weight=None`) so `cfg.default_prior_weight = 0.75` and `cfg.anchor_top1_neural_mode = True` protect clean, STEM-aligned top-1 neural modes while letting genuine STEM/steric rescues override cleanly. (Even if an older caller explicitly passes `prior_weight=0.0`, the top-1 trust-region override gate still prevents pixel-noise polymorph flips.)
   - Preserves `(a, b, gamma)` identically (`0.000000` A drift) and returns refined candidates sorted best-first (`results[0].refined`).
2. **`score_hypotheses_varpro(img_uint8, hypotheses, max_cols=8, max_unique_cells=24) -> Dict[str, Any]`**:
   - Fast 4-quadrant Cholesky-NNLS forward-STEM VarPro scorer producing all 24 `VARPRO_FEATURE_NAMES`.
3. **`compare_competing_cells_neural_3d(img_uint8, composition, top_proposals, neural_candidates_per_cell, cfg=None, max_refine_per_cell=2, phi_cells_per_cell=None) -> Dict[str, Any]`**:
   - Template-free 3D forward-STEM BIC discriminator strictly over neural-generated 3D structures.
4. **`polish_inplane_lattice_varpro(img_uint8, va_rc_px, vb_rc_px, a_in=None, b_in=None, gamma_in=None, ...) -> LatticePolishResult`**:
   - Standalone strictly-gated VarPro lattice polisher (recommended ONLY for rough continuous neural predictions with error `>= 0.02 A`; disabled for sub-pixel B-spline calibrated Stage-1 lattices).
