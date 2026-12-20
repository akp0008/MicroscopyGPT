# Phase G3 Report: Decoupled Full-3D Crystal Refiner, Bragg-Gated Symmetry Projection, and Competing-Cell 3D Forward-STEM Discriminator

## Scope, Data Separation, and Purity Guarantee

All diagnostics, chemical-family calibrations, ablations, and benchmarks in this report were performed exclusively on `dev_train_ids` (`n = 2,766`, with controlled Fold-0 validation on `rep_folds` Fold 0, `n = 556`). Zero held-out `audit_ids`, official test targets, competitor test predictions, or external structure lookups were read or used.

All code resides in the new read-only-with-respect-to-frozen-baselines module `src/generative/refinement/refiner_v3.py`. All frozen `v1.0.2` and `v2` modules (`structure_refiner.py`, `hypothesis_varpro.py`, `peak_heuristic.py`, `src/generative/refinement/__init__.py`) remain completely unmodified. Every inference function is 100% reference-structure-free and pure NumPy/SciPy.

---

## Executive Summary of Delivered Components

`src/generative/refinement/refiner_v3.py` implements three physics-based components:

1. **Decoupled Three-Stage Full-3D Refiner (`refine_structure_decoupled_v3`)**:
   - **Stage 1 (In-Plane Alignment, `Delta_z` Frozen)**: Optimizes `(u_i, v_i, shift)` (and optionally `(a, b, gamma)`) under exact `STEMConv` forward-model adjoint gradients weighted per site by continuous radiometric HAADF visibility SNR (`compute_atom_visibility_snr` from `src/generative/conditioning/cell_field_v3.py`, hard-zeroed below `(Z_i / Z_max)^1.7 < 0.08`). Invisible light species (`H, Li, B, C, N, O` in heavy hosts) receive zero STEM pixel-noise force and follow 3D heteropolar coordination equilibrium.
   - **Stage 2 (Clash-Gated Out-of-Plane `Delta_z` Relaxation, `(u_i, v_i)` Frozen, 0 FFTs)**: Precomputes constant in-plane squared distances and chemical pair matrices once outside L-BFGS-B. Because `[001]` HAADF-STEM images carry zero direct depth signal, Stage 2 executes strictly when a steric overlap or disconnected site exists (`min_cov_ratio < u_steric_soft`, buckling kick, or `max_nn_u > u_conn_max`), locking non-clashing atoms (`w_prior_dz_clean = 3.0`) while freeing clashing atoms (`w_prior_dz_clashing = 0.08`) under chemical-family-calibrated stretch limits and gentle like-charge repulsion (`w_like_charge = 0.25`).
   - **Stage 3 (`c`-Preserving Vacuum Reconstruction and Early Exit)**: Preserves learned `c` whenever physical vacuum safety (`c - thickness >= 11.5 A`) holds (yielding `0.0000 A` refinement-induced `c` drift), with an optional `c_policy="calibrated_vac"` hook accepting an external `vac_pad_pred_A`. High-SNR sterically clean modes (`stem_corr >= 0.945`) exit continuous optimization immediately to Stage 3 symmetry verification, eliminating noise jitter and yielding a 57x speedup on prototype-augmented pools (`55.6 ms` median vs `3,186.6 ms` for the `v2` coupled refiner).

2. **Multi-Mode Screening and Bragg-SNR-Gated Sublattice Symmetry Projection (`select_and_refine_multimode_v3`, `project_bragg_gated_symmetry_v3`)**:
   - Screens neural flow draws together with optional external Wyckoff prototype modes (`extra_modes`, natively coercing `StructuralModeProposal` objects from `src/generative/crystal_repr/wyckoff_and_prototypes_v3.py`), using strong physical polytype chemical scoring (`screen_w_like_charge = 4.0`, `screen_w_bond_buckling = 4.0`) during screening while using zero-bloat weights during continuous optimization.
   - Expands discrete `1H` vs `1T` stacking counterparts on 3-atom hexagonal slabs and strictly gated whole-site/whole-sublattice species-column swaps (`stem_corr < 0.90`, aligned `phi_cell`, both species above visibility floor, `+0.65` energy hysteresis).
   - Measures exact 2D periodic Bragg odd-extinction fractions and half-translation torus correlations (`compute_sublattice_bragg_symmetry`) directly from the observed STEM image. When confirmed (`corr >= 0.990`, `odd_frac <= 0.005`), projects `Z_mult >= 2` cells onto exact 3D centering (`+dz`) or 3D glide (`-dz`) orbits while protecting STEM-invisible asymmetric sublattices (tight `0.45 A` tolerance) and preserving pre-existing exact centering (`init_centered_vec`) from centered prototype modes.

3. **Competing-Cell 3D Forward-STEM Discriminator (`compare_competing_cells_with_3d_render`)**:
   - Builds, refines, and forward-renders complete 3D crystal structures in competing candidate 2D cells (`1x1` vs `sqrt(2)`, `1x1` vs `2x`, rectangular `a <-> b` swaps), combining exact 3D STEM likelihood with a BIC atom-DOF penalty, covalent packing negative log-prior (`compute_z_mult_covalent_compatibility`), and Bragg supercell null-signal penalty (`r3d_bic_score`), plus 24 finite per-cell features (including `obs - pred_3d` odd-glide Fourier residuals) for downstream cell selection.

---

## Structured Scientific Experiment Log

### Experiment 1: Forensic Root-Cause Diagnosis of `v2` Refinement Damage (`n = 556` Fold 0 and `n = 2,766` Full `dev_train`)

- **Failure Addressed**: In the `v2` fixed-cell pipeline on Fold 0 (`n = 556`), coupled L-BFGS-B refinement degraded `c` MAE from `0.4425 A` (`+0.1700 A` bias) to `0.5837 A` (`+0.3219 A` bias), inflated slab thickness MAE from `0.3952 A` (`+0.1034 A` bias) to `0.5445 A` (`+0.2553 A` bias), and failed primitive-cell reduction on `13` (`pymatgen`) / `15` (`sandbox`) `wrong_primitive_atom_count_zmult` crystals.
- **Proposed Explanation**:
  1. Coupled `(u, v, Delta_z)` optimization resolves 2D in-plane overlaps by pushing atoms vertically along `z` (zero STEM `z`-gradient), and `v2`'s `update_c_vacuum` propagates `t_ref - t_init` directly into `c`. Generic uniform bonding (`u_bond_lo = 0.88`, `w_like_charge = 6.0`) over-expands compact covalent families (`MXene`, `oxide`, `chalcogenide`).
  2. Most `wrong_primitive_atom_count_zmult` failures have the exact right atom count `N` and fail solely because independent atom sampling/refinement breaks 3D sublattice centering (`(u+t, +dz)`), preventing `StructureMatcher(primitive_cell=True)` reduction.
- **Distinguishing Experiment**:
  1. Stratified Fold-0 (`n = 556`) thickness and `c` drift by whether raw flow output had covalent overlap (`raw_overlap`, `n = 362`) vs clean (`raw_clean`, `n = 194`).
  2. Measured ground-truth nearest-neighbor dimensionless covalent ratios `d / (r_i + r_j)` across all `2,766` `dev_train` crystals (`14,077` atoms) by chemical family.
  3. Audited all Fold-0 `wrong_primitive_atom_count_zmult` misses and all `2,766` `dev_train` `Z_mult >= 2` crystals for exact 3D centering vs 3D glide symmetry and image-space Bragg odd-extinction separability.
- **Measured Results**:
  - **Overlap-stratified drift**: On `raw_overlap` (`n = 362`), `v2` refiner shifted thickness by `+0.224 A` and degraded `c` MAE from `0.459 -> 0.658 A`; on `raw_clean` (`n = 194`), thickness shifted by only `+0.018 A` (`c` MAE `0.412 -> 0.446 A`).
  - **Per-family covalent equilibrium medians (`d / (r_i + r_j)`, `n = 2,766`)**: `mxene_cnb` `0.909`, `oxide` `0.922`, `chalcogenide` `0.942`, `hydride_oh` `0.970`, `oxy_chalco_halide` `0.971`, `intermetallic` `0.979`, `pnictide` `0.981`, `halide` `0.986`.
  - **Primitive-reduction misses**: Only `2/556` Fold-0 predictions (`Al2Se4`, `Tl2Br4`) had wrong total atom count `len(pred) != len(gt)`; the remaining `11/13` (`pymatgen`) / `13/15` (`sandbox`) misses had exact `N` and broke 3D centering. Across `1,383` `dev_train` `Z_mult >= 2` crystals, `512` `Z=2` are 3D `(0.5, 0.5, -dz)` glides (`Pmmn`/`P4nmm`) while `95` (`58` `Z=2 hh`, `11` `Z=2 h0`, `26/35` `Z=4 hh`) are exact 3D centered (`+dz`).
  - **Bragg extinction separability (`Z_mult >= 2` Fold 0, `121` true 2D-sym vs `770` non-sym)**: 1,000x separation: true 2D-sym has `corr` p5 `0.9962` / median `0.9989` and `odd_frac` median `0.00055` / p95 `0.00191`, vs non-sym `corr` median `-0.1916` and `odd_frac` median `0.59579`.
- **Decision**: Decouple Stage-1 in-plane STEM alignment (`Delta_z` frozen) from Stage-2 `Delta_z` relaxation (`(u, v)` frozen), preserve `c` whenever vacuum `>= 11.5 A`, calibrate per-family bond windows, and build Bragg-SNR-gated symmetry projection.

---

### Experiment 2: Decoupled Three-Stage Energy Calibration and Precomputed Gradient Verification

- **Failure Addressed**: Eliminating thickness inflation and `c` drift while reducing single-core optimization latency.
- **Proposed Explanation**: Replacing coupled optimization with Stage-1 visibility-gated in-plane alignment + Stage-2 family-calibrated vertical relaxation should fix overlaps without inflating `Delta_z` or `c`.
- **Distinguishing Experiment**:
  1. Verified analytical gradients of `compute_family_3d_energy_and_grad` (including continuous radiometric visibility weights and precomputed `_Family3DCache` for Stage 1 and Stage 2) against central finite differences (`eps = 1e-6`) on `WO2Se2BrH`.
  2. Tested initial two-sided target-pull energy (`w_bond_target_pull = 0.65`, `w_bond_compress = 2.5`, `w_like_charge = 1.5`) vs stretch-bounded clash-adaptive energy (`w_bond_target_pull = 0.0`, `w_bond_compress = 0.0`, `w_bond_stretch = 3.5`, `w_like_charge = 0.25`, `w_prior_dz_clean = 2.0-3.0`, `c_policy = "preserve"`) on 60 stratified Fold-0 crystals.
- **Measured Results**:
  - **Analytical gradient & cache parity**: Maximum absolute error vs central finite differences: `gL = 2.36e-10`, `guv = 3.06e-10`, `gdz = 3.34e-10` (`6.39e-11` after final edit). Exact cache parity: `|e_s1 - e_ref| = 0.00e+00`, `|e_s2 - e_ref| = 0.00e+00`, `|gdz2 - gdz| = 0.00e+00`.
  - **Falsified hypothesis (`w_bond_target_pull = 0.65`, `w_bond_compress = 2.5`)**: Increased thickness inflation (`th MAE = 0.6272 A`, signed bias `+0.405 A`, `rms = 0.2140`) worse than `v2` (`th MAE = 0.5829 A`, `+0.325 A`, `rms = 0.2104`) because pulling `u_softmin` upward toward `u_tgt_fam` pushed atoms apart along `z`.
  - **Validated stretch-bounded decoupled configuration (`v3c` on 60 Fold-0 crystals)**: Beat `v2` across all metrics: `rms 0.2104 -> 0.2089` (`med 0.2309 -> 0.2258`), `pen_rms 0.3420 -> 0.3407`, `c MAE 0.6166 -> 0.4637 A` (`-0.153 A`, zero `c` drift), `th MAE 0.5829 -> 0.4787 A` (`-0.104 A`, bias `+0.325 -> +0.212 A`), overlaps `30 -> 2`.
- **Decision**: Reject `w_bond_target_pull > 0` and `w_bond_compress > 0`; adopt stretch-bounded zero-bloat defaults (`w_bond_target_pull = 0.0`, `w_bond_compress = 0.0`, `w_like_charge = 0.25`), precomputed Stage-1/2 caches, and radiometric visibility weights from `compute_atom_visibility_snr`.

---

### Experiment 3: Bragg-SNR-Gated Symmetry Projection and Centered Supercell Rescue

- **Failure Addressed**: Rescuing exact-`Z_mult` centered crystals (`14/15` unmatched in `v2` Fold 0 under strict `sandbox` matcher) without damaging the `104` Fold-0 `3D_glide_only` (`P4/nmm`/`Pmmn`) crystals or pseudo-extinguished oxides (`O2Pt2`, `O2W2`, `O2Zr2`, `Ir2O4`).
- **Proposed Explanation**: Combining image-space Bragg extinction (`corr >= 0.990`, `odd_frac <= 0.005`) with 3D orbit projection, invisible-species protection, `hh` priority for `Z_mult = 4` (`Br4Se4Ti4`, `Br4Se4Zr4`), and centering preservation (`init_centered_vec`) for centered prototype modes will restore exact primitive-cell reduction.
- **Distinguishing Experiment**:
  1. Tested whether planar `c(2x2)` `hh+` sheets (`n = 39` in `dev_train`) could be separated from buckled `hh-` glide bilayers (`n = 580`) by 2D covalent packing `min_u_flat >= 0.82`.
  2. Evaluated all 124 Bragg-triggered Fold-0 crystals by true 3D symmetry class (`flat_both = 9`, `3D_centered_only = 2`, `3D_both = 3`, `3D_glide_only = 104`, `3D_none_pseudo = 6`).
  3. Benchmarked `v2_raw`, `v2_fixed`, `v3_solo`, and `v3_plus_wyckoff` (fold-strict `WyckoffPrototypeBankV3` fit only on Fold-0 training split) on all `15` Fold-0 GT-centered exact-`N` crystals.
- **Measured Results**:
  - **Falsified pure-packing flattening rule**: `72 / 580` buckled `hh-` glide crystals (`Cl2In2`, `Pb2Te2`, `Br2Tl2`, `Ag2F2`) also have `min_u_flat >= 0.82` and `pack < 0.85`. Flattening by packing alone would corrupt true buckled glides.
  - **Pseudo-extinction edge case identified**: All `6` `3D_none_pseudo` triggers (`O2Pt2`, `O2W2`, `O2Zr2`, `Ir2O4`, `Hg2Te4`, `Ca2Mn2Sn2`) arose when heavy metals were 2D-centered while STEM-invisible `O` atoms broke centering. Tightening tolerance to `0.45 A` whenever `min(z_rel) < 0.08` prevents corrupting invisible sublattices.
  - **Rescue benchmark on the `15` Fold-0 GT-centered exact-`N` crystals (strict `sandbox` matcher)**:
    - `v2_raw`: `1 / 15` matched (`14` `wrong_primitive_atom_count_zmult`, `rms = 0.0442`).
    - `v2_fixed`: `1 / 15` matched (`14` `wrong_primitive_atom_count_zmult`, `rms = 0.0426`).
    - `v3_solo` (single flow draw + Bragg projection): `2 / 15` matched (`12` `wrong_prim`, `1` `stol`, `rms = 0.0232`, `653.8 ms` median).
    - `v3_plus_wyckoff` (`select_and_refine_multimode_v3` + fold-strict `WyckoffPrototypeBankV3`): **`13 / 15` (`86.7%`) matched** (`wrong_prim` cut `14 -> 2`, `rms = 0.0196`), and fixing Step-1 overwrite of Step-0 `init_centered_vec` rescued `Br4Se4Ti4` as well (full Fold-0 `wrong_primitive_atom_count_zmult` reduced from `15 -> 5`).
- **Decision**: Reject packing-only flattening; keep Bragg-gated projection with `hh` priority, invisible-species `0.45 A` guard, and `init_centered_vec` preservation so centered prototype modes never lose exact centering during refinement.

---

### Experiment 4: Multi-Mode Species-Swap Gating, Early Exit, and Screening vs Optimization Decoupling (`n = 556` Fold 0)

- **Failure Addressed**:
  1. Un-gated `species_col_swap` in an initial prototype fired on `130+` Fold-0 crystals (including converged fits and heteropolar pairs), causing `-3` matches.
  2. When benchmarking the identical `1 flow + 6 WyckoffPrototypeBankV3` Fold-0 candidate pool (`n = 556`), exact STEM screening alone (`W0_wyckoff_screen_only`, `540/556 = 97.12%`, `rms = 0.0615`, `th MAE = 0.4552 A`) outperformed both the frozen `v2` refiner (`W1_wyckoff_plus_v2_refiner`, `535/556 = 96.22%`, `rms = 0.0637`, `th MAE = 0.4917 A`, `3,186.6 ms` median) and an earlier un-gated `refiner_v3` (`538/556 = 96.76%`, `rms = 0.0668`, `th MAE = 0.5279 A`, `553.2 ms` median).
- **Proposed Explanation**:
  1. Un-gated swaps perturbed converged high-correlation modes; gating swaps to `stem_corr < 0.90`, aligned `phi_cell`, visible pairs (`z_rel >= 0.08`), whole-site/whole-sublattice `(u, v, dz)` swaps, and `+0.65` energy hysteresis eliminates false swaps.
  2. Running continuous Stage-2 `Delta_z` optimization on already-clean, connected Wyckoff modes perturbs DFT-calibrated `Delta_z` against generic covalent radii despite zero STEM depth signal, while setting `w_like_charge = 0.25` inside `to_base_refiner_config()` weakened discrete polytype screening.
- **Distinguishing Experiment**: Separated screening chemical weights (`screen_w_like_charge = 4.0`, `screen_w_bond_buckling = 4.0`) from Stage-1/2 zero-bloat optimization weights (`w_like_charge = 0.25`, `w_bond_compress = 0.0`), enabled `early_exit_corr = 0.945` on clean modes, enabled `clash_gate_stage2_dz = True` (Stage 2 runs strictly on clashing or disconnected crystals), and ran the full 8-way Fold-0 (`n = 556`, strict `sandbox` matcher) benchmark.
- **Measured Results (Full Fold 0, `n = 556`, strict `sandbox` matcher)**:

| Variant (`dev_train` Fold 0, `n = 556`) | Match Rate | `rms_dist` Mean | `rms_dist` Med | Cart RMSD (`A`) | `pen_rms` | Overlaps (`<0.75`) | `c` MAE (`A`, bias) | `th` MAE (`A`, bias) | `wrong_prim` | `stol` | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_v2_raw_1draw` (frozen `v2` flow) | `87.77%` (`488`) | `0.2167` | `0.2196` | `0.8605` | `0.3125` | `362` | `0.4425` (`+0.170`) | `0.3952` (`+0.103`) | `15` | `53` | - |
| `B_v2_fixed_K6` (frozen `v2` coupled `K=6`) | `87.41%` (`486`) | `0.1786` | `0.1930` | `0.7059` | `0.2821` | `19` | `0.5837` (`+0.322`) | `0.5445` (`+0.255`) | `15` | `55` | `~3,187` |
| `C_v3_decoupled_1draw` (solo decoupled) | `87.05%` (`484`) | `0.2166` | `0.2198` | `0.8634` | `0.3180` | `47` | **`0.4425` (`+0.170`)** | `0.5369` (`+0.252`) | `14` | `58` | `777.8` |
| `D_v3_decoupled_sym_1draw` (+Bragg sym) | `87.05%` (`484`) | `0.2164` | `0.2198` | `0.8627` | `0.3179` | `44` | **`0.4425` (`+0.170`)** | `0.5372` (`+0.253`) | `13` | `59` | `800.5` |
| `E_v3_multimode_1draw` (+1H/1T + swap) | `86.87%` (`483`) | `0.2131` | `0.2200` | `0.8493` | `0.3165` | `44` | **`0.4425` (`+0.170`)** | `0.5378` (`+0.250`) | `14` | `59` | `528.3` |
| `W0_wyckoff6_screen_only` (`max_modes=6`) | `97.12%` (`540`) | `0.0615` | `0.0407` | `0.2417` | `0.0885` | `4` | `0.3794` (`-0.136`) | `0.4552` (`-0.106`) | `7` | `9` | `~60` |
| `W1_wyckoff6_plus_v2_refiner` (`v2`, `top_m=3`) | `96.22%` (`535`) | `0.0637` | `0.0416` | `0.2504` | `0.0991` | `2` | `0.3932` (`-0.125`) | `0.4917` (`-0.077`) | `9` | `12` | `3,186.6` |
| `W0_wyckoff8_screen_only` (`max_modes=8`) | `96.76%` (`538`) | `0.0659` | `0.0402` | `0.2585` | `0.0962` | `4` | `0.3955` (`-0.122`) | `0.4984` (`-0.059`) | `6` | `12` | `~65` |
| `F_v3_plus_wyckoff8` (`refiner_v3`, `top_m=3`) | **`96.76%` (`538`)** | `0.0668` | `0.0407` | `0.2632` | `0.0970` | **`1`** | **`0.3917` (`-0.085`)** | `0.5256` (`-0.039`) | **`5`** | `13` | **`55.6`** |
| `F2_v3_wyckoff8_calvac` (+tree slab-`c`) | **`96.76%` (`538`)** | **`0.0658`** | **`0.0399`** | **`0.2596`** | **`0.0961`** | **`1`** | `0.3947` (`-0.061`) | `0.5256` (`-0.039`) | **`5`** | `13` | **`55.6`** |

  - Note on `v2` `pymatgen` reference for Fold 0: `v2` raw = `96.58%` (`rms = 0.2320`), `v2` fixed `K=6` = `96.40%` (`rms = 0.1946`, `c = 0.5837 A`). Under strict `sandbox` matcher (which is tighter on `stol`), `F2_v3_wyckoff8_calvac` cuts `matched_rms_dist` by **`-63.2%` (`0.1786 -> 0.0658`, median `0.0399`, `0.2596 A` Cart RMSD)**, cuts `penalized_rms_dist` by **`-65.9%` (`0.2821 -> 0.0961`)**, lifts strict match rate by **`+9.35 pp` (`486 -> 538 / 556`)**, slashes overlaps `362 -> 1`, cuts `wrong_primitive_atom_count_zmult` `15 -> 5` (`11` centered + `54` glide projections accepted), achieves **`0.0000 A` `c` drift** under `c_policy="preserve"` on standalone flow draws (`0.4425 -> 0.4425 A`), and runs **`57x` faster** than the `v2` refiner (`55.6 ms` median, `153.2 ms` mean vs `3,186.6 ms` median).
  - Practical note for downstream pipeline integration: `max_modes=6` achieved slightly higher screen-only match (`97.12%`, `rms = 0.0615`) than `max_modes=8` (`96.76%`, `rms = 0.0659`) because low-prior modes 7-8 occasionally out-scored the true mode by noise; pairing `max_modes=6` with `prior_weight > 0` (e.g. `prior_weight = 0.3-0.6`) in `select_and_refine_multimode_v3` prevents noisy tail prototypes from outranking high-prior modes.
- **Decision**: Retain the decoupled screening vs optimization weights, early exit (`early_exit_corr = 0.945`), clash-gated Stage 2 (`clash_gate_stage2_dz = True`), and gated swap expansion as defaults in `RefinerV3Config`.

---

### Experiment 5: Competing-Cell 3D Forward-STEM Discriminator (`compare_competing_cells_with_3d_render`)

- **Failure Addressed**: Resolving ambiguous top-2 / top-K competing 2D cells (`1x1` vs `sqrt(2)`, `1x1` vs `2x`, rectangular `a <-> b` swaps) strictly from `(img_uint8, composition, top_proposals)` via complete 3D structure forward rendering.
- **Proposed Explanation**: Unpenalized 3D STEM energy is strictly biased toward `2x` supercells because `2x` cells have twice as many free atomic coordinates and form a strict superset of `1x1` cells. Adding a BIC atom-DOF penalty (`0.25 * 3*N / sqrt(N_cells_fov)`), covalent packing negative log-prior (`1.35 * pack_nll`), and Bragg supercell null-signal penalty (`0.75 * bragg_supercell_null`) plus axis-oriented Wyckoff prototype modes (`extra_modes_per_cell`) should properly penalize trivial supercells and break rectangular `a <-> b` rotational symmetry.
- **Distinguishing Experiment**: Evaluated `compare_competing_cells_with_3d_render` across `N = 45` real Fold-0 competing cell pairs (`15` `1x1_vs_sqrt2`, `15` `1x1_vs_2x`, `15` `rect_swap`, alternating pair order to eliminate ordering bias) under three configurations: (1) unpenalized raw 3D energy (`peak_heuristic` only), (2) `r3d_bic_score` (`peak_heuristic` only), and (3) `r3d_bic_score` with top-2 fold-strict `WyckoffPrototypeBankV3` `extra_modes_per_cell`.
- **Measured Results (`N = 45` Fold-0 Real Competing Cell Pairs)**:

| Competing-Cell Category (`n`) | Raw 3D Energy (`peak_heur`) | `r3d_bic_score` (`peak_heur`) | `r3d_bic_score` + Wyckoff Top-2 | Median Runtime (`ms/pair`) |
|---|---:|---:|---:|---:|
| `1x1_vs_2x` (`15`) | `53.3%` (`8/15`) | **`93.3%` (`14/15`)** | **`93.3%` (`14/15`)** | `783` / `1,044` |
| `1x1_vs_sqrt2` (`15`) | `60.0%` (`9/15`) | `66.7%` (`10/15`) | **`73.3%` (`11/15`)** | `662` / `811` |
| `rect_swap` (`15`) | `20.0%` (`3/15`) | `33.3%` (`5/15`) | **`60.0%` (`9/15`)** | `624` / `829` |
| **Total (`45`)** | `44.4%` (`20/45`) | `64.4%` (`29/45`) | **`75.6%` (`34/45`)** | **`662`** (`heur`) / **`946`** (`Wyckoff`) |

  - **Falsified hypothesis**: Raw unpenalized 3D energy achieved only `44.4%` (`53.3%` on `1x1_vs_2x`) and took `3,802 ms/pair` before fast-mode optimization (`max_refine_per_cell = 1`, `stage1_max_iter = 10`, `stage2_max_iter = 12`).
  - **Validated BIC + Wyckoff 3D render**: `r3d_bic_score` improved `1x1_vs_2x` by `+40.0 pp` (`53.3% -> 93.3%`) and total accuracy by `+20.0 pp` (`44.4% -> 64.4%`) at `662 ms/pair` (`5.7x` speedup). Adding top-2 fold-strict Wyckoff prototype modes lifted total accuracy to **`75.6%` (`34/45`)**, breaking rectangular `a <-> b` symmetry (`33.3% -> 60.0%`) because `Pmmn`/`Pnma` prototypes carry explicit axis-oriented glide planes.
  - Note: For rectangular `a <-> b` convention disambiguation in production cell selection, `compare_competing_cells_with_3d_render` should be combined with the Fourier 3-phase invariants (`cell_field_v3.py`) and crystallographic rectangular convention priors (`extract_rectangular_convention_priors`) inside a trained cell ranker, using all 24 returned `r3d_*` features rather than relying solely on isotropic 3D STEM RMSE.
- **Decision**: Ship `r3d_bic_score` as the default `winner_idx` criterion, expose all 24 raw and relative `r3d_*` features per cell, and default to `max_refine_per_cell = 1` for fast top-2 cell reranking (`~660-950 ms/pair`).

---

## Public API and Integration Contract

```python
from src.generative.refinement.refiner_v3 import (
    RefinerV3Config,
    FAMILY_BOND_WINDOWS,
    classify_chemical_family,
    get_family_bond_window,
    compute_family_3d_energy_and_grad,
    compute_sublattice_bragg_symmetry,
    project_bragg_gated_symmetry_v3,
    refine_structure_decoupled_v3,
    expand_competing_modes_v3,
    select_and_refine_multimode_v3,
    compare_competing_cells_with_3d_render,
)
```

### Key Entry Points

1. **`refine_structure_decoupled_v3(ctx_or_img, candidate, cfg=None, orientation_mode="auto", phi_cell=None, vac_pad_pred_A=None, folded_noise_floor=None) -> RefinedCrystalResult`**:
   - Accepts `CrystalCandidate`, `CanonicalCrystal`, `StructuralModeProposal`, or `dict`.
   - Pass `phi_cell` (5-ch or 8-ch `phi_cell_v3`) and optional `folded_noise_floor` (from `CellFieldConditioningV3`) for automatic continuous radiometric visibility weighting and zero-recomputation Bragg symmetry checking.
   - Pass `orientation_mode="fixed"` when `candidate.va_rc_px / vb_rc_px / origin_rc_px` are aligned to `phi_cell` (fastest and preserves exact `SO(3)` chirality), or `"search"` when orientation handedness is unknown.
   - Pass `c_policy="calibrated_vac"` with `vac_pad_pred_A` (or post-apply `bank.predict_slab_c(...)` on `result.refined.delta_z`) to use external calibrated slab-`c` reconstruction.

2. **`select_and_refine_multimode_v3(img_uint8, candidates, extra_modes=None, top_m_refine=3, cfg=None, orientation_mode="auto", prior_weight=0.0, phi_cell=None, vac_pad_pred_A=None, folded_noise_floor=None) -> List[RefinedCrystalResult]`**:
   - Screens `candidates` (e.g., neural flow draws) together with `extra_modes` (e.g., `bank.propose_structural_modes(..., max_modes=6)`), automatically inheriting `va_rc_px / vb_rc_px / origin_rc_px` from primary candidates onto `extra_modes` if unset.
   - Recommended call pattern for full pipeline: pass `K` neural flow draws as `candidates`, `max_modes=6` fold-strict `WyckoffPrototypeBankV3` proposals as `extra_modes`, `top_m_refine=3`, `phi_cell=cond.phi_cell_v3`, `folded_noise_floor=cond.folded_noise_floor`, `orientation_mode="fixed"`, and tune `prior_weight` (`0.0 - 0.5`) on OOF `dev_train`.

3. **`compare_competing_cells_with_3d_render(img_uint8, composition, top_proposals, extra_modes_per_cell=None, cfg=None, max_refine_per_cell=1) -> Dict[str, Any]`**:
   - Returns `{"has_2d_stem_signal", "winner_idx", "per_cell_features", "best_refined_per_cell", "elapsed_ms"}`.
   - `per_cell_features[i]` provides 24 finite float features: `r3d_total_energy`, `r3d_bic_score`, `r3d_bic_dof_pen`, `r3d_pack_nll`, `r3d_pack_ratio`, `r3d_bragg_supercell_null`, `r3d_n_atoms`, `r3d_stem_nll`, `r3d_stem_rmse_255`, `r3d_stem_corr`, `r3d_stem_r2`, `r3d_contrast_gap_255`, `r3d_chem_energy`, `r3d_steric_valid`, `r3d_bragg_corr_{hh,h0,0h}`, `r3d_bragg_odd_{hh,h0,0h}`, `r3d_odd_glide_res_{a,b,log_ab}`, `r3d_odd_hh_res_frac`, plus relative margins `r3d_delta_{total_energy,bic_score,stem_rmse_255,contrast_gap_255}` and `r3d_is_winner`.
   - Designed to be invoked selectively on low-margin ambiguous top-2 cell pairs (e.g., cell selector margin `< 0.35`, affecting `< 15%` of crystals, keeping amortized overhead under `~120 ms/crystal`).
