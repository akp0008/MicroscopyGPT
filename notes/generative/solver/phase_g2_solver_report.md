# Phase G2 Per-Hypothesis VarPro Scorer & Upgraded 3D Coordination Refiner

**Branch**: `gen-atomgen` (`0` frozen `v1.0.2` files modified; `0` audit or test targets read).
**Owned Deliverables**:
- `src/generative/refinement/hypothesis_varpro.py` (pure live callable + 48-core `dev_train` cache builder)
- `src/generative/refinement/outputs/dev_train_hyp_varpro.pkl` (`18.22 MB`, all `2,766` `dev_train` images, `54,764` v2 hypotheses)
- `src/generative/refinement/outputs/dev_train_hyp_varpro.summary.json`
- `src/generative/refinement/structure_refiner.py` (upgraded 3D coordination, heteropolar/homopolar energy, co-columnar 1H/1T scoring, and edge-on/blank gating)
- `src/generative/refinement/outputs/phase_g1_refiner_benchmark.json` (refreshed G2 benchmark metrics)

---

## 1. Per-Hypothesis Fast 4-Quadrant VarPro Scorer (`hypothesis_varpro.py`)

Reuses the 4-quadrant Gram-matrix Cholesky-NNLS forward-STEM solver in `src/solver/cell_evaluator.py` (read-only) to score every 2D lattice hypothesis `(va_rc_px, vb_rc_px)` produced by the Phase G2 conditioning generator, deduplicating lattice-equivalent 2D cells via Lagrange-Gauss reduced signatures (`max_cols = 8` to resolve `2x2` `Z_mult = 4` supercells).

### 1.1 Live API & Precomputed `dev_train` Cache Schema
- **Pure live callable**: `score_hypotheses_varpro(img_uint8, hypotheses, max_cols=8)` -> returns `is_low_signal`, `is_edge_on_stripe`, `has_2d_stem_signal`, and `hyp_features` (list aligned 1-to-1 with `hypotheses`, `24` features per hypothesis: `varpro_fwd_{rmse,r2}`, `varpro_cal_{rmse,r2}`, `varpro_xpred_{lr_rmse,tb_rmse,mean_rmse,r2,gen_gap}`, `varpro_bic_score`, `varpro_n_{cols,active_cols}`, `varpro_col_w_ratio`, `varpro_weak_z_{snr,val}`, `varpro_cell_area_A2`, plus within-image relative contrast features `varpro_delta_{xpred_r2,bic,fwd_rmse,cal_rmse}`, `varpro_is_best_{xpred,bic}`, `varpro_rank_{xpred,bic}`).
- **Cache verification (`dev_train_hyp_varpro.pkl`, `37.79 s` on 48 cores)**:
  - `n_dev_train = 2,766`: `n_low_signal = 11`, `n_edge_on_stripe = 7`, `n_top_view_2d = 2,748`
  - **1-to-1 alignment with `dev_train_hypotheses_and_peaks.pkl`**: `mismatch_low = 0`, `mismatch_eo = 0`, `mismatch_len = 0` (`54,764` total hypotheses, mean `19.80` hyps/img, mean `4.86` unique 2D cells scored per top-view image)
  - Median best withheld-half `varpro_xpred_r2` across all `2,748` top-view images: **`0.9575`** (mean `0.9419`)
  - **Live-vs-cached parity**: `max_abs_diff = 0.0` (bit-exact across all `24` feature columns)

---

## 2. Upgraded 3D Coordination Refiner (`structure_refiner.py`)

### 2.1 Edge-On 1D Stripe & Blank-Frame Hypothesis-Switch Gating
- `detect_low_signal_and_edge_on_stripe(img_uint8)` mirrors the exact Phase G2 detector (`11` blank frames, `7` true central/border-wrapped 1D edge-on stripes including border-wrapped `IrF`, and sparse 2D square lattice rescue restoring `SnCl2`/`TlCl2`/`PbCl2` to full 2D top-view signal).
- When `not ctx.has_2d_stem_signal` (`is_low_signal` or `is_edge_on_stripe`), `select_and_refine_candidates` gates OFF multi-cell forward-STEM hypothesis switching (restricting selection strictly to the highest-prior lattice hypothesis group) and refines 3D coordinates under covalent/heteropolar/steric physics alone, eliminating spurious edge-on cell switches.

### 2.2 Physics-Tested Co-Columnar Same-$Z$ `quirk=True` Scoring (1H vs 1T)
- Empirical `dev_train` analysis across `8,490` vertically separated same-species pairs (`|dz| >= 1.2 A`) revealed a sharp bimodal gap: `1,417` (`16.69%`) exact co-columnar stacks (`d_xy < 0.02 A`), only `9` (`0.11%`) pairs in `[0.30, 0.60) A`, and `6,927` (`81.59%`) distinct columns (`d_xy >= 1.00 A`).
- Because `STEMConv.superpose_deltas` saturates pixel-coincident same-species atoms to `1 * Z^1.7` (`buffered_quirk=True`), small 2D flow-sampling jitter (`0.10–0.25 A`) artificially doubles a noisy 1H column to `2 * Z^1.7`.
- `snap_cocolumnar_same_z_uv` tests merging vertically separated same-$Z$ pairs (`d_xy < 0.55 A`, `|dz| >= 1.20 A`) directly under exact `buffered_quirk=True` total energy (keeping the snap only if energy improves by `> 0.05`) and locks exact co-columnar groups together during L-BFGS-B.
- **Verified noisy-1H vs 1T benchmark (`N = 30` real 1H-MX2 `dev_train` slabs with `~0.16 A` 2D jitter)**:
  - Without co-columnar snap: `16 / 30` (**`53.3%`**)
  - With physics-tested co-columnar `quirk=True` snap: **`27 / 30` (`90.0%`, `+36.7 pp`)**

### 2.3 Heteropolar Cation-Anion Preference, Homopolar Like-Charge Repulsion & Safe Saddle Kick
- Calibrated on `dev_train` (`17,452` cation-anion pairs `p10 = 0.909`, `p50 = 0.992`; `11,159` anion-anion pairs `p5 = 1.190` same / `p25 = 1.430` diff, `0 / 14,020` halide-halide or halide-chalcogen bonds `< 1.15 R_ij`):
  - Adds smooth bounded log-Huber heteropolar cation-anion coordination preference (`u_opp_min > 1.08`, including covalent bridges `H/B/C/P/As + strong anion`), plus Pauling like-charge repulsion (`u < 1.12` halide/oxide-anion, `1.05` diff-chalcogen, `0.96` same-chalcogen, `0.94` diff-cation).
  - Exact analytical gradients verified on quaternary `CuBr2Ca2S2` (`Ca2CuS2Br2`) against central finite differences: `gL2 = 2.94e-10`, `guv = 4.77e-11`, `gdz = 2.48e-10`.
  - Restricted `initialize_buckling_if_clashing` strictly to exact flat zero-gradient saddles (`|dz_ij| < 0.05 A` & `d_3d < 0.65 R_ij`, or co-columnar `|dz_ij| < 0.15 A`), preventing sublayer-sign flips on already-3D ternary/quaternary slabs.

---

## 3. Verified Phase G2 vs Phase G1 Benchmark Improvements (`dev_train`)

### 3.1 Perturbed Full-3D Joint Recovery (`N = 80` diverse `dev_train`, identical seeds)

| Metric (`N = 80`) | Before Ref. | Phase G1 Refiner | **Phase G2 Refiner** |
|---|---|---|---|
| Lattice `a` MAE (median) | `0.0679 A` (`0.0594 A`) | `0.0124 A` (`0.0051 A`) | **`0.0071 A` (`0.0048 A`)** |
| Lattice `b` MAE (median) | `0.0686 A` (`0.0580 A`) | `0.0105 A` (`0.0056 A`) | **`0.0061 A` (`0.0049 A`)** |
| Angle `gamma` MAE | `0.717 deg` | `0.096 deg` | **`0.060 deg`** |
| Periodic 2D `uv` RMSD | `0.1949 A` | `0.1060 A` | **`0.0820 A`** |
| Slab Thickness MAE | `0.4356 A` | `0.3992 A` | **`0.3872 A`** |
| Forward-STEM Pearson `corr` | `0.9012` | `0.9637` | **`0.9768`** |
| Forward-STEM `RMSE / 255` | `19.53` | `11.49` | **`9.26`** |
| Steric Valid / Accepted Rate | `95.0%` / — | `100.0%` / `92.5%` | **`100.0%` / `100.0%`** |
| Species-Swap Discrimination (`N = 70`) | — | `95.7%` | **`98.6%` (`69/70`)** |

### 3.2 Ternary & Quaternary Fixed-Basis Sublayer Ablation (`N = 60` `dev_train`, `evaluate_predictions`)

| Variant (`18` quaternary + `42` ternary, `0.25 A` 2D + `0.65 A` `dz` noise) | `StructureMatcher` Match | Matched `rms_dist` (med) | Penalized `rms_dist` | Covalent Overlaps |
|---|---|---|---|---|
| Noisy Input | `96.67%` | `0.1641` (`0.1629`) | `0.1920` | `29 / 60` (`48.3%`) |
| Phase G1 Refiner | `90.00%` | `0.1383` (`0.1362`) | `0.2245` | `1 / 60` (`1.7%`) |
| **Phase G2 Refiner** | **`96.67%`** | **`0.1384` (`0.1294`)** | **`0.1671`** | **`0 / 60` (`0.0%`)** |

---

## 4. Reference-Free Purity Audit, 8-Family Equilibrium Check & Peak-Heuristic Helper

### 4.1 Element-Radius-Adaptive & Family-Equilibrium Audit (`n = 2,766` `dev_train`)
- Set the absolute singularity floor `d_steric_abs = 0.55 A` (pure evaluator `0.50 A` safeguard), letting element-radius-adaptive covalent ratios `d / (r_i + r_j)` govern steric and bonding distances across light (`H, B, C, N, O`) and heavy (`Cs, Ba, Bi, Pb, Te, I`) elements proportionally.
- Required genuine Pauling electronegativity contrast (`|dEN| >= 0.35` or strong-anion / `H, B, C` metal-hydride/carbide bond) for heteropolar coordination so metalloid-metalloid sublayers (e.g., `As-Sb` in `HfSbAs`) are never forced into ionic geometry.
- **8-Family Ground-Truth Equilibrium Check (`n = 2,766`, only `3 / 2,766` [`0.11%`] with `chem_energy > 0.35`)**:
  - `chalcogenide` (`n=924`): `med = 0.0000`, `p90 = 0.0021`
  - `halide` (`n=867`): `med = 0.0000`, `p90 = 0.0388`
  - `oxy/chalco-halide` (`n=318`): `med = 0.0000`, `p90 = 0.0097`
  - `MXene/carbide/nitride` (`n=193`): `med = 0.0000`, `p90 = 0.0006`
  - `oxide` (`n=175`): `med = 0.0000`, `p90 = 0.0103`
  - `hydride/OH` (`n=130`): `med = 0.0000`, `p90 = 0.0083`
  - `intermetallic` (`n=89`): `med = 0.0000`, `p90 = 0.0000`
  - `pnictide` (`n=70`): `med = 0.0000`, `p90 = 0.0000`
- Confirmed 100% reference-structure-free inference across all public callables in `src/generative/refinement/` (zero dataset/target imports, zero reference coordinates/lattices/atom counts).

### 4.2 Pure Geometric Peak-Heuristic Helper (`peak_heuristic.py`)
- Added `generate_peak_heuristic_structure(img_uint8, composition, cell_proposal, phi_cell=None, peak_tokens=None, z_mult=None, refine=True, refiner_cfg=None, orientation_mode="fixed")` exported from `src/generative/refinement/` for the controlled generator-contribution ablation (no neural flow weights, no reference templates).
- Places descending-$Z$ species onto brightest `PeakToken2D` sites, handles compact same-species anion stacking and covalent-distance torus-grid placement for light atoms, initializes physical 3D buckling from 2D projected bond shortening, and optionally applies fixed-cell forward-STEM + 3D physics refinement.
- Verified on `N = 60` Fold-0 crystals (pure unranked top-1 conditioning cell): `100.0%` POSCAR parseable / positive volume / steric `>= 0.5 A` / exact reduced composition (`701.6 ms` median single-core runtime).

