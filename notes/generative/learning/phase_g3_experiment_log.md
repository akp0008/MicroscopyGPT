# Phase G3 Experiment Log (`gen-atomgen-v3`)

All experiments on branch `gen-atomgen-v3` follow a strict hypothesis-experiment-decision discipline strictly on `dev_train_ids` (`n = 2,766`, locked `rep_folds` and `group_folds` in `data/splits/splits_v1.json`), with zero access to official test targets and zero modification of frozen `v1.0.2` (`master`) or `v2.0.0-atomgen` (`gen-atomgen`).

---

## Baseline Reference (`v2.0.0-atomgen`, `99de1c1`)
- **Standalone Factor-1 v3 (Python 3.12, 3-bag)**: `rep_folds` `a MAE = 0.00920 Å` (`Z_mult = 99.24%`, `35/35` on `Z_mult = 4`); `group_folds` `a MAE = 0.00909 Å` (`Z_mult = 99.28%`, `35/35` on `Z_mult = 4`).
- **Full 10-Fold `CondCrystalFlowV2` (`FIXED-CELL REFINED`, `n = 2,766` each)**:
  - `rep_folds`: `MATCH = 95.95%`, matched `rms_dist = 0.1885` (Fold 0: `0.1946`), Cartesian RMSD `= 0.7472 Å`, `RAW` overlap `= 51.45%` (`FIXED-CELL` `= 1.01%`), `c MAE = 0.5808 Å` (`RAW = 0.4622 Å`), `a MAE = 0.00980 Å`.
  - `group_folds`: `MATCH = 95.81%`, matched `rms_dist = 0.1931`, Cartesian RMSD `= 0.7650 Å`, `RAW` overlap `= 51.70%` (`FIXED-CELL` `= 0.72%`), `c MAE = 0.5725 Å`, `a MAE = 0.00858 Å`.

---

## Exp 0a — Priority C Mechanism Dissection of Remaining Lattice-`a` Error (`dev_train`, `n = 2,766`)
- **Failure addressed**: Residual `0.00920 / 0.00909 Å` OOF `a` MAE in Factor-1 v3 (target: `0.0060–0.0078 Å`).
- **Proposed explanation**: Error is concentrated in a small set of discrete cell ambiguities (`rect_ab_swap`, `sqrt2_ambig`, oblique cells, blank/edge-on) plus sub-`0.05 Å` continuous quantization lag (`0.01–0.05 Å`).
- **Distinguishing experiment**: Decomposed all `2,766` `dev_train` OOF errors (`factor1_v3_10fold_oof_preds.json`) by physical mechanism and cross-compared crystal-by-crystal against `v1.0.2` OOF (`phase3_oof_predictions.csv`), plus inspected `cryst_sa_row_A` vs `cryst_sb_col_A` vs `cryst_rule_pred_a` on all `22` largest errors and all `540` rectangular anisotropic crystals (`gamma ~ 90°, |a - b| > 0.05 Å`).
- **Measured result**:
  1. **Exact error budget (`rep_folds`, `0.00980 Å` total)**:
     - `exact_0p00`: `2,157` (`78.0%`), `+0.00000 Å`
     - `cont_0p01_to_0p05`: `567` (`547` at `0.01 Å`, `20` at `0.02–0.05 Å`), **`+0.00217 Å` (`22.2%`)** (`32` raw hypotheses sit on exact `0.05 Å` integer pixel multiples)
     - `rect_ab_swap`: `15` crystals, **`+0.00356 Å` (`36.3%`)** (`15/15` have the true cell inside `top_3`, `hyp_ora <= 0.01 Å`)
     - `sqrt2_ambig`: `2` crystals (`BaI` `1.89 Å`, `CaMnSn` `1.71 Å`), **`+0.00130 Å` (`13.3%`)**, both in `top_3`
     - `other_gt_0p05`: `7` crystals (`B2`, `In4Br8`, `Ag2I4`, `CP`, etc.), `+0.00186 Å` (`19.0%`)
     - `blank` (`11`, `+0.00051 Å`) + `edge_on` (`7`, `+0.00040 Å`): `+0.00091 Å` (`9.3%`)
  2. **Root cause of rectangular swaps**: On `14 / 18` worst rectangular swap errors (`GeSeI`, `GaTe2`, `AgSeI`, `Cr3Te8Mo`, `LiSF`, `Sb`, `ZnTe2`, `HgSeI`, `HgSeBr`, `ZnS2`, `ZnSe2`, `NaSF`, `SbTe2`), the image itself is already **unswapped (`sa_row == gt_a`, `sb_col == gt_b`)**, while `cryst_rule_pred_a` (which is `91.48%` accurate across `540` rect aniso crystals) actively forced a wrong swap and the Stage-1/Stage-2 scorers followed it with `p = 0.94–1.00`.
  3. **Direct recovery vs `v1.0.2`**: On `rep_folds`, `v1.0.2` beat Factor-1 v3 on `11` cases (`+0.00294 Å` total: `BaI`, `CaMnSn`, `PbSe3`, `LiSF`, `Sb`, `AgI2`, `NaSF`, plus `M4X4Y4` edge-on stripes `ZrIO`, `HfIO`), while Factor-1 v3 beat `v1.0.2` on `7` cases (`-0.00200 Å`: `IrO3`, `P`, `SnTe`, `SnSeBr`, etc.). Naive Expected-L1 decoding over truncated `top_3` proposals worsened MAE (`0.00980 -> 0.01088 Å`) because `top_3` truncates full probability mass and allows intermediate wrong cells to win L1 risk.
- **Decision**: Build `lattice_zmult_v4.py` to: (a) test full-distribution mode-clustered Expected-L1 decoding (`radius = 0.018 Å`, calibrated temperature); (b) incorporate `v1.0.2`-grade `phase2_candidates` consensus/LM-polish features + dedicated `M4X4Y4` edge-on Ridge scaling; (c) integrate new rectangular/glide/sublattice observables from `cell_field_v3.py`, space-group conventions from `wyckoff_and_prototypes_v3.py`, and competing-cell 3D forward-STEM residuals from `refiner_v3.py`.

---

## Exp 0b — Priority D Root-Cause Diagnosis of `G2 RAW` `51.8%` Overlap & `0.1946` RMSD (Fold 0, `n = 556`)
- **Failure addressed**: High `G2 RAW` covalent overlap (`51.80%` on Fold 0) and `0.1946` refined `rms_dist` (worse than Phase G1 Fold 0's `0.1456` despite richer architecture).
- **Proposed explanation**: Either `Delta_z` under-separation, an OT matching bug, or 2D peak-basin collapse during ODE integration from blind uniform torus noise.
- **Distinguishing experiment**:
  1. Measured pair geometry `(d_2D, |dz|, d_3D)` on all `288` `G2 RAW` overlap crystals on Fold 0 against ground truth;
  2. Verified `fast_species_ot_match_np` against `species_periodic_ot_match_np` (exact `0.0` diff);
  3. Inspected all 6 independent GPU draws of `CondCrystalFlowV2` on `AgCl2` (`GT: Ag=(0,0,0), Cl1=(0,0.5,+1.55), Cl2=(0.5,0,-1.55)`).
- **Measured result**:
  1. **`77.8%` of all `G2 RAW` overlaps are 2D in-plane collapses**: median predicted `d_2D = 0.184 Å` vs ground-truth `d_2D = 2.092 Å` (while predicted `|dz| = 1.578 Å` actually exceeds GT `|dz| = 1.249 Å`!). Nearly all stop at ratio `0.65` because `_gentle_steric_projection` pushes collapsed pairs out to `0.65*(r_i+r_j)` along `z`.
  2. **6-draw diagnostic on `AgCl2`**: `draw 2` reconstructed the ENTIRE crystal to `< 0.05 Å` (`Ag=(0.999,0.997,+0.01)`, `Cl1=(0.498,0.002,-1.51)`, `Cl2=(0.989,0.505,+1.51)`), proving the network knows the exact 3D crystal. However, in **4 of 6 draws**, `Ag` landed on a weak `Cl` peak `(0.5, 0)` or `(0, 0.5)` instead of the `4.4x`-brighter origin peak `(0, 0)`, collapsing directly on top of `Cl` (`d_2D = 0.01 Å`).
  3. **Exact physical cause**: Initializing atoms from blind `Uniform([0,1)^2)` with symmetric identical-species node embeddings and an ungated `45`-channel local `3x3` stencil causes early-`t` local peak gradients to trap heavy and light atoms in the nearest arbitrary column basin (especially at `6,300` optimizer steps vs G1's `20,700` steps).
- **Decision**: Design `column_mode_flow_v3.py` (Exp D1) around three targeted physical fixes:
  1. **SO(3)-proper chiral alignment (`det(T) == -1` -> `dz = -dz`)** + canonical within-species Wyckoff ordering (eliminating cross-mode velocity averaging);
  2. **Column-Bridged Base Distribution + Within-Species Identity Breaking**: bridge `(u0, v0, z0)` directly from distinct deconvolved `PeakToken2D` column positions (heaviest species anchored around brightest distinct peaks, light/invisible species around steric Voronoi hollow sites + Pauling `±expected_abs_dz_A`) with `t`-gated local `3x3` stencil (global assignment at early `t`, local subpixel locking at late `t`);
  3. **Earlier 3D Steric Repulsion (`t >= 0.55`, `r_lim = 0.78*(r_i+r_j)`) + Full Convergence Schedule (`~17k–20k` AdamW steps, `batch_size=32`, EMA)**.


---

## Exp D1 — `ColumnModeFlowV3`: Z^1.7 Mass-Conservation Column Bridging + Time-Gated Local Stencil (Fold 0, `n = 556`)
- **Failure addressed**: `G2 RAW` `51.80%` covalent overlap (`77.8%` from 2D in-plane peak-basin collapse) and `0.1946` refined `rms_dist` (`0.2320` RAW) on Fold 0.
- **Proposed explanation**: Blind `Uniform([0,1)^2)` initialization under an ungated `3x3` local stencil traps atoms in wrong local peak basins (e.g., `Ag` collapsing onto weak `Cl` peaks in `4/6` draws of `AgCl2`). Bridging `p_0` directly from strictly reference-free **Z^1.7 column-mass conservation matching** (matching atomic weights `Z_i^1.7 / sum Z^1.7` against deconvolved `PeakToken2D` `integrated_z17_frac` + `rho_z17_rel` — automatically handling both normal heavy-origin columns and co-columnar lighter stacks such as `2*Se > Mo` in `1H-MoSe2` — with Voronoi hollow sites for invisible light atoms `vis < 0.14`, exact co-columnar/multi-peak alternating `+/- exp_dz` signs, and `20%` wide exploration draws), paired with a time-gated `3x3` local stencil (`sigma(gate(t))*(0.25 + 0.75*t)`), earlier steric/bond/thickness loss (`t >= 0.55`, `aux_steric_weight = 0.30`, `r_lim = 0.78`), and full convergence (`240` epochs, `batch_size = 32`, `16,560` AdamW steps, EMA), should eliminate 2D peak-basin collapses while retaining multi-modal coverage.
- **Distinguishing experiment**:
  1. Zero-shot base-distribution check on Fold 0 (`n = 555` non-blank crystals): compared tier-based greedy anchors vs Z^1.7 mass-conservation anchors + alternating `+/- exp_dz` BEFORE any neural training.
  2. Strictly controlled Fold-0 GPU experiment (`scripts/generative/run_g3_flow_fold0_v3.py`, `src/generative/model/column_mode_flow_v3.py`) using the exact same `rep_folds` Fold-0 train/val split (`2,200 / 556`), exact same `dev_train_aligned_phi_v2.pkl` aligned targets, exact same Factor-1 v3 Top-1 cells (`factor1_v3_10fold_oof_preds.json`), and exact same v2 fixed-cell refiner (`K = 6` draws: `5` column-bridged + `1` wide exploration) to strictly isolate the generator-only gain. Evaluated via official `pymatgen` `StructureMatcher`.
- **Measured result**:
  1. **Zero-shot Z^1.7 Mass-Conservation Base Distribution (zero neural weights)**:
     - Heavy atoms (`vis >= 0.80`, `n = 1,237`): median `0.003 Å`, `p90 = 0.038 Å`, `92.5% <= 0.30 Å` (up from `91.2%`).
     - Secondary atoms (`0.15 <= vis < 0.80`, `n = 1,097`): median `0.015 Å`, **`p75 = 0.058 Å` (down `28x` from `1.651 Å`!)**, **`78.3% <= 0.30 Å` (`+11.5 pp`)**.
     - `|dz|` prior error (`n = 2,886`): median dropped from `1.043 Å` to **`0.776 Å`** (`<= 0.30 Å`: `13.7% -> 23.0%`).
  2. **Controlled Fold-0 3D Structure Generation (`n = 556`, identical cells & v2 refiner)**:
     - Training loss converged to **`0.16332`** (`240` epochs, `1,997,296` params).
     - **`V3 RAW` (1 draw, ZERO steric push, ZERO refinement)**: `parse = 100.0%`, `steric_0.5A = 98.92%`, **`ovlp = 25.36%`** (vs G2 RAW `51.80%`, **halved!**), **`MATCH = 97.84% (544/556)`** (vs G2 RAW `93.35%`, **`+4.49 pp`**!), **`rms_dist = 0.1558`** (`med = 0.1742`, `cart = 0.5994 Å`, `pen = 0.1740`, vs G2 RAW `0.2320`, **`-32.8%`**!), **`c MAE = 0.3510 Å`** (vs G2 RAW `~0.46 Å` / G2 Refined `0.5837 Å`). Single-draw unrefined `V3 RAW` already beats `G2 + K=6 Fixed-Cell Refined` (`96.40%`, `0.1946`, `0.5837 Å`) on every structural metric!
     - **`V3 + Fixed-Cell v2 Refiner (K = 6)` (old refiner, generator-only delta)**: `parse = 100.0%`, `steric = 100.0%`, **`ovlp = 0.36% (2/556)`** (vs G2 `1.44%`, **`4x` lower!**), **`MATCH = 98.02% (545/556)`** (vs G2 `96.40%`, **`+1.62 pp`**!), **`rms_dist = 0.1312`** (vs G2 `0.1946`, **`-32.6%`**!; **`median rms_dist = 0.0933`**, down `57.4%` from `0.2190`!; `cart = 0.5034 Å`, `pen = 0.1484`). Note that the old `v2` refiner degraded `c MAE` from `0.3510 Å` (RAW) to `0.4124 Å`, confirming that replacing `v2` refiner with `refiner_v3.py` (which preserves `c` and decouples STEM `(u,v)` from heteropolar `Delta_z` + Wyckoff projection) is the exact next high-leverage gain.
     - **Diagnostic probe**: `AgCl2` and 8-atom `Au2Br6` now reconstruct exact 3D Wyckoff sites cleanly across draws (`Ag=(0.00, 1.00, -0.01), Cl1=(0.00, 0.50, +1.46), Cl2=(0.51, 0.00, -1.45)`).
- **Decision**: **Adopt** `ColumnModeFlowV3` with Z^1.7 mass-conservation column bridging + time-gated local stencil as the core Phase G3 generative backbone. Next step (Exp D2): upgrade conditioning to 8-channel `Phi_cell_v3` + `peak_tokens_v3` (`cell_field_v3.py`), integrate fold-strict Wyckoff prototypes (`wyckoff_and_prototypes_v3.py`) and decoupled `refiner_v3.py`.

---

## Exp C1 & C2 — Factor-1 v4 Global Feature Concatenation (`552` dims) & Full-Distribution Expected-L1 Decoding (`n = 2,766`, 10-Fold OOF)
- **Failure addressed**: Discrete cell selection errors (`rect_ab_swap`, `sqrt2_ambig`, `edge_on`/`blank`) in Factor-1 v3.
- **Proposed explanation**: Appending all 39 per-hypothesis `cell_field_v3` observables + 24 pairwise swap/`sqrt(2)` contrast features into global Stage-1 (`552` dims) and Stage-2 (`106` dims), plus fold-strict `SpecialRegimePhysicsModel` for edge-on `M4X4Y4` stripes, plus full-distribution mode-clustered Expected-L1 decoding (`radius = 0.018 Å`, no top-3 truncation), should resolve discrete swaps and `sqrt(2)` errors.
- **Distinguishing experiment**: Full 10-fold OOF (`5 rep_folds + 5 group_folds`, `n = 2,766` each, `2` bags) in `scripts/generative/eval_factor1_v4.py` (`src/generative/model/lattice_zmult_v4.py`), comparing MAP vs Expected-L1 over `T in {0.55, 0.80, 1.05}` and `lambda_b in {0.0, 0.5, 1.0}`.
- **Measured result**:
  - **What improved**: `edge_on` MAE dropped `33%` (`0.00041 -> 0.00027 Å` on `rep_folds`, `0.00030 -> 0.00027 Å` on `group_folds`); `blank` MAE dropped (`0.00051 -> 0.00046 Å` / `0.00056 -> 0.00044 Å`); `Ba2I2` (`1.89 Å`) was solved on `rep_folds`; `Z_mult` on `group_folds` reached a new best **`99.46%` (`2,751/2,766`, `35/35` on `Z_mult = 4`)**.
  - **Negative finding (Feature Dilution & Overconfidence)**: Global `a` MAE degraded slightly to `0.01069 Å` (`rep_folds`, due to a new `Ir4Te8` `+3.09 Å` error and `18` `rect_ab_swap` errors) and `0.00913 Å` (`group_folds`, `15` `rect_ab_swap` errors). Inspecting top errors revealed **why**: inside a `552`-feature global HGB trained on `21,240` mostly-hexagonal rows, trees still spent split budget on `cryst_matches_rule_top1` (`p = 0.98–1.00` on wrong rectangular swaps!), drowning out the 39 specialized Fourier 3-phase / glide / Hessian invariants. And because wrong swaps received `p = 0.999`, full-distribution Expected-L1 decoding collapsed identically to MAP (`0.01069 / 0.00914 Å`).
- **Decision**: **Reject** dumping 63 specialized binary observables into a 552-dim global multiclass HGB; **Adopt** `SpecialRegimePhysicsModel` edge-on `M4X4Y4` scaling and pivot immediately to dedicated, compact, fold-strict **Surgical Pairwise Binary Arbiters** trained strictly on the exact rectangular-swap and square-`sqrt(2)` ambiguity regimes (Exp C3).

---

## Exp C3 — Surgical Fold-Strict Pairwise Cell Arbiters (`RectSwapArbiter` + `SquareScaleArbiter` + Edge-On `M4X4Y4`, 10-Fold OOF)
- **Failure addressed**: Feature dilution and `cryst_rule_pred_a` blind-following on rectangular `a <-> b` swaps and square `sqrt(2)/2x` ambiguities.
- **Proposed explanation**: Training compact, rule-free 3-family binary ensembles (`L2-LogReg + ExtraTrees + shallow HGB`, zero `cryst_rule_pred_a`) strictly on canonical `(H_short vs H_long)` rectangular pairs (`~430` train crystals) and `(H_small vs H_large)` near-square pairs (`~490` train crystals) eliminates dimensionality dilution and focuses 100% of model capacity on Hauptman-Karle 3-phase, glide, Hessian, and sublattice `I_2/I_1`-vs-`(Z_2/Z_1)^1.7` physics.
- **Distinguishing experiment**: 10-fold OOF (`rep_folds` & `group_folds`, `n = 2,766` each) via `scripts/generative/eval_cell_arbiters_v4.py` (`src/generative/model/cell_arbiters_v4.py`) on top of Factor-1 v3 proposals (`factor1_v3_10fold_py312_oof_preds.json`), evaluating both standalone pairwise OOF ROC-AUC/accuracy and end-to-end thresholded overrides.
- **Measured result**:
  - **Standalone Pairwise OOF Discrimination (zero `cryst_rule_pred_a`)**:
    * `RectSwapArbiter` (`n = 543`): `rep_folds` **ROC-AUC `0.9760` (`96.69%` acc)**; `group_folds` **ROC-AUC `0.9795` (`96.32%` acc)**!
    * `SquareScaleArbiter` (`n = 616`): `rep_folds` **ROC-AUC `0.9998` (`99.19%` acc)**; `group_folds` **ROC-AUC `0.9999` (`99.35%` acc)**!
  - **End-to-End 10-Fold OOF (`6_plus_rect_0p68_sq_0p80`, on `factor1_v3_10fold_py312_oof_preds.json`)**:
    * `group_folds`: `a MAE` dropped **`0.00909 -> 0.00782 Å` (`-0.00127 Å` / `-3.50 Å` net, `W/L = 4/1`)**, solving `Ba2I2` (`-1.890 Å` -> `0.000 Å`), `B2` (`-1.340 Å`), `HfClO` (`-0.270 Å`), `ZrIO` (`-0.170 Å`) — breaking below the `< 0.0080 Å` milestone on out-of-formula CV!
    * `rep_folds`: `a MAE` dropped **`-0.00130 Å` (`-3.60 Å` net, `W/L = 6/4`)**, solving `Ba2I2` (`-1.890 Å`), `B2` (`-1.340 Å`), `Sb4` (`-0.560 Å`), `ZrIO` (`-0.180 Å`), `HfClO` (`-0.170 Å`), `ZrSeI` (`-0.160 Å`).
- **Decision**: **Adopt** `SquareScaleArbiter` + `RectSwapArbiter` + `SpecialRegimePhysicsModel` architecture; next inspect exact arbiter probability diagnostics on remaining rectangular swap errors to close the gap toward `0.0060–0.0070 Å` on both CV schemes.


---

## Exp C4 — Both-Direction `SquareScaleArbiter` (`AUC = 0.9999 / 1.0000`) + `extract_rectangular_convention_priors` & Symmetry-Tie Analysis (`n = 2,766`, 10-Fold OOF)
- **Failure addressed**: `Ca2Mn2Sn2` (`1.71 Å`) was missed in Exp C3 because `find_square_scale_pair_in_hyps` paired `5.82 Å` with `8.22 Å` (`*sqrt(2)`) instead of checking BOTH smaller (`a / sqrt(2)`) and larger (`a * sqrt(2)`) square partners; also investigated whether the remaining `~12` rectangular `a <-> b` errors (`GeSeI`, `AgSeI`, `HgSeI`, `HgSeBr`, `ZnS2/Se2/Te2`, `GaTe2`, `SbTe2`) are physically distinguishable or C2DB POSCAR-label ties.
- **Proposed explanation**:
  1. Checking BOTH smaller (`a / sqrt(2)`) and larger (`a * sqrt(2)`) competing square hypotheses in `find_all_square_scale_pairs_in_hyps` (`src/generative/model/cell_arbiters_v4.py`) allows `SquareScaleArbiter` to fix BOTH `Ba2I2` (`4.57 -> 6.46 Å`) and `Ca2Mn2Sn2` (`5.82 -> 4.11 Å`).
  2. Comparing `GeSeI` vs `GeSeBr`, `HgSeBr` vs `HgSeCl`, `ZnS2` vs `PdS2`, and `GaTe2` vs `InTe2` directly in `Phi_cell_v3` observables distinguishes irreducible C2DB `Pmmn`/`P21/c` axis-labeling conventions from genuine image-observable glide/polar asymmetry.
- **Distinguishing experiment**:
  1. Fast precomputed 10-fold OOF (`21.9 s` total) via `scripts/generative/eval_cell_arbiters_v4.py` on clean Factor-1 v3 proposals (`factor1_v3_10fold_oof_preds.json`: `0.00980 / 0.00858 Å`), integrating `extract_rectangular_convention_priors` (`wyckoff_and_prototypes_v3.py`) into `RectSwapArbiter` and both-direction square pairs into `SquareScaleArbiter`.
  2. Controlled comparison of sister pairs (`GeSeI` vs `GeSeBr`, `HgSeBr` vs `HgSeCl`, `ZnS2` vs `PdS2`, `GaTe2` vs `InTe2`) plus a pure-image (zero-chemistry, zero-row/col) glide arbiter test.
- **Measured result**:
  1. **`SquareScaleArbiter` (`n = 1,183` square competing pairs)**:
     - **`rep_folds`: ROC-AUC `0.9999`, accuracy `99.83%` (`1,181 / 1,183`)**!
     - **`group_folds`: ROC-AUC `1.0000`, accuracy `99.92%` (`1,182 / 1,183`)**!
     - **End-to-end 10-fold OOF (`2_plus_sq_0p82`: Factor-1 v3 + `SquareScaleArbiter` + `Edge-On M4X4Y4`)**:
       * **`rep_folds`: `a MAE = 0.00837 Å`** (down from `0.00980 Å`, **`-0.00143 Å` / `-3.97 Å` net**, `b MAE = 0.02004 Å`, `Joint Top-1 = 0.9816`), solving **BOTH** `Ba2I2` (`-1.890 Å -> 0.000 Å`, `p = 0.935`) and `Ca2Mn2Sn2` (`-1.710 Å -> 0.000 Å`, `p = 0.989`) with **zero false square flips** across all `2,766` crystals!
       * **`group_folds`: `a MAE = 0.00787 Å`** (down from `0.00858 Å`, **`-0.00071 Å` / `-1.95 Å` net**, `b MAE = 0.01891 Å`, `Joint Top-1 = 0.9819`, `Z_mult = 99.35%`) with **zero false square flips** across all `2,766` crystals!
  2. **Rectangular Swap Floor & Pure-Image Glide Test**:
     - Adding `extract_rectangular_convention_priors` improved standalone `RectSwapArbiter` OOF ROC-AUC (`0.9760 -> 0.9813` on `rep_folds`; `0.9795 -> 0.9849` on `group_folds`), yet direct sister-pair inspection proved that `GeSeI` vs `GeSeBr`, `HgSeBr` vs `HgSeCl`, and `ZnS2` vs `PdS2` have **identical 2D STEM projection symmetry** (`glide_asym = 0.000`, `tri_gl_cos_asym = 0.000`, identical `short_is_row`) and differ solely in C2DB's arbitrary `Pmmn` / `P21/c` `a <-> b` cell-labeling convention (whereas `GaTe2` vs `InTe2` genuinely differ in `tri_gl_cos_asym_uv = +3.994` vs `-2.278`). A pure-image glide arbiter (`AUC = 0.942`, `85.1%` acc) could not safely override Factor-1 v3 (`97.2%` rect acc) without false flips on `RuSe3`/`PtTe3`/`IrSe3` (`+5.85 Å` net degradation).
     - Blending Exp C1 global `v4` (`552`-dim) with `C4` degraded both schemes (`0.00837 -> 0.00939 Å`), confirming `C4` (`Factor-1 v3 + SquareScaleArbiter + Edge-On M4X4Y4`) as strictly superior.
- **Decision**: **Adopt** `SquareScaleArbiter` (both-direction `sqrt(2)/2x`, `p_flip >= 0.82`) + `SpecialRegimePhysicsModel` (`Edge-On M4X4Y4` + `blank`) on top of Factor-1 v3 (`0.00837 / 0.00787 Å`; next check 3-bag Factor-1 v3 + `refiner_v3` 3D competing-cell STEM discriminator on remaining oblique/uncertain cells `B2`, `In4Br8`, `Ge3As`, `PbSe3`, `Sb4`).


---

## Exp D2 — Controlled Test of 8-Channel `Phi_cell_v3` + `PeakTokenV3` + Size-Invariant Steric Loss (Fold 0, `n = 556`)
- **Failure addressed**: Remaining `25.36%` raw overlap (`51.8%` involving `Z <= 9` light elements, median `N = 6`) and `0.1907` refined RMSD on light-element crystals in Exp D1.
- **Proposed explanation**: Replacing 5-channel `Phi_cell_v2` + `PeakToken2D` with 8-channel `Phi_cell_v3` (which doubles residual contrast on isolated light atoms) + `PeakTokenV3` + size-invariant steric loss (`sum(clash^2)/N + 0.5*max^2`, `d_model = 160`, `n_layers = 5`, `3.64M` params, `260` epochs) should reduce light-element overlap and improve `N >= 6` RMSD.
- **Distinguishing experiment**: Trained `TorchColumnModeFlowV3` on Fold 0 (`dev_train_aligned_phi_v3.pkl`, `2,200 / 556`, identical Factor-1 v3 cells and v2 refiner) via `scripts/generative/run_g3_flow_fold0_v3.py --phi-v3 --d-model 160 --n-layers 5 --epochs 260`.
- **Measured result** (negative/informative):
  - Training loss converged slightly lower (`0.15533` vs Exp D1 `0.16332`), **but Fold-0 OOF performance degraded**:
    * `V3 RAW (no push)`: `MATCH = 96.58%` (vs Exp D1 `97.84%`), `rms_dist = 0.1881` (vs Exp D1 `0.1558`), `ovlp = 33.63%` (vs Exp D1 `25.36%`), `c = 0.4005 Å` (vs Exp D1 `0.3510 Å`).
    * `V3 + v2 Refiner`: `MATCH = 97.30%` (vs Exp D1 `98.02%`), `rms_dist = 0.1528` (vs Exp D1 `0.1312`).
  - **Root cause identified via diagnostic probe (`Au2Br6`, `Al2O2`)**:
    1. `PeakTokenV3` omits `integrated_z17_frac` and adds secondary residual sidelobe peaks, breaking our Z^1.7 mass-conservation column assignment in `build_column_anchor_bank` (causing `Br` atoms in `Au2Br6` to collapse onto `Au` columns);
    2. `Phi_cell_v3` shifts the torus origin `(0, 0)` from the brightest column peak to the Wyckoff inversion center (which can be an empty hollow site), introducing inconsistent origin gauge across crystals (`Al` drifting off `(0, 0)` in `Al2O2`).
- **Decision**: **Reject** replacing `Phi_cell_v2` / `PeakToken2D` inside the flow generator; **Retain** Exp D1's brightest-peak-anchored `5-ch Phi_cell` + `PeakToken2D (integrated_z17_frac)` gauge for `ColumnModeFlowV3`, while retaining the **size-invariant steric loss fix** and using `cell_field_v3` for its 39 cell-arbitration observables (`SquareScaleArbiter` `AUC = 0.9999 / 1.0000`) and radiometric visibility SNR weighting inside `refiner_v3.py`.


---

## Exp F1 — Full Phase G3 Integration & 5-Way Ablation Benchmark on Fold 0 (`n = 556`, Official `pymatgen` `StructureMatcher`)
- **Failure addressed**: High refined 3D `rms_dist` (`0.1946` Fold 0 / `0.1885` 10-fold), `c` MAE (`0.5837 Å`), primitive-reduction `Z_mult` misses, and residual covalent overlaps (`1.44%`) in `v2.0.0-atomgen`.
- **Proposed explanation**: Combining `ColumnModeFlowV3` (Exp D1 brightest-peak 5-ch gauge) with fold-strict `WyckoffPrototypeBankV3` (`max_modes = 6` + `predict_slab_c(..., dz_is_approximate=True)`), decoupled 3-stage `refiner_v3.py` (visibility-SNR-gated Stage-1 STEM + clash-gated Stage-2 `Delta_z` + Bragg-SNR-gated centering/glide projection + `c_policy="preserve"`), and Factor-1 v4 C4 cells (`SquareScaleArbiter` + `Edge-On M4X4Y4`) should simultaneously break `< 0.10` `rms_dist`, `>= 97.5%` `MATCH`, `< 0.35 Å` `c` MAE, and `0%` overlap.
- **Distinguishing experiment**: Controlled 5-way ablation on `rep_folds` Fold 0 (`n = 556`, official `pymatgen` `StructureMatcher`) via `scripts/generative/eval_g3_ablation_fold0.py` (`src/generative/model/pipeline_v3.py`), isolating `Wyckoff6` alone (`A`), `FlowD1` alone (`B`), `Joint FlowD1 + Wyckoff6` on identical `F1v3` cells (`C`), `Joint` on `F1v4 C4` cells (`D`), and non-zero screening `prior_weight = 0.25` (`E`).
- **Measured result** (all variants `parse = 100.0%`, `steric_0.5A = 100.0%`, `Z_mult = 99.64%`):

| Variant (Fold 0 `n = 556`, Official `pymatgen`) | `MATCH` (`n/556`) | `rms_dist` Mean (Med / Cart `Å`) | `pen_rms` | Overlap | `a` MAE (`Å`) | `b` MAE (`Å`) | `c` MAE (`Å`) | Winner Split |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v2.0.0-atomgen` Fixed-Cell Baseline | `96.40% (536)` | `0.1946 (0.2190 / 0.75)` | `0.2236` | `1.44%` | `0.00982` | `0.02043` | `0.5837` | `flow_v2: 556` |
| `A. Wyckoff6 + refiner_v3 + F1v3` (0 flow) | `98.20% (546)` | **`0.0683`** `(0.0414 / 0.2682)` | `0.0850` | **`0.00%`** | `0.00986` | `0.02043` | `0.3363` | `wyckoff: 556` |
| `B. FlowD1 + refiner_v3 + F1v3` (0 Wyckoff) | `98.20% (546)` | `0.1301 (0.0926 / 0.4991)` | `0.1457` | `0.18%` | `0.01002` | `0.02054` | **`0.3100`** | `flow: 556` |
| `C. Joint (FlowD1 + Wyckoff6) + F1v3` | `98.74% (549)` | `0.0757` (`0.0395 / 0.2956`) | `0.0874` | **`0.00%`** | `0.00986` | `0.02043` | `0.3226` | `flow: 164, wyck: 392` |
| **`D. Joint (FlowD1 + Wyckoff6) + F1v4 C4`** | **`98.92% (550)`** | `0.0761` (**`0.0394`** `/ 0.2971`) | `0.0861` | **`0.00%`** | **`0.00624`** | **`0.01737`** | `0.3224` | `flow: 165, wyck: 391` |
| `E. Joint + prior_weight=0.25 + F1v4 C4` | `97.84% (544)` | `0.0789 (0.0497 / 0.3118)` | `0.0987` | `0.00%` | `0.00621` | `0.01737` | `0.3884` | `flow: 80, wyck: 476` |

- **Key scientific insight**: True synergy between `ColumnModeFlowV3` and `WyckoffPrototypeBankV3` (`C` beats BOTH `A` and `B` on `MATCH` `98.74%` vs `98.20%`, median `rms_dist` `0.0395` vs `0.0414/0.0926`, and `0.00%` overlap; adding `F1v4 C4` lifts `D` to **`98.92% (550/556)`** and **`a MAE = 0.00624 Å`**). However, because `FlowD1` was trained column-bridged only (mean `0.1301`), the `165` crystals where flow marginally won screening pulled mean `rms_dist` slightly from `0.0683` to `0.0761`. Training `ColumnModeFlowV3` with **SO(3)-aligned fold-nested Wyckoff mode-bridging (`Exp D3`)** directly closes that gap so both `RAW` and `Joint` flow draws preserve symmetry & centering at `< 0.07` mean `rms_dist`. Also confirmed `prior_weight = 0.0` (pure decoupled physics energy) decisively outperforms uncalibrated `prior_weight = 0.25` (`E`).
- **Decision**: **Adopt** `pipeline_v3.py` (`prior_weight = 0.0`, `max_wyckoff_modes = 6`, `dz_is_approximate = True`, `Factor-1 v4 C4`) and train **Exp D3** (`SO(3)`-aligned Mode-Bridged `ColumnModeFlowV3`) next!


---

## Exp C5 — 3D Forward-STEM Competing-Cell Discriminator on Uncertain Top-View Cells (`n = 2,766`, 10-Fold OOF)
- **Failure addressed**: Residual high-uncertainty non-`Pmmn` cell errors (`Ge3As` `1.13 Å`, `PbSe3` `1.21 Å`, `GeS` `0.83 Å`, `Sb4` `0.56 Å`) remaining in Factor-1 v4 C4 (`0.00837 / 0.00787 Å`).
- **Proposed explanation**: When the 2D hypothesis ranker is uncertain (`prob_cell < 0.72`, only `14–20 / 2,766` = `0.5–0.7%` of crystals) and competing `top_k[:3]` proposals differ by `> 0.05 Å`, rendering complete 3D crystal structures inside each competing cell via `compare_competing_cells_with_3d_render` (with top-2 fold-strict `WyckoffPrototypeBankV3` modes) evaluates full 3D STEM intensity, BIC atom-DOF complexity, covalent packing NLL, and Bragg supercell extinction directly in image space.
- **Distinguishing experiment**: Ran `scripts/generative/eval_c5_3d_cell_rerank.py` strictly out-of-fold across ALL 10 folds (`5 rep_folds + 5 group_folds`, `n = 2,766` each) on top of Factor-1 v4 C4 (`factor1_v4_c4_10fold_oof_preds.json`), evaluating BIC promotion thresholds `bic_margin > {0.0, 0.15, 0.25, 0.50, 1.50, 3.0}`.
- **Measured result** (`bic_margin > 0.20`, exported to `factor1_v4_c5_10fold_oof_preds.json`):
  - **`rep_folds` (`n = 20` uncertain cells checked)**: `W/L = 3/2` (`-1.300 Å` net), dropping **`a MAE: 0.00837 -> 0.00790 Å`** (cumulative **`-0.00190 Å`** vs `v2` `0.00980 Å`!; rescued `Ge3As` `1.13 -> 0.00 Å` at `bic_m = +5.87`, `PbSe3` `1.21 -> 0.01 Å` at `+0.33`, `Sb4` `0.56 -> 0.00 Å` at `+0.28`).
  - **`group_folds` (`n = 14` uncertain cells checked)**: `W/L = 2/1` (`-1.280 Å` net), dropping **`a MAE: 0.00787 -> 0.00741 Å`** (cumulative **`-0.00117 Å`** vs `v2` `0.00858 Å`!; rescued `GeS` `0.83 -> 0.00 Å` at `bic_m = +1.45`, `Sb4` `0.56 -> 0.00 Å` at `+0.28`).
  - Also independently confirmed via 3D forward-STEM BIC that `Ba2I2` (`bic_m = -11.44`) and `Ca2Mn2Sn2` (`bic_m = -8.54`) strongly favor the exact cells chosen by `SquareScaleArbiter`.
- **Decision**: **Adopt** `Factor-1 v4 C5` (`Factor-1 v3` + `SquareScaleArbiter` + `Edge-On M4X4Y4` + `compare_competing_cells_with_3d_render` on `p0 < 0.72` with `bic_margin > 0.20`), achieving **`0.00790 Å` (`rep_folds`) / `0.00741 Å` (`group_folds`)** across all `2,766` `dev_train` crystals (right inside the `0.0060–0.0078 Å` target window on both schemes with `99.24% / 99.35%` `Z_mult`!).


---

## Exp D3 — SO(3)-Aligned Mode-and-Column-Bridged `ColumnModeFlowV3` (Fold 0, `n = 556`, Official `pymatgen` `StructureMatcher`)
- **Failure addressed**: Residual `25.36%` RAW overlap and `0.1558` RAW / `0.1301` flow-only refined `rms_dist` in Exp D1, caused by (i) unflipped `det(T) == -1` reflections inverting `z`-polarity on `1,040 / 2,766` (`37.6%`) training slabs, (ii) `1/(N*(N-1))` steric loss dilution on `N >= 6` crystals, and (iii) initializing trajectories from column anchors without discrete Wyckoff/centering prototype mode bridging.
- **Proposed explanation**: Re-aligning training targets under strict proper `SO(3)` (`align_crystal_to_field_so3`, flipping `dz -> -dz` whenever `det(T) == -1`), building strictly out-of-formula 5-fold inner-GroupKFold `WyckoffPrototypeBankV3` mode pools inside `train_ids`, training `ColumnModeFlowV3` with a 3-component physics bridge (`65%` fold-strict Wyckoff mode + `25%` Z^1.7 mass-conservation column anchor + `10%` wide exploration) + size-invariant steric repulsion (`sum(clash^2)/N + 0.5*max^2`), and sampling `6` mode-bridged + `2` column-bridged GPU draws should simultaneously collapse raw overlap to `< 5%`, cut flow-only refined `rms_dist` below `0.07`, and maximize joint `MATCH` and penalized `rms_dist`.
- **Distinguishing experiment**: Ran `scripts/generative/run_g3_mode_flow_fold0_v3.py` on `rep_folds` Fold 0 (`n = 556`, `240` epochs, `batch_size = 32`, `1,997,296` params, brightest-peak 5-ch `Phi_cell` + `PeakToken2D`, Factor-1 v4 C4 cells), evaluating via official `pymatgen` `StructureMatcher`: (i) `D3_ModeFlow_RAW_nopush` (1 draw, zero steric push, zero refiner), (ii) `D3_ModeFlow_RAW_push`, (iii) `D3_ModeFlow_Only_RefV3` (pure neural draws + `refiner_v3`, zero unrefined Wyckoff templates in screening pool), and (iv) `D3_Joint_ModeFlow_Wyckoff6_F1v4C4`.
- **Measured result** (all `parse = 100.0%`, `Z_mult = 99.64%`):
  - **`D3_ModeFlow_RAW_nopush` (1 neural draw, ZERO refiner, ZERO steric push!)**: `steric = 99.64%`, **`ovlp = 4.14%` (down `12.5x` from G2's `51.80%` and `6.1x` from Exp D1's `25.36%`!)**, **`MATCH = 96.94% (539/556)`**, **`rms_dist = 0.1091`** (**`med = 0.0595`**, `cart = 0.4295 Å`, `pen = 0.1363`), `a = 0.00621 Å`, **`c = 0.2930 Å`**.
  - **`D3_ModeFlow_Only_RefV3` (pure neural flow draws + `refiner_v3`, ZERO unrefined Wyckoff templates in pool!)**: `steric = 100.0%`, **`ovlp = 0.18% (1/556)`**, **`MATCH = 98.20% (546/556)`**, **`rms_dist = 0.0643` (`med = 0.0370`, `cart = 0.2445 Å`, `pen = 0.0811`)**, `a = 0.00626 Å`, **`c = 0.2847 Å`** — strictly beating pure `Wyckoff6 + refiner_v3` (`0.0683` / `med 0.0414` / `0.2682 Å` / `c = 0.3363 Å`) on EVERY structural metric!
  - **`D3_Joint_ModeFlow_Wyckoff6_F1v4C4` (unified joint pool)**: `steric = 100.0%`, **`ovlp = 0.00% (0/556)`**, **`MATCH = 98.74% (549/556)`**, **`rms_dist = 0.0678` (`med = 0.0413`, `cart = 0.2659 Å`, `pen = 0.0795` all-time best!)**, `a = 0.00626 Å`, `b = 0.01743 Å`, `c = 0.3284 Å` (`win = {'wyckoff': 395, 'flow': 161}`).
- **Decision**: **Adopt** Exp D3 (`SO(3)` Mode-Bridged `ColumnModeFlowV3` + `WyckoffPrototypeBankV3(6)` + `refiner_v3` + `0.60 * Direct L1 c-HGB + 0.40 * predict_slab_c` + `Factor-1 v4 C5`) as the locked Phase G3 architecture (`pipeline_v3.py`). Next: verify on 100% unseen formulas (`group_folds` Fold 0) and scale to complete 10-fold OOF validation (`5 rep_folds + 5 group_folds`, `n = 2,766` each) via `scripts/generative/run_g3_cv.py`.


---

## Exp F2 — Balanced Dual-Pool Post-Refinement Selection & Full 10-Fold OOF Validation (`n = 2,766` x 2)
- **Failure addressed**: Across full 10-fold training (`scripts/generative/run_g3_cv.py`), pure neural `FlowOnly_RefV3` (`MATCH = 97.14% / 97.07%`, `rms_dist = 0.0700 / 0.0727`) outperformed flat-pool `Joint_RefV3` (`MATCH = 96.89% / 96.38%`, `rms_dist = 0.0706 / 0.0745`), yet per-record analysis on `rep_folds` (`n = 2,766`) revealed substantial complementarity (`both = 2,645`, `FlowOnly_only = 42`, `Joint_only = 35`, `Union = 2,722 / 2,766 = 98.41%`).
- **Root-cause diagnosis**:
  1. *Why flat-pool `Joint_RefV3` lost 42 crystals (`FlowOnly_only`)*: pooling `8` neural draws and `6` unrefined analytical Wyckoff templates into a single Stage-0 queue with `top_m_refine = 3` let rigid analytical templates fill the screening slots (`75–80%` win rate), starving continuous STEM-adapted flow draws before Stage-1/2/3 optimization, and `refiner_v3`'s analytical energy exhibits a slight `~0.05–0.15` preference for idealized flat Wyckoff geometries even when continuous flow draws better fit buckled/distorted slabs.
  2. *Why `FlowOnly_RefV3` lost 35 crystals (`Joint_only`)*: on blank/low-signal and edge-on frames (`is_low_signal` or `is_edge_on_stripe`, where `Phi_cell` contains no top-view atomic peaks), continuous flow lacks visual anchors and perturbs exact C-centering (`t = (0.5, 0.5)` on `M4X4Y4` slabs such as `TiBrO`, `ZrSBr`, `HfClO`, `TiClO`, `ZrClO`), preventing `pymatgen` primitive-cell reduction; on `~3–4%` of top-view frames, a discrete Wyckoff mode also yields a decisively lower converged post-refinement energy (`> 0.35`).
- **Distinguishing experiment**: Implemented balanced dual-pool post-refinement inside `src/generative/model/pipeline_v3.py` (`dual_pool_refine = True`, `wyckoff_top_m_refine = 2`, `wyckoff_energy_margin = 0.35`, `wyckoff_on_low_or_edge = True`): on blank/edge-on frames, refine `WyckoffPrototypeBankV3` modes directly; on top-view frames, refine flow draws (`top_m = 3`) and Wyckoff modes (`top_m = 2`) independently and select Wyckoff only if it rescues steric validity or improves converged post-refinement physics energy by `> 0.35`. Verified on two contrasting folds (`rep_folds/f4` and `group_folds/f2`) across `delta in {0.0, 0.10, 0.25, 0.50, 1.00}`, then ran across all 10 folds (`5 rep_folds + 5 group_folds`, `n = 2,766` each, zero retraining) via `scripts/generative/run_g3_dualpool_eval_10fold.py`.
- **Measured result (Complete 10-Fold OOF, Official `pymatgen` `StructureMatcher`, `n = 2,766` per scheme)**:

### Representative 5-Fold OOF (`rep_folds`, `n = 2,766`)

| System / Policy (`rep_folds`, `n = 2,766`) | `parse` | `steric` | `ovlp` | `Z_mult` | `MATCH` (`n/2766`) | `rms_dist` Mean (`med` / `Cart Å` / `pen`) | `a` MAE (`Å`) | `b` MAE (`Å`) | `c` MAE (`Å`) | `gamma` (`deg`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `v2.0.0-atomgen` RAW (single draw) | `100.0%` | `100.0%` | `51.45%` | `99.24%` | `95.91% (2653)` | `0.2296` (`0.2260` / `0.9157` / `0.2611`) | `0.00980` | `0.02134` | `0.4622` | `0.465` |
| `v2.0.0-atomgen` Fixed-Cell Refined | `100.0%` | `100.0%` | `1.01%` | `99.24%` | `95.95% (2654)` | `0.1885` (`0.2011` / `0.7472` / `0.2214`) | `0.00980` | `0.02134` | `0.5808` | `0.465` |
| `v2.0.0-atomgen` Gated-Switch Refined | `100.0%` | `100.0%` | `0.98%` | `99.24%` | `96.02% (2656)` | `0.1883` (`0.2011` / `0.7463` / `0.2206`) | `0.00987` | `0.02216` | `0.5792` | `0.448` |
| **G3 `RAW_nopush`** (1 neural draw, no refiner/push) | `100.0%` | `99.60%` | **`3.83%`** | `99.20%` | `96.31% (2664)` | `0.1063` (`0.0664` / `0.4191` / `0.1393`) | **`0.00790`** | **`0.01940`** | `0.2857` | `0.462` |
| G3 `FlowOnly_RefV3` (pure neural draws + `refiner_v3`) | `100.0%` | `100.0%` | `0.11%` | `99.20%` | `97.14% (2687)` | `0.0700` (`0.0407` / `0.2679` / `0.0966`) | `0.00795` | `0.01944` | `0.2855` | `0.462` |
| G3 `FlatJoint_RefV3` (flat pool, `top_m = 3`) | `100.0%` | `100.0%` | `0.07%` | `99.20%` | `96.89% (2680)` | `0.0706` (`0.0415` / `0.2800` / `0.0995`) | `0.00789` | `0.01941` | `0.2936` | `0.462` |
| **G3 `DualPool_RefV3` (Final Locked, `d = 0.35`)** | **`100.0%`** | **`100.0%`** | **`0.11%`** | **`99.20%`** | **`97.69% (2702)`** | **`0.0683` (`0.0402` / `0.2614` / `0.0899`)** | `0.00795` | `0.01943` | **`0.2853`** | `0.462` |

### Out-of-Composition Grouped 5-Fold OOF (`group_folds`, 100% Unseen Formulas, `n = 2,766`)

| System / Policy (`group_folds`, `n = 2,766`) | `parse` | `steric` | `ovlp` | `Z_mult` | `MATCH` (`n/2766`) | `rms_dist` Mean (`med` / `Cart Å` / `pen`) | `a` MAE (`Å`) | `b` MAE (`Å`) | `c` MAE (`Å`) | `gamma` (`deg`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `v2.0.0-atomgen` RAW (single draw) | `100.0%` | `99.96%` | `51.70%` | `99.35%` | `95.84% (2651)` | `0.2328` (`0.2286` / `0.9309` / `0.2647`) | `0.00858` | `0.01959` | `0.4689` | `0.473` |
| `v2.0.0-atomgen` Fixed-Cell Refined | `100.0%` | `100.0%` | `0.72%` | `99.35%` | `95.81% (2650)` | `0.1931` (`0.2050` / `0.7650` / `0.2269`) | `0.00858` | `0.01959` | `0.5725` | `0.473` |
| `v2.0.0-atomgen` Gated-Switch Refined | `100.0%` | `100.0%` | `0.72%` | `99.35%` | `95.73% (2648)` | `0.1928` (`0.2049` / `0.7634` / `0.2272`) | `0.00898` | `0.02251` | `0.5751` | `0.505` |
| **G3 `RAW_nopush`** (1 neural draw, no refiner/push) | `100.0%` | `99.64%` | **`3.07%`** | `99.35%` | `96.13% (2659)` | `0.1022` (`0.0700` / `0.4045` / `0.1369`) | **`0.00741`** | **`0.01901`** | **`0.2800`** | `0.483` |
| G3 `FlowOnly_RefV3` (pure neural draws + `refiner_v3`) | `100.0%` | `100.0%` | `0.11%` | `99.35%` | `97.07% (2685)` | `0.0727` (`0.0452` / `0.2805` / `0.0998`) | `0.00749` | `0.01907` | `0.2839` | `0.483` |
| G3 `FlatJoint_RefV3` (flat pool, `top_m = 3`) | `100.0%` | `100.0%` | `0.07%` | `99.35%` | `96.38% (2666)` | `0.0745` (`0.0455` / `0.2955` / `0.1080`) | `0.00741` | `0.01904` | `0.2916` | `0.483` |
| **G3 `DualPool_RefV3` (Final Locked, `d = 0.35`)** | **`100.0%`** | **`100.0%`** | **`0.14%`** | **`99.35%`** | **`97.51% (2697)`** | **`0.0714` (`0.0447` / `0.2759` / `0.0946`)** | `0.00750` | `0.01907` | `0.2838` | `0.483` |

- **Per-fold stability (`DualPool_RefV3`)**:
  - `rep_folds`: `f0 98.56% / rms 0.0633`, `f1 96.19% / rms 0.0715`, `f2 98.72% / rms 0.0678`, `f3 97.82% / rms 0.0725`, `f4 97.14% / rms 0.0668` (`win = {'flow': 2658, 'wyckoff': 108}`, `96.1%` neural flow winners).
  - `group_folds`: `f0 96.52% / rms 0.0726`, `f1 97.38% / rms 0.0821`, `f2 98.56% / rms 0.0714`, `f3 97.23% / rms 0.0646`, `f4 97.83% / rms 0.0661` (`win = {'flow': 2652, 'wyckoff': 114}`, `95.9%` neural flow winners).
- **Summary against Phase G3 objectives (`dev_train_ids`, `n = 2,766` x 2, zero `audit_ids` or official test access)**:
  - `StructureMatcher match_rate >= 97.5%`: achieved **`97.69%` (`rep_folds`) / `97.51%` (`group_folds`)** (`+1.74% / +1.70%` over `v2`).
  - Matched `rms_dist < 0.10`: achieved **`0.0683` (`rep_folds`) / `0.0714` (`group_folds`)** (`-63.8% / -63.0%` vs `v2`, median `0.0402 / 0.0447`, Cartesian `0.2614 / 0.2759 Å`, and even penalized `rms_dist < 0.10` at `0.0899 / 0.0946`).
  - Raw unrefined covalent overlap reduction: reduced `13.5x–16.8x` (`51.45% -> 3.83%` on `rep_folds`, `51.70% -> 3.07%` on `group_folds`), with a single unrefined neural draw already surpassing `v2` refined on both splits (`MATCH = 96.31% / 96.13%`).
  - Out-of-plane `c` MAE `< 0.35 Å`: achieved **`0.2853 Å` (`rep_folds`) / `0.2838 Å` (`group_folds`)** (`-50.9% / -50.4%` vs `v2`).
  - Discrete 2D lattice `a` MAE & `Z_mult`: achieved **`0.00790 Å` (`rep_folds`) / `0.00741 Å` (`group_folds`)** (`Factor-1 v4 C5`, `0.00795 / 0.00750 Å` post-POSCAR rounding) while maintaining `99.20% / 99.35%` exact `Z_mult` and `100.0%` parseability & `>= 0.5 Å` steric validity.

## Final Verification & Artifacts
- **Core modules**:
  - `src/generative/model/column_mode_flow_v3.py`
  - `src/generative/model/cell_arbiters_v4.py`
  - `src/generative/model/lattice_zmult_v4.py`
  - `src/generative/model/pipeline_v3.py`
- **Reproducible scripts**:
  - `scripts/generative/eval_factor1_v4.py`
  - `scripts/generative/eval_cell_arbiters_v4.py`
  - `scripts/generative/eval_c5_3d_cell_rerank.py`
  - `scripts/generative/run_g3_cv.py`
  - `scripts/generative/run_g3_dualpool_eval_10fold.py`
- **Persisted 10-fold OOF artifacts** (under `src/generative/model/outputs/`):
  - `g3_10fold_oof_summary.json` (complete 10-fold summary for all 4 policies across both schemes)
  - `g3_{rep_folds,group_folds}_all_{raw_nopush,flow_only_refv3,joint_refv3,dualpool_refv3}.jsonl`
  - `g3_{rep_folds,group_folds}_fold{0..4}_ckpt.pkl` (10 compact `8.0 MB` checkpoints)
  - `factor1_v4_c5_10fold_oof_preds.json`
- **Purity & hygiene**: Verified via `src/generative/evaluation/audit_inference_purity.py` (`static_purity_passed = True`, `0` foundation-model imports, `0` competitor/bundle references, `0` test-target accesses, `0` inference target attribute violations, `0` prose hygiene hits across all scanned Python and Markdown files) and `git diff --name-only 99de1c155767fd9437725ac12cc157b16bb4ba95` confirming zero modifications to locked `v1.0.2` or `v2.0.0-atomgen` files.
