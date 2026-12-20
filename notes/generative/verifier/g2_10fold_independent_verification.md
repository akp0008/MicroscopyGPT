# Phase G2 Complete 10-Fold Out-of-Fold and Ablation Verification Report

## 1. Scope, Split-Domain Framing, and Preservation Audit

This report records the independent verification of the Phase G2 full-3D conditional crystal generation system (`Factor-1 v3` conditional cell/multiplicity/vacuum generator + `CondCrystalFlowV2Net` Riemannian flow-matching transformer + controlled forward-STEM and 3D coordination refinement) across all **10 cross-validation folds** (`5` stratified `rep_folds` + `5` formula-disjoint `group_folds`, `N = 2,766` out-of-fold crystals per scheme; `16,596` generated 3D POSCAR structures evaluated across three refinement policies) and the **5-way Fold-0 generator contribution ablation** on branch `gen-atomgen`.

*Validation domain & split-history disclosure*: All metrics reported in this document are internal out-of-fold cross-validation measurements on `dev_train_ids` (`N = 2,766` from the training split of `knc6/microscopygpt-c2db-stem`) computed with official `pymatgen.analysis.structure_matcher.StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` (`rebuild.py` parity). Because `dev_train_ids` belongs to the training partition, these validation numbers are never framed as head-to-head rankings against external methods evaluated on the official `352`-crystal test split. As documented in `notes/generative/verifier/split_history_and_protocol.md`, scalar `a` on `audit_ids` (`N = 389`) and official `test` (`N = 352`) was evaluated once post-freeze during `v1.0.2`; neither partition is described as untouched, and zero `audit_ids` or `test` targets were accessed during Phase G2 development or verification.

### 1.1 Cryptographic Preservation, Purity, and Packaging Summary

| Audit Check | Verification Procedure | Result |
|---|---|---|
| **Immutable `master` & `v1.0.2` Freeze Manifest** | `git rev-parse master v1.0.2`, `git diff master` across all `v1.0.2` directories, and SHA-256 verification of all `17` entries in `notes/verifier/frozen_code_and_bundle_sha256.json` (`16` modules + `phase3_model_bundle.pkl`) | **PASS** (`master == v1.0.2 == 77097b9a9360737e5ada0f554ae020dc277bb5f5`; `0 / 17` SHA-256 mismatches; `0` bytes modified) |
| **Reference-Free Inference Purity (`v1 + v2 + v3`)** | `src/generative/evaluation/audit_inference_purity.py --strict-prose`: static AST scan (`31` `.py` + `12` `.md` files) + live poisoned-record (`StrictInputOnlyRecord`) runtime execution across all 7 inference stages | **PASS** (`overall_inference_purity_passed = True`; `0` `v1.0.2` bundle refs; `0` foundation-model imports; `0` test accesses; `0` internal handle/board prose hits) |
| **Saved 10-Fold Checkpoints** | File inventory under `src/generative/model/outputs/` | **PASS** (`10 / 10` checkpoints saved: `g2_rep_folds_fold{0..4}_ckpt.pkl` and `g2_group_folds_fold{0..4}_ckpt.pkl`) |
| **Zero In-Plane Lattice Drift (`RAW` vs. `FIXED-CELL REFINED`)** | Exact paired comparison across all `2,766` `rep_folds` and `2,766` `group_folds` predictions | **PASS** (`max_abs_diff == 0.0` on `a, b, alpha, beta, gamma` across all `5,532` pairs) |
| **POSCAR-to-Scalar Self-Consistency & 7-Archive Packaging** | `Poscar.from_string` verification across all `16,596` rows + `validate_atomgen_7file_dir` on 7-archive `.csv.zip` bundles (`id,prediction` header) | **PASS** (`16,596 / 16,596` parseable; `max_diff`: `a=0.0`, `b=6.46e-6`, `c=0.0`, `alpha=0.0`, `beta=0.0`, `gamma=9.50e-5`; `valid = True`) |

---

## 2. Controlled Refinement Policy Comparison (`N = 2,766` OOF on Both Split Schemes)

Three controlled policies were evaluated independently across all `2,766` crystals of `rep_folds` and all `2,766` crystals of formula-disjoint `group_folds`:
1. **`RAW`**: Single `CondCrystalFlowV2Net` geodesic ODE draw inside the Factor-1 v3 top-1 mode-clustered `(a, b, gamma, Z_mult)` cell, unrefined.
2. **`FIXED-CELL REFINED` (Selected Frozen Policy)**: `K = 6` flow draws inside the top-1 mode-clustered `(a, b, gamma, Z_mult)` cell (`refine_lattice = False`), screened and 3D-coordinate-refined under forward-STEM image reconstruction + element-adaptive 3D covalent/steric coordination energy (preserving exact zero in-plane lattice drift).
3. **`GATED CELL-SWITCH REFINED`**: Allows prior-regularized (`prior_weight = 8.0`) switching to the rank-2 cell on uncertain top-view crystals (`prob_cell_top1 < 0.65`) sharing identical `Z_mult`.

| Scheme & Policy (`N = 2,766` OOF) | Syntactic Valid | Physical Valid (Overlap-Free) | Covalent Overlap | Exact Formula / Exact $Z_{\text{mult}}$ | `StructureMatcher` Match Rate | Official Matched `rms_dist` (`4dp`) | Matched Cartesian RMSD (Å) | Diagnostic Penalized `rms_dist`* | Generated POSCAR `a` MAE (`4dp` / `6dp`) | 352-Equiv `a` Error Budget (`< 3.5024 Å`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rep_folds` — `RAW`** | `100.00%` | `48.55%` | `51.45%` | `100.00%` / `99.24%` | `95.91%` (`2653`) | `0.2296` | `0.9157 Å` | `0.2611` | `0.0098 Å` (`0.009801`) | `3.4500 Å` (**PASS**) |
| **`rep_folds` — `FIXED-CELL REFINED`** | **`100.00%`** | **`98.99%`** | **`1.01%`** | **`100.00%` / `99.24%`** | **`95.95%` (`2654`)** | **`0.1885`** | **`0.7472 Å`** | **`0.2214`** | **`0.0098 Å` (`0.009801`)** | **`3.4500 Å` (PASS)** |
| **`rep_folds` — `GATED-SWITCH REFINED`** | `100.00%` | `99.02%` | `0.98%` | `100.00%` / `99.24%` | `96.02%` (`2656`) | `0.1883` | `0.7463 Å` | `0.2206` | `0.0099 Å` (`0.009873`) | `3.4755 Å` (**PASS**) |
| **`group_folds` — `RAW`** | `100.00%` | `48.30%` | `51.70%` | `100.00%` / `99.35%` | `95.84%` (`2651`) | `0.2328` | `0.9309 Å` | `0.2647` | `0.0086 Å` (`0.008576`) | `3.0186 Å` (**PASS**) |
| **`group_folds` — `FIXED-CELL REFINED`** | **`100.00%`** | **`99.28%`** | **`0.72%`** | **`100.00%` / `99.35%`** | **`95.81%` (`2650`)** | **`0.1931`** | **`0.7650 Å`** | **`0.2269`** | **`0.0086 Å` (`0.008576`)** | **`3.0186 Å` (PASS)** |
| **`group_folds` — `GATED-SWITCH REFINED`** | `100.00%` | `99.28%` | `0.72%` | `100.00%` / `99.35%` | `95.73%` (`2648`) | `0.1928` | `0.7634 Å` | `0.2272` | `0.0090 Å` (`0.008980`) | `3.1611 Å` (**PASS**) |

*\*Note: Penalized `rms_dist` (`unmatched = 1.0` across all `2,766` crystals) is an internal full-dataset diagnostic and not an official `rebuild.py` leaderboard column.*

**Out-of-Fold Policy Decision**: `FIXED-CELL REFINED` reduces covalent overlaps by **`51x–72x`** (`51.5% -> 1.01%` on `rep_folds`; `51.7% -> 0.72%` on `group_folds`), lowers official matched `rms_dist` by **`-17.9%`** (`0.2296 -> 0.1885`) and **`-17.1%`** (`0.2328 -> 0.1931`), increases sub-`0.25 Å` Cartesian coordinate matches by **`3.4x`** (`7.6% -> 26.1%`), and preserves zero lattice drift (`0.009801 Å` on `rep_folds`, `0.008576 Å` on `group_folds`), whereas `GATED-SWITCH` degrades `a` MAE on both schemes (`+0.000072 Å` on `rep_folds`, `+0.000404 Å` and `-2` matches on `group_folds`). **`FIXED-CELL REFINED` is therefore verified as the optimal frozen inference policy.**

---

## 3. Per-Fold Stability (`fold_0 .. fold_4`) for `FIXED-CELL REFINED`

### 3.1 Stratified `rep_folds` (`N = 2,766`)

| Fold | `N` | `StructureMatcher` Match Rate | Official Matched `rms_dist` | Matched Cartesian RMSD (Å) | Diagnostic Penalized `rms_dist` | POSCAR `a` MAE (Å) | `a <= 0.01 Å` | POSCAR `b` / `c` MAE (Å) | POSCAR `gamma` MAE (°) | Exact $Z_{\text{mult}}$ | Physical Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fold_0` | `556` | `96.40%` (`536`) | `0.1946` | `0.7759` | `0.2236` | `0.00982` | `88.31%` | `0.0205` / `0.5837` | `0.318°` | `99.64%` | `98.56%` |
| `fold_1` | `551` | `95.83%` (`528`) | `0.1874` | `0.7458` | `0.2213` | `0.00704` | `92.01%` | `0.0216` / `0.6070` | `0.583°` | `98.73%` | `99.82%` |
| `fold_2` | `549` | `95.08%` (`522`) | `0.1898` | `0.7534` | `0.2297` | `0.01042` | `91.07%` | `0.0116` / `0.5823` | `0.503°` | `99.64%` | `98.18%` |
| `fold_3` | `551` | `96.73%` (`533`) | `0.1879` | `0.7407` | `0.2144` | `0.01123` | `91.47%` | `0.0218` / `0.5981` | `0.279°` | `99.64%` | `99.46%` |
| `fold_4` | `559` | `95.71%` (`535`) | `0.1829` | `0.7202` | `0.2180` | `0.01048` | `91.77%` | `0.0311` / `0.5336` | `0.639°` | `98.57%` | `98.93%` |
| **Fold Mean ± Std** | — | **`95.95% ± 0.57%`** | **`0.1885 ± 0.0038`** | **`0.7472 ± 0.0181`** | `0.2214 ± 0.0052` | **`0.00980 ± 0.00145`** | `90.93% ± 1.35%` | — | — | **`99.24% ± 0.49%`** | **`98.99% ± 0.59%`** |
| **Pooled OOF** | **`2,766`** | **`95.95%` (`2,654`)** | **`0.1885`** | **`0.7472`** | **`0.2214`** | **`0.009801` (`0.0098`)** | **`90.93%`** | **`0.0213` / `0.5808`** | **`0.4646°`** | **`99.24%`** | **`98.99%`** |

### 3.2 Formula-Disjoint `group_folds` (`N = 2,766`, Zero Formula Overlap Across Folds)

| Fold | `N` | `StructureMatcher` Match Rate | Official Matched `rms_dist` | Matched Cartesian RMSD (Å) | Diagnostic Penalized `rms_dist` | POSCAR `a` MAE (Å) | `a <= 0.01 Å` | POSCAR `b` / `c` MAE (Å) | POSCAR `gamma` MAE (°) | Exact $Z_{\text{mult}}$ | Physical Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fold_0` | `546` | `95.24%` (`520`) | `0.1947` | `0.7700` | `0.2331` | `0.00910` | `89.56%` | `0.0370` / `0.5815` | `0.636°` | `98.72%` | `99.27%` |
| `fold_1` | `572` | `95.45%` (`546`) | `0.1929` | `0.7669` | `0.2296` | `0.01276` | `90.03%` | `0.0191` / `0.5686` | `0.552°` | `99.83%` | `99.30%` |
| `fold_2` | `554` | `96.03%` (`532`) | `0.1889` | `0.7490` | `0.2211` | `0.00922` | `91.70%` | `0.0141` / `0.5902` | `0.560°` | `99.64%` | `99.82%` |
| `fold_3` | `541` | `95.56%` (`517`) | `0.1921` | `0.7599` | `0.2279` | `0.00379` | `90.39%` | `0.0088` / `0.5541` | `0.262°` | `99.45%` | `99.26%` |
| `fold_4` | `553` | `96.75%` (`535`) | `0.1969` | `0.7790` | `0.2231` | `0.00776` | `90.96%` | `0.0190` / `0.5679` | `0.349°` | `99.10%` | `98.73%` |
| **Fold Mean ± Std** | — | **`95.81% ± 0.54%`** | **`0.1931 ± 0.0027`** | **`0.7650 ± 0.0100`** | `0.2270 ± 0.0044` | **`0.00853 ± 0.00289`** | `90.53% ± 0.74%` | — | — | **`99.34% ± 0.40%`** | **`99.28% ± 0.34%`** |
| **Pooled OOF** | **`2,766`** | **`95.81%` (`2,650`)** | **`0.1931`** | **`0.7650`** | **`0.2269`** | **`0.008576` (`0.0086`)** | **`90.53%`** | **`0.0196` / `0.5725`** | **`0.4729°`** | **`99.35%`** | **`99.28%`** |

---

## 4. Complete 6-Parameter Lattice Quantiles, Error Budget, and Unmatched Diagnostics

### 4.1 Generated-POSCAR Lattice Error Distribution (`FIXED-CELL REFINED`, `N = 2,766`)

| Quantity | `rep_folds` (`N = 2,766`) | `group_folds` (`N = 2,766`) |
|---|---:|---:|
| **POSCAR `a` MAE (`4dp` / unrounded)** | **`0.0098 Å`** (`0.009801 Å`) | **`0.0086 Å`** (`0.008576 Å`) |
| **POSCAR `a` Median / P75 / P90 / P95 / P99 / Max AE** | **`0.0000` / `0.0000` / `0.0100` / `0.0100` / `0.1670` / `1.8900 Å`** | **`0.0000` / `0.0000` / `0.0100` / `0.0100` / `0.1270` / `1.8900 Å`** |
| **POSCAR `a` Hit Rates ($\le 0.01 / \le 0.05 / \le 0.10\text{ Å}$)** | `90.93%` (`2515`) / `98.70%` (`2730`) / `98.84%` (`2734`) | `90.53%` (`2504`) / `98.70%` (`2730`) / `98.88%` (`2735`) |
| **POSCAR `a` Exceedances ($> 0.01 / 0.05 / 0.10 / 0.50 / 1.0\text{ Å}$)** | `251` / `36` / `32` / `14` / `9` | `262` / `36` / `31` / `11` / `6` |
| **POSCAR `a` Worst `1% / 2% / 5% / 10%` Outlier Error Share** | `74.3%` / `79.5%` / `82.7%` / `87.8%` | `70.7%` / `76.1%` / `79.8%` / `85.6%` |
| **352-Test Scaled Total `a` Error vs. `3.5024 Å` (`< 0.01 Å` 4dp)** | **`3.4500 Å`** (`passes_0p01_strict_4dp = True`) | **`3.0186 Å`** (`passes_0p01_strict_4dp = True`) |
| **POSCAR `b` MAE (`4dp` / Median)** | `0.0213 Å` (`0.0000 Å`) | `0.0196 Å` (`0.0000 Å`) |
| **POSCAR `c` MAE (`4dp` / Median)** | `0.5808 Å` (`0.4169 Å`) | `0.5725 Å` (`0.4008 Å`) |
| **POSCAR `alpha` / `beta` MAE** | `0.0000°` / `0.0000°` | `0.0000°` / `0.0000°` |
| **POSCAR `gamma` MAE (`4dp` / Median)** | `0.4646°` (`0.0000°`) | `0.4729°` (`0.0000°`) |

### 4.2 Unmatched Structure Breakdown (`FIXED-CELL REFINED`)
- **`rep_folds` (`112 / 2,766 = 4.05%` unmatched)**:
  - `missing_or_unparseable`: **`0`** (`0.00%`)
  - `wrong_reduced_composition`: **`0`** (`0.00%`)
  - `lattice_mismatch_ltol_angletol`: **`3`** (`0.11%`)
  - `wrong_primitive_atom_count_zmult`: **`83`** (`3.00%`) — note that unit-cell $Z_{\text{mult}}$ classification itself is **`99.24%` exact (`2,745 / 2,766`, including `35 / 35 = 100.00%` on $Z_{\text{mult}} = 4$)**; `62` of these `83` cases are weak-distortion Peierls/CDW supercells ($Z_{\text{mult}} \in \{2, 4\}$) where generated coordinates relaxed toward the undistorted $1\times 1$ parent sublattice so `StructureMatcher(primitive_cell=True)` reduced the predicted cell to a smaller primitive cell than the dimerized reference.
  - `coordinate_or_site_mismatch_stol`: **`26`** (`0.94%`).
- **`group_folds` (`116 / 2,766 = 4.19%` unmatched)**:
  - `missing_or_unparseable`: **`0`** (`0.00%`), `wrong_reduced_composition`: **`0`** (`0.00%`), `lattice_mismatch_ltol_angletol`: **`3`** (`0.11%`), `wrong_primitive_atom_count_zmult`: **`84`** (`3.04%`; direct $Z_{\text{mult}}$ accuracy is **`99.35%`**, `35 / 35` on $Z_{\text{mult}} = 4$), `coordinate_or_site_mismatch_stol`: **`29`** (`1.05%`).

### 4.3 Stratified Crystallographic Breakdown (`rep_folds` `FIXED-CELL REFINED`, `N = 2,766`)
- **By Multiplicity**: `Z_mult = 1` (`N = 1,383`): **`99.35%` match**, `0.1500` `rms_dist`, **`0.00286 Å` `a` MAE**; `Z_mult = 2` (`N = 1,348`): **`94.29%` match**, `0.2295` `rms_dist`, `0.01416 Å` `a` MAE (`98.89%` exact $Z_{\text{mult}}$); `Z_mult = 4` (`N = 35`): **`100.00%` (`35 / 35`) exact $Z_{\text{mult}}$** (`25.71%` primitive-preserved `StructureMatcher` match, up from `0.00%` in Phase G1, with `a` MAE cut `23x` from `2.701 Å -> 0.116 Å`).
- **By Symmetry Regime**: Hexagonal (`N = 1,569`): **`98.34%` match**, `0.1616` `rms_dist`, **`0.00338 Å` `a` MAE**; Orthogonal (`N = 1,151`): `93.57%` match, `0.2244` `rms_dist`, `0.01497 Å` `a` MAE; Oblique (`N = 46`): `73.91%` match, `0.2741` `rms_dist`, `0.09935 Å` `a` MAE.
- **By Chemical Complexity**: Binary (`N = 1,768`): `95.87%` match, `0.1526` `rms_dist`, **`0.00749 Å` `a` MAE**; Ternary (`N = 885`): `95.93%` match, `0.2439` `rms_dist`, **`0.01272 Å` `a` MAE** (down **8x** from `0.1031 Å` in G1); Quaternary+ (`N = 103`): **`98.06%` match**, `0.3324` `rms_dist`, **`0.00282 Å` `a` MAE** (`100.0%` exact $Z_{\text{mult}}$).

---

## 5. Independent Cross-Check of 5-Way Fold-0 Generator Contribution Ablation (`N = 556`)

Cross-checked `src/generative/model/outputs/g2_ablation_fold0.json` against our independent `rep_folds` `fold_0` evaluations (`0.000000` discrepancy across all shared modes). All five ablations share the **exact same out-of-fold Factor-1 v3 Fold-0 predicted cells** (`99.64%` exact $Z_{\text{mult}}$):

| Ablation Mode (`rep_folds` Fold 0, `N = 556`) | `StructureMatcher` Match Rate | Official Matched `rms_dist` (`4dp`) | Matched Cartesian RMSD (Å) | Diagnostic Penalized `rms_dist` | Covalent Overlap Rate | POSCAR `a` MAE (Å) | POSCAR `c` MAE (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Untrained `CondCrystalFlowV2Net` (random weights)** | `62.23%` (`346/556`) | `0.3471` | `1.4367 Å` | `0.5937` | `78.96%` | `0.00982` | `1.8973` |
| **2. Pure Geometric Peak-Heuristic + 3D Refinement (0 neural weights)** | `88.13%` (`490/556`) | `0.2030` | `0.7939 Å` | `0.2976` | `12.23%` | `0.01093` | `1.0719` |
| **3. Trained `CondCrystalFlowV2Net` (`Phi_cell = 0`, no image field)** | `96.22%` (`535/556`) | `0.2172` | `0.8682 Å` | `0.2468` | `56.47%` | `0.00982` | `0.5166` |
| **4. Trained `CondCrystalFlowV2Net` `RAW` (full STEM field, 1 draw)** | **`96.58%` (`537/556`)** | `0.2320` | `0.9239 Å` | `0.2583` | `51.80%` | **`0.00982`** | **`0.4425`** |
| **5. Trained `CondCrystalFlowV2Net` + `FIXED-CELL REFINED` (`K=6`)** | **`96.40%` (`536/556`)** | **`0.1946`** | **`0.7759 Å`** | **`0.2236`** | **`1.44%`** | **`0.00982`** | `0.5837` |
| *5b. Trained `CondCrystalFlowV2Net` + `GATED-SWITCH REFINED`* | `96.40%` (`536/556`) | `0.1940` | `0.7732 Å` | `0.2230` | `1.26%` | `0.01255` | `0.5819` |

**Scientific Conclusions from the 5-Way Ablation**:
1. **Genuine Neural Coordinate Learning**: Training `CondCrystalFlowV2Net` lifts `StructureMatcher` match rate by **`+34.35 pp`** (`62.23% -> 96.58%`), slashes matched Cartesian RMSD from `1.4367 Å -> 0.9239 Å` (`0.7759 Å` refined), and cuts $c$-axis slab thickness error by **`4.3x`** (`1.8973 -> 0.4425 Å`) relative to untrained flow weights in the exact same cell.
2. **Decisive Superiority Over Non-Generative Geometric Peak Placement + Refinement**: Compared against pure geometric `PeakToken2D` placement + 3D forward-STEM/bond refinement (`Mode 2`, `88.13%` match, `12.23%` covalent overlap, `1.0719 Å` $c$ MAE), `CondCrystalFlowV2Net + FIXED-CELL REFINED` (`Mode 5`) improves `StructureMatcher` match coverage by **`+8.27 pp` (`69.7%` reduction in misses)**, cuts covalent overlaps **`8.5x`** (`12.23% -> 1.44%`), lowers $c$-axis MAE by **`1.84x`**, and reduces diagnostic penalized `rms_dist` by **`-24.9%`** (`0.2976 -> 0.2236`).
3. **Synergy of Flow Generation and Fixed-Cell 3D Physics Refinement**: Combining `K = 6` conditional flow draws with fixed-cell forward-STEM and 3D heteropolar coordination refinement lowers matched `rms_dist` from `0.2320 -> 0.1946` (`-16.1%`) and eliminates `97.2%` of steric/covalent overlaps (`51.80% -> 1.44%`) with **zero degradation** of in-plane lattice precision (`0.00982 Å`).
