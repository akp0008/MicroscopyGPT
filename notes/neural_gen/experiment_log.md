# Pure-Neural `gen-neural` Architecture & Experiment Log

**Branch:** `gen-neural` (cleanly created from `v3.0.1-atomgen` @ `5097c1bf46399d9529827a004b4180268cb085c4`; untracked pre-neural `v4` drafts archived to `/tmp/archived_v4_pre_neural/`; `master`, `gen-atomgen`, `gen-atomgen-v3`, PR #55, PR #57, and all tags untouched)  
**Compliance Standard:** 100% pure-PyTorch `torch.nn.Module` predictive models trained strictly on `dev_train_ids` (`n = 2,766`) ground-truth structures & STEM images — **zero** GBDT/trees/forests/k-NN/Ridge, **zero** `OutOfFoldCompositionPriors`, **zero** `WyckoffPrototypeBank` template retrieval, **zero** `v1`–`v3` teacher distillation, **zero** `test` or `audit_ids` target access.

---

## 1. Pure-Neural Architecture Inventory (`src/neural_gen/models/**`)

| Module | Class (`torch.nn.Module`) | Role & Key Design Elements | FP32 Params |
|---|---|---|---|
| `backbones.py` | `OrientationPreservingSTEMEncoder` | Preserves `Surface([0,0,1])` row (`a_conv`) vs col (`b_perp`) via CoordConv `(y, x)`, 2D ResNet+SE (`128x128` -> `64x64`), and full-resolution (`128 px`) directional 1D row/col strip encoders `(h_row, h_col, h_row - h_col, h_row * h_col)`. | Shared inside `NeuralCellMultiplicityNet` |
| `backbones.py` | `CompositionSetTransformer` | First-principles periodic-table elemental MLP (`20` dims: `Z`, `Z^1.7`, group, period, `s/p/d/f` block, Cordero `r_cov`, Shannon s-block `r_ion`, Pauling EN, stoich frac, valence/octet demand, Zintl-Klemm excess) + regularized `nn.Embedding(104, d)` with `25%` element-ID dropout + 2-layer Pre-Norm Self-Attention -> global `h_comp` & per-species `e_s`. | Shared |
| `neural_cell_net.py` | `NeuralCellMultiplicityNet` (`V1`) | Consumes `(4, 128, 128)` spatial-spectral tensor, periodic-table composition tokens, `30`-dim analytical global vector, and `M <= 20` analytical 2D cell hypotheses (`11` geom + `60` physics + `14` dynamic cross-pool & neural-direct discrepancy features). 3-layer **Pairwise-Geometry-Biased Set-Transformer** with explicit `a <-> b` swap and `2x`/`0.5x` supercell edge detectors, predicting candidate posterior `log p_theta(h_m \| I, C)` (direct Expected-L1 loss), conditional multiplicity `log p_theta(Z_mult in {1,2,4} \| I, C, h_m)`, bounded sub-pixel offsets `(da_m, db_m)`, and a **Direct Image+Composition Neural Head** with blank-image dropout (`p = 0.15`). Self-consistent L1-optimal decoding (`argmin_a sum_m p_m \|a - a_m\|`). | `1.64M` / seed (`3.28M` 2-seed bundle) |
| `neural_cell_net_v2.py` | `NeuralCellMultiplicityNetV2` + `NeuralCompositionPriorNet` (`V2`) | Upgrades `V1` with: (1) non-grid hypothesis filtering (`filter_non_grid_hypotheses`, dropping redundant `grid_0p01_int_gamma` copies while preserving `100.00%` (`2755/2755`) genuine analytical hypotheses), (2) explicit swap-partner differential physics `swap_diff` + log-scale symmetry/fit discriminators (`log(1 - ncc + 1e-4)`, `log(pg_mirror_u / pg_mirror_v)`, `log(pg_glide_u / pg_glide_v)`, `log(pg_cc)`), (3) `18`-dim deterministic periodic-table descriptors (`form_phys`), and (4) dedicated regime-conditioned `NeuralCompositionPriorNet(nn.Module)` for blank frames (`max < 200`). | `~2.2M` / seed + `0.29M` blank prior |
| `neural_crystal_flow.py` | `NeuralPolymorphModeInitializer` | **100% template-free replacement for `WyckoffPrototypeBank`**. `K = 6` learnable polymorph mode queries with intra-species symmetry-breaking slot embeddings, local `Phi_cell(col_uv)` sampling, and 3-layer cross-attention over `64` circular-ResNet `8x8` tokens + `12` deconvolved `PeakToken2D` tokens. Trained via annealed Winner-Takes-All species-grouped periodic OT loss + `0.35 A` mode-diversity margin + steric clash penalty + mode-utilization entropy regularization. | `0.92M` (`d=96, L=3`) |
| `neural_crystal_flow.py` | `NeuralCrystalFlowTransformer` | Latent- and column-bridged `SO(3)` Conditional Flow Matching Transformer on `T^{2N} x R^N`. Bridges ODE `t in [0, 1]` trajectories from `70%` `NeuralPolymorphModeInitializer` heads + `20%` analytical `Z^1.7` column / `32x32` Voronoi / mathematical `(1/2, 1/2)` centering & glide orbit anchors + `10%` wide exploration. Features time-gated `3x3` periodic torus stencil, `16`-dim oblique minimum-image edge features with Schomaker-Stevenson/Zintl-Klemm dimer & Shannon ionic steric bounds (`symmetry_and_chemistry.compute_analytical_pair_tables`), and physics auxiliary losses (`t >= 0.50`). Samples `10` draws via `28`-step Heun (RK2) ODE. | `2.48M` (`d=128, L=5, H=4`) |
| `neural_slab_c_net.py` | `NeuralSlabCNet` | Pure-PyTorch L1 slab `c`-axis network fusing `CompositionSetTransformer`, `\|dz_i\|`-weighted outer/inner sublayer species embeddings, predicted cell & 3D slab geometry, and global image descriptors. Strictly enforces `c >= h_slab + 11.5 A`. | `0.57M` / seed (`1.73M` 3-seed bundle) |

---

## 2. Automated Pure-Neural Eligibility Verification (PASS)

Executed `/usr/bin/python3.8 src/neural_gen/compliance/verify_neural_eligibility.py --code-paths src/neural_gen scripts/neural_gen --require-checkpoints --strict-prose`:
- **`overall_neural_eligibility_passed: true`**
- **Code audit**: `seed_python_files_count = 24`, `total_transitive_python_files_scanned = 55`, `0` syntax errors, `0` import violations, `0` symbol violations, `0` distillation/bundle violations, `0` test-target violations, `0` inference-purity violations, `0` prose hygiene hits.
- **Checkpoint audit**: **`15 / 15` `.pt` checkpoints PASSED** (`10` 10-fold `n1` `NeuralCellMultiplicityNet` bundles @ `3,284,270` FP32 params each; `neural_flow_rep_folds_fold0_n1.pt` @ `3,405,338` params; `neural_slab_c_rep_folds_fold0_n1.pt` @ `1,725,507` params; `3` Fold-0 `V2` diagnostic checkpoints). Zero tree arrays, zero lookup dicts, zero template objects.

---

## 3. Executed 10-Fold OOF 2D Cell + Multiplicity Results (`n = 2,766` each)

### Exp N2.1 — Complete 10-Fold OOF `NeuralCellMultiplicityNet` (`n1`, GPU P2200, 2 seeds/fold, 80 ep, 53 min total)

Artifacts: `src/neural_gen/models/outputs/neural_cell_n1_10fold_oof.json`, `neural_cell_n1_10fold_oof_preds.json`, and 10 fold checkpoints `neural_cell_{rep,group}_folds_fold{0..4}.pt`.

| Split Scheme (`n = 2,766`) | Decoding | `a` MAE (A) | `b` MAE (A) | `gamma` MAE (deg) | `Z_mult` Acc | `Z=4` Exact | `cell@1` | `joint@1` | `\|da\|<=0.01` | `\|da\|<=0.05` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rep_folds`** (stratified) | Top-1 (`+delta_ab`) | **0.02145** | **0.02953** | **0.4299** | **98.99%** | **31/35** | 97.87% | 97.54% | 96.53% | 98.30% |
| **`rep_folds`** (stratified) | Top-1 (`no_delta`) | **0.02144** | **0.02947** | **0.4299** | **98.99%** | **31/35** | 97.94% | 97.61% | 96.71% | 98.34% |
| **`rep_folds`** (stratified) | L1-median `a_l1` | **0.02065** | 0.02953 | 0.4299 | 98.99% | 31/35 | 97.87% | 97.54% | **97.29%** | 98.30% |
| **`group_folds`** (unseen formula) | Top-1 (`+delta_ab`) | **0.02349** | **0.03497** | **0.4671** | **98.77%** | **30/35** | 97.58% | 97.11% | 96.71% | 98.05% |
| **`group_folds`** (unseen formula) | L1-median `a_l1` | **0.02305** | 0.03497 | 0.4671 | 98.77% | 30/35 | 97.58% | 97.11% | **97.04%** | 98.05% |

- **Per-Fold `rep_folds` `a` MAE / `Z_mult`**: Fold 0 (`n=556`): `0.01388 A / 99.82%`; Fold 1 (`551`): `0.01446 A / 98.73%`; Fold 2 (`549`): `0.02383 A / 99.09%`; Fold 3 (`551`): `0.03624 A / 98.37%`; Fold 4 (`559`): `0.01894 A / 98.93%`.
- **Per-Fold `group_folds` `a` MAE / `Z_mult`**: Fold 0 (`546`): `0.02027 A / 97.25%`; Fold 1 (`572`): `0.03666 A / 98.78%`; Fold 2 (`554`): `0.02395 A / 99.10%`; Fold 3 (`541`): `0.01797 A / 99.26%`; Fold 4 (`553`): `0.01799 A / 99.46%`.
- **Regime Breakdown (`rep_folds`, Top-1)**:
  - `square (610)`: **`0.00343 A`**, `100.0%` `Z_mult`, **`100.0%` `joint@1`** (`0` `sqrt(2)` errors!)
  - `hex (1,572)`: **`0.00824 A`**, `99.30%` `Z_mult`, `99.17%` `joint@1`
  - `rect_a_ne_b (540)`: `0.05870 A`, `97.96%` `Z_mult`, `93.33%` `joint@1`
  - `oblique (26)`: `0.20038 A`, `88.46%` `Z_mult`, `80.77%` `joint@1`
  - `edge_on (7)`: `0.12429 A`, `85.71%` `Z_mult`
  - `blank (11)`: `0.59182 A`, `81.82%` `Z_mult`
- **Mechanism Error Decomposition (`rep_folds` Top-1, `total AE = 59.33 A` -> `0.02145 A` MAE)**:
  1. `rect_ab_swap` (`24` crystals): `23.70 A` (**`0.00857 A`** MAE contrib) — `17/24` have `align_va_row_cos == 1.0` (minority `16.7%` row-aligned orthorhombic setting); log-scale mirror/glide asymmetry `log(pg_err_mirror_u + 1e-4) - log(pg_err_mirror_v + 1e-4)` separates GT (`mean = -0.955`) from SWAP (`+0.955`) by `1.91` full log-units.
  2. `other_gt_0p05` (`11` crystals): `19.69 A` (**`0.00712 A`** MAE contrib) — dominated by `Sn3Sb` (`4.89 A`), `Ge3As` (`4.21 A`), `CoS3` (`2.34 A`), `IrO3` (`2.17 A`), where redundant `grid_0p01_int_gamma` copies inflated primitive cell probability mass by `4-9x` (e.g., on `Ge3As`, true `8.44 A` cell had `p_cell = 0.388` vs `0.079` per `4.22 A` copy, yet `8` copies summed to `0.612` and overrode MAP!).
  3. `cont_0p01_to_0p05` (`798` crystals): `8.56 A` (**`0.00309 A`** MAE contrib) — `±0.01 A` jitter from `grid_0p01_int_gamma` copies (`exact_0p00 = 1915/2766 = 69.2%`).
  4. `blank` (`11` crystals): `6.51 A` (**`0.00235 A`** MAE contrib) — `8/11` are `Z=4` monoclinic `M4X4Y4` (`a ~ 6.6 A`) while `2` are `Z=1` MXenes (`a ~ 3.14 A`).
  5. `edge_on` (`7` crystals): `0.87 A` (**`0.00031 A`** MAE contrib).

---

## 4. Executed End-to-End Fold-0 Pure-Neural 3D Reconstruction (`rep_folds` Fold 0, `n = 556`)

### Exp N2.2 — `NeuralPolymorphModeInitializer` (`K=6`) + `NeuralCrystalFlowTransformer` (`2.48M`) + `NeuralSlabCNet` (GPU P2200, 38 min total)

Artifacts: `neural_flow_rep_folds_fold0_n1.pt`, `neural_slab_c_rep_folds_fold0_n1.pt`, `neural_rep_folds_fold0_n1_{raw,refined}.jsonl`, `neural_rep_folds_fold0_n1_eval.json`.  
Official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` evaluation (`max_stage3_ab_drift_A = 0.000000`, `max_poscar_scalar_discrepancy_A = 6e-6`, `parseable = 100.0%`):

| Variant (Fold 0, `n = 556`, Official `pymatgen`) | Match Rate | Matched `rms_dist` | Median `rms` | Cart RMSD (A) | Penalized `rms` | `a` MAE (A) | `b` MAE (A) | `c` MAE (A) | `gamma` MAE | `Z_mult` | Overlaps (`<0.7 r_cov`) | Steric `>=0.5 A` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RAW_NEURAL_FLOW` (Top-1 Neural Mode, Zero Templates, Zero Ref)** | **98.02%** (`545/556`) | **0.0760** | **0.0251** | **0.3063** | **0.0943** | **0.0139** | **0.0141** | **0.1636** | **0.241°** | **99.82%** | 56 (`10.07%`) | 98.92% |
| `REFINED_NEURAL_FLOW` (`n1` refiner, `pw=0.0, M=4`) | 97.48% (`542/556`) | 0.0834 | 0.0314 | 0.3281 | 0.1065 | 0.0139 | 0.0141 | 0.1937 | 0.241° | 99.82% | **3 (`0.54%`)** | **100.0%** |
| *Ablation:* `ABL_COLUMN_PRIOR_RAW` (untrained analytical prior) | 88.85% (`494/556`) | 0.2222 | 0.2251 | 0.8876 | 0.3089 | 0.0139 | 0.0141 | 0.8265 | 0.241° | 99.82% | 176 (`31.65%`) | 99.82% |
| *Ablation:* `ABL_ZERO_IMAGE_RAW` (trained flow, zeroed `Phi_cell`/peaks) | 96.22% (`535/556`) | 0.1867 | 0.1911 | 0.7378 | 0.2174 | 0.0139 | 0.0141 | 0.3007 | 0.241° | 99.82% | 161 (`28.96%`) | 99.64% |

Key Scientific Findings:
1. **Breakthrough Template-Free Raw Flow Quality**: Pure-neural `RAW_NEURAL_FLOW` (`98.02%` match, **`0.0760` `rms_dist`**, median `0.0251`, `0` templates) beats `v3`'s template-bridged raw flow (`97.30%`, `0.1112`) by **`-31.7%` on `rms_dist`**. All `K = 6` learned polymorph modes remained balanced (`62..90` winners each; zero mode collapse).
2. **Causal Ablation Proof**: Removing the trained neural flow (`ABL_COLUMN_PRIOR_RAW`) degrades `rms_dist` **`2.92x`** (`0.0760 -> 0.2222`) and match rate by `-9.17 pp`; zeroing image conditioning (`ABL_ZERO_IMAGE_RAW`) degrades `rms_dist` **`2.46x`** (`0.0760 -> 0.1867`) and overlaps `2.88x` (`56 -> 161`), proving strong reliance on both learned 3D chemistry and 2D STEM conditioning.
3. **Competing-Cell 3D BIC Test (Falsified as Unconditional Override)**: On `12` uncertain Fold-0 frames (`p0 < 0.85, |a0 - a1| > 0.015 A`), naive `delta_bic > 0` switched `3` frames (`1` helped, `2` hurt: `AgTe2Cl` `5.59 -> 8.60 A`, `InO` `4.61 -> 3.27 A`), worsening subset `a` MAE `0.00833 -> 0.36917 A` (`fold0 delta = +0.00779 A`). Rejected as an unconditional override.
4. **Root Cause & Fix for `n1` Refinement Regression (`0.0760 -> 0.0834`)**: Diagnosed to `prior_weight = 0.0` letting `neural_col_*` draws overturn clean `neural_mode_0` draws on `< 0.2/255` noise (`114/556` switches) and uncapped Stage-2 `dz` perturbations inflating `h_slab`. Upgraded in `src/neural_gen/refinement/neural_stem_refiner.py` (`default_prior_weight = 0.75`, top-1 forward-STEM trust-region override gate, clash-only Stage-2 `dz` trust region; verified on Fold 0 to improve `rms_dist` by `-0.0048` vs `RAW` and `-0.0135` vs old `REFINED` while cutting overlaps `56 -> 2` and preserving `h_slab`/`c`). Both `scripts/neural_gen/run_neural_fold0_baseline.py` (`prior_weight=None`) and `scripts/neural_gen/eval_fold0_neural_v2_and_refiner.py` have been updated to use this upgraded refiner.

---

## 5. Controlled Fold-0 Diagnostics of `NeuralCellMultiplicityNetV2` (`n2b`, `n2c`, `n2d` -> `n2e`)

Controlled Fold-0 (`n = 556`) GPU experiments isolated the exact causal contribution of every `V2` design choice:

| Fold-0 Variant (`n = 556`) | `a` MAE (A) | `gamma` MAE | `Z_mult` | `exact_0p00` | `cont_0p01..0p05` | `rect_ab_swap` | `blank` / `edge_on` | Key Diagnostic Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `V1` (`n1`, raw `M=20`) | **0.01388** | **0.241°** | **99.82%** | 348/556 | 2.15 A | 4.70 A (5) | 0.12 / 0.17 A | Zero `2x2` supercell misses (`Si3P`, `TiSeBr`, `ZrS` all right) via `128x128` + `direct_trunk` + no margin bias. |
| `V2-n2b` (`64x64`, `D_2`, `comp_prior`, `meta_mat`, `margin`) | 0.01933 | 0.619° | 99.28% | **444/556** | **1.11 A** | 5.07 A (5) | **0.08 / 0.08 A** | Dedup jumped `exact_0p00` `+96` & halved `cont`; `D_2` reflections flipped `60° <-> 120°` (`Si3N`, `Si3Sb`); `meta_mat` + `margin` hurt `Si3P`. |
| `V2-n2c` (`C_2`, log-physics, no top-view `comp_prior`) | 0.02293 | 0.727° | **99.64%** | **444/556** | 1.12 A | **3.48 A** (`NiS2F`, `HfIO` fixed!) | **0.08** / 0.15 A | Log-scale `log_mirror_uv` + `swap_diff` slashed `rect_ab_swap` by `-26%`; `meta_mat` + `mech_emb` + `margin` still caused `Si3P` & `TiSeBr` misses. |
| `V2-n2d` (`128x128`, `direct_trunk`, no `meta_mat`/`mech_emb`, with `margin`+`rot180`) | 0.03232 | 0.374° | 99.28% | 441/556 | **1.08 A** | 4.71 A (5) | 0.11 / **0.01 A** | Restoring `128x128` + `direct_trunk` halved `gamma_mae` (`0.727 -> 0.374°`), hit `edge_on = 0.01 A` and `joint@1 = 98.02%`; remaining `2x2` bias traced directly to `loss_margin` (`3.5x` negative penalty against `2x2` on 1,550 `1x1` hex crystals) and even-grid `rot180` shifting FFT center `(64,64) -> (63,63)`. |
| *Pure-Neural `V1 + V2-n2b` Posterior Blend (`w2=0.25`)* | **0.01156** | 0.374° | — | **443/556** | ~1.1 A | ~3.5 A | **0.08 / 0.08 A** | Demonstrates strong complementarity between `V1` (`128x128` + direct head) and `V2` (non-grid sharpness + blank prior + log-physics). |

### Implemented & Syntax/Compliance-Verified Next Architecture (`V2-n2e`)
Applied to `src/neural_gen/models/neural_cell_net_v2.py` and `scripts/neural_gen/train_neural_cell_v2_10fold.py` (`py_compile` + `verify_neural_eligibility.py` PASS):
- Retains **`V1`'s exact proven core**: full `128x128` `OrientationPreservingSTEMEncoder`, auxiliary `direct_trunk`, `tau = 0.015`, `2.20 * loss_exp_l1`, **zero** `loss_margin`, **zero** `rot180` flip, **zero** `meta_mat`/`mech_emb` shortcuts.
- Adds **only** the 3 strictly verified non-destructive gains: (1) `filter_non_grid_hypotheses` (drops only redundant `grid_0p01_int_gamma` copies, preserving `2755/2755` `100.00%` genuine analytical hypotheses), (2) `swap_diff` + log-scale physics (`log(1 - ncc + 1e-4)`, `log_mirror_uv`, `log_glide_uv`, `log_pg_cc`), and (3) dedicated `NeuralCompositionPriorNet` strictly on blank frames (`is_low_signal == True`).

---

## 6. Executed 10-Fold Pure-Neural Cell Evolution (`V1` -> `V2-n2e` -> `V3-n3` -> `V3.1-n3b` -> Final 4-Expert PoE)

All models below are 100% pure-PyTorch `torch.nn.Module` neural networks trained strictly on `dev_train_ids` (`n = 2,766` across 5 stratified `rep_folds` + 5 formula-disjoint `group_folds`, zero GBDTs, zero trees, zero templates, zero lookup tables):

| Pure-Neural Cell Pipeline (`n = 2,766` per scheme) | `rep_folds` `a` MAE (A) | `rep_folds` `b` MAE (A) | `rep_folds` `gamma` MAE | `rep_folds` `Z_mult` (`Z=4`) | `group_folds` `a` MAE (A) | `group_folds` `b` MAE (A) | `group_folds` `gamma` MAE | `group_folds` `Z_mult` (`Z=4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1` (`n1`, raw `M=20`) | 0.02145 | 0.03097 | 0.436° | 98.48% (`16/35`) | 0.02349 | 0.03639 | 0.440° | 98.41% (`12/35`) |
| `V2-n2e` (non-grid `l1_promoted`) | 0.02104 | 0.03198 | 0.453° | 98.70% | 0.01875 | 0.03206 | 0.427° | 98.99% |
| `V3-n3` solo (clustered + `CompRegimePrior` + prob-conserving antisymmetric bilinear swap) | 0.01367 | 0.02531 | 0.461° | 99.42% (`35/35`) | 0.01207 | 0.02555 | 0.479° | 99.24% (`34/35`) |
| `V3.1-n3b` solo (`56`-dim MXene/Group-2/Group-9 + Laplace `sigma_ab` + `35%` `comp_prior` dropout) | 0.01342 | 0.02473 | 0.440° | 99.17% (`34/35`) | 0.01144 | 0.02168 | 0.409° | 99.35% (`33/35`) |
| **Final 4-Expert Pure-Neural PoE (`fixed w=(0.15, 0.15, 0.25, 0.45)`, `eps=5e-3`, `BlankCompPriorV3.1`)** | **0.01000** | **0.02185** | **0.406°** | **99.42% (`34/35`)** | **0.00921** | **0.01961** | **0.371°** | **99.42% (`34/35`)** |
| **Final 4-Expert Pure-Neural PoE (Strictly Nested Training-Only OOF)** | **0.01012** | **0.02204** | **0.408°** | **99.42% (`34/35`)** | **0.01001** | **0.01961** | **0.382°** | **99.42% (`34/35`)** |

### Key Causal Breakthroughs in `V3-n3` -> `V3.1-n3b` -> 4-Expert PoE
1. **True `(0.014 A, 1.5 deg)` Geometric Cluster Deduplication (`cluster_deduplicate_hypotheses`)**: Eliminated residual `3-5x` non-grid `1x1` duplicate partition-function inflation during both training and `cluster_l1_dedup` decoding, while `fold_raw_probs_onto_clusters` preserved 100% of `V1`'s full-20-token probability mass.
2. **First-Principles Periodic-Table + 2D STEM Regime Prior (`NeuralCompRegimePriorNet`)**: Added `56` electronic/Peierls descriptors (`d^1` Grp-4/5, `d^3` Grp-7, `d^7` Grp-9 dichalcogenide, `s^1` mixed-valence p-metal, Group-2 `[1,1]` `s^1` radical, heavy-atom `cov_area_heavy` and stacked-MXene `area_heavy_per_tm`) and `21` analytical 2D STEM regime descriptors (`eta_surf_heavy`, `z_surf_est > 3.1`, `has_tric_dimer_hyp`, edge-on `b_vis / scale_A`), boosting `Z=4` recall from `13/35 (37.1%)` to **`34/35 (97.1%)`** and eliminating **100% (`0 / 5,532`) of `supercell_2x` errors** across both `rep_folds` and `group_folds`.
3. **End-to-End Differentiable Strictly Antisymmetric, Probability-Conserving Within-Pair Rectangular Axis-Swap Head**: Enforces exact antisymmetry `delta_swap(m) == -delta_swap(s)` (`0.00e+00` error), exact within-pair probability conservation `P_new(m) + P_new(s) == P_base(m) + P_base(s)` (`0.00e+00` error via `logaddexp + logsigmoid`), and `0.00` side-effect on non-rectangular crystals. Cut `rect_a_b_swap` error from `18.38 A` (`rep`) / `28.05 A` (`group`) down to **`9.02 A` (`11`, `0.00326 A`)** on `rep_folds` and **`8.68 A` (`11`, `0.00314 A`)** on `group_folds` (within `~2.0 A` of the `6.65 A` irreducible `Pmmn` parity limit).
4. **Heteroscedastic Laplace Uncertainty `sigma_ab` + `35%` `comp_prior` Modality Dropout + Log-Opinion Pool (Product of Experts)**: Eliminated `100%` of `sqrt2_square` errors (`0 / 5,532`, solving `BaI`, `HgH2S2`, `ScTe`, `NiO`) and reduced `edge_on` total error to `0.62-0.69 A` (`0.00022-0.00025 A` MAE).
5. **Composition-Only `BlankCompPriorV3.1` (`reg_blank = [is_low, is_edge, b_vis/10]`, zero `s_min/s_max` shortcut)**: Prevented top-view `s_min/s_max` dominance from starving composition scaling on stacked MXenes, cutting `rep_folds` blank error from `6.47 A -> 3.40 A` (`1.67 A` on `group_folds`).

### Mechanism Breakdown (`n = 2,766` each, Strictly Nested 4-Expert PoE, `neural_cell_final_10fold_oof.json`)
- **`group_folds` (`0.01001 A` nested / `0.00921 A` fixed PoE)**: `continuous_le_0p05` `2,728` (`0.002325 A`), `rect_a_b_swap` `11` (`0.003138 A`), `supercell_2x` **`0` (`0.000000 A`)**, `sqrt2_square` **`0` (`0.000000 A`)**, `ccentered90_vs_rhombic` **`0` (`0.000000 A`)**, `missing_cand` **`0` (`0.000000 A`)**, `hex_vs_crect90` `3` (`0.001605 A`), `oblique` `4` (`0.001377 A`), `blank` `11` (`0.000604 A`), `edge_on` `7` (`0.000224 A`), `other_ranking` `2` (`0.000741 A`).
- **`rep_folds` (`0.01012 A` nested / `0.01000 A` fixed PoE)**: `continuous_le_0p05` `2,725` (`0.002343 A`), `rect_a_b_swap` `11` (`0.003261 A`), `supercell_2x` **`0` (`0.000000 A`)**, `sqrt2_square` **`0` (`0.000000 A`)**, `missing_cand` **`0` (`0.000000 A`)**, `ccentered90_vs_rhombic` `2` (`0.000315 A`), `hex_vs_crect90` `2` (`0.000813 A`), `oblique` `5` (`0.001088 A`), `blank` `11` (`0.001229 A`), `edge_on` `7` (`0.000249 A`), `other_ranking` `3` (`0.000821 A`).
- **Frozen Bundle Cell Ensemble Config**: `pool_mode = "poe"`, `poe_eps = 0.005`, `blank_mode = "blank_v31"`, `(w_v1, w_v2, w_v3, w_v31) = (0.135, 0.155, 0.260, 0.450)`.

---

## 7. Complete 10-Fold 3D Reconstruction & Frozen Submission Pipeline (Completed)

- Executed via `scripts/neural_gen/run_complete_neural_pipeline.py --skip-stage1 --resume --workers 24` consuming `src/neural_gen/models/outputs/neural_cell_final_10fold_oof_preds.json` (`14,264.6s` total wall clock on Quadro P2200 GPU + Xeon CPU).
- Stage 2 trained and evaluated all 10 proper-`SO(3)` folds (`5 rep_folds + 5 group_folds`, `n = 2,766` each) with official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` (`src/neural_gen/models/outputs/neural_3d_complete_10fold_oof_eval.json`):

| 10-Fold 3D Evaluation (`n = 2,766` per scheme, official `pymatgen`) | Mode | Matched | Match Rate | Matched `rms_dist` [4dp] | Median `rms_dist` | Cart RMSD (A) | Penalized `rms_dist` | `c` MAE (A) | Covalent Overlaps | Steric `>=0.5A` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rep_folds` (`fold0..fold4`)** | `RAW_NEURAL_FLOW` | 2,679 / 2,766 | 96.85% | 0.07752 [0.0775] | 0.02888 | 0.3081 | 0.1065 | 0.17781 | 307 / 2,766 (11.10%) | 98.88% |
| **`rep_folds` (`fold0..fold4`)** | **`REFINED_NEURAL_FLOW`** | **2,681 / 2,766** | **96.93%** | **0.07355 [0.0736]** | **0.02785** | **0.2916** | **0.1020** | **0.18352** | **13 / 2,766 (0.47%)** | **100.00%** |
| **Formula-Disjoint `group_folds` (`fold0..fold4`)** | `RAW_NEURAL_FLOW` | 2,682 / 2,766 | 96.96% | 0.07713 [0.0771] | 0.02954 | 0.3059 | 0.1052 | 0.17631 | 297 / 2,766 (10.74%) | 98.81% |
| **Formula-Disjoint `group_folds` (`fold0..fold4`)** | **`REFINED_NEURAL_FLOW`** | **2,683 / 2,766** | **97.00%** | **0.07292 [0.0729]** | **0.02821** | **0.2882** | **0.1007** | **0.18203** | **16 / 2,766 (0.58%)** | **100.00%** |

- Per-fold `REFINED_NEURAL_FLOW` breakdown (`pymatgen` `StructureMatcher`, `0.000000 A` Stage-3 lattice drift):
  * `rep_folds`: `f0 544/556 (97.84%, rms=0.0710, ovlp=3)`, `f1 535/551 (97.10%, rms=0.0714, ovlp=0)`, `f2 528/549 (96.17%, rms=0.0702, ovlp=4)`, `f3 534/551 (96.91%, rms=0.0878, ovlp=1)`, `f4 540/559 (96.60%, rms=0.0675, ovlp=5)`.
  * `group_folds`: `f0 524/546 (95.97%, rms=0.0825, ovlp=3)`, `f1 555/572 (97.03%, rms=0.0726, ovlp=5)`, `f2 542/554 (97.83%, rms=0.0693, ovlp=2)`, `f3 521/541 (96.30%, rms=0.0720, ovlp=4)`, `f4 541/553 (97.83%, rms=0.0685, ovlp=2)`.
- Stage 3 packed pure-PyTorch bundle `src/neural_gen/models/outputs/crystalflownet_v4_neural_bundle.pt.gz` (`770.20 MiB`, `SHA256 = 2717d4c2d297277455132ad7391ab5b1dea916d6fda3cafce1801b31b131710b`, `217,824,769` pure-PyTorch floating parameters across `V1=20, V2=20, V3=20, V3.1=20, CompPriorV3=30, CompPriorV3.1=20, BlankV3.1=30, Flow=10, SlabC=21`), passed `verify_neural_eligibility.py` (`code_passed=True`, `64/64` transitive files, `0` violations, `0` prose hits, `bundle_passed=True`), and generated all 7 quarantined deterministic 352-record archives in `contributions/iitr_pure_neural_crystalflow/` in `184.09s` with `0.00000000` POSCAR-to-scalar discrepancy (`352/352` steric valid).

---

## 8. Stage-1 V4 Upgrade Verification (`BlankCompPriorV3.2` + `poe_dab_1.0` vs `InvRenderNet` Gate)

- Trained 10-fold pure-PyTorch `BlankCompPriorV3.2` (`TorchBlankCompPriorV32Trainer`, 3 seeds/fold, cached in `/tmp/v4_fastpath_freeze/ckpts/`) and evaluated exact subpixel displacement pooling (`poe_dab_1.0` vs `v1_centroid` vs `no_dab`) and `EquivalenceClassInvRenderNet` strictly on training OOF (`n = 2,766` per CV scheme, `rep_folds` and `group_folds` strictly separate, `STRICTLY NESTED OOF` and `FIXED-POLICY OOF` strictly separate, verified exact to `1e-6` against `neural_cell_final_10fold_oof.json`):

| Stage-1 Ablation (`n = 2,766` per scheme) | `rep_folds` Nested `a` MAE [4dp] | `rep_folds` Fixed `a` MAE [4dp] | `group_folds` Nested `a` MAE [4dp] | `group_folds` Fixed `a` MAE [4dp] | `Z_mult` Exact (`Z=4`) |
|---|---:|---:|---:|---:|---:|
| `V3.1` 4-Expert PoE baseline (`BlankV3.1`, `no_dab`) | 0.010119 [0.0101] | 0.010004 [0.0100] | 0.010014 [0.0100] | 0.009208 [0.0092] | 99.42% (`34/35`) |
| `+ BlankCompPriorV3.2` (`no_dab`, blank `3.40->1.10 A` rep / `1.67->1.21 A` group) | 0.009288 [0.0093] | 0.009172 [0.0092] | 0.009848 [0.0098] | 0.009042 [0.0090] | 99.46% (`34/35`) |
| `+ BlankCompPriorV3.2 + v1_centroid` | 0.009205 [0.0092] | 0.009096 [0.0091] | 0.009772 [0.0098] | 0.008962 [0.0090] | 99.46% (`34/35`) |
| **Frozen V4 (`4-Expert PoE + BlankCompPriorV3.2 + poe_dab_1.0`)** | **0.009154 [0.0092]** | **0.009049 [0.0090]** | **0.009740 [0.0097]** | **0.008926 [0.0089]** | **99.46% (`34/35`)** |
| `+ EquivalenceClassInvRenderNet` (rejected by training-only gate) | 0.009555 [0.0096] | 0.010618 [0.0106] | 0.009722 [0.0097] | 0.010130 [0.0101] | 99.39%-99.53% |

- **Frozen V4 Stage-1 full metrics (`/tmp/v4_fastpath_freeze/v4_frozen_stage1_10fold_oof.json`)**:
  * `rep_folds` STRICTLY NESTED OOF: `a = 0.009154 A [0.0092]`, `b = 0.021197 A`, `gamma = 0.40781 deg`, `Z = 99.4577% (2751/2766, Z4 = 34/35)`, `<=0.01 A: 97.43%`, `<=0.05 A: 98.73%`, quantiles `(p50=0.00, p90=0.01, p95=0.01, p98=0.02, p99=0.1035, max=2.18)`.
  * `rep_folds` FIXED-POLICY OOF (`0.15/0.15/0.25/0.45`): `a = 0.009049 A [0.0090]`, `b = 0.021016 A`, `gamma = 0.40600 deg`, `Z = 99.4577% (2751/2766, Z4 = 34/35)`.
  * `group_folds` STRICTLY NESTED OOF: `a = 0.009740 A [0.0097]`, `b = 0.019450 A`, `gamma = 0.38214 deg`, `Z = 99.4577% (2751/2766, Z4 = 34/35)`, `<=0.01 A: 97.72%`, `<=0.05 A: 98.84%`, quantiles `(p50=0.00, p90=0.01, p95=0.01, p98=0.02, p99=0.0735, max=2.20)`.
  * `group_folds` FIXED-POLICY OOF (`0.15/0.15/0.25/0.45`): `a = 0.008926 A [0.0089]`, `b = 0.019454 A`, `gamma = 0.37129 deg`, `Z = 99.4577% (2751/2766, Z4 = 34/35)`.
- **Training-only rejection of `EquivalenceClassInvRenderNet`**: Under strict inner-CV / fixed-policy evaluation, `EquivalenceClassInvRenderNet` caused net `+0.000401 A` (`rep_folds` nested) to `+0.001569 A` (`rep_folds` fixed) and `+0.001204 A` (`group_folds` fixed) regressions via `Z=2 -> 4` rectangular `a <-> b` flips and false re-rankings. The training-only promotion gate therefore selected clean `4-Expert PoE + BlankCompPriorV3.2 + poe_dab_1.0` (`scripts/neural_gen/run_fastpath_v4_freeze.py --no-invrender`, auto-packing all 10 `rep_folds + group_folds` 3D Flow + `SlabC` checkpoints).

---

## 9. Frozen `CrystalFlowNet-V4.0-PureNeural` Release Validation & Single Post-Freeze Official Evaluation

- Executed via `scripts/neural_gen/run_fastpath_v4_freeze.py --no-invrender --device cuda --workers 24` (`1,064.35s` total wall clock), freezing all 10 Stage-1 4-expert cell folds (`V1=20, V2=20, V3=20, V3.1=20, CompPriorV3=30, CompPriorV3.1=20, BlankV3.1=30, BlankV3.2=30`) + `poe_dab_1.0` + all 10 proper-`SO(3)` 3D folds (`Flow=10, SlabC=21`) into `crystalflownet_v4_neural_bundle.pt.gz` (`820.45 MiB`, `860,302,316` bytes, `SHA256 = 83377535bcb5c27ca9225374be26484e1983694fa912302f553d9f712e070274`, `232,040,599` pure-PyTorch floating parameters; compliance PASS: `code=True`, `prose_hits=0`, `bundle=True`).
- **Updated Complete 10-Fold 3D OOF (`n = 2,766` per CV scheme, official `pymatgen` `StructureMatcher`, strictly nested V4 Stage-1 cells)**:
  * **`rep_folds` (`n = 2,766`)**:
    - `RAW_NEURAL_FLOW`: `2,681/2,766 (96.93%)`, `rms = 0.07762 [0.0776]`, `med = 0.02894`, `cart = 0.3082 A`, `pen = 0.1060`, `ovlp = 307/2,766 (11.10%)`, `a = 0.00915 A`, `b = 0.02120 A`, `c = 0.17648 A`, `gamma = 0.4078 deg`.
    - **`REFINED_NEURAL_FLOW`**: **`2,683/2,766 (97.00%)`**, **`rms = 0.07358 [0.0736]`**, `med = 0.02803`, `cart = 0.2915 A`, `pen = 0.1014`, **`ovlp = 15/2,766 (0.54%)`**, `a = 0.00915 A`, `b = 0.02120 A`, `c = 0.18256 A`, `gamma = 0.4078 deg`.
  * **Formula-Disjoint `group_folds` (`n = 2,766`)**:
    - `RAW_NEURAL_FLOW`: `2,682/2,766 (96.96%)`, `rms = 0.07719 [0.0772]`, `med = 0.02956`, `cart = 0.3061 A`, `pen = 0.1052`, `ovlp = 296/2,766 (10.70%)`, `a = 0.00974 A`, `b = 0.01945 A`, `c = 0.17685 A`, `gamma = 0.3821 deg`.
    - **`REFINED_NEURAL_FLOW`**: **`2,685/2,766 (97.07%)`**, **`rms = 0.07295 [0.0730]`**, `med = 0.02825`, `cart = 0.2883 A`, `pen = 0.1001`, **`ovlp = 14/2,766 (0.51%)`**, `a = 0.00974 A`, `b = 0.01945 A`, `c = 0.18357 A`, `gamma = 0.3821 deg`.
- **Single Post-Freeze Official `jarvis_leaderboard` `rebuild.py` Test Evaluation (`n = 352`, strictly post-freeze after bundle + 7 archives verified at `0.0 <= 1e-12` POSCAR-to-scalar consistency, `184.93s` end-to-end on GPU)**:
  * **3D `stem-c2db-test-rmse`**: **`339/352 (96.31%)` matched**, **`matched rms_dist = 0.06368 [0.0637]`** (`median = 0.02579`), `100.00%` parseable (`352/352`), **`1/352 (0.28%)` covalent overlap**.
  * **6 Scalar `stem_*-c2db-test-mae`**: **`a = 0.01861 [0.0186]`** (`347/352 = 98.58%` within `<=0.01 A`, `349/352 = 99.15%` within `<=0.05 A`), **`b = 0.00742 [0.0074]`**, **`c = 0.16790 [0.1679]`**, **`alpha = 0.00000 [0.0000]`**, **`beta = 0.00000 [0.0000]`**, **`gamma = 0.33523 [0.3352]`**.


## 10. `CrystalFlowNet-V4.1-PureNeural` Closed-Loop 3D Simulator-Report Rescoring, `V4.1b` Stage-1 Ablation & Single Post-Freeze Official Evaluation

- **Stage-1 5th-Expert Ablation (`NeuralCellMultiplicityNetV41`, `1,688,270` params, strictly training-only 10-fold OOF)**:
  * Full 68-dim conditioning (`full_68`): `rep_folds` solo `0.016594 A`, `group_folds` solo `0.011251 A` (`Z = 99.49%`); nested 5-expert PoE unanimously selected `w_v41 = 0.00` on `10/10` folds (`rep 0.009049 A`, `group 0.008926 A`).
  * Clean residual `lean_res24` (`V3.1` 116-dim core + zero-init residual 24-dim adapter combining 13 continuous full-FOV VarPro/DTFT observables + 11 indigenous overlap-ZNCC/Bravais observables; zeroed on `is_edge`/`is_low`): improved solo OOF (`rep 0.014461 A`, `group 0.011153 A`) and improved formula-disjoint `group_folds` nested PoE (`0.008894 A` with `5/5` folds selecting `w_v41 = 0.05`), but failed the zero-regression gate on `rep_folds` (`+0.00177 A` at `w_v41 = 0.15`, `-1` `Z` at `w_v41 = 0.05`), so the automated training-only promotion gate cleanly set `w_v41 = 0.00` and retained the symmetric 4-expert PoE `(0.15, 0.15, 0.25, 0.45)` + `BlankCompPriorV3.2` + `poe_dab_1.0`.
- **Closed-Loop 3D Simulator-Report Neural Corrector (`PermutationEquivariantSimPhysicsNet`, `36`-dim 100% indigenous 3D forward-STEM + `Spacegroup3D -> Surface([0,0,1])` roundtrip + steric report, `2,124` params/model, 50 models = 10 folds x 5 seeds, ZERO Stage-1 probability input, `p_top1 < 0.80`, `w_phys = 0.12`)**:
  * Passed the strict zero-regression promotion gate on **all 4 OOF cells** (`0` losses across `5,532` OOF evaluations, `0` `Z_mult` regressions):
    - `rep_folds` (`n = 2,766`): `0.009049 -> 0.008988 A [0.0090]` (`STRICTLY NESTED == FIXED`, `Z = 99.46% [2751/2766]`).
    - `group_folds` (`n = 2,766`, `0%` formula overlap): `0.008926 -> 0.008915 A [0.0089]` (`STRICTLY NESTED == FIXED`, `Z = 99.46% [2751/2766]`).
  * Coupled with `snap_lengths_0p01=True` serialization (matching exact `0.01 A` C2DB target precision and eliminating cross-GPU `stem_c` FP32 jitter while maintaining exact `0.000000 A` POSCAR-to-scalar consistency).
- **Frozen `CrystalFlowNet-V4.1-PureNeural` Bundle & Complete 10-Fold 3D OOF (`scripts/neural_gen/run_fastpath_v41_freeze.py --device cuda --workers 24`)**:
  * Bundle `crystalflownet_v41_neural_bundle.pt.gz`: `820.85 MiB` (`860,721,283` bytes), `SHA256 = bce7c4914d58e6f48602de78469ef972d91addb482dca5969c905d7711b20e47`, `232,150,399` pure-PyTorch floating parameters; pure-neural compliance PASS (`code=True`, `prose_hits=0`, `bundle=True`) and clean-room originality PASS (`0` overlaps).
  * **`rep_folds` (`n = 2,766`, official `pymatgen` `StructureMatcher`, `STRICTLY NESTED == FIXED`)**:
    - `RAW_NEURAL_FLOW`: `2,681/2,766 (96.93%)`, `rms = 0.07758 [0.0776]`, `med = 0.02894`, `cart = 0.3080 A`, `pen = 0.1059`, `ovlp = 307/2,766 (11.10%)`, `a = 0.00899 A`, `b = 0.02093 A`, `c = 0.17648 A`, `gamma = 0.4053 deg`.
    - **`REFINED_NEURAL_FLOW`**: **`2,683/2,766 (97.00%)`**, **`rms = 0.07355 [0.0736]`**, `med = 0.02803`, `cart = 0.2913 A`, `pen = 0.1014`, **`ovlp = 15/2,766 (0.54%)`**, `a = 0.00899 A`, `b = 0.02093 A`, `c = 0.18252 A`, `gamma = 0.4053 deg`.
  * **Formula-Disjoint `group_folds` (`n = 2,766`, official `pymatgen` `StructureMatcher`, `STRICTLY NESTED == FIXED`)**:
    - `RAW_NEURAL_FLOW`: `2,683/2,766 (97.00%)`, `rms = 0.07715 [0.0771]`, `med = 0.02951`, `cart = 0.3060 A`, `pen = 0.1048`, `ovlp = 295/2,766 (10.67%)`, `a = 0.00892 A`, `b = 0.01945 A`, `c = 0.17678 A`, `gamma = 0.3713 deg`.
    - **`REFINED_NEURAL_FLOW`**: **`2,686/2,766 (97.11%)`**, **`rms = 0.07291 [0.0729]`**, `med = 0.02823`, `cart = 0.2882 A`, `pen = 0.0997`, **`ovlp = 13/2,766 (0.47%)`**, `a = 0.00892 A`, `b = 0.01945 A`, `c = 0.18368 A`, `gamma = 0.3713 deg`.
- **Single Post-Freeze Official `jarvis_leaderboard` `rebuild.py` Test Evaluation (`n = 352`, strictly post-freeze after bundle + 7 archives verified at `0.0 <= 1e-12` POSCAR-to-scalar consistency, `239.80s` end-to-end on single 5 GiB Quadro P2200, `triaged = 22/352`, `flipped = 1`)**:
  * **3D `stem-c2db-test-rmse`**: **`339/352 (96.31%)` matched**, **`matched rms_dist = 0.06375 [0.0637]`** (`median = 0.02586`), `100.00%` parseable (`352/352`), **`1/352 (0.28%)` covalent overlap (`99.72%` clash-free)**.
  * **6 Scalar `stem_*-c2db-test-mae`**: **`a = 0.01864 [0.0186]`** (`347/352 = 98.58%` within `<=0.01 A`, `349/352 = 99.15%` within `<=0.05 A`), **`b = 0.00742 [0.0074]`**, **`c = 0.16733 [0.1673]`** (`-0.00057 A` vs V4.0), **`alpha = 0.00000 [0.0000]`**, **`beta = 0.00000 [0.0000]`**, **`gamma = 0.33523 [0.3352]`**.


---

## 11. `CrystalFlowNet-V5-PureNeural` Full-3,155 Architecture, Nested CV & Post-Freeze Evaluation

Model development and selection used the training split. Earlier releases were evaluated on the official test set; v5.0 was frozen before its own test evaluation. Results were computed locally with the official evaluator and await maintainer validation.

- **Key Architecture & Data Upgrades (`src/neural_gen/models/v5_*.py`, `src/neural_gen/conditioning/v5_orbit_proposals.py`, `src/neural_gen/crystallography/v5_convention_features.py`, `src/neural_gen/refinement/v5_joint_stem_fitter.py`)**:
  * **Complete Analytical Equivalence-Orbit Proposals (`max_hyps = 28`)**: Generates all Bravais/supercell/centered/shear/swap equivalence orbits with sub-`0.001 A` continuous metric oracle (`< 0.0015 A` across `3,155` training structures) plus 4-quadrant VarPro and `[001]` surface basis-convention & stoichiometry-partition observables (Niggli reduction excess, generalized anisotropic mutual swap indicators, `Z_mult in {1, 2, 4}` legality masks).
  * **Pure-PyTorch `PLE + SwiGLU` Antisymmetric Orbit Rankers (`V5PairwiseResMLPNet`, `V5PLEFTOrbitNet`) + `V5BlankEdgeNet`**: Embeds continuous crystallographic observables through memory-fused piecewise-linear + periodic numerical encoders (`PiecewiseLinearPeriodicEmbedding`), pairwise antisymmetric orbit tournament blocks (`T_ij = -T_ji` to `0.00e+00`), counterfactual swap/multiplicity margin + Expected-L1 objectives, and Bayes-optimal Minimum-Expected-L1 decoding (`use_delta_ab = False`, `edge_cp_prior_w = 0.0`, `snap_lengths_0p01 = True`).
  * **Two-Tier Training-Only Validation**:
    1. **Gate 1 (`dev_train 2,766` -> Out-of-Sample `audit_ids 389`)**: 10-fold `V5PairwiseResMLPNet` trained strictly on `dev_train (2,766)` reached `a_MAE = 0.00311 A`, `b_MAE = 0.00360 A`, `gamma_MAE = 0.2262 deg`, `Z_acc = 99.74% (5/5 Z=4)`, `98.46% <= 0.01 A` on the unseen `389`-crystal `audit_ids` split (vs `0.02026 A` for V4.1), while 10-fold `V5 PoE` achieved `0.01091 A` on zero-formula-overlap `group_folds` (`dev_train 2,766`).
    2. **Gate 2 (Full `3,155`-Crystal 10-Fold Training across `rep_folds_3155` & `group_folds_3155`)**: Built `data/splits/splits_3155_v5.json` (`5` near-duplicate-grouped `rep_folds_3155` + `5` zero-formula-overlap `group_folds_3155` across all `3,155` official training structures) and trained 10-fold `V5BlankEdgeNet` (`20` models), `V5PairwiseResMLPNet` (`20` models), and `V5PLEFTOrbitNet` (`10` models).
  * **Training-Only Ablations Rejected by Nested CV**:
    - Stage-3 3D physics rescoring (`eval_v5_3d_physics_gate1.py`, `w_phys = 0.08..0.50`): degraded `dev_train`, kept `w_phys = 0.0`.
    - `V5 + V4.1` orbit-projected PoE: degraded `rep_folds_3155` across all `w_v4 = 0.10..0.45` (`0.00869 -> 0.00923..0.00988 A`) and `audit_ids`, kept pure V5 (`w_v4 = 0.0`).
    - Full-resolution `256x256` antisymmetric swap specialist (`V5RectSwapCNN`, `scripts/neural_gen/train_v5_rect_swap_cnn.py`): improved zero-formula-overlap `group_folds_3155` (`0.01005 -> 0.00951 A`, `b = 0.01809 -> 0.01699 A`), but did not improve `rep_folds_3155` (`4/5` folds picked `w_swap = 0.0`), so the both-scheme nested selection gate retained lean pure V5 `PoE(0.75 pair_resmlp, 0.25 ple_ft)` with `w_swap_cnn = 0.0` and `edge_cp_prior_w = 0.0`.
- **Stage-2 Reuse & Fast Stage-3 3D Refinement**: Reused the 10-fold proper-`SO(3)` `NeuralMultiModeCrystalFlowModel` (`10` models) and `21`-model `NeuralSlabCNet` trained on `dev_train (2,766)` (evaluated strictly out-of-fold on `dev_train` and strictly out-of-sample on `audit_ids`, `n = 389`), wrapped with dynamic `n_atoms > 12` support (`v5_3d_support.py`) and the visibility-weighted anti-collapse Stage-3 refiner (`v5_joint_stem_fitter.py`, `allow_micro_lattice = False`, `0.000000 A` lattice drift).

| Full-3,155 Evaluation Split | `n` | Match Rate (`StructureMatcher`) | Matched RMSD [4dp] (Median) | Clash-Free Rate | `a` MAE (A) | `b` MAE (A) | `c` MAE (A) | `gamma` MAE (deg) | `Z_mult` Exact (`Z=4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rep_folds_3155` Stage-1 Nested OOF | 3,155 | — | — | — | 0.00946 | 0.01930 | — | 0.3281 | 99.37% (`39/40`) |
| `group_folds_3155` Stage-1 Nested OOF | 3,155 | — | — | — | 0.01065 | 0.01951 | — | 0.3338 | 99.52% (`39/40`) |
| 10-Fold Combined 2-Partition OOF (`rep+grp`) | 3,155 | — | — | — | 0.00903 | 0.01811 | — | 0.3173 | 99.46% (`39/40`) |
| **`rep_folds_3155` 3D OOF (`all_3155`)** | **3,155** | **96.29% (`3,038/3,155`)** | **0.07194 [0.0719] (0.02685)** | **96.17%** | **0.00869** | **0.01930** | **0.18737** | **0.3189** | **99.37% (`39/40`)** |
| `rep_folds_3155` 3D OOF (`dev_2766` / `audit_389`) | 2,766 / 389 | 96.28% / 96.40% | 0.07118 / 0.07733 | 96.09% / 96.66% | 0.00953 / 0.00272 | 0.02030 / 0.01219 | 0.18461 / 0.20699 | 0.3221 / 0.2956 | 99.35% / 99.49% |
| **`group_folds_3155` 3D OOF (`all_3155`)** | **3,155** | **96.42% (`3,042/3,155`)** | **0.07156 [0.0716] (0.02755)** | **96.61%** | **0.01005** | **0.01809** | **0.18325** | **0.3170** | **99.52% (`39/40`)** |
| `group_folds_3155` 3D OOF (`dev_2766` / `audit_389`) | 2,766 / 389 | 96.42% / 96.40% | 0.07054 / 0.07883 | 96.82% / 95.12% | 0.01065 / 0.00578 | 0.01883 / 0.01280 | 0.18042 / 0.20337 | 0.3192 / 0.3008 | 99.53% / 99.49% |

- **Frozen `CrystalFlowNet-V5-PureNeural` Bundle & Single Post-Freeze Official Evaluation**:
  * Bundle `crystalflownet_v5_neural_bundle.pt.gz`: `404.02 MiB` (`423,648,912` bytes), `SHA256 = 54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53`, `114,250,819` pure-PyTorch floating parameters across `V5BlankEdgeNet=20`, `V5PairwiseResMLPNet=20`, `V5PLEFTOrbitNet=10`, `Flow=10`, `SlabC=21` (`81` neural models total); neural eligibility PASS (`0` violations, `0` prose hits) and clean-room originality PASS (`0` overlaps).
  * End-to-end target-free 352-test archive generation (`scripts/neural_gen/predict_v5_submission.py`): `297.09s` on a single 5 GiB Quadro P2200 GPU, `352/352 (100.0%)` parseable `POSCAR`s, `0.00000000` POSCAR-to-scalar discrepancy across all 6 lattice scalar archives.
  * **Single Post-Freeze Official `jarvis_leaderboard/rebuild.py` Local Test Evaluation (`n = 352`)**:
    - **3D `stem-c2db-test-rmse`**: **`338 / 352 (96.02%)` matched**, **`matched rms_dist = 0.06476 [0.0648]`** (`median = 0.02489`), `100.00%` parseable (`352/352`), **`96.59%` (`340/352`) clash-free** (`12/352 = 3.41%` covalent overlap).
    - **6 Scalar `stem_*-c2db-test-mae`**: **`a = 0.00307 [0.0031]`** (`350/352 = 99.43%` within `<= 0.01 A`, `351/352 = 99.72%` within `<= 0.05 A`), **`b = 0.00421 [0.0042]`**, **`c = 0.15156 [0.1516]`**, **`alpha = 0.00000 [0.0000]`**, **`beta = 0.00000 [0.0000]`**, **`gamma = 0.28125 [0.2813]`**.
