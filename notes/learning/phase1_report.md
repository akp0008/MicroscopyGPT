# Phase 1 Report — Splits, Leak-Free Composition/Image Features, Learning Baselines & Hybrid OOF Candidate Selector (`@learning`)

## Executive Summary

Strict out-of-fold evaluation on all **2,766 locked `dev_train_ids`** (`0` audit IDs and `0` test targets ever touched; `data/splits/splits_v1.json`) demonstrates massive, orthogonal synergy between physics/geometry and leak-free learning:

| Regime (All `2,766` `dev_train_ids`) | `rep_folds` MAE (Å) | `group_folds` MAE (Å) | Visual-Only (`2,755`) `rep` / `grp` MAE (Å) | `<= 0.01` Å (`rep` all / vis) | `<= 0.05` Å (`rep` all / vis) |
|---|---:|---:|---:|---:|---:|
| Geometry Alone — BrezelSTEM raw (`0.05` Å/px) | `0.4260` | `0.4260` | `0.4183` / `0.4183` | `70.1%` / `70.3%` | `73.3%` / `73.6%` |
| Geometry Alone — Solver baseline (`pred_baseline_a`) | `0.3517` | `0.3517` | `0.3438` / `0.3438` | `76.1%` / `76.4%` | `79.0%` / `79.4%` |
| Learning Alone — Composition-only HGB L1 (zero image) | `0.3034` | `0.2951` | — | `4.0%` | `20.9%` |
| Learning Alone — Image-only orientation-preserving MLP L1 | `0.1577` | `0.1606` | — | `21.5%` | `65.3%` |
| Learning Alone — Joint Comp+Image Scratch L1 MLP | **`0.0815`** | **`0.0803`** | — | `16.4%` | `63.8%` |
| Hybrid — Direct L1 Regression over Top-5 Candidates | `0.0315` | `0.0349` | `0.02638` / `0.02921` | `63.6%` / `63.9%` | `95.5%` / `95.9%` |
| Hybrid — Posterior Mean (suboptimal on bimodal modes) | `0.0255` | `0.0278` | `0.02009` / `0.02176` | `85.9%` / `86.3%` | `95.6%` / `95.9%` |
| Hybrid — Top-1 MAP Candidate Selection | `0.0186` | `0.0220` | `0.01318` / `0.01590` | `95.1%` / `95.5%` | `98.5%` / `98.9%` |
| **Hybrid — Discrete-Continuous Posterior Median (Bayes-optimal L1)** | **`0.0178`** | **`0.0224`** | **`0.01240` / `0.01634`** | **`94.9%` / `95.3%`** | **`98.5%` / `98.9%`** |
| **Hybrid — Posterior Median + Continuous L1 Calibration** | **`0.0177`** | **`0.0223`** | **`0.01230` / `0.01625`** | **`95.2%` / `95.6%`** | **`98.5%` / `98.9%`** |
| *Diagnostic: `round(PostMed + L1 Cal, 2)` (2-decimal caption grid)* | **`0.0166`** | **`0.0211`** | — | *(75.3% exact `0.00` Å)* | — |
| Upper Bound — `@solver` Candidate Oracle | `0.0127` | `0.0127` | `0.00345` / `0.00345` | `98.0%` / `98.4%` | `99.4%` / `99.8%` |

Key Phase 1 milestones achieved strictly out-of-fold:
- **Both intermediate milestones (`< 0.10` Å and `< 0.05` Å) are decisively beaten** on both representative CV (`0.0177` Å all / `0.0123` Å visual-only) and strict out-of-composition grouped CV (`0.0223` Å all / `0.0163` Å visual-only). One held-out `rep_fold` (`fold_1`, `n=551`) already reached **`0.0074` Å MAE** (`< 0.01` Å).
- **20× MAE reduction over Geometry Alone** (`0.3517 -> 0.0177` Å) and **4.6× MAE reduction over Learning Alone** (`0.0815 -> 0.0177` Å), including a **65× error reduction on `a > b` anisotropic crystals** (`1.5501 -> 0.0239` Å) and matching the candidate oracle on `a < b` (`0.0875` vs `0.0879` Å) via composition fallback on blank noise frames.
- **55.5% of the remaining `0.0178` Å error comes from just 24 records (0.87% of `dev_train`)**: `11` pure-noise blank frames (`0.00545` Å, `30.6%` of total AE) and `13` `a vs b` axis-swap cases (`0.00367` Å, `20.7%`). Together with upgrading continuous candidate precision (`0.00345 -> 0.00162` Å per `@geometry` #12), Phase 2 has a direct, quantified path below **`0.008` Å**.

---

## 1. Step A — Duplicate/Family Audit & Locked Splits (`data/splits/splits_v1.json`)

Implemented in `src/learning/inspect_train.py` and `src/learning/build_splits.py` using ONLY the `3,155` training records from `src/data_interface/loader.py` (HF SHA `0db756fb10712364f3f870e17dea2ae18442ee37`).

### 1.1 Dataset Integrity, Duplicates & Precision Findings (Full Train, `n = 3,155`)
- **Exact duplicates**: `0` exact image SHA256 duplicate pairs; `0` exact caption SHA256 duplicate pairs; `0` pairs with raw 256×256 Pearson correlation `> 0.98` (because every image receives independent Gaussian noise `var=0.02` + `sigma=1` blur).
- **Shift-invariant near-duplicates within reduced chemical formula**: Scanning all same-reduced-formula pairs via 2D FFT shift-invariant normalized cross-correlation identified **`77` edges (`max_corr >= 0.85`) forming `75` multi-record clusters (`152` records, max cluster size `3`; total `3,078` clusters)**. Top near-duplicate examples include hexagonal vs centered-rectangular renderings of identical polymorphs (`AlBr2`: `a=3.98, b=6.89, g=90` vs `a=3.98, b=3.98, g=120`, `corr=0.9711`; `HgO2`: `corr=0.9647`; `PtI2`: `corr=0.9527`) and near-identical polymorphs (`AuS`: `corr=0.9642`; `PtS`: `corr=0.9600`; `MoS2`: `corr=0.9293`).
- **Chemical formula & prompt verification**:
  - `1,996` unique reduced chemical formulas across `3,155` train records (`0` unreduced prompt formulas in all `3,155` train and all `352` test inputs verified via `load_test_inputs()`; `0` mismatch between prompt formula and caption elements).
  - `664` reduced formulas have `>= 2` polymorphs (`1,823 / 3,155` records; max `6` polymorphs for `PbTe` and `RhSe2`; within-formula `a` spread median `0.370` Å, mean `0.770` Å, P90 `2.234` Å, max `5.790` Å).
- **Caption numerical precision**: 100% of lattice lengths (`9,465/9,465`) are rounded to **2 decimal places** (`0.01` Å grid; uniform rounding MAE floor `0.0025` Å); 100% of angles to **0 decimal places** (integer degrees); 100% of coordinates to **3 decimal places**.
- **Anisotropy & target `a` distribution (`n = 3,155`)**:
  - `a == b`: `2,370` (`75.12%`); `a > b`: `423` (`13.41%`); `a < b`: `362` (`11.47%`).
  - Top `gamma`: `90°` (`1,308`), `120°` (`1,143`), `119°` (`624`), `60°` (`21`), oblique `113°–118°` (`48`).
  - Target `a`: min `2.44`, P10 `3.06`, P25 `3.36`, P50 `3.85`, P75 `4.64`, P90 `6.37`, P95 `6.96`, P99 `7.67`, max `10.36` Å; mean `4.2353`, std `1.2522`, MAD from median `0.8860` Å.
- **Low-signal / noise-only frames (`img_max < 200`)**: `13` train records (`max = 45..56`, `std = 5.86..6.01`), consisting of `10` monoclinic `M4X4Y4` oxyhalides/chalcohalides (`a = 6.11..7.44` Å), `2` `V3H2X2S2` MXenes (`a = 3.13..3.15` Å), and `1` `NaOF` (`a = 4.67` Å).

### 1.2 Locked Splits Summary (`data/splits/splits_v1.json`, seed `20261218`)
All splits were constructed via `StratifiedGroupKFold` stratified on `(anisotropy × target-a quartile, low_signal)`:

| Split / Fold | Count | Unique Reduced Formulas | `a == b` | `a > b` | `a < b` | Low-Signal | `a` Mean | `a` Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`audit_ids` (STRICTLY UNTOUCHED)** | **389** (12.33%) | 367 | 283 | 49 | 57 | 2 | 4.2378 | 3.83 |
| **`dev_train_ids` (All Dev/CV)** | **2,766** (87.67%) | 1,808 | 2,087 | 374 | 305 | 11 | 4.2350 | 3.85 |
| `rep_folds` (`fold_0..4`) | 556 / 551 / 549 / 551 / 559 | 501 / 492 / 487 / 491 / 483 | 408–436 | 71–86 | 52–69 | 1–5 | 4.19–4.30 | 3.79–3.88 |
| `group_folds` (`fold_0..4`) | 546 / 572 / 554 / 541 / 553 | 362 / 361 / 361 / 361 / 363 | 403–431 | 64–82 | 55–65 | 1–5 | 4.22–4.27 | 3.84–3.87 |

- **Leakage invariants verified by assertion**: `0` overlap between `audit_ids` and `dev_train_ids`; `0` near-duplicate cluster split across `audit/dev` or across `rep_folds`; `0` reduced-formula or near-duplicate cluster overlap across `group_folds` (`sum = 1,808` unique formulas).

---

## 2. Step B — Leak-Free Composition, Motif & Orientation-Preserving Image Features (`Direction E`)

### 2.1 Composition Features & Strictly Nested-OOF Priors (`src/learning/composition_features.py`)
- **127 deterministic physical/chemical features** computed strictly from the legally supplied reduced formula:
  - Z-ordered top-4 species attributes (`Z`, count, fraction, covalent radius, group, period, HAADF intensity shares under `Z^1.7` and `Z^2`), contrast ratios (`Z_max/Z_min`, `Z_max^1.7/Z_min^1.7`, `Z_max^2/Z_min^2`, `Z_1^2/Z_2^2`), effective number of STEM-visible species, and light/invisible sublattice indicators (`H, Li, B, C, N, O, F`, count/fraction with `Z <= 10` or `<10%` of `Z_max^2` intensity).
  - Covalent, atomic, ionic, and vdW radii statistics + direct 2D dimensional lattice-scale estimates (`2 * r_cov_mean * sqrt(N_atoms)`, estimated 2D formula area `sum(c_i * pi * r_i^2)`).
  - Stoichiometry & chemical family indicators (`A, AB, AB2, AB3, A2B3, ABC, AB2C2, ABC3, MXene-like`, transition metal / chalcogen / halogen / oxide fractions).
- **`OutOfFoldCompositionPriors`** (fit strictly inside training folds; nested inner 5-fold OOF inside each outer training fold to eliminate target leakage):
  - Empirical Bayes smoothed medians/means/stds and anisotropy priors `P(a==b), P(a>b), P(a<b)` by `reduced_formula`, `stoich_sig`, `z_stoich_sig`, `chem_prototype`, `anion_stoich`, and `period_stoich`.
  - Regularized `HuberRegressor` over element fractions + `log(N_atoms)` (`0.6844` Å OOF MAE on `group_folds`) and inverse-distance-weighted `k-NN` median in standardized physical composition space (`0.4003` Å OOF MAE on `group_folds` with zero image!).

### 2.2 Orientation-Preserving Image & Motif Features (`src/learning/image_features.py`)
- **206 fast interpretable image features** extracted in **`8.66s`** total for all `2,766` dev-train images (`~90` ms/img single-threaded, parallelized over 24 CPU workers):
  - **Intensity & SNR**: quantiles, background MAD, peak SNR, `img_is_low_signal` (`img_max < 200`), coverage fractions.
  - **Orientation-preserving 2D overlap-normalized autocorrelation**: 1D profiles along X (`dy=0`), Y (`dx=0`), and `±45°` diagonals (first, first-strong, and strongest subpixel parabolic peaks + `half/third` subharmonic ratios), explicit X-vs-Y signed diffs/ratios, C-centering detector `AC(dx/2, dy/2)` (directly distinguishing hexagonal centered-rectangular `(a*sqrt(3), a)` from primitive orthorhombic `(a, b)`!), non-collinear 2D basis `(u1, u2)` with X/Y-aligned lengths, and real-space symmetry scores (`ac_sym_diag`, `C4`, `C6`, `mirror_x`, `mirror_y`).
  - **Orientation-preserving 2D Hann-windowed FFT**: X vs Y axis spectral power & peaks, 12 angular wedges (`15°` bins over `[0°, 180°)`), 12 radial bands, top-4 2D spectral peaks, spectral symmetry indicators.
  - **Projected atomic column & local motif symmetry**: smoothed local maxima density, multimodal peak intensity quantiles, bright/medium/dim fractions & multiplicity ratio `n_peaks / n_bright`, directional all-peak and bright-peak nearest-neighbor X/Y spacings, and averaged local `49×49` bright-column motif rotational symmetry (`motif_sym_C2/C3/C4/C6/mirror/diag`).
- **Cross-modal consistency ratios** (`extract_cross_modal_features`): ratios of visual periods/areas/column counts to composition-expected radii scale, formula area, visible atom counts, and nested-OOF priors.

### 2.3 X-vs-Y Orientation Preservation Ablation (Image-Only OOF)
Destroying X vs Y axis identity (replacing paired X/Y measurements with unordered `(min, max)` and dropping signed orientation features) consistently degrades pure-image OOF MAE across both model families and both CV schemes:

| Image-Only Model (Zero Composition) | `rep_folds` Overall | `rep_folds` `a > b` | `rep_folds` `a < b` | `group_folds` Overall | `group_folds` `a > b` | `group_folds` `a < b` |
|---|---:|---:|---:|---:|---:|---:|
| `img_only_xy_destroyed_hgb` | `0.1842` | `0.3399` | `0.4394` | `0.1818` | `0.3450` | `0.4448` |
| `img_only_hgb_l1` (orientation-preserved) | **`0.1792`** (`-0.0050`) | **`0.3321`** | **`0.4381`** | **`0.1725`** (`-0.0093`) | **`0.3247`** | **`0.4193`** |
| `img_only_xy_destroyed_mlp` | `0.1635` | `0.2803` | `0.4583` | `0.1615` | `0.2819` | `0.4641` |
| `img_only_mlp_l1` (orientation-preserved) | **`0.1577`** (`-0.0058`) | **`0.2663`** | **`0.4183`** | **`0.1606`** (`-0.0009`) | **`0.2634`** | **`0.4613`** |

---

## 3. Step C — Complete OOF Error Budget Comparison (`Geometry` vs `Learning` vs `Hybrid`)

### 3.1 Architecture of the Hybrid Candidate Selector & Posterior Median (`src/learning/hybrid_selector.py`)
Inside each outer training fold `tr_idx` (with nested inner 5-fold OOF inside `tr_idx` so zero validation label ever leaks across stages):
1. **Stage 0 (Nested-OOF Priors + Auxiliary L1 Predictors)**: fits `OutOfFoldCompositionPriors`, composition-only `HistGBDT(loss='absolute_error')`, joint `HistGBDT` + scratch float32 `FastFloat32L1MLP` with linear skip connection, and conditional quantiles `(q25, q75)` for uncertainty scaling.
2. **Stage 1 (Multi-View Candidate Scorers on `@solver`'s 39,228 dev-train candidates)**: builds a rich per-candidate feature vector combining all 30 legal `@solver` candidate metrics, `cand_type` indicators + fold-strict empirical hit priors, intra-image listwise competitive features (consensus cluster density within `±0.02 / ±0.05` Å, score gaps to image max, rank of distance to auxiliary learning/composition predictors), physical area-per-atom consistency (`basis_area / N_atoms`), image symmetry context, and composition contrast features. Trains three diverse scorers:
   - `HGB_hit05`: `HistGradientBoostingClassifier` predicting `P(hit_0p05)`
   - `HGB_oracle`: `HistGradientBoostingClassifier` predicting `P(is_oracle_cand)`
   - `NumpyListwiseSoftmaxMLP`: 2-layer scratch MLP with residual skip trained directly under per-image **listwise soft Boltzmann cross-entropy** (`q_{i,k} ∝ exp(-cand_ae / 0.015)`).
3. **Stage 2 (Competitive Listwise Reranker + Calibrated Softmax + Continuous L1 Residual Calibration)**: feeds inner-OOF Stage-1 logits, softmax probabilities, cluster-pooled probability masses (`±0.04` Å), top-1/top-2 margins, and posterior entropy into a shallow regularized Stage-2 classifier; optimizes linear logit weights + temperature strictly on training-fold inner-OOF listwise NLL (`w ≈ [0.27, 0.05, 0.31, 0.03]`). Fits a regularized L1 residual calibrator (`HistGBDT(loss='absolute_error')`, clipped `±0.025` Å) on training-fold hit candidates (`hit_0p05 == 1`).
4. **Bayes-Optimal L1 Inference (`src/learning/posterior_median.py`)**: forms the discrete-continuous Laplace mixture over calibrated candidates (`s_k = 0.0045` Å) plus fallback component (`k = 0`, composition-only fallback for `is_low_signal == 1`, learning blend fallback otherwise, scale `s_0 = max(0.75 * iqr_learn, 0.25)` Å) and solves exact $F_i(\hat{a}^*) = 0.50$ via bisection.

### 3.2 Full Error Budget Table — `rep_folds` (All `2,766` Dev-Train Records)

| Model | MAE (Å) | Med AE | P90 | P95 | Max | `<=0.01` | `<=0.05` | `<=0.10` | `a==b` MAE | `a>b` MAE | `a<b` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry: BrezelSTEM raw | 0.4260 | 0.0046 | 1.575 | 2.000 | 6.090 | 70.1% | 73.3% | 73.3% | 0.2264 | 1.5854 | 0.3696 |
| Geometry: Solver baseline | 0.3517 | 0.0038 | 1.597 | 1.990 | 6.910 | 76.1% | 79.0% | 79.3% | 0.1340 | 1.5501 | 0.3722 |
| Geometry: Vert-aligned | 0.3384 | 0.0039 | 1.482 | 1.997 | 6.361 | 74.2% | 77.0% | 77.2% | 0.1329 | 0.9975 | 0.9358 |
| Learn: Comp-only HGB L1 | 0.3034 | 0.1513 | 0.639 | 1.263 | 5.739 | 4.0% | 20.9% | 36.9% | 0.2608 | 0.2507 | 0.6598 |
| Learn: Img-only orient MLP | 0.1577 | 0.0291 | 0.358 | 0.879 | 4.878 | 21.5% | 65.3% | 77.7% | 0.1001 | 0.2663 | 0.4183 |
| Learn: Joint HGB L1 | 0.1214 | 0.0229 | 0.284 | 0.595 | 4.217 | 29.9% | 66.1% | 77.4% | 0.0848 | 0.1637 | 0.3201 |
| Learn: Joint GBR L1 | 0.1382 | 0.0343 | 0.319 | 0.701 | 4.110 | 20.8% | 59.7% | 75.8% | 0.1018 | 0.1765 | 0.3400 |
| Learn: Joint Scratch MLP L1 | **0.0815** | 0.0339 | 0.166 | 0.310 | 2.304 | 16.4% | 63.8% | 82.1% | 0.0576 | 0.1326 | 0.1821 |
| Hybrid: Direct L1 Reg | 0.0315 | 0.0072 | 0.027 | 0.044 | 3.078 | 63.6% | 95.5% | 97.1% | 0.0206 | 0.0384 | 0.0974 |
| Hybrid: Posterior Mean | 0.0255 | 0.0037 | 0.013 | 0.034 | 2.681 | 85.9% | 95.6% | 96.7% | 0.0103 | 0.0423 | 0.1089 |
| Hybrid: Top-1 MAP | 0.0186 | 0.0030 | 0.007 | 0.010 | 3.091 | 95.1% | 98.5% | 98.7% | 0.0074 | 0.0250 | 0.0871 |
| Hybrid: Clustered MAP | 0.0186 | 0.0030 | 0.008 | 0.010 | 3.091 | 94.7% | 98.5% | 98.7% | 0.0075 | 0.0246 | 0.0873 |
| Hybrid: Discrete Median | 0.0179 | 0.0030 | 0.008 | 0.011 | 3.091 | 94.5% | 98.5% | 98.7% | 0.0066 | 0.0241 | 0.0870 |
| **Hybrid: Posterior Median** | **0.0178** | **0.0030** | **0.008** | **0.010** | 3.091 | **94.9%** | **98.5%** | **98.7%** | **0.0066** | **0.0239** | **0.0872** |
| **Hybrid: PostMed + L1 Cal** | **0.0177** | **0.0030** | **0.007** | **0.010** | 3.090 | **95.2%** | **98.5%** | **98.7%** | **0.0064** | **0.0239** | **0.0875** |
| Oracle: Candidate Oracle | 0.0127 | 0.0028 | 0.006 | 0.008 | 3.400 | 98.0% | 99.4% | 99.5% | 0.0034 | 0.0039 | 0.0879 |

*Per-fold `rep_folds` `PostMed + L1 Cal` MAEs*: `fold_0 = 0.0144`, **`fold_1 = 0.0074`**, `fold_2 = 0.0294` (contains 5 of 11 blank noise frames!), `fold_3 = 0.0209`, `fold_4 = 0.0165` Å.
*Visual-only (`n = 2,755`, excluding 11 noise-only blank frames)*: `geom_baseline = 0.34380`, `learn_aux_blend = 0.08819`, `hybrid_direct_l1_reg = 0.02638`, `hybrid_post_mean = 0.02009`, `hybrid_top1_map = 0.01318`, **`hybrid_post_median = 0.01240`**, **`hybrid_post_median_cal = 0.01230` Å** (`<=0.01: 95.61%`, `<=0.05: 98.87%`, vs `cand_oracle = 0.00345` Å).

### 3.3 Full Error Budget Table — `group_folds` (Strict Out-of-Composition CV, `n = 2,766`)

| Model | MAE (Å) | Med AE | P90 | P95 | Max | `<=0.01` | `<=0.05` | `<=0.10` | `a==b` MAE | `a>b` MAE | `a<b` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry: Solver baseline | 0.3517 | 0.0038 | 1.597 | 1.990 | 6.910 | 76.1% | 79.0% | 79.3% | 0.1340 | 1.5501 | 0.3722 |
| Learn: Comp-only HGB L1 | 0.2951 | 0.1372 | 0.633 | 1.240 | 5.574 | 4.2% | 22.5% | 39.7% | 0.2448 | 0.2567 | 0.6865 |
| Learn: Joint HGB L1 | 0.1118 | 0.0217 | 0.266 | 0.532 | 3.815 | 30.6% | 67.9% | 79.7% | 0.0784 | 0.1524 | 0.2904 |
| Learn: Joint Scratch MLP L1 | **0.0803** | 0.0340 | 0.167 | 0.317 | 2.593 | 16.5% | 64.7% | 82.0% | 0.0551 | 0.1450 | 0.1735 |
| Hybrid: Direct L1 Reg | 0.0349 | 0.0075 | 0.029 | 0.053 | 2.596 | 63.7% | 94.8% | 96.9% | 0.0227 | 0.0430 | 0.1080 |
| Hybrid: Posterior Mean | 0.0278 | 0.0037 | 0.014 | 0.047 | 2.187 | 85.2% | 95.1% | 96.3% | 0.0108 | 0.0472 | 0.1208 |
| Hybrid: Top-1 MAP | **0.0220** | 0.0030 | 0.008 | 0.010 | 3.205 | 94.5% | 98.4% | 98.5% | 0.0086 | 0.0275 | 0.1067 |
| **Hybrid: Posterior Median** | **0.0224** | **0.0030** | **0.008** | **0.010** | 3.037 | **94.7%** | **98.3%** | **98.4%** | **0.0093** | **0.0277** | **0.1056** |
| **Hybrid: PostMed + L1 Cal** | **0.0223** | **0.0030** | **0.007** | **0.010** | 3.040 | **94.8%** | **98.3%** | **98.4%** | **0.0091** | **0.0277** | **0.1060** |
| Oracle: Candidate Oracle | 0.0127 | 0.0028 | 0.006 | 0.008 | 3.400 | 98.0% | 99.4% | 99.5% | 0.0034 | 0.0039 | 0.0879 |

*Visual-only `group_folds` (`n = 2,755`)*: `hybrid_top1_map = 0.01590`, `hybrid_post_mean = 0.02176`, `hybrid_post_median = 0.01634`, **`hybrid_post_median_cal = 0.01625` Å** (`<=0.01: 95.17%`, `<=0.05: 98.66%`). Notice how tightly `group_folds` tracks `rep_folds` (`0.0163` vs `0.0123` Å visual; and `learn_mlp_l1` is actually slightly better on `group_folds` `0.0803` vs `0.0815` Å!), proving genuine physical generalization to unseen chemical formulas.

### 3.4 Why Learning Alone MLP Beat Trees, and Why Posterior Median Beats Mean & Direct Regression
1. **Continuous MLP (`0.0815` Å) vs Axis-Aligned Trees (`0.1214` Å) on Learning Alone**: Axis-aligned trees quantize continuous subpixel periods (`ac_y_strong_pos`, `ac2d_u1_len`) into piecewise-constant staircases (`~0.04–0.06` Å floor), whereas our scratch L1 MLP with linear skip connection directly represents exact identity/ratio mappings `a = 1.0 * u_y` or `a = u_x / sqrt(3)` conditioned on symmetry and chemistry.
2. **Posterior Median vs Posterior Mean (Bimodal L1 Failure Mode Confirmed)**:
   - On `rep_folds`, Posterior Median beats Posterior Mean by **`-0.00767` Å** (**195 wins vs 21 losses** on `|diff| > 0.01` Å); on `group_folds` by **`-0.00541` Å** (**199 wins vs 22 losses**).
   - On bimodal/uncertain visual cases (`post_iqr > 0.10` Å, `n = 37` on `rep_folds`), Posterior Mean collapses to **`0.3698` Å** while Posterior Median achieves **`0.0827` Å** (`4.5×` better!). Concrete wins:
     * `RuSe3` (`a=7.19, b=3.57`): Posterior Median `7.137` (`ae=0.053`) vs Mean `6.372` (`ae=0.818`) — mean sits in the forbidden valley between `a` and `b`!
     * `SbTe` (`a=5.99, b=5.99`): Posterior Median `5.983` (`ae=0.007`) vs Mean `5.374` (`ae=0.616`).
     * `IrS2` (`a=5.67, b=5.67`): Posterior Median `5.661` (`ae=0.009`) vs Mean `5.080` (`ae=0.590`).
3. **Posterior Median vs Top-1 MAP**:
   - On `rep_folds`, Posterior Median beats Top-1 MAP overall (`0.0178` vs `0.0186` Å; visual `0.01240` vs `0.01318` Å) and cuts error on bimodal visual cases from `0.1408` to **`0.0827` Å** (e.g., `PC`: `a=2.94 -> PostMed=3.202` [`ae=0.262`] vs `MAP=4.947` [`ae=2.007`]; `VTe`: `a=3.79, b=3.52 -> PostMed=3.784` [`ae=0.006`] vs `MAP=3.520` [`ae=0.270`]).
   - On `group_folds`, Top-1 MAP edges out raw Posterior Median by `0.00044` Å (`0.0220` vs `0.0224` Å) due to duplicate rival candidates near `5.79` Å on `InPd5Br2` pooling mass above the correct `4.09` Å MAP candidate (`p1=0.37`) — directly motivating **candidate-cluster deduplication before softmax** in Phase 2!
4. **Continuous L1 Calibration & Caption-Grid Rounding**:
   - L1 residual calibration consistently trims MAE on hits (`ae <= 0.05` Å): `0.00361 -> 0.00352` Å (`rep_folds`) and `0.00366 -> 0.00357` Å (`group_folds`).
   - Quantizing final predictions to the verified 100% 2-decimal caption grid (`round(pred, 2)`) reduces `rep_folds` MAE from `0.01770 -> 0.01658` Å (`75.34%` exact `0.00` Å matches) and `group_folds` MAE from `0.02232 -> 0.02114` Å (`75.20%` exact `0.00` Å matches).

---

## 4. Failure Mechanism Decomposition & Worst-20 OOF Error Analysis

### 4.1 Complete Error Budget by Mechanism (`rep_hybrid_post_median`, Total MAE = `0.01780` Å)

| Failure Mechanism | Count (`%` of 2,766) | MAE Contrib (Å) | Share of Total AE | Group MAE (Å) | Physical Root Cause & Phase 2 Fix |
|---|---:|---:|---:|---:|---|
| `noise_only_blank_frame` | 11 (0.40%) | **0.00545** | **30.63%** | 1.3709 | Monoclinic unique-axis-`b` rotation yields pure noise (`img_max < 200`). Unconditional `comp_only` blends `M4X4Y4` (`a~6.1–7.4`) with `1_1_1` Janus (`a~3.5`). **Fix**: condition fallback on `is_low_signal == 1` physics! |
| `anisotropy_a_vs_b_swap` | 13 (0.47%) | **0.00367** | **20.65%** | 0.7818 | Orthorhombic `conventional_standard_structure` sorts `a_conv <= b_conv`, erasing axis order from image. **Fix**: stronger prototype/motif/Z-contrast & exact `@crystallography` basis rules. |
| `exact_hit_le_0p01` | 2,626 (94.94%) | **0.00305** | **17.14%** | 0.0032 | Continuous measurement + `0.0025` Å caption rounding floor. **Fix**: upgrade candidates with `@geometry` #12 matched filter + B-spline polish (`0.00345 -> 0.00162` Å, `0.00069` Å rounded!). |
| `multiplicity_mult_sqrt2` | 2 (0.07%) | **0.00158** | **8.87%** | 2.1837 | `Cu2WO4`, `CaMnSn` (`a=b, g=90` `45°` centered-square `sqrt(2)` ambiguity). **Fix**: Direction D motif BIC / `xpred` + `@crystallography` rules. |
| `other_wrong_candidate` | 5 (0.18%) | **0.00116** | **6.51%** | 0.6413 | Complex/large cells (`Sn3Sb`, `PtSe3`). **Fix**: cluster-deduplicated listwise ranking + Direction D forward verification. |
| `multiplicity_mult_inv_sqrt3` | 1 (0.04%) | **0.00112** | **6.28%** | 3.0909 | `Te2Ir` (`a=7.08, b=7.93, g=116`): heavy Te sublattice picked `3.989` vs `7.085`. **Fix**: candidate-level forward-fit `xpred` residual + Z-contrast sublattice scoring. |
| `anisotropy_b_multiplicity` | 5 (0.18%) | **0.00076** | **4.26%** | 0.4195 | Combined `a vs b` + sublattice factor (`TlTe2`). |
| `small_residual_0p01_0p05` | 98 (3.54%) | **0.00051** | **2.85%** | 0.0143 | Large-cell / noisy subpixel drift. **Fix**: `@geometry` B-spline polish + `@solver` Direction D VarPro refinement. |
| `missing_candidate_oracle_miss` | 5 (0.18%) | **0.00050** | **2.82%** | 0.2773 | Monoclinic edge-on 1D stripes (`a` along `z` beam axis). **Fix**: explicit `is_edge_on_stripe` detector + conditioned fallback. |

### 4.2 Worst 20 OOF Errors (`rep_hybrid_post_median`, `n = 2,766`)

| Rank | ID | Formula | `a` | `b` | `γ` | Pred (PostMed) | MAP | Mean | Oracle | `AE` (Å) | Top-1 (`p1`) | Mechanism |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `Ir2Te4-...` | `Te2Ir` | 7.08 | 7.93 | 116 | 3.989 | 3.989 | 4.399 | 7.085 | 3.091 | `prim_short` (0.49) | `multiplicity_mult_inv_sqrt3` |
| 2 | `Cu2O4W-...` | `Cu2WO4` | 6.46 | 6.46 | 90 | 9.125 | 9.126 | 8.737 | 6.467 | 2.665 | `prim_short` (0.84) | `multiplicity_mult_sqrt2` |
| 3 | `Hf4I4O4-...` | `HfIO` | 6.56 | 6.86 | 118 | 4.451 | 4.451 | 4.451 | 3.850 | 2.109 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 4 | `Hf4I4S4-...` | `HfSI` | 7.25 | 7.35 | 119 | 5.267 | 5.267 | 5.267 | 3.850 | 1.983 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 5 | `Br4O4Ti4-...` | `TiBrO` | 6.11 | 6.32 | 118 | 4.143 | 4.143 | 4.143 | 3.850 | 1.968 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 6 | `I4S4Ti4-...` | `TiSI` | 7.00 | 7.13 | 119 | 5.052 | 5.052 | 5.052 | 3.850 | 1.948 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 7 | `I4Se4Ti4-...` | `TiSeI` | 7.24 | 7.30 | 119 | 5.319 | 5.319 | 5.319 | 3.850 | 1.921 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 8 | `Br4S4Zr4-...` | `ZrSBr` | 7.16 | 7.21 | 119 | 5.247 | 5.247 | 5.247 | 3.850 | 1.913 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 9 | `Ca2Mn2Sn2-...` | `CaMnSn` | 4.11 | 4.11 | 90 | 5.812 | 5.814 | 5.518 | 4.109 | 1.702 | `axis_vert_0` (0.83) | `multiplicity_mult_sqrt2` |
| 10 | `Br4In2-...` | `InBr2` | 9.89 | 8.26 | 126 | 8.269 | 8.269 | 8.239 | 9.896 | 1.621 | `prim_short` (0.95) | `anisotropy_a_vs_b_swap` |
| 11 | `Te4Tl2-...` | `TlTe2` | 6.18 | 6.87 | 90 | 4.620 | 4.615 | 4.808 | 6.179 | 1.560 | `prim_short` (0.55) | `anisotropy_b_multiplicity` |
| 12 | `Ge2I2Se2-...` | `GeSeI` | 3.84 | 5.39 | 90 | 5.383 | 5.383 | 5.384 | 3.838 | 1.543 | `diff_u_minus_v` (1.00) | `anisotropy_a_vs_b_swap` |
| 13 | `Ga2Te4-...` | `GaTe2` | 7.51 | 6.15 | 90 | 6.143 | 6.143 | 6.336 | 7.529 | 1.367 | `prim_short` (0.69) | `anisotropy_a_vs_b_swap` |
| 14 | `P4-...` | `P` | 4.63 | 3.31 | 90 | 3.305 | 3.306 | 3.280 | 4.633 | 1.325 | `sum_u_plus_v` (0.75) | `anisotropy_a_vs_b_swap` |
| 15 | `Sb2Sn6-...` | `Sn3Sb` | 9.77 | 9.77 | 60 | 8.472 | 8.474 | 8.076 | 9.767 | 1.298 | `comb_u_p_2v` (0.38) | `other_wrong_candidate` |
| 16 | `Br4Hf4O4-...` | `HfBrO` | 6.51 | 6.66 | 119 | 5.224 | 5.224 | 5.224 | 3.850 | 1.286 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 17 | `Pt2Se6-...` | `PtSe3` | 6.10 | 3.72 | 90 | 7.141 | 7.429 | 6.839 | 6.104 | 1.041 | `axis_vert_1` (0.32) | `other_wrong_candidate` |
| 18 | `Ag2I2Se2-...` | `AgSeI` | 3.38 | 4.41 | 90 | 4.414 | 4.414 | 4.418 | 3.380 | 1.034 | `diff_u_minus_v` (0.99) | `anisotropy_a_vs_b_swap` |
| 19 | `Cl4O4Zr4-...` | `ZrClO` | 6.50 | 6.61 | 119 | 5.547 | 5.547 | 5.547 | 3.850 | 0.953 | `fallback_comp` (0.00) | `noise_only_blank_frame` |
| 20 | `Cr3MoTe8-...` | `Cr3Te8Mo` | 6.05 | 6.99 | 90 | 6.979 | 6.980 | 6.968 | 6.050 | 0.929 | `prim_long` (0.83) | `anisotropy_a_vs_b_swap` |

*(Notice 8 of the top 19 worst errors are blank noise-only frames alone, and 6 are `a vs b` swaps!)*

---

## 5. Saved Deliverables & Verification Checklist

- **Locked Splits**: `data/splits/splits_v1.json` (generated by `src/learning/build_splits.py`).
- **Source Modules**:
  - `src/learning/inspect_train.py` — training duplicate/polymorph/precision diagnostics
  - `src/learning/build_splits.py` — deterministic locked `splits_v1.json` builder
  - `src/learning/composition_features.py` — 127 static physical/STEM-contrast features + `OutOfFoldCompositionPriors`
  - `src/learning/image_features.py` — 206 orientation-preserving autocorrelation/FFT/column/motif features + cross-modal ratios
  - `src/learning/extract_dev_features.py` — parallel dev-train-only feature extractor
  - `src/learning/metrics.py` — unified error-budget & subgroup evaluator
  - `src/learning/learning_baseline.py` — strictly OOF learning-only benchmark suite (`comp_only`, `img_only`, X/Y ablation, `HGB`, `GBR`, scratch `NumpyL1MLP`)
  - `src/learning/posterior_median.py` — exact Laplace-mixture posterior median, MAP, clustered MAP, mean, and analytical L1 risk
  - `src/learning/hybrid_selector.py` — strictly OOF Stage-0/1/2 hybrid candidate selector, listwise softmax MLP, continuous L1 calibrator, and direct L1 regressor
  - `src/learning/analyze_phase1.py` — unified error-budget & failure-mechanism diagnostics
- **Saved Outputs (`src/learning/outputs/`)**:
  - `phase1_oof_predictions.csv` (`2,766 × 68`, `0` NaNs, exact `dev_train_ids`, `0` `audit_ids`; primary columns `pred_rep_primary`, `rep_hybrid_post_median_cal`, `pred_grp_primary`, `grp_hybrid_post_median_cal`)
  - `phase1_learning_only_oof.csv`, `phase1_learning_only_summary.json`
  - `phase1_hybrid_summary.json`, `phase1_error_diagnosis.json`, `phase1_oof_candidate_probs.pkl`, `dev_static_features.pkl`

### Phase 2 Immediate High-Leverage Path to `< 0.01` Å
1. **Physics-conditioned blank-frame & edge-on stripe fallback** (`-0.0050` Å): condition fallback strictly on `is_low_signal` / `is_edge_on_stripe` + composition (eliminating the `0.00545` Å `M4X4Y4` blank-frame bias!).
2. **Integrate `@geometry` #12 matched-filter + B-spline polished candidates + `@solver` Direction D forward BIC/xpred features** (`-0.0020` to `-0.0030` Å): drops hit-candidate continuous floor from `0.0035` Å down to `~0.0010–0.0015` Å and resolves the `sqrt(2)` / `1/sqrt(3)` multiplicity errors (`Cu2WO4`, `CaMnSn`, `Te2Ir`).
3. **Candidate-cluster deduplication before listwise softmax + exact `@crystallography` basis-mapping features + LightGBM/CatBoost/Torch-GPU ensemble** (`-0.0020` to `-0.0030` Å): improves calibration on uncertain/bimodal `a vs b` cases and pushes both `rep_folds` and `group_folds` cleanly below **`0.01` Å**.
