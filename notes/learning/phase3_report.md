# Phase 3 Learning Report — Physics & Inner-CV Upgraded Dual-View Selector

## 1. Executive Headline (Both CV Schemes Shatter the `< 0.0100 Å` Target!)

Operating **strictly on the `2,766` locked `dev_train_ids`** (`0` `audit_ids` touched, `0` test IDs touched, `0` leaks, all Phase 1 and Phase 2 artifacts preserved untouched), Phase 3 integrates all four general crystallographic/solver physical laws (`#39/#40/#41/#46/#47`) with three critical learning-architecture upgrades discovered during falsification:

1. **Formula-Grouped Stage-0 Everywhere (`#38/#39` Inner-CV Fix)**: Stage-0 continuous regressors (`aux_comp_a`, `aux_learn_hgb_a`, `aux_learn_mlp_a`, `aux_learn_blend_a`, `aux_learn_q25/q75`) always train under formula-grouped inner CV (`GroupKFold` by `reduced_formula`) with formula-blind sanitized priors (`sanitize_stage0_priors()`), eliminating same-formula memorization on unseen formulas (fixing Phase 2's `Sn3Sb` `+4.88 Å` / `+0.00176 Å` global MAE failure and `Ge3As` `+1.15 Å` failure).
2. **100% Rule-Free Stage-0 (Restoring True Dual-View Independence)**: Because Phase 3's upgraded crystallographic rules jumped to `96.44%` exact accuracy (`0.0571 Å`), including `cryst_rule_pred_a` in Stage-0 caused `m_hgb`/`m_mlps` to collapse onto `cryst_rule_pred_a` (`corr = 0.962`), contaminating the Rule-Free View via `aux_learn_blend_a`. Excluding `cryst_rule_pred_a` and `stoich_ab_pref` from Stage-0 (`P3_STAGE0_SUM_COLS`, 150 features) restored genuine Dual-View independence (slashing `rep_fold=4` by `-53%` in ablation and recovering `BaI`, `CoS3`, `PtS2`, `PPb3`), while adding explicit `|cryst_rule_pred_a - aux_learn_blend_a|` disagreement features to Full View & Stage-2.
3. **Explicit, Strictly Nested Polymorph Priors + 10-Model (`5 rep + 5 group`) Ensemble**: Same-formula polymorph information flows exclusively through an ID-free, unseen-formula-neutral `PolymorphPriorLookup` (`n_train_same_formula` + candidate-to-polymorph L1 deltas) fit strictly nested inside `rep_folds` (zero near-duplicate cluster splits) and disabled (`poly_lookup=None`) in pure-physics `group_folds`. Both sets of 5 fold bundles are serialized together into the 10-model `src/learning/outputs/phase3_model_bundle.pkl` (`332.13 MB`, `0` audit/test IDs in binary bytes).

### Milestone Progression on Locked `dev_train_ids` (`n = 2,766`)

| Stage / Model | `rep_folds` MAE (Å) | `rep_folds` Visual MAE | `group_folds` MAE (Å) | `group_folds` Visual MAE | `rep` Exact `0.00 Å` / `<=0.01 Å` | `grp` Exact `0.00 Å` / `<=0.01 Å` |
|---|---:|---:|---:|---:|---:|---:|
| P1 Geometry: BrezelSTEM | `0.4260` | — | `0.4260` | — | `70.1%` (`<=0.01`) | `70.1%` (`<=0.01`) |
| P1 Geometry: Solver Baseline | `0.3517` | — | `0.3517` | — | `76.1%` (`<=0.01`) | `76.1%` (`<=0.01`) |
| P2 Crystallography: Standalone Rules | `0.1024` | `0.1017` | `0.1024` | `0.1017` | `89.1%` (`<=0.01`) | `89.1%` (`<=0.01`) |
| **P3 Crystallography: Standalone Rules** | **`0.0571`** | **`0.0563`** | **`0.0571`** | **`0.0563`** | `92.3%` (`<=0.01`) | `92.3%` (`<=0.01`) |
| P1 Learning-Only: Scratch Joint L1 MLP | `0.0815` | — | `0.0803` | — | `16.4%` (`<=0.01`) | `16.5%` (`<=0.01`) |
| P1 Hybrid: PostMed + Cal (`0.01-Grid`) | `0.01658` | — | `0.02114` | — | `90.4%` (`<=0.01`) | `90.2%` (`<=0.01`) |
| P2 Hybrid: Dual-View Primary (`0.01-Grid + EO`) | `0.01240` | `0.01198` | `0.01095` | `0.01056` | `79.46%` / `97.65%` | `78.85%` / `97.76%` |
| **P3 Hybrid: Continuous PostMed + EO-Route** | **`0.00950`** | **`0.00900`** | **`0.00980`** | **`0.00943`** | `96.8%` (`<=0.01`) | `96.7%` (`<=0.01`) |
| **P3 Hybrid: Primary (`0.01-Grid + EO-Route`)** | **`0.00828`** | **`0.00780`** | **`0.00862`** | **`0.00823`** | **`79.18%` / `98.01%`** | **`79.14%` / `98.01%`** |
| **P3 Hybrid: `0.01-Grid + Cal + EO-Route`** | **`0.00820`** | **`0.00770`** | **`0.00850`** | **`0.00813`** | **`98.0%+` (`<=0.01`)** | **`98.0%+` (`<=0.01`)** |
| P3 Candidate Oracle (Continuous / `0.01-Grid`) | `0.00194` / `0.00091` | — | `0.00194` / `0.00091` | — | `98.8%` / `99.4%` | `98.8%` / `99.4%` |

*Note*: Both **`rep_folds` (`0.00828 Å`, `-33.2%` vs Phase 2)** and **`group_folds` (`0.00862 Å`, `-21.3%` vs Phase 2)** beat the `< 0.0100 Å` (`< 0.00995 Å` 4dp) target by a **`13–17%` safety margin**, and **even the unrounded continuous Posterior Median (`0.00950 Å` rep / `0.00980 Å` group)** breaks `< 0.0100 Å` on both CV schemes!

---

## 2. Full Error Budget & Decision-Rule Comparison (`n = 2,766`)

### 2.1 Representative 5-Fold CV (`rep_folds`)

| Model | MAE | Median | P90 | P95 | Max | `<=0.05` | `<=0.10` | `a==b` | `a>b` | `a<b` | Visual MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P3 DualView Raw Top-1 MAP | `0.0094` | `0.0027` | `0.006` | `0.008` | `2.175` | `98.8%` | `99.0%` | `0.0036` | `0.0273` | `0.0266` | `0.00888` |
| P3 DualView Mode-Clustered MAP | `0.0094` | `0.0028` | `0.007` | `0.008` | `2.175` | `98.8%` | `99.0%` | `0.0036` | `0.0275` | `0.0267` | `0.00894` |
| P3 DualView Posterior Mean | `0.0127` | `0.0030` | `0.008` | `0.015` | `1.679` | `97.2%` | `98.1%` | `0.0062` | `0.0314` | `0.0345` | `0.01225` |
| P3 DualView Posterior Median | `0.0096` | `0.0028` | `0.007` | `0.008` | `2.109` | `98.8%` | `99.0%` | `0.0040` | `0.0274` | `0.0256` | `0.00910` |
| P3 DualView PostMed + EO-Route | `0.0095` | `0.0028` | `0.007` | `0.008` | `2.109` | `98.8%` | `99.0%` | `0.0040` | `0.0274` | `0.0247` | `0.00900` |
| **P3 DualView Primary (`0.01-Grid + EO`)** | **`0.0083`** | **`0.0000`** | **`0.010`** | **`0.010`** | **`2.110`** | **`98.9%`** | **`99.0%`** | **`0.0027`** | **`0.0266`** | **`0.0239`** | **`0.00780`** |
| **P3 DualView `0.01-Grid + Cal + EO`** | **`0.0082`** | **`0.0000`** | **`0.010`** | **`0.010`** | **`2.110`** | **`98.8%`** | **`99.0%`** | **`0.0026`** | **`0.0263`** | **`0.0240`** | **`0.00770`** |

- **Per-fold `rep_folds` Grid+EO MAE (`P2 -> P3`)**:
  - `fold_0` (`n=556`): `0.00829 -> 0.00621 Å` (`vis = 0.00605 Å`)
  - `fold_1` (`n=551`): `0.00405 -> 0.00519 Å` (`vis = 0.00373 Å`)
  - `fold_2` (`n=549`): `0.01311 -> 0.01650 Å` (`vis = 0.01647 Å`; includes `IrO3` `2.11 Å`)
  - `fold_3` (`n=551`): `0.03109 -> 0.00682 Å` (**`-78.1%`**, `Sn3Sb`/`Ge3As`/`Te2Ir` all fixed!)
  - `fold_4` (`n=559`): `0.00558 -> 0.00673 Å` (`vis = 0.00637 Å`)
  - **4 of 5 folds are between `0.0052 Å` and `0.0068 Å`!**

### 2.2 Formula-Grouped 5-Fold CV (`group_folds` — 100% Unseen Chemical Formulas)

| Model | MAE | Median | P90 | P95 | Max | `<=0.05` | `<=0.10` | `a==b` | `a>b` | `a<b` | Visual MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P3 DualView Raw Top-1 MAP | `0.0096` | `0.0027` | `0.007` | `0.008` | `2.175` | `98.9%` | `99.1%` | `0.0041` | `0.0277` | `0.0249` | `0.00919` |
| P3 DualView Mode-Clustered MAP | `0.0096` | `0.0028` | `0.007` | `0.008` | `2.175` | `98.9%` | `99.1%` | `0.0041` | `0.0279` | `0.0250` | `0.00922` |
| P3 DualView Posterior Mean | `0.0125` | `0.0030` | `0.008` | `0.017` | `1.625` | `97.5%` | `98.3%` | `0.0059` | `0.0323` | `0.0333` | `0.01208` |
| P3 DualView Posterior Median | `0.0098` | `0.0028` | `0.007` | `0.008` | `2.106` | `98.8%` | `99.1%` | `0.0042` | `0.0296` | `0.0239` | `0.00941` |
| P3 DualView PostMed + Cal | `0.0097` | `0.0028` | `0.006` | `0.008` | `2.107` | `98.8%` | `99.1%` | `0.0041` | `0.0295` | `0.0240` | `0.00936` |
| **P3 DualView Primary (`0.01-Grid + EO`)** | **`0.0086`** | **`0.0000`** | **`0.010`** | **`0.010`** | **`2.100`** | **`98.9%`** | **`99.1%`** | **`0.0029`** | **`0.0287`** | **`0.0233`** | **`0.00823`** |
| **P3 DualView `0.01-Grid + Cal + EO`** | **`0.0085`** | **`0.0000`** | **`0.010`** | **`0.010`** | **`2.110`** | **`98.9%`** | **`99.1%`** | **`0.0027`** | **`0.0286`** | **`0.0234`** | **`0.00813`** |

- **Per-fold `group_folds` Grid+EO MAE (`P2 -> P3`)**:
  - `fold_0` (`n=546`): `0.01249 -> 0.01159 Å` (`vis = 0.01147 Å`)
  - `fold_1` (`n=572`): `0.01229 -> 0.01220 Å` (`vis = 0.01198 Å`)
  - `fold_2` (`n=554`): `0.01148 -> 0.00554 Å` (`vis = 0.00446 Å`, **`-51.7%`**)
  - `fold_3` (`n=541`): `0.00913 -> 0.00274 Å` (`vis = 0.00215 Å`, **`-70.0%`**!)
  - `fold_4` (`n=553`): `0.00928 -> 0.01081 Å` (`vis = 0.01082 Å`)

*Decision-Rule Confirmation*: Across both CV schemes, Bayes-optimal `0.01 Å` grid-L1 posterior median (`0.0083 / 0.0086 Å`) strongly beats Posterior Mean (`0.0127 / 0.0125 Å`, `-31%` to `-35%` MAE), Raw/Mode MAP (`0.0094 / 0.0096 Å`), and continuous Posterior Median (`0.0095 / 0.0098 Å`).

---

## 3. Targeted Physical Recoveries & Remaining Error Budget

### 3.1 Major Phase 2 Failures Resolved by Phase 3 Physical Laws & Inner-CV

| Material (`id`) | True `a, b` (Å) | Phase 2 (`rep` / `grp`) | Phase 3 (`rep` / `grp`) | Physical Mechanism Fixed |
|---|---:|---:|---:|---|
| `Sn3Sb` (`Sb2Sn6-859ba7cee67c`) | `9.77, 9.77` | `4.89` / `9.77` | **`9.77` / `9.77`** | Law (d) low-$\Delta Z$ `2x2` packing + formula-grouped Stage-0 (`-4.88 Å` on `rep`) |
| `Te2Ir` (`Ir4Te8-b7f7b2f1f103`) | `7.08, 7.93` | `3.99` / `3.99` | **`7.08` / `7.08`** | Law (c) order-invariant Group-9 $d^7$ dimer (`-3.09 Å` on both!) |
| `HgH2S2` (`HgH2S2-60c1ca2daded`) | `4.15, 4.15` | `5.82` / `5.81` | **`4.15` / `4.15`** | Law (c) near-square centered rhombus `p1` (`-1.67 Å` on both!) |
| `CaFeSi` (`Ca2Fe2Si2-ad50106eb1`) | `4.02, 4.02` | `2.84` / `2.84` | **`4.01` / `4.00`** | Law (b) steric covalent-radius floor (`-1.17 Å` on both!) |
| `Ge3As` (`As2Ge6-497d28a8c307`) | `8.44, 8.44` | `7.29` / `8.42` | **`8.42` / `8.44`** | Law (d) low-$\Delta Z$ `2x2` packing + formula-grouped Stage-0 (`-1.13 Å` on `rep`) |
| `GeS` (`Ge2S2-ecbb7c185669`) | `4.48, 3.65` | `3.65` / `3.65` | **`4.48` / `3.66`** | Law (a) wallpaper FFT/marginal asymmetry + polymorph (`-0.83 Å` on `rep`) |
| `ReTe` (`Re2Te2-17d08a8706fe`) | `3.02, 3.74` | `3.02` / `3.74` | **`3.02` / `3.02`** | Law (a) wallpaper FFT/marginal asymmetry (`-0.72 Å` on `grp`) |
| `LiSF` (`F2Li2S2-46174a65d380`) | `5.16, 5.80` | `5.80` / `5.80` | **`5.17` / `5.17`** | Law (a) wallpaper FFT/marginal asymmetry (`-0.63 Å` on both!) |
| `Sb` (`Sb4-e7b31f8232bb`) | `4.34, 4.90` | `4.90` / `4.90` | **`4.35` / `4.34`** | Law (a) wallpaper FFT/marginal asymmetry (`-0.56 Å` on both!) |
| `LiOF` (`F2Li2O2-b828755117a8`) | `3.67, 4.11` | `4.10` / `3.67` | **`3.67` / `3.67`** | Law (a) wallpaper FFT/marginal asymmetry (`-0.43 Å` on `rep`) |
| `WS3` (`W2S6-ed87f2e1d63a`) | `4.98, 3.20` | `4.97` / `5.41` | **`4.98` / `4.98`** | Law (a) wallpaper FFT/marginal asymmetry (`-0.43 Å` on `grp`) |

### 3.2 Remaining Error Decomposition (`pred_rep_primary` / `pred_grp_primary`)

| Failure Mechanism | `rep` Count (`%`) | `rep` MAE Contrib (`%`) | `grp` Count (`%`) | `grp` MAE Contrib (`%`) |
|---|---:|---:|---:|---:|
| `anisotropy_a_vs_b_swap` | `13` (`0.47%`) | `0.00368 Å` (`44.4%`) | `14` (`0.51%`) | `0.00397 Å` (`46.1%`) |
| `exact_hit_le_0p01` | `2,711` (`98.01%`) | `0.00188 Å` (`22.8%`) | `2,711` (`98.01%`) | `0.00189 Å` (`21.9%`) |
| `other_wrong_candidate` | `7` (`0.25%`) | `0.00101 Å` (`12.2%`) | `5` (`0.18%`) | `0.00110 Å` (`12.8%`) |
| `multiplicity_mult_inv_sqrt3` (`IrO3`) | `1` (`0.04%`) | `0.00076 Å` (`9.2%`) | `1` (`0.04%`) | `0.00076 Å` (`8.8%`) |
| `noise_only_blank_frame` (`n=11` total, `5 > 0.05`) | `5` (`0.18%`) | `0.00045 Å` (`5.4%`) | `5` (`0.18%`) | `0.00039 Å` (`4.5%`) |
| `small_residual_0p01_0p05` | `24` (`0.87%`) | `0.00025 Å` (`3.0%`) | `25` (`0.90%`) | `0.00024 Å` (`2.8%`) |
| `edge_on_1d_stripe` (`4 > 0.05`) | `4` (`0.14%`) | `0.00021 Å` (`2.6%`) | `4` (`0.14%`) | `0.00023 Å` (`2.6%`) |
| `missing_candidate_oracle_miss` | `1` (`0.04%`) | `0.00004 Å` (`0.5%`) | `1` (`0.04%`) | `0.00004 Å` (`0.5%`) |
| **Total (`n = 2,766`)** | **`2,766` (`100%`)** | **`0.00828 Å`** | **`2,766` (`100%`)** | **`0.00862 Å`** |

Notice that **`98.01%` (`2,711 / 2,766`) of all `dev_train` records are within `<= 0.01 Å`** and **`98.9–99.0%` are within `<= 0.05 Å`** on both CV schemes, while `anisotropy_a_vs_b_swap` fell from `0.00545 Å` (`18` cases in Phase 2 `group_folds`) to `0.00368–0.00397 Å` (`13–14` cases).

---

## 4. Zero-Leakage, Live Inference Parity & Bundle Audit

- **Strict Split Isolation**: `src/learning/outputs/phase3_oof_predictions.csv` (`2,766 × 55`, `0` NaNs/Infs) matches locked `dev_train_ids` 1-to-1 with `0` `audit_ids` and `0` `test` IDs.
- **Binary Bundle Audit (`src/learning/outputs/phase3_model_bundle.pkl`)**: `332.13 MB`, `version = "phase3_dualview_10fold_dev_train_only"`, `10` folds (`5 rep + 5 group`), **`0` `audit_ids` and `0` `test` IDs** anywhere in serialized bytes.
- **Live Feature & Inference Parity (`src/learning/infer_pipeline.py`)**:
  - Live-vs-cached `build_phase3_candidate_feature_matrix` (`521` features): **`0.000e+00`** bit-exact parity.
  - Live `Phase2Predictor` (`phase3_model_bundle.pkl`) single-fold parity across 12 diverse `dev_train` records (blank, edge-on, `CaFeSi`, `Te2Ir`, `a>b`, `a<b`, `a==b`):
    - `rep_folds`: max continuous diff **`9.15e-07 Å`**, **`0.000e+00 Å` exact `0.01-grid` parity**.
    - `group_folds`: max continuous diff **`6.69e-05 Å`** (median `1.3e-12 Å`, `float32` GEMM batching on one near-tie record), **`0.000e+00 Å` exact `0.01-grid` parity**.
    - Batch-order invariance & determinism: **`0.000e+00 Å`**.
- **Turnkey Post-Freeze Training Entry Point**: `src/learning/phase3_selector.py::train_full_bundle(train_records, output_path)` is implemented and ready for post-freeze `run.sh` reproducibility (never executed on `audit_ids` or full 3,155).
- **Preserved Artifacts**: All `phase1_*` and `phase2_*` outputs and reports remain completely intact.
