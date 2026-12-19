# Phase 3 Learning Report — Dual-View Candidate Selector and Inner-CV Revision

## 1. Summary

Evaluated out-of-fold on the `2,766` locked `dev_train_ids` (`data/splits/splits_v1.json`; `audit_ids` and official test data excluded), Phase 3 combines the expanded Phase 3 crystallographic and solver descriptors with three learning-architecture changes identified from Phase 2 error analysis:

1. **Formula-Grouped Stage-0 Inner CV**: Stage-0 continuous regressors (`aux_comp_a`, `aux_learn_hgb_a`, `aux_learn_mlp_a`, `aux_learn_blend_a`, `aux_learn_q25/q75`) train under formula-grouped inner CV (`GroupKFold` by reduced formula) with formula-blind sanitized priors (`sanitize_stage0_priors()`) inside both `rep_folds` and `group_folds`, removing same-formula memorization on unseen formulas (resolving Phase 2's `Sn3Sb` `+4.88 Å` and `Ge3As` `+1.15 Å` errors on `rep_folds`).
2. **Rule-Free Stage-0 for Dual-View Independence**: Once the upgraded Phase 3 heuristic crystallographic rules reached `96.44%` accuracy (`0.0571 Å` MAE), including `cryst_rule_pred_a` in Stage-0 caused `m_hgb`/`m_mlps` to track `cryst_rule_pred_a` closely (`r = 0.962`), leaking rule outputs into the Rule-Free View through `aux_learn_blend_a`. Excluding `cryst_rule_pred_a` and `stoich_ab_pref` from Stage-0 (`P3_STAGE0_SUM_COLS`, 150 features) restored independence between views (reducing `rep_fold=4` error by `53%` in ablation and recovering `BaI`, `CoS3`, `PtS2`, and `PPb3`), while adding explicit `|cryst_rule_pred_a - aux_learn_blend_a|` disagreement features to the Full View and Stage-2 reranker.
3. **Explicit Doubly-Nested Polymorph Priors and 10-Model Ensemble**: Same-formula polymorph statistics pass solely through an ID-free `PolymorphPriorLookup` (`n_train_same_formula` and candidate-to-polymorph L1 deltas) fit strictly nested inside `rep_folds` (keeping near-duplicate clusters intact) and disabled (`poly_lookup=None`) in `group_folds`. All 10 fold models (`5 rep + 5 group`) are serialized together in `src/learning/outputs/phase3_model_bundle.pkl` (`332.13 MB`).

### Progression on Locked `dev_train_ids` (`n = 2,766`)

| Stage / Model | `rep_folds` MAE (Å) | `rep_folds` Visual MAE | `group_folds` MAE (Å) | `group_folds` Visual MAE | `rep` `<=0.01 Å` | `grp` `<=0.01 Å` |
|---|---:|---:|---:|---:|---:|---:|
| P1 Geometry: BrezelSTEM | `0.4260` | — | `0.4260` | — | `70.1%` | `70.1%` |
| P1 Geometry: Solver Baseline | `0.3517` | — | `0.3517` | — | `76.1%` | `76.1%` |
| P2 Crystallography: Heuristic Rules Only | `0.1024` | `0.1017` | `0.1024` | `0.1017` | `89.1%` | `89.1%` |
| P3 Crystallography: Heuristic Rules Only | `0.0571` | `0.0563` | `0.0571` | `0.0563` | `92.3%` | `92.3%` |
| P1 Learning-Only: Scratch Joint L1 MLP | `0.0815` | — | `0.0803` | — | `16.4%` | `16.5%` |
| P1 Hybrid: PostMed + Cal (`0.01-Grid`) | `0.01658` | — | `0.02114` | — | `90.4%` | `90.2%` |
| P2 Hybrid: Dual-View Primary (`0.01-Grid + EO`) | `0.01240` | `0.01198` | `0.01095` | `0.01056` | `97.65%` | `97.76%` |
| P3 Hybrid: Continuous PostMed + EO-Route | `0.00947` | `0.00900` | `0.00982` | `0.00943` | `96.8%` | `96.7%` |
| P3 Hybrid: Primary (`0.01-Grid + EO-Route`) | `0.00828` | `0.00780` | `0.00862` | `0.00823` | `98.01%` | `98.01%` |
| **P3 Hybrid: `0.01-Grid + Cal + EO-Route` (Frozen)** | **`0.00817`** | **`0.00770`** | **`0.00853`** | **`0.00813`** | **`98.01%`** | **`98.01%`** |
| P3 Candidate Oracle (Continuous / `0.01-Grid`) | `0.00194` / `0.00091` | — | `0.00194` / `0.00091` | — | `98.8%` / `99.4%` | `98.8%` / `99.4%` |

Both `rep_folds` (`0.00817 Å` calibrated / `0.00828 Å` uncalibrated) and `group_folds` (`0.00853 Å` calibrated / `0.00862 Å` uncalibrated) are below `0.00995 Å` (the strict unrounded threshold for `round(MAE, 4) < 0.01 Å`), as are the continuous posterior-median predictions (`0.00947 Å` `rep` / `0.00982 Å` `grp`).

---

## 2. Error Budget and Decision-Rule Comparison (`n = 2,766`)

### 2.1 Representative 5-Fold CV (`rep_folds`)

| Model | MAE | Median | P90 | P95 | Max | `<=0.05` | `<=0.10` | `a==b` | `a>b` | `a<b` | Visual MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P3 DualView Raw Top-1 MAP | `0.0094` | `0.0027` | `0.006` | `0.008` | `2.175` | `98.8%` | `99.0%` | `0.0036` | `0.0273` | `0.0266` | `0.00888` |
| P3 DualView Mode-Clustered MAP | `0.0094` | `0.0028` | `0.007` | `0.008` | `2.175` | `98.8%` | `99.0%` | `0.0036` | `0.0275` | `0.0267` | `0.00894` |
| P3 DualView Posterior Mean | `0.0127` | `0.0030` | `0.008` | `0.015` | `1.679` | `97.2%` | `98.1%` | `0.0062` | `0.0314` | `0.0345` | `0.01225` |
| P3 DualView Posterior Median | `0.0096` | `0.0028` | `0.007` | `0.008` | `2.109` | `98.8%` | `99.0%` | `0.0040` | `0.0274` | `0.0256` | `0.00910` |
| P3 DualView PostMed + EO-Route | `0.0095` | `0.0028` | `0.007` | `0.008` | `2.109` | `98.8%` | `99.0%` | `0.0040` | `0.0274` | `0.0247` | `0.00900` |
| P3 DualView Primary (`0.01-Grid + EO`) | `0.0083` | `0.0000` | `0.010` | `0.010` | `2.110` | `98.9%` | `99.0%` | `0.0027` | `0.0266` | `0.0239` | `0.00780` |
| P3 DualView `0.01-Grid + Cal + EO` | `0.0082` | `0.0000` | `0.010` | `0.010` | `2.110` | `98.8%` | `99.0%` | `0.0026` | `0.0263` | `0.0240` | `0.00770` |

Per-fold `rep_folds` `0.01-Grid + EO` MAE (`P2 -> P3`):
- `fold_0` (`n=556`): `0.00829 -> 0.00621 Å` (`vis = 0.00605 Å`)
- `fold_1` (`n=551`): `0.00405 -> 0.00519 Å` (`vis = 0.00373 Å`)
- `fold_2` (`n=549`): `0.01311 -> 0.01650 Å` (`vis = 0.01647 Å`; includes `IrO3` `2.11 Å`)
- `fold_3` (`n=551`): `0.03109 -> 0.00682 Å` (`-78.1%`; `Sn3Sb`, `Ge3As`, and `Te2Ir` recovered)
- `fold_4` (`n=559`): `0.00558 -> 0.00673 Å` (`vis = 0.00637 Å`)

### 2.2 Formula-Grouped 5-Fold CV (`group_folds`, Unseen Reduced Formulas)

| Model | MAE | Median | P90 | P95 | Max | `<=0.05` | `<=0.10` | `a==b` | `a>b` | `a<b` | Visual MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P3 DualView Raw Top-1 MAP | `0.0096` | `0.0027` | `0.007` | `0.008` | `2.175` | `98.9%` | `99.1%` | `0.0041` | `0.0277` | `0.0249` | `0.00919` |
| P3 DualView Mode-Clustered MAP | `0.0096` | `0.0028` | `0.007` | `0.008` | `2.175` | `98.9%` | `99.1%` | `0.0041` | `0.0279` | `0.0250` | `0.00922` |
| P3 DualView Posterior Mean | `0.0125` | `0.0030` | `0.008` | `0.017` | `1.625` | `97.5%` | `98.3%` | `0.0059` | `0.0323` | `0.0333` | `0.01208` |
| P3 DualView Posterior Median | `0.0098` | `0.0028` | `0.007` | `0.008` | `2.106` | `98.8%` | `99.1%` | `0.0042` | `0.0296` | `0.0239` | `0.00941` |
| P3 DualView PostMed + Cal | `0.0097` | `0.0028` | `0.006` | `0.008` | `2.107` | `98.8%` | `99.1%` | `0.0041` | `0.0295` | `0.0240` | `0.00936` |
| P3 DualView Primary (`0.01-Grid + EO`) | `0.0086` | `0.0000` | `0.010` | `0.010` | `2.100` | `98.9%` | `99.1%` | `0.0029` | `0.0287` | `0.0233` | `0.00823` |
| P3 DualView `0.01-Grid + Cal + EO` | `0.0085` | `0.0000` | `0.010` | `0.010` | `2.110` | `98.9%` | `99.1%` | `0.0027` | `0.0286` | `0.0234` | `0.00813` |

Per-fold `group_folds` `0.01-Grid + EO` MAE (`P2 -> P3`):
- `fold_0` (`n=546`): `0.01249 -> 0.01159 Å` (`vis = 0.01147 Å`)
- `fold_1` (`n=572`): `0.01229 -> 0.01220 Å` (`vis = 0.01198 Å`)
- `fold_2` (`n=554`): `0.01148 -> 0.00554 Å` (`vis = 0.00446 Å`, `-51.7%`)
- `fold_3` (`n=541`): `0.00913 -> 0.00274 Å` (`vis = 0.00215 Å`, `-70.0%`)
- `fold_4` (`n=553`): `0.00928 -> 0.01081 Å` (`vis = 0.01082 Å`)

Across both CV schemes, decoding on the `0.01 Å` grid by minimizing expected absolute error under the fitted candidate-mixture distribution (`0.0082–0.0086 Å`) consistently outperforms Posterior Mean (`0.0127 / 0.0125 Å`), Raw/Mode MAP (`0.0094 / 0.0096 Å`), and continuous Posterior Median (`0.0095 / 0.0098 Å`).

---

## 3. Targeted Recoveries and Remaining Error Budget

### 3.1 Phase 2 Failures Resolved in Phase 3

| Material (`id`) | True `a, b` (Å) | Phase 2 (`rep` / `grp`) | Phase 3 (`rep` / `grp`) | Primary Mechanism |
|---|---:|---:|---:|---|
| `Sn3Sb` (`Sb2Sn6-859ba7cee67c`) | `9.77, 9.77` | `4.89` / `9.77` | `9.77` / `9.77` | Low-$\Delta Z$ `2x2` packing descriptor + formula-grouped Stage-0 (`-4.88 Å` on `rep`) |
| `Te2Ir` (`Ir4Te8-b7f7b2f1f103`) | `7.08, 7.93` | `3.99` / `3.99` | `7.08` / `7.08` | Element-order-invariant Group-9 $d^7$ dimer indicator (`-3.09 Å`) |
| `HgH2S2` (`HgH2S2-60c1ca2daded`) | `4.15, 4.15` | `5.82` / `5.81` | `4.15` / `4.15` | Near-square centered-rhombus `p1` branch (`-1.67 Å`) |
| `CaFeSi` (`Ca2Fe2Si2-ad50106eb1`) | `4.02, 4.02` | `2.84` / `2.84` | `4.01` / `4.00` | Steric covalent-radius floor (`-1.17 Å`) |
| `Ge3As` (`As2Ge6-497d28a8c307`) | `8.44, 8.44` | `7.29` / `8.42` | `8.42` / `8.44` | Low-$\Delta Z$ `2x2` packing descriptor + formula-grouped Stage-0 (`-1.13 Å` on `rep`) |
| `GeS` (`Ge2S2-ecbb7c185669`) | `4.48, 3.65` | `3.65` / `3.65` | `4.48` / `3.66` | Wallpaper FFT/marginal asymmetry + polymorph prior (`-0.83 Å` on `rep`) |
| `ReTe` (`Re2Te2-17d08a8706fe`) | `3.02, 3.74` | `3.02` / `3.74` | `3.02` / `3.02` | Wallpaper FFT/marginal asymmetry (`-0.72 Å` on `grp`) |
| `LiSF` (`F2Li2S2-46174a65d380`) | `5.16, 5.80` | `5.80` / `5.80` | `5.17` / `5.17` | Wallpaper FFT/marginal asymmetry (`-0.63 Å`) |
| `Sb` (`Sb4-e7b31f8232bb`) | `4.34, 4.90` | `4.90` / `4.90` | `4.35` / `4.34` | Wallpaper FFT/marginal asymmetry (`-0.56 Å`) |
| `LiOF` (`F2Li2O2-b828755117a8`) | `3.67, 4.11` | `4.10` / `3.67` | `3.67` / `3.67` | Wallpaper FFT/marginal asymmetry (`-0.43 Å` on `rep`) |
| `WS3` (`W2S6-ed87f2e1d63a`) | `4.98, 3.20` | `4.97` / `5.41` | `4.98` / `4.98` | Wallpaper FFT/marginal asymmetry (`-0.43 Å` on `grp`) |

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
| **Total (`n = 2,766`)** | `2,766` (`100%`) | `0.00828 Å` | `2,766` (`100%`) | `0.00862 Å` |

`98.01%` (`2,711 / 2,766`) of `dev_train` records fall within `<= 0.01 Å` and `98.9%` within `<= 0.05 Å` on both CV schemes, while `anisotropy_a_vs_b_swap` fell from `18` cases (`0.00545 Å` in Phase 2 `group_folds`) to `13–14` cases (`0.00368–0.00397 Å`).

---

## 4. Verification Summary

- **Split Isolation**: `src/learning/outputs/phase3_oof_predictions.csv` (`2,766 x 55`, zero NaN/Inf) contains the exact `2,766` `dev_train_ids` (`0` `audit_ids`, `0` test IDs).
- **Serialized Bundle (`src/learning/outputs/phase3_model_bundle.pkl`)**: `332.13 MB`, `version = "phase3_dualview_10fold_dev_train_only"`, 10 folds (`5 rep + 5 group`), zero `audit_ids` or test IDs in serialized bytes.
- **Live Feature and Inference Parity (`src/learning/infer_pipeline.py`)**:
  - Live-vs-cached `build_phase3_candidate_feature_matrix` (`521` features): `0.000e+00` maximum absolute difference.
  - Single-fold live-vs-OOF parity across 12 `dev_train` records: `rep_folds` max continuous diff `9.15e-07 Å` (`0.000e+00` on `0.01 Å` grid); `group_folds` max continuous diff `6.69e-05 Å` (median `1.3e-12 Å`, `float32` GEMM batching on one near-tie case; `0.000e+00` on `0.01 Å` grid); batch-order invariance `0.000e+00 Å`.
