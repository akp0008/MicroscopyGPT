# Phase G3 Full 10-Fold Independent Verification Report (`gen-atomgen-v3`)

## 1. Scope and Verification Protocol

This report documents the independent verification of the Phase G3 3D crystal structure generation system (`ColumnModeFlowV3` + `SurgicalCellArbitersV4` + `WyckoffPrototypeBankV3` + `refiner_v3` + blended slab-`c` reconstructor, unified in `src/generative/model/pipeline_v3.py`) across the complete 10-fold out-of-fold validation matrix (`5 rep_folds + 5 group_folds`, `N = 2,766` `dev_train_ids` per fold scheme, `8 x 2,766 = 22,128` generated 3D `POSCAR` evaluations) on branch `gen-atomgen-v3`.

All evaluations were executed independently from raw generated `POSCAR` strings via `src/generative/evaluation/run_g3_independent_audit.py` and `src/generative/evaluation/evaluate_structures.py` using the official `pymatgen.analysis.structure_matcher.StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` backend (`backend_used = "pymatgen"`). Full machine-readable verification outputs are persisted in `notes/generative/verifier/g3_10fold_independent_verification.json` and `notes/generative/verifier/inference_purity_audit_g3.json`.

Strict data quarantine was maintained throughout:
- Only `dev_train_ids` (`N = 2,766`) from `data/splits/splits_v1.json` were accessed.
- Neither `audit_ids` (`n = 389`, reserved for post-freeze validation) nor official test targets (`n = 352`, strictly quarantined) were opened or scored during Phase G3 development or OOF verification.

---

## 2. Preservation, Split Integrity, Formula Blindness, and Reference-Free Purity Audit

1. **Frozen Baseline Preservation (`v1.0.2` and `v2.0.0-atomgen`)**:
   - Tag `v1.0.2` remains at `77097b9a9360737e5ada0f554ae020dc277bb5f5`, with `0` SHA-256 mismatches across all `17` frozen `v1.0.2` files in `notes/verifier/frozen_code_and_bundle_sha256.json`.
   - Branch `gen-atomgen` and tag `v2.0.0-atomgen` remain at `99de1c155767fd9437725ac12cc157b16bb4ba95`, and `git diff --name-only 99de1c155767fd9437725ac12cc157b16bb4ba95` is empty (`0` tracked `v1.0.2` or `v2.0.0-atomgen` files modified on `gen-atomgen-v3`).
   - All `10` compact fold checkpoints (`src/generative/model/outputs/g3_{rep_folds,group_folds}_fold{0..4}_ckpt.pkl`, `~8.00 MB` each, `~1.997M` FP32 parameters per fold) are present and load cleanly.

2. **Split Coverage and Formula-Blind Generalization**:
   - All `8` full-OOF `.jsonl` files (`g3_{rep_folds,group_folds}_all_{raw_nopush,flow_only_refv3,joint_refv3,dualpool_refv3}.jsonl`) contain the exact `2,766` unique `dev_train_ids` with `0` `audit_ids` overlap and `0` test IDs.
   - Across all `5` folds of `group_folds`, training-vs-validation canonical reduced-formula overlap is `0` (`fold_0..fold_4: 0` shared formulas; `100.0%` unseen chemical formulas at validation time).
   - Direct serialized-byte inspection of `WyckoffPrototypeBankV3` fitted on `group_folds` Fold-0 training records confirmed `0` validation formula strings stored in the mode bank (`wyckoff_bank_zero_formula_memorization = true`), verifying universal crystal-chemical role-slot indexing `(reduced_count, sublayer_shell_tier, pauling_chi, -rcov_A)`.

3. **Static AST, Prose/Path Hygiene, and Live Monkey-Patched Runtime Reference-Free Purity**:
   - Static AST inspection across all `51` generative Python modules/scripts and `20` generative Markdown notes passed with `0` pretrained foundation-model imports, `0` scalar-bundle or competitor-prediction references, `0` test-target accesses, `0` inference target-attribute violations, `0` internal handle/sequence tokens, and `0` hardcoded local user paths.
   - Live runtime execution of the full Phase G3 stack (`extract_image_hypotheses_v3_observables`, `compute_cell_conditioning_field_v3`, `compute_atom_visibility_snr`, `extract_rectangular_convention_priors`, `WyckoffPrototypeBankV3`, `compare_competing_cells_with_3d_render`, `build_column_anchor_bank`, `TorchColumnModeFlowV3`, and `generate_and_refine_v3` with `dual_pool_refine=True`) on synthetic `StrictInputOnlyRecord` inputs (`SYNTH_V3_MoS2`, `SYNTH_V3_GeSe`, `SYNTH_V3_BLANK`) with `load_train_records` monkey-patched to raise `PermissionError` passed end-to-end with `0.000000` `POSCAR`-to-scalar discrepancy.

---

## 3. Independent Full 10-Fold OOF Evaluation (`22,128` Generated 3D Crystals)

### 3.1 Representative 5-Fold OOF (`rep_folds`, `N = 2,766`)

| Policy / Checkpoint (`rep_folds`, `N = 2,766`) | Parseable | Physical Valid (All 5 Checks) | Covalent Overlap | Exact `Z_mult` (`Z=4`) | `StructureMatcher` Match (`n/2766`) | Official Matched `rms_dist` (Med) | Matched Cart. RMSD (`Å`) | Diag. Penalized `rms_dist` | `a` MAE (`Å`, 4dp / Unrounded) | `b` MAE (`Å`) | `c` MAE (`Å`) | `gamma` MAE (`deg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.0.0-atomgen` `RAW` | `100.00%` | `48.55%` | `51.45%` | `99.24%` (`35/35`) | `95.91%` (`2,653`) | `0.2296` (`0.2260`) | `0.9157` | `0.2611` | `0.0098` (`0.009801`) | `0.0213` | `0.4622` | `0.4646` |
| `v2.0.0-atomgen` `FIXED-CELL REFINED` | `100.00%` | `98.99%` | `1.01%` | `99.24%` (`35/35`) | `95.95%` (`2,654`) | `0.1885` (`0.2011`) | `0.7472` | `0.2214` | `0.0098` (`0.009801`) | `0.0213` | `0.5808` | `0.4646` |
| **G3 `raw_nopush`** (1 neural draw, zero refiner/push) | `100.00%` | `96.17%` | **`3.83%`** | `99.20%` (`35/35`) | `96.31%` (`2,664`) | `0.1063` (`0.0664`) | `0.4191` | `0.1393` | **`0.0079` (`0.007896`)** | `0.0194` | `0.2857` | `0.4624` |
| **G3 `flow_only_refv3`** (pure neural draws + `refiner_v3`) | `100.00%` | `99.89%` | `0.11%` | `99.20%` (`35/35`) | `97.14%` (`2,687`) | `0.0700` (`0.0407`) | `0.2679` | `0.0966` | `0.0080` (`0.007954`) | `0.0194` | `0.2855` | `0.4624` |
| **G3 `joint_refv3`** (flat joint queue, `top_m=3`) | `100.00%` | `99.93%` | `0.07%` | `99.20%` (`35/35`) | `96.89%` (`2,680`) | `0.0706` (`0.0415`) | `0.2800` | `0.0995` | `0.0079` (`0.007892`) | `0.0194` | `0.2936` | `0.4624` |
| **G3 `dualpool_refv3` (Locked Candidate)** | **`100.00%`** | **`99.89%`** | **`0.11%`** | **`99.20%` (`35/35`)** | **`97.69%` (`2,702`)** | **`0.0683` (`0.0402`)** | **`0.2614`** | **`0.0899`** | **`0.0080` (`0.007954`)** | **`0.0194`** | **`0.2853`** | **`0.4624`** |

### 3.2 Out-of-Formula Grouped 5-Fold OOF (`group_folds`, `N = 2,766`, 100% Unseen Formulas)

| Policy / Checkpoint (`group_folds`, `N = 2,766`) | Parseable | Physical Valid (All 5 Checks) | Covalent Overlap | Exact `Z_mult` (`Z=4`) | `StructureMatcher` Match (`n/2766`) | Official Matched `rms_dist` (Med) | Matched Cart. RMSD (`Å`) | Diag. Penalized `rms_dist` | `a` MAE (`Å`, 4dp / Unrounded) | `b` MAE (`Å`) | `c` MAE (`Å`) | `gamma` MAE (`deg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.0.0-atomgen` `RAW` | `100.00%` | `48.30%` | `51.70%` | `99.35%` (`35/35`) | `95.84%` (`2,651`) | `0.2328` (`0.2286`) | `0.9309` | `0.2647` | `0.0086` (`0.008576`) | `0.0196` | `0.4689` | `0.4729` |
| `v2.0.0-atomgen` `FIXED-CELL REFINED` | `100.00%` | `99.28%` | `0.72%` | `99.35%` (`35/35`) | `95.81%` (`2,650`) | `0.1931` (`0.2050`) | `0.7650` | `0.2269` | `0.0086` (`0.008576`) | `0.0196` | `0.5725` | `0.4729` |
| **G3 `raw_nopush`** (1 neural draw, zero refiner/push) | `100.00%` | `96.93%` | **`3.07%`** | `99.35%` (`35/35`) | `96.13%` (`2,659`) | `0.1022` (`0.0700`) | `0.4045` | `0.1369` | **`0.0074` (`0.007408`)** | `0.0190` | **`0.2800`** | `0.4826` |
| **G3 `flow_only_refv3`** (pure neural draws + `refiner_v3`) | `100.00%` | `99.89%` | `0.11%` | `99.35%` (`35/35`) | `97.07%` (`2,685`) | `0.0727` (`0.0452`) | `0.2805` | `0.0998` | `0.0075` (`0.007495`) | `0.0191` | `0.2839` | `0.4826` |
| **G3 `joint_refv3`** (flat joint queue, `top_m=3`) | `100.00%` | `99.93%` | `0.07%` | `99.35%` (`35/35`) | `96.38%` (`2,666`) | `0.0745` (`0.0455`) | `0.2955` | `0.1080` | `0.0074` (`0.007408`) | `0.0190` | `0.2916` | `0.4826` |
| **G3 `dualpool_refv3` (Locked Candidate)** | **`100.00%`** | **`99.86%`** | **`0.14%`** | **`99.35%` (`35/35`)** | **`97.51%` (`2,697`)** | **`0.0714` (`0.0447`)** | **`0.2759`** | **`0.0946`** | **`0.0075` (`0.007502`)** | **`0.0191`** | **`0.2838`** | **`0.4826`** |

Every metric reported in `src/generative/model/outputs/g3_10fold_oof_summary.json` matches the independent `evaluate_structures.py` re-evaluation to `6` decimal places (`0.000000` discrepancy across all `8` evaluation runs). Angles `alpha` and `beta` achieve `0.0000°` MAE across all runs, and `POSCAR`-to-`atomgen_7` self-consistency + 7-archive `.csv.zip` packaging validation (`validate_atomgen_7file_dir`) passed across all `22,128` rows.

---

## 4. Technical Diagnostics, Generator Contribution, and Pre-Freeze Packaging Recommendations

1. **Neural Generator Contribution vs. Prototype Bank**:
   - A single unrefined neural flow draw (`raw_nopush`, zero steric push, zero refiner) reduces raw covalent overlap `13.4x–16.8x` relative to `v2.0.0-atomgen` (`51.45% -> 3.83%` on `rep_folds`; `51.70% -> 3.07%` on `group_folds`) and already surpasses `v2.0.0-atomgen` `FIXED-CELL REFINED` on both `StructureMatcher` match rate (`96.31% / 96.13%` vs. `95.95% / 95.81%`) and matched `rms_dist` (`0.1063 / 0.1022` vs. `0.1885 / 0.1931`).
   - Pure neural flow draws refined with `refiner_v3` (`flow_only_refv3`, zero Wyckoff templates in the refinement pool) achieve `97.14% / 97.07%` match rate and `0.0700 / 0.0727` matched `rms_dist` (`0.0966 / 0.0998` diagnostic penalized `rms_dist`).
   - Adding balanced dual-pool post-refinement (`dualpool_refv3`, where neural flow draws win `2,658 / 2,766 = 96.1%` on `rep_folds` and `2,652 / 2,766 = 95.9%` on `group_folds`, while `WyckoffPrototypeBankV3` rescues blank/edge-on and high-margin frames) strictly improves or ties `flow_only_refv3` on **all `5/5` folds of `rep_folds` and all `5/5` folds of `group_folds`** for both match rate (`97.69% / 97.51%`) and matched `rms_dist` (`0.0683 / 0.0714`), confirming that `wyckoff_energy_margin = 0.35` is fold-invariant and non-overfit.

2. **Remaining Unmatched Structures (`64 / 2,766` on `rep_folds`, `69 / 2,766` on `group_folds`)**:
   - `rep_folds` (`64` unmatched, down `42.9%` from `112` in `v2.0.0-atomgen`): `32` `wrong_primitive_atom_count_zmult` (down `56.8%` from `74` in `v2`), `30` `coordinate_or_site_mismatch_stol`, and `2` `lattice_mismatch_ltol_angletol`. On `Z_mult = 4`, `35/35` (`100%`) have exact `Z_mult` and `33/35` (`94.3%`) match in 3D (`29/35` on `group_folds`).
   - `group_folds` (`69` unmatched, down `40.5%` from `116` in `v2.0.0-atomgen`): `33` `wrong_primitive_atom_count_zmult`, `33` `coordinate_or_site_mismatch_stol`, and `3` `lattice_mismatch_ltol_angletol`.

3. **Lattice-`a` Error Budget Breakdown and `0.01 Å` Pixel-Vector Drift Finding**:
   - On `dualpool_refv3`, `rep_folds` achieves `0.007954 Å` unrounded MAE (`22.00 Å` total over `2,766` records, equivalent to `2.80 Å` per `352` test records vs. the `3.52 Å` `< 0.01 Å` budget; `2,148` exact `0.00 Å`, `560` at `<= 0.01 Å`, `28` in `(0.01, 0.05] Å`, and `30` tail outliers `> 0.05 Å` contributing `15.61 Å` = `70.95%` of total error, led by `B2`, `In4Br8`, `Ge2I2Se2`, `Ga2Te4`, `P4`, `Ag2I2Se2`, `MoCr3Te8`).
   - On `group_folds`, `dualpool_refv3` achieves `0.007502 Å` unrounded MAE (`20.75 Å` total over `2,766` records, equivalent to `2.64 Å` per `352` test records; `2,125` exact `0.00 Å`, `580` at `<= 0.01 Å`, `29` in `(0.01, 0.05] Å`, and `32` tail outliers `> 0.05 Å` contributing `14.14 Å` = `68.14%` of total error).
   - **Actionable `0.01 Å` Lattice Drift Finding (`refiner_v3.py:1316` / `pipeline_v3.py:665`)**: Comparing `raw_nopush` (`0.007896 Å` on `rep_folds`, `0.007408 Å` on `group_folds`) against `flow_only_refv3` / `dualpool_refv3` (`0.007954 Å` / `0.007502 Å`) revealed a `0.01 Å` difference on `86` (`rep_folds`) and `94` (`group_folds`) crystals. Root cause: `refine_structure_decoupled_v3` (`src/generative/refinement/refiner_v3.py:1316`) recomputes `a0, b0, g0 = _lattice_2d_params_from_px(L2_px_init, c.px_scale)` from the uncalibrated B-spline pixel vectors `(va_rc_px, vb_rc_px)` rather than retaining Factor-1's L1-calibrated `(prop.a, prop.b, prop.gamma_deg)` when `refine_lattice=False`. Locking `a=prop.a, b=prop.b, gamma=prop.gamma_deg` at `pipeline_v3.py:665` when `refine_lattice=False` eliminates all in-plane drift (`0.000000 Å`) and recovers `-0.000058 Å` (`rep_folds`) / `-0.000094 Å` (`group_folds`) in `a` MAE with zero change to 3D fractional coordinates.

4. **Pre-Freeze Live Packaging Checklist (If Selected for `v3.0.0-atomgen` Freeze)**:
   - Currently `scripts/generative/predict_generative_submission.py` still points to the frozen `v2` bundle (`condcrystalflow_v2_bundle.pkl.gz`).
   - To freeze and package `v3` for standalone clean-checkout inference on arbitrary `(img_uint8, composition)` inputs without precomputed `dev_train` caches, the `v3` bundle builder and inference script should serialize all `10` fold ensembles (`Factor-1 v3` + `SurgicalCellArbitersV4` + `compare_competing_cells_with_3d_render` C5 gate + `WyckoffPrototypeBankV3` + `DirectSlabCRegressorV3` + `TorchColumnModeFlowV3`), lock `(prop.a, prop.b, prop.gamma_deg)` in `pipeline_v3.py:665`, and pass both `audit_ids` (`n = 389`) post-freeze validation and virgin clean-checkout 7-archive verification.
