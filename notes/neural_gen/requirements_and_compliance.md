# Organizer Requirements, Recent Leaderboard PR Audit, and Pure-Neural Eligibility Specification

**Audit Date:** 2026-12-20  
**Target Branch:** `gen-neural` (branched cleanly from `v3.0.1-atomgen` @ `5097c1bf46399d9529827a004b4180268cb085c4`; `master`, `gen-atomgen`, `gen-atomgen-v3`, PR #55, and PR #57 preserved untouched)  
**Enforcement Gate:** [`src/neural_gen/compliance/verify_neural_eligibility.py`](../../src/neural_gen/compliance/verify_neural_eligibility.py)

---

## 1. Source Provenance and Accessibility Record

All public upstream sources were rechecked on `2026-12-20` without contacting the organizer or posting any GitHub comments:

| Source | Identifier / Revision | Direct Accessibility & Verification Method |
|---|---|---|
| `atomgptlab/jarvis_leaderboard` (`develop`) | Commit `668725d130e84f2c8797394b04623a5e2c346e1b` (local clone @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`) | **Directly verified** via `gh api`, `gh pr list --state all --limit 20` (confirming PR `#60` is the newest PR; zero PRs `#61+` and zero open/closed issues), and direct code audit of `jarvis_leaderboard/rebuild.py` and `jarvis_leaderboard/tests/test_build.py`. |
| GitHub PRs `#49`, `#53`, `#54`, `#55`, `#57`, `#58`, `#59`, `#60` | `atomgptlab/jarvis_leaderboard` | **Directly verified** via `gh pr view <num> --json number,title,state,author,createdAt,mergedAt,closedAt,body,comments,reviews,files` (strictly metadata, descriptions, comments, and file lists; zero competitor test prediction CSVs or test targets read). |
| PR `#60` source repository README | `faridf/microscopygpt-stem-generative-tier100` @ `fd34cc59f68f3dae1215ba366c5626d3ea77ba07` | **Directly verified** via `gh api repos/faridf/microscopygpt-stem-generative-tier100/readme` (documentation only). |
| Dataset `knc6/microscopygpt-c2db-stem` | HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37` | **Directly verified** (`3,155` `train` records = `2,766` `dev_train_ids` + `389` `audit_ids`; `352` `test` records quarantined to `(id, image, question)` inputs only). |
| Organizer X post (`@dr_k_choudhary`) | `https://x.com/dr_k_choudhary/status/2134307251787804967` (Dec 19, 2026) | **Not directly accessible without X login / API token** (live tweet-ID endpoints are not indexed by public web search). Exact eligibility rule text is independently corroborated by explicit project rules and verbatim citation in PR `#60` (`faridf_stem_flowmm`). |
| Hackathon Miro board | `https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=498880137409` | **Not directly accessible without authenticated Miro session** (unindexed by public web search; Challenge 2.8 rules are documented in merged public hackathon repositories `zyzou8/hackathon_2.8` and `OHANAN1/mic-hackathon_brezelstem`). |

---

## 2. Explicit Organizer Requirements and Challenge Deadline

Combining the organizer's direct GitHub ruling on PR `#54` (`knc6`, `2026-12-19T15:21:06Z`) and the Dec 19, 2026 eligibility clarification (`https://x.com/dr_k_choudhary/status/2134307251787804967`):

1. **Generative AI Full-Structure Reconstruction Requirement (`AI/AtomGen`)**:
   - On PR `#54` (`https://github.com/atomgptlab/jarvis_leaderboard/pull/54#issuecomment-7869560816`), organizer `knc6` (Dr. Kamal Choudhary) stated:
     > *"Thanks for the submission! However, the MicroscopyGPT challenge prize is limited to generative AI models (VLMs, LLMs, or diffusion models, 'AtomGen' subcategory) that reconstruct the crystal structure. FFT-feature-based and tree-ensemble methods that predict only lattice parameter a aren't eligible ."*
   - Qualifying entries must reconstruct the complete 3D crystal structure $\mathcal{S} = (a, b, c, \alpha, \beta, \gamma, \{(s_i, u_i, v_i, w_i)\}_{i=1}^{N})$ as a valid `POSCAR` from the simulated HAADF-STEM image $I$ and supplied chemical formula $C$, and derive all scalar lattice parameters self-consistently from that generated structure.

2. **Strict Exclusion of Template Retrieval and GBDT-Based Pipelines**:
   - **Explicit Rule**: **`"Template retrieval and GBDT-based pipelines are not eligible."`**
   - As corroborated by the Dec 19, 2026 X post citation in PR `#60`, qualifying generative entries must use:
     - **Zero GBDT / decision-tree / random-forest / extra-trees models** (`HistGradientBoosting*`, `GradientBoosting*`, `ExtraTrees*`, `RandomForest*`, `DecisionTree*`, `XGBoost`, `LightGBM`, `CatBoost`, or decision trees exported into NumPy lookup arrays) anywhere in 2D lattice estimation, multiplicity classification, coordinate generation, slab-$c$ prediction, or candidate reranking.
     - **Zero template or prototype retrieval** from training structures (no k-medoid coordinate banks keyed by stoichiometry/multiplicity/crystal system, no stored 3D Wyckoff coordinate templates used either to initialize/bridge ODE trajectories or as a fallback/dual-pool candidate set).
     - **Zero k-NN or empirical training-target lookup dictionaries** (`NearestNeighbors` / `KNeighbors` over training lattice targets, empirical formula/stoichiometry/prototype median tables such as `OutOfFoldCompositionPriors` or `PolymorphPriorLookup`).
     - **Zero knowledge distillation or teacher supervision** from `v1`–`v3` GBDT or template-retrieval pipelines. Every learned component in the predictive path must be a genuine `torch.nn.Module` neural network trained directly against ground-truth training structures and STEM images.

3. **Zero Test-Split Training or Hyperparameter Selection**:
   - No training, checkpoint selection, threshold tuning, or hyperparameter optimization on the `352`-record official `test` split is permitted. All model training, architecture selection, and ablation decisions on `gen-neural` are restricted strictly to `dev_train_ids` (`n = 2,766`, evaluated via 5-fold stratified `rep_folds` and 5-fold formula-disjoint `group_folds`).

4. **Award Tiers and Submission Deadline**:
   - **Award Tiers** (evaluated on `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` via `round(MAE, 4)` in `rebuild.py` line 338 across $N = 352$ test structures):
     - **$100 Tier (`< 0.1 Å`)**: displayed `round(MAE, 4) <= 0.0999` (unrounded `< 0.09995 Å`, total error `< 35.1824 Å`).
     - **$500 Tier (`< 0.05 Å`)**: displayed `round(MAE, 4) <= 0.0499` (unrounded `< 0.04995 Å`, total error `< 17.5824 Å`).
     - **$1,000 Tier (`< 0.01 Å`)**: displayed `round(MAE, 4) <= 0.0099` (unrounded `< 0.00995 Å`, total error `< 3.5024 Å`).
   - **Deadline**: **December 24, 2026 at 5:00 PM EST** (**December 25, 2026 at 03:30 AM IST** / `2026-12-24T22:00:00Z`), via reproducible pull request to `atomgptlab/jarvis_leaderboard` (`develop` branch).

---

## 3. Technical Submission and `rebuild.py` Evaluation Requirements

Code-verified against `jarvis_leaderboard/rebuild.py` (lines 243–560) and `jarvis_leaderboard/tests/test_build.py`:

1. **9-File Contribution Directory Layout**:
   A complete `AI/AtomGen` C2DB STEM contribution under `jarvis_leaderboard/contributions/<contribution_name>/` must provide `metadata.json`, `run.sh`, and seven single-member `.csv.zip` (`ZIP_DEFLATED`) archives:
   - `AI-AtomGen-stem-c2db-test-rmse.csv.zip` (inner member `AI-AtomGen-stem-c2db-test-rmse.csv`): single-line `\n`-escaped VASP5/JARVIS `Direct` POSCAR string (`System\n1.0\n...`).
   - `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` (`a` in Å)
   - `AI-AtomGen-stem_b-c2db-test-mae.csv.zip` (`b` in Å)
   - `AI-AtomGen-stem_c-c2db-test-mae.csv.zip` (`c` in Å)
   - `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip` ($\alpha$ in degrees)
   - `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip` ($\beta$ in degrees)
   - `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip` ($\gamma$ in degrees)

2. **CSV Schema and ID Coverage (`id,prediction`)**:
   - Each inner CSV must contain **1 header line (`id,prediction`) + `352` prediction rows** (`353` lines total, `\n` line terminators), matching the exact 352 canonical test IDs of `knc6/microscopygpt-c2db-stem["test"]` without any `test-` prefix and with zero duplicate or missing IDs.
   - `rebuild.py` reads only `csv_data["id"]` and `csv_data["prediction"]`; emitting two columns (`id,prediction`) guarantees zero contact with `benchmarks/AI/AtomGen/*.json.zip["test"]` during inference or packaging.
   - Each `.csv.zip` archive must contain **only** its single matching `.csv` file (`pandas.read_csv` raises `ValueError: Multiple files found in ZIP file` if extra metadata files are bundled).

3. **Uncaught `Poscar.from_string` Crash Hazard and Self-Consistency**:
   - In `rebuild.py` lines 478–492, `Poscar.from_string(mm["prediction"].replace("\\n", "\n")).atoms` runs **outside** the `try ... except Exception:` block. Every one of the 352 POSCAR strings must contain zero unquoted commas `,`, parse cleanly via `jarvis.io.vasp.inputs.Poscar.from_string`, have finite fractional coordinates, valid IUPAC species grouped contiguously, and strictly positive cell volume ($\det L > 0$).
   - All six scalar archives (`a, b, c, alpha, beta, gamma`) must be extracted directly from `Poscar.from_string(poscar).atoms.lattice` (`0.000000` POSCAR-to-scalar discrepancy).

4. **`StructureMatcher` Normalized RMSD and Unmatched-Structure Blind Spot**:
   - `rebuild.py` line 472 instantiates `pymatgen.analysis.structure_matcher.StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` (`primitive_cell=True`, `scale=True`, `attempt_supercell=False`).
   - `rebuild.py` lines 498–501 average `rms_dist[0]` (dimensionless site RMSD normalized by $(V_{\text{avg}}/N_{\text{prim}})^{1/3}$) **only over matched structures** (`rms_dist is not None`), omitting unmatched (`None`) structures. Local validation must therefore track **three** structural metrics simultaneously: (i) `StructureMatcher` match coverage (`%`), (ii) official matched-only `rms_dist`, and (iii) penalized `rms_dist` (`1.0` assigned to unmatched predictions).

5. **`metadata.json` and `run.sh` CI Requirements**:
   - `metadata.json` must include all 9 required keys (`model_name`, `team_name`, `date_submitted`, `author_email` containing `@`, `project_url`, `git_url`, `time_taken_seconds` listing all 7 `.csv.zip` archives, `software_used`, `hardware_used`; `software_used` must **not** list `scikit-learn` once pure-neural packaging is used).
   - `run.sh` must reproducibly regenerate all 7 `.csv.zip` archives from a clean clone at a pinned commit/tag using only training-split weights and test-split inputs `(id, image, question)`.

---

## 4. Accepted Precedents and Recent Competitor PR Audit (`#49`–`#60`)

Inspection of `atomgptlab/jarvis_leaderboard` on `2026-12-20` confirms 5 merged C2DB STEM entries on `develop` (`microscopygpt_qwen3vl_8b`, `microscopygpt_gemma3_12b`, `microscopygpt_llama32_11b`, `qwen3vl8b_wide_lora`, `brezelstem`) and 6 open C2DB STEM pull requests (`#54`, `#55`, `#57`, `#58`, `#59`, `#60`; zero PRs `#61+`):

| PR | State & Timestamp | Author & Contribution | Architecture & Conditioning | Reported Test / Val Metrics | Compliance & Precedent Analysis |
|---|---|---|---|---|---|
| **#49** | **MERGED** `2026-12-18T02:07Z` | `zyzou8` (`qwen3vl8b_wide_lora`) | `Qwen3-VL-8B` wide LoRA (`r=16`, vision + attention + MLP), zero retrieval, 7-file suite. | Test `a` MAE **`0.1784 Å`**, `b` `0.2017 Å`, `c` `0.3030 Å`, $\gamma$ `1.455°`, match `93.8%`, `LB_RMSD` **`0.0593`**. | Current #1 merged entry on `develop`; pure neural VLM fine-tune without retrieval. |
| **#53** | **MERGED** `2026-12-18T16:50Z` | `OHANAN1` (`brezelstem`) | Analytical 2D autocorrelation lattice estimates $(a, b, \gamma)$ (`features.py`) passed into `Qwen2-VL-2B` LoRA generating full POSCAR + 6 scalars. | Test `a` MAE **`~0.15 Å`**, match `85.0%`, `LB_RMSD` `~0.096`. | **Merged precedent confirming that deterministic analytical image-processing measurements passed as conditioning inputs into a neural generative structure model are accepted.** |
| **#54** | OPEN `2026-12-19T01:26Z` | `rscbose21` (`fft_template_gbm`) | Scalar-only `stem_a` from FFT reciprocal-lattice template features + `ExtraTrees`/GBM stackers. | Train CV `a` MAE `0.0971 Å` (1 file only). | **Ruled ineligible for prize** by `knc6` (`2026-12-19T15:21:06Z`): tree-ensemble / scalar-only methods do not qualify. |
| **#55** | OPEN `2026-12-19T07:37Z` | `akp0008` (`iitr_physics_crystvarpro`) | Scalar-only `CrystVarPro-DualViewL1` (VarPro + HGB/MLP dual-view selector). | Test `a` MAE `0.0083 Å` (1 file only); 0 comments. | Preserved untouched as historical scalar benchmark record; ineligible for generative prize under PR `#54` and Dec 19 X post rules. |
| **#57** | OPEN `2026-12-20T06:32Z` | `akp0008` (`iitr_physics_condcrystalflow`) | `CondCrystalFlowV3-DualPoolRefV3` (`v3.0.1-atomgen`), 7-file suite. | Test `a` MAE `0.0031 Å`, match `99.15%`, `LB_RMSD` `0.0577`; 0 comments. | Preserved untouched, **but contains excluded GBDT/ExtraTrees/k-NN components and `WyckoffPrototypeBankV3` template retrieval** (audited in Section 5 below), motivating the clean `gen-neural` replacement. |
| **#58** | OPEN `2026-12-20T09:16Z` | `rscbose21` (`microscopygpt_qwen3vl8b_synth_fft`) | `Qwen3-VL-8B` LoRA on 2x train split + `30,000` synthetic STEM renders from train structures + log-FFT panel; 8-sample median. | Held-out val (`n=631`) `a` MAE **`0.0913 Å`**, `352/352` valid POSCAR; 0 comments. | Pure VLM + analytical log-FFT image panel + forward-STEM training augmentation; clears `$100` tier (`< 0.1 Å`) on validation if test matches. |
| **#59** | OPEN `2026-12-20T16:04Z` | `crhysc` (`qwen3vl8b_forward_simulation_refinement`) | 4-bit `Qwen3-VL-8B-Instruct` LoRA + deterministic forward-STEM simulator fitting in-plane lattice, multi-temp rejection sampling (`corr < 0.93`), and 1-step VLM text correction. | Self-computed test `a` MAE **`0.0218 Å`**, `b` `0.0343 Å`, `c` `0.3181 Å`, $\gamma$ `0.7017°`; 0 comments. | Demonstrates VLM + deterministic forward-STEM simulation loop, **but explicitly discloses in PR body that no validation split was kept and `test` MAE was used to choose the training checkpoint and inference thresholds/temperatures/steps** (violating test-split quarantine). |
| **#60** | OPEN `2026-12-20T16:17Z` | `faridf` (`faridf_stem_flowmm`) | **STEM-FlowMM**: 5-fold pure-PyTorch (`~15.2M` params/fold) dual-domain image/FFT/Patterson + periodic-table encoder, Riemannian flow matching on $T^2 \times \mathbb{R}$ + Euclidean lattice flow + $Z \in \{1,2,4\}$ head, refined via differentiable forward-STEM guidance (`diff_stem_v3.py`). | Test `a` MAE **`0.0653 Å`** (`0.0661 Å` unrounded; 5-fold OOF `0.0656 Å`), `b` `0.0627 Å`, `c` `0.2124 Å`, $\gamma$ `0.634°`, match `94.60%` (`333/352`), `LB_RMSD` **`0.0956`**; 0 comments. | **Directly cites Dr. Choudhary's Dec 19 X post (`2134307251787804967`)**: confirms pure-PyTorch crystal flow matching + differentiable forward-STEM physics guidance (with zero template retrieval, zero k-NN lookup, zero GBDT) is fully compliant. Clears only the `$100` tier (`< 0.1 Å`), leaving `$500` (`< 0.05 Å`) and `$1,000` (`< 0.01 Å`) unclaimed by a leak-free pure-neural model. |

### Key Takeaways from Precedents (`#49`, `#53`, `#58`, `#59`, `#60`)
1. **Permitted Analytical Physics & Chemistry**:
   - Deterministic image transforms and analytical periodicity/Fourier/autocorrelation measurements (`brezelstem` `#53`, `synth_fft` `#58`, `STEM-FlowMM` `#60`).
   - Periodic-table atomic constants (`Z`, period, group, orbital block, Cordero covalent radii, Shannon ionic radii, Pauling electronegativity, Zintl-Klemm valence electron count).
   - Analytical forward-STEM simulation and template-free physics refinement operating **exclusively on structures sampled by the neural network** (`Challenge 2.8` prompt, `#59`, `#60`).
2. **Strictly Forbidden**:
   - Any GBDT / tree / forest / k-NN / tabular `sklearn` estimator (including trees exported to NumPy arrays).
   - Any stored training-set crystal coordinate templates, medoids, or empirical formula/stoichiometry target lookup tables.
   - Any checkpoint selection or hyperparameter tuning on the `352`-record `test` split.

---

## 5. Complete Exclusion Audit of Existing `v3` Pipeline (`src/generative/**` & `condcrystalflow_v3_bundle.pkl.gz`)

Direct AST inspection of `src/generative/**` and `scripts/generative/**`, together with low-level pickle opcode and object-graph inspection of `src/generative/model/outputs/condcrystalflow_v3_bundle.pkl.gz` (`619,079,391` bytes), identifies **every excluded non-neural, GBDT/tree, k-NN, and template-retrieval component** present in `v3` (and archived `v4` drafts):

| # | `v3` / `v4` Component & Source File | Bundle Key / Serialized Objects | Excluded Algorithms / Stored Training Data | Exact Role in `v3` Inference (`predict_generative_submission.py`) & Required `gen-neural` Replacement |
|---|---|---|---|---|
| **1** | **`BaggedFactor1V3` & `ConditionalLatticeZMultV3`** (`src/generative/model/lattice_zmult_v3.py`, plus `v1`/`v2`/`v4` variants in `lattice_zmult_{model,v2,v4}.py` and legacy `Phase2Selector` / `Phase3Selector`) | `bundle["factor1_folds"]` (`10` folds; embeds `sklearn.ensemble.HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`, `TreePredictor`, `_BinMapper`, `_loss.Cy*`, `LogisticRegression`, `Ridge`, `StandardScaler`) | Stage-0 formula-grouped HGB regressors (`s0_comp_a`, `s0_hgb_a`, `s0_q25_a`, `s0_q75_a`, `s0_reg_b`, `s0_reg_area`) + `heldout_formulas` sets; Stage-1 Dual-View HGB classifiers/regressors (`full_h05`, `full_h015`, `full_util`, `rf_h05`, `rf_h015`, `rf_util`); Stage-2 bagged HGB rerankers (`s2_clfs`, `s2_regs`) + `LogisticRegression`; HGB `zmult_clf_{a,b}`, `cvac_reg`, `cal_reg_{a,b}`; blank-frame `Ridge` (`grp4_ridge_{a,b}`, `mx_ridge_{a,b}`). | Scored 2D cell hypotheses, predicted `Z_mult` and `c_vac`, and regressed blank frames. **Must be 100% replaced by `NeuralCellMultiplicityNet` (`torch.nn.Module`) with a direct neural image+composition head for blank/edge-on frames.** |
| **2** | **`OutOfFoldCompositionPriors`** (`src/learning/composition_features.py`) & legacy **`PolymorphPriorLookup`** (`src/learning/phase3_features.py`) | Embedded inside every `ConditionalLatticeZMultV3` (`comp_priors`, `s0_inner_folds[k]["comp_priors"]`) and `SurgicalCellArbitersV4.comp_priors` (`NearestNeighbors`, `HuberRegressor`, `group_stats_`, `train_a_`, `train_aniso_`) | Stores empirical training-target dictionaries `group_stats_` (`reduced_formula`, `stoich_sig`, `z_stoich_sig`, `chem_prototype`, `anion_stoich`, `period_stoich` medians/quantiles/anisotropy rates) plus `sklearn.neighbors.NearestNeighbors` (`knn_`) indexing raw training targets `train_a_`, `train_aniso_`. | Provided k-NN and group-median target lookup features to Stage-0/1 and pairwise arbiters. **Must be 100% eliminated; neural `CompositionSetTransformer` consumes only periodic-table elemental constants.** |
| **3** | **`SurgicalCellArbitersV4` & `_BinaryPairEnsemble` & `SpecialRegimePhysicsModel`** (`src/generative/model/cell_arbiters_v4.py`, `src/learning/special_regimes.py`) | `bundle["arbiter_folds"]` (`10` folds; embeds `ExtraTreesClassifier`, `ExtraTreeClassifier`, `sklearn.tree._tree.Tree`, `HistGradientBoostingClassifier`, `LogisticRegression`, `Ridge`, `OutOfFoldCompositionPriors`) | Pairwise `ExtraTreesClassifier` + `HistGradientBoostingClassifier` + `LogisticRegression` ensembles (`sq_ens`, `rect_ens`), `OutOfFoldCompositionPriors`, and `SpecialRegimePhysicsModel` (`m4x4y4_reg_` `Ridge` + empirical training medians `m4x4y4_med_a_`, `edge_on_med_delta_`, `low_sig_other_med_`). | Overrode square $\sqrt{2}/2\times$ cells (`sq_flipped`) and edge-on `M4X4Y4` lattice `a` (`edge_on_m4_scale`). **Must be 100% eliminated; handled end-to-end inside `NeuralCellMultiplicityNet`.** |
| **4** | **`WyckoffPrototypeBankV3`** (`src/generative/crystal_repr/wyckoff_and_prototypes_v3.py`) & archived **`WyckoffDimerOrbitBankV4`** (`unmatched_and_dimers_v4.py`) | `bundle["wyckoff_folds"]` (`10` folds; stores `modes_by_bucket` and `modes_by_stoich_z` k-medoid coordinate dictionaries `uv_role`, `zeta_role`, `role_ids`, `centering_t`) | Stores k-medoid 3D fractional-coordinate and normalized-buckling templates fitted on training crystals (`fold_fitted_medoid`, `fold_fitted_backoff`) plus discrete lookup templates (`_analytical_wyckoff_templates`). | Contaminated **three** stages of `v3`: (a) Stage-1 C5 3D BIC cell reranking (`extra_modes_per_cell`), (b) Stage-2 `ColumnModeFlowV3` ODE base bridging (`65%` in training; `8/10` folds `f_idx < 8` at inference), and (c) Stage-3 `DualPool_RefV3` direct template refinement/replacement (`wyck_objs`, winning outright on blank/edge-on frames or within `0.35` energy margin). **Must be 100% eliminated across all stages and replaced by learned `nn.Module` multi-head neural polymorph initializers + analytical deconvolved image-column/Voronoi base anchors, with refiner accepting ONLY neural-sampled draws.** |
| **5** | **`PureNumpyL1VacuumReconstructor`** (`src/generative/crystal_repr/wyckoff_and_prototypes_v3.py` lines 535–806) | Embedded as `WyckoffPrototypeBankV3.vacuum_reconstructor` (`vac_ensemble`, `direct_c_ensemble`, `bucket_l1_resid`) | Fits two `sklearn.ensemble.GradientBoostingRegressor` ensembles (`gbr_vac`, `gbr_c`) and **exports `tree_.children_left` / `children_right` / `feature` / `threshold` / `value` into plain NumPy arrays** (`left_mat`, `right_mat`, `feat_mat`, `thr_mat`, `val_mat`), plus training bucket residual lookup dict `bucket_l1_resid`. | Contributed `40%` of final slab-$c$ prediction via `bk.predict_slab_c(...)`. **Disguised NumPy-array decision trees are still GBDTs and are explicitly caught and banned by `verify_neural_eligibility.py`; replaced by `NeuralSlabCNet` (`torch.nn.Module`).** |
| **6** | **`DirectSlabCRegressorV3`** (`src/generative/model/pipeline_v3.py` lines 47–195) & archived **`PostStage3SlabCRegressorV4`** (`slab_and_selector_v4.py`) | `bundle["direct_c_folds"]` (`10` folds $\times$ `3` bagged `HistGradientBoostingRegressor` = `30` GBDTs; `v4` added `ExtraTreesRegressor` + `GradientBoostingRegressor` + `NearestNeighbors`) | Bagged L1 `HistGradientBoostingRegressor` trees predicting slab `c` from 2D cell and tabular static features. | Contributed `60%` of final slab-$c$ prediction (`0.60 * direct_c + 0.40 * bank_c`). **Must be 100% replaced by `NeuralSlabCNet` (`torch.nn.Module`).** |

### Audit of Reusable Analytical Modules & Training Targets
- **Verified Clean Shared Analytical Modules** (100% NumPy/SciPy/PIL/ASE/JARVIS, zero `sklearn`, zero trees, zero stored training coordinate/target dictionaries):
  - `src/geometry/{pixel_scale,periodicity,candidates,phase2_candidates}.py`
  - `src/generative/conditioning/{cell_field,cell_field_v3}.py`
  - `src/generative/crystal_repr/{canonical_crystal,zmult_and_layer_priors}.py` (uses only periodic-table constants `ELEMENT_ELECTRONIC_TABLE` and `ELEMENT_Z_RCOV`)
  - `src/generative/refinement/hypothesis_varpro.py` & `src/solver/{forward_model,cell_evaluator,refinement,periodicity,baseline}.py`
  - `src/generative/evaluation/evaluate_structures.py` & `src/data_interface/loader.py`
- **Verified Clean Ground-Truth Training Cache (`src/generative/model/outputs/dev_train_aligned_phi_v2_so3.pkl`)**:
  - Direct inspection confirms `2,766` `dev_train_ids` entries containing only ground-truth crystal attributes (`a, b, c, alpha, beta, gamma, z_mult, c_vac, species, uv, dz`) proper-`SO(3)`-aligned (`so3_det_2d in {-1, +1}`) to the analytical 5-channel `phi_cell` and deconvolved `peak_tokens`. Contains **zero** `WyckoffPrototypeBank` templates and **zero** GBDT/Factor-1 predictions (permitted strictly for offline `dev_train` neural network training; strictly forbidden in inference code or saved checkpoints).

---

## 6. Automated Pure-Neural Eligibility Gate (`verify_neural_eligibility.py`)

[`src/neural_gen/compliance/verify_neural_eligibility.py`](../../src/neural_gen/compliance/verify_neural_eligibility.py) enforces a zero-exception automated compliance gate across code and checkpoints:

1. **Static AST + Package-Aware Transitive Import Closure**:
   - Walks every `.py` file in `src/neural_gen/**` and `scripts/neural_gen/**` plus **all transitively imported local repository modules and intermediate package `__init__.py` files**.
   - Fails on any banned tree/GBDT/k-NN/tabular import (`sklearn.ensemble`, `sklearn.tree`, `sklearn.neighbors`, `sklearn.linear_model`, `sklearn._loss`, `_loss`, `xgboost`, `lightgbm`, `catboost`, or any `sklearn` import inside `src/neural_gen/**`), any banned external foundation-model import (`transformers`, `peft`, `unsloth`, `diffusers`, `huggingface_hub`, `timm`, `torchvision`), any banned class/identifier/exported-tree-array token (`HistGradientBoosting*`, `GradientBoosting*`, `ExtraTrees*`, `RandomForest*`, `DecisionTree*`, `KNeighbors*`, `NearestNeighbors`, `children_left`, `children_right`, `left_mat`, `right_mat`, `thr_mat`, `PureNumpyL1VacuumReconstructor`, `WyckoffPrototypeBank*`, `WyckoffDimerOrbitBank*`, `OutOfFoldCompositionPriors`, `PolymorphPriorLookup`, `Phase2Selector`, `Phase3Selector`, `ConditionalLatticeZMult*`, `BaggedFactor1*`, `SurgicalCellArbiters*`, `DirectSlabCRegressor*`, `PostStage3SlabCRegressor*`), any `v1`–`v4` distillation/OOF artifact reference, any test-target indexing (`["test"]`), or any `id`/`record_id` usage inside `src/neural_gen/**` prediction functions.
2. **Version-Agnostic Recursive Checkpoint Scanner (`.pt`, `.pth`, `.pkl`, `.pkl.gz`)**:
   - Unpacks raw pickles, gzip-compressed pickles, and PyTorch `torch.save` ZIP archives (`archive/data.pkl`), scanning both raw pickle opcodes (`GLOBAL` / `STACK_GLOBAL`) and the full reconstructed object graph via a version-independent safe stub unpickler.
   - Fails if any checkpoint references any `sklearn` / `_loss` / GBDT / tree / k-NN / legacy class, contains exported NumPy tree arrays (`children_left`, `children_right`, `left_mat`, `right_mat`, `thr_mat`), or stores any training coordinate/medoid/formula lookup dictionary (`modes_by_bucket`, `modes_by_stoich_z`, `uv_role`, `zeta_role`, `group_stats_`, `train_a_`, `bucket_l1_resid`, or heuristic dicts/lists of $\ge 15$ formula/stoichiometry coordinate or target-statistic entries).
   - Verifies that every model checkpoint carries genuine floating-point neural parameter tensors.
