# MicroscopyGPT — `CondCrystalFlowV3-DualPoolRefV3` and `CrystVarPro-DualViewL1`

Physics-informed 3D crystal structure reconstruction (`CondCrystalFlowV3-DualPoolRefV3`, `v3.0.0-atomgen`) and scalar lattice-`a` prediction (`CrystVarPro-DualViewL1`, frozen `v1.0.2` on `master`) for the JARVIS-Leaderboard C2DB HAADF-STEM benchmarks (`knc6/microscopygpt-c2db-stem`).

All models are trained from scratch on the C2DB STEM training split without external pretrained weights. Every predictive entry point takes only `(image, question, composition)` and excludes record identifiers from model inputs.

---

## 1. Benchmark Task and Forward-Model Structure

The `knc6/microscopygpt-c2db-stem` dataset (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`, `3,155` train / `352` test) pairs `256 x 256` simulated HAADF-STEM images (`0.05 Å/px`, `12.80 x 12.80 Å` field of view) and chemical formulas with 2D C2DB crystal structures.

Inspection of the upstream rendering pipeline (`STEMConv`, `Surface([0, 0, 1])`, `Spacegroup3D`) establishes four structural properties of the forward map:

1. Column intensities scale approximately as $Z^{1.7}$ convolved with a Gaussian point-spread function and clipped Gaussian noise, making light sublattices (H, Li, B, C, N, O) weak or invisible in heavy-element hosts.
2. `Surface([0, 0, 1])` aligns the conventional vector $a_{\text{conv}}$ along vertical image rows and the orthogonal projection along columns, while `spglib` orders primitive orthorhombic axes as $s_a < s_b$ and in-plane monoclinic cells as $s_a > s_b$.
3. Axial glides projected along `[001]` suppress odd low-order Fourier harmonics along one axis and create apparent half-diagonal translations in primitive rectangular `Pmmn`/`P2_1/m` cells.
4. Monoclinic cells whose unique axis is parallel to the vacuum normal project edge-on as 1D stripes or fall outside the `12.80 Å` frame (`max < 200`, blank noise frames).

---

## 2. Full-3D Generative Method (`CondCrystalFlowV3-DualPoolRefV3`, `v3.0.0-atomgen`)

Given `(I, C)`, the pipeline generates a full 3D VASP5/JARVIS POSCAR structure (`AI-AtomGen-stem-c2db-test-rmse.csv.zip`) and reads all six lattice scalars `(a, b, c, alpha, beta, gamma)` directly from `Poscar.from_string(prediction).atoms.lattice` (`0.000000` POSCAR-to-scalar discrepancy across all 7 archives).

```mermaid
flowchart LR
    IN["Input: 256x256 STEM Image I + Formula C"] --> F1["Stage 1: Factor-1 v4 C5<br/>10-fold cell + Z_mult + SquareScaleArbiter + Edge-On M4X4Y4 + C5 3D BIC"]
    F1 --> FIELD["Brightest-Peak 5-ch Phi_cell + PeakToken2D (Z^1.7 mass)"]
    F1 --> WYCK["Fold-Strict WyckoffPrototypeBankV3<br/>(max 6 discrete centering/Wyckoff modes, no formula lookup)"]
    F1 --> DC["10-Fold DirectSlabCRegressorV3<br/>(3-bag L1 HGB on cell + comp + image)"]
    FIELD --> FLOW["Stage 2: 10-Fold SO(3) ColumnModeFlowV3<br/>8 mode-bridged + 2 Z^1.7 column-bridged Heun ODE draws"]
    WYCK --> FLOW
    FLOW --> REF["Stage 3: DualPool_RefV3 (d = 0.35)<br/>Independent flow (top-3) & Wyckoff (top-2) decoupled 3-stage refinement"]
    WYCK --> REF
    REF --> SLABC["Zero-Drift Lattice Lock + 10-Fold Blended c<br/>(0.60 DirectSlabC + 0.40 predict_slab_c, >= h_slab + 11.5 A)"]
    DC --> SLABC
    SLABC --> OUT["VASP5 POSCAR + 6 Exact Lattice Scalars (7 AtomGen Archives)"]
```

1. **Stage 1 — Factor-1 v4 C5 Discrete Cell and Multiplicity (`lattice_zmult_v3.py`, `cell_arbiters_v4.py`, `cell_field_v3.py`)**: Ensembles 10 bagged Factor-1 v3 fold models (`5 rep_folds + 5 group_folds`, 3 bags/fold) to decode calibrated Top-3 `(a, b, round(gamma), Z_mult, c_vac)` proposals, then applies three targeted fold-trained arbiters: linear covalent-radii scaling for edge-on `M4X4Y4` stripes, a both-direction `SquareScaleArbiter` (`a/sqrt(2)` and `a*sqrt(2)`/`2x`, `p_flip >= 0.82`) over `cell_field_v3` sublattice-contrast and C-centering observables, and 3D forward-STEM competing-cell BIC reranking (`compare_competing_cells_with_3d_render`, `prob_cell < 0.72`, `bic_margin > 0.20`) on uncertain top-view cells.
2. **Stage 2 — SO(3)-Aligned Mode-and-Column-Bridged `ColumnModeFlowV3` (`column_mode_flow_v3.py`, `wyckoff_and_prototypes_v3.py`)**: Re-aligns training targets under proper `SO(3)` (`det(T) == -1` flips `dz -> -dz`), builds fold-nested out-of-formula `WyckoffPrototypeBankV3` mode pools (universal chemical roles without formula lookup), and trains a `1.997M`-parameter conditional flow transformer on `T^{2N} x R^N` using a 3-component bridge (`65%` Wyckoff mode, `25%` $Z^{1.7}$ mass-conservation column anchor, `10%` wide exploration), time-gated local `3 x 3` periodic stencil sampling on brightest-peak 5-channel `Phi_cell`, and size-invariant steric repulsion. At inference, the 10 fold EMA models generate `8` mode-bridged + `2` column-bridged 28-step Heun trajectories per crystal.
3. **Stage 3 — Balanced Dual-Pool Decoupled Refinement and Blended Slab-`c` (`refiner_v3.py`, `pipeline_v3.py`)**: On blank or edge-on frames, refines Wyckoff modes directly to preserve centering; on top-view frames, refines the flow pool (`top_m = 3`) and Wyckoff pool (`top_m = 2`) independently via decoupled 3-stage refinement (visibility-SNR-gated Stage-1 STEM, clash-gated Stage-2 `Delta_z`, Bragg-SNR-gated centering/glide projection) and selects Wyckoff only if it rescues steric validity or improves converged energy by `> 0.35`. The in-plane lattice is locked to Factor-1's calibrated Top-1 cell (`0.000000 Å` drift), and cell height `c` blends `0.60 * DirectSlabCRegressorV3 + 0.40 * WyckoffPrototypeBankV3.predict_slab_c` (clamped `>= h_slab + 11.5 Å`).

---

## 3. Training-Split Validation and Ablation Results

All architecture choices, arbiter thresholds, and refinement policies were selected strictly inside `dev_train_ids` (`n = 2,766`, `data/splits/splits_v1.json`) using both `rep_folds` (stratified 5-fold CV grouping near-duplicate images) and `group_folds` (formula-disjoint 5-fold CV, 100% unseen formulas per fold). Because scalar `a` on `audit_ids` (`n = 389`) and official `test` (`n = 352`) was evaluated once post-freeze during `v1.0.2` (and `v2.0.0-atomgen` was checked once post-freeze on `audit_ids`), `audit_ids` is reported strictly as a secondary post-freeze full-3D train-split check rather than an untouched test split. Official test targets were not opened or scored during `v3.0.0-atomgen` development or packaging.

All 3D metrics use official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`. Penalized `rms_dist` (assigning `1.0` to unmatched structures) is included as a non-leaderboard diagnostic alongside official matched `rms_dist`.

| Version / Partition / Policy | `n` | Syntactic Valid | Physical Valid (OvLp `<0.70`) | Exact `Z_mult` | `StructureMatcher` Match | Matched `rms_dist` (med) | Cart. RMSD | Diag. Pen. `rms` | `a` MAE | `b` MAE | `c` MAE | `gamma` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` `rep_folds` `RAW` | `2,766` | `100.00%` | `48.55%` (`51.45%`) | `99.24%` | `95.91%` | `0.2296` (`0.2260`) | `0.9157 Å` | `0.2611` | `0.00980 Å` | `0.02134 Å` | `0.4622 Å` | `0.465°` |
| `v2` `rep_folds` `FIXED-CELL REFINED` | `2,766` | `100.00%` | `98.99%` (`1.01%`) | `99.24%` | `95.95%` | `0.1885` (`0.2011`) | `0.7472 Å` | `0.2214` | `0.00980 Å` | `0.02134 Å` | `0.5808 Å` | `0.465°` |
| `v3` `rep_folds` `RAW_nopush` (1 draw, no refiner) | `2,766` | `100.00%` | `96.17%` (`3.83%`) | `99.20%` | `96.31%` | `0.1063` (`0.0664`) | `0.4191 Å` | `0.1393` | `0.00790 Å` | `0.01940 Å` | `0.2857 Å` | `0.462°` |
| `v3` `rep_folds` `FlowOnly_RefV3` (0 Wyckoff in pool) | `2,766` | `100.00%` | `99.89%` (`0.11%`) | `99.20%` | `97.14%` | `0.0700` (`0.0407`) | `0.2679 Å` | `0.0966` | `0.00795 Å` | `0.01944 Å` | `0.2855 Å` | `0.462°` |
| **`v3` `rep_folds` `DualPool_RefV3` (Locked)** | `2,766` | **`100.00%`** | **`99.89%`** (`0.11%`) | **`99.20%`** | **`97.69%`** (`2,702`) | **`0.0683`** (`0.0402`) | **`0.2614 Å`** | **`0.0899`** | **`0.00795 Å`** | **`0.01943 Å`** | **`0.2853 Å`** | **`0.462°`** |
| `v2` `group_folds` `RAW` | `2,766` | `100.00%` | `48.30%` (`51.70%`) | `99.35%` | `95.84%` | `0.2328` (`0.2286`) | `0.9309 Å` | `0.2647` | `0.00858 Å` | `0.01959 Å` | `0.4689 Å` | `0.473°` |
| `v2` `group_folds` `FIXED-CELL REFINED` | `2,766` | `100.00%` | `99.28%` (`0.72%`) | `99.35%` | `95.81%` | `0.1931` (`0.2050`) | `0.7650 Å` | `0.2269` | `0.00858 Å` | `0.01959 Å` | `0.5725 Å` | `0.473°` |
| `v3` `group_folds` `RAW_nopush` (1 draw, no refiner) | `2,766` | `100.00%` | `96.93%` (`3.07%`) | `99.35%` | `96.13%` | `0.1022` (`0.0700`) | `0.4045 Å` | `0.1369` | `0.00741 Å` | `0.01901 Å` | `0.2800 Å` | `0.483°` |
| `v3` `group_folds` `FlowOnly_RefV3` (0 Wyckoff in pool) | `2,766` | `100.00%` | `99.89%` (`0.11%`) | `99.35%` | `97.07%` | `0.0727` (`0.0452`) | `0.2805 Å` | `0.0998` | `0.00749 Å` | `0.01907 Å` | `0.2839 Å` | `0.483°` |
| **`v3` `group_folds` `DualPool_RefV3` (Locked)** | `2,766` | **`100.00%`** | **`99.86%`** (`0.14%`) | **`99.35%`** | **`97.51%`** (`2,697`) | **`0.0714`** (`0.0447`) | **`0.2759 Å`** | **`0.0946`** | **`0.00750 Å`** | **`0.01907 Å`** | **`0.2838 Å`** | **`0.483°`** |
| Secondary post-freeze check (`audit_ids`, frozen `v3` bundle) | `389` | `100.00%` | `100.00%` (`0.00%`) | `99.23%` | `98.20%` (`382`) | `0.0752` (`0.0411`) | `0.2804 Å` | `0.0919` | `0.00889 Å` | `0.02113 Å` | `0.2832 Å` | `0.496°` |

Key findings supported by the controlled ablations (see `notes/generative/learning/phase_g3_experiment_log.md` and `notes/generative/method_and_validation_report.md`):
- **Single-draw generative quality**: `v3 RAW_nopush` reduces raw unrefined covalent overlap `13.4x–16.8x` (`51.45% -> 3.83%` on `rep_folds`, `51.70% -> 3.07%` on `group_folds`) and cuts raw `rms_dist` by `53.7%–56.1%`, outperforming the full `v2` refined pipeline without running the refiner.
- **Neural flow vs. templates**: Pure neural `FlowOnly_RefV3` (`0` unrefined Wyckoff templates in the screening pool) beats pure `Wyckoff6 + refiner_v3` on both `rep_folds` Fold 0 (`rms_dist 0.0643` vs `0.0683`) and unseen-formula `group_folds` Fold 2 (`MATCH 98.38%` vs `96.57%`, `rms_dist 0.0727` vs `0.0763`). In locked `DualPool_RefV3`, neural flow draws win `96.1%` (`rep_folds`) and `95.9%` (`group_folds`) of crystals while balanced Wyckoff fallback rescues centering on blank/edge-on frames and decisive discrete-mode gaps (`+0.55 pp` / `+0.44 pp` match rate over `FlowOnly_RefV3`).
- **Pre-freeze lattice-drift fix**: Locking `(a, b, gamma)` directly to Factor-1's calibrated cell in `pipeline_v3.py` and `predict_generative_submission.py` eliminates the `0.01 Å` pixel-vector drift noted between OOF `RAW_nopush` (`0.00790 / 0.00741 Å`) and pre-fix `DualPool_RefV3` (`0.00795 / 0.00750 Å`).

---

## 4. Clean-Checkout Reproduction (All 7 Test Archives)

```bash
git clone -b v3.0.0-atomgen https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-generative.txt

# Downloads & SHA256-verifies condcrystalflow_v3_bundle.pkl.gz (590.40 MiB) and
# pinned HF test inputs (id, image, question only), then runs 10-fold inference:
bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_v3

# Target-free verification of all 7 archives (352/352 Poscar.from_string parseable,
# 0.000000 POSCAR-to-scalar discrepancy, and parity against frozen contribution archives):
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_gen_v3 \
  --reference-dir contributions/iitr_physics_condcrystalflow
```

- **Measured Inference Runtime (`352` test images)**: `157.76 s` on GPU (`Intel Xeon Gold 6154` 24 CPU workers + `NVIDIA Quadro P2200` 5 GiB FP32, `< 250 MiB` VRAM); `216.15 s` pure CPU (`--device cpu`, `24` CPU workers, `0.0` max scalar difference and exact SHA256 parity on all 6 lattice scalar archives vs. GPU).
- **Standalone Contribution Script**: `contributions/iitr_physics_condcrystalflow/run.sh` runs both inside this checkout and standalone inside `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/` at pinned ref `v3.0.0-atomgen`.
- **Full Training Reproduction from Scratch**:
  ```bash
  bash scripts/generative/reproduce_generative_training.sh --isolated-workdir /tmp/repro_gen_train_v3
  ```
  Rebuilds all `v3` prerequisite caches (`dev_train_v3_observables.pkl`, `dev_train_aligned_phi_v2_so3.pkl`, 10-fold Factor-1 + arbiters + C5, 10-fold `ColumnModeFlowV3` + `WyckoffPrototypeBankV3` + `DirectSlabCRegressorV3`) strictly from `scripts/prepare_dataset.py --split train` and packs `condcrystalflow_v3_bundle.pkl.gz`.

---

## 5. Version History

- **`v1.0.2` (`master` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`, PR #55)**: Frozen scalar lattice-`a` pipeline (`CrystVarPro-DualViewL1`, `dev_train` OOF `0.00817 / 0.00853 Å`, `audit_ids` `0.00658 Å`, post-freeze local `rebuild.py` test `0.0083 Å`). All 17 frozen `v1.0.2` files remain untouched (`contributions/iitr_physics_crystvarpro/`, `scripts/make_submission.sh`, `scripts/reproduce_training.sh`).
- **`v2.0.0-atomgen` (`99de1c155767fd9437725ac12cc157b16bb4ba95`, initial PR #57 checkpoint)**: First full-3D generative `AtomGen` 7-archive pipeline (`CondCrystalFlowV2-FixedCellRefined`, `dev_train` `rep_folds / group_folds` `MATCH 95.95% / 95.81%`, `rms_dist 0.1885 / 0.1931`, `c MAE 0.5808 / 0.5725 Å`, `a MAE 0.00980 / 0.00858 Å`).
- **`v3.0.0-atomgen` (`gen-atomgen-v3` / `gen-atomgen`, updated PR #57)**: Full-3D `CondCrystalFlowV3-DualPoolRefV3` adding Factor-1 v4 C5 (`SquareScaleArbiter` + Edge-On `M4X4Y4` + C5 3D BIC reranker), SO(3)-aligned mode-and-column-bridged `ColumnModeFlowV3`, decoupled `refiner_v3` with balanced dual-pool selection, and 10-fold blended slab-`c` reconstruction (`dev_train` `rep_folds / group_folds` `MATCH 97.69% / 97.51%`, `rms_dist 0.0683 / 0.0714`, `c MAE 0.2853 / 0.2838 Å`, `a MAE 0.00790 / 0.00741 Å`).

---

## 6. Known Limitations and Detailed Reports

1. **Rectangular Axis-Labeling Convention Floor**: A small set of orthorhombic `Pmmn` and monoclinic `P2_1/c` rectangular slabs (`~10` cases in `dev_train`) exhibit identical 2D HAADF-STEM projection symmetry along `a` and `b`, setting an irreducible 2D axis-swap floor without out-of-plane tilt information.
2. **Remaining Primitive-Cell Reduction Discrepancies**: Among the `~2.3%–2.5%` unmatched structures in `dev_train`, unit-cell multiplicity `Z_mult` is already exact on `99.20% / 99.35%`; residual misses arise mostly from `0.8%` `Z_mult` errors and rare symmetry-breaking distortions that alter `pymatgen`'s primitive-cell reduction.
3. **Simulated-Renderer Specificity**: The `0.05 Å/px` calibration, `Surface([0, 0, 1])` orientation, and $Z^{1.7}$ contrast model are specific to the AtomGPT/JARVIS C2DB simulated STEM benchmark and would require recalibration for experimental micrographs.

Detailed reports and verification records:
- Method, ablations, and checksums: `notes/generative/method_and_validation_report.md`
- Complete Phase G3 experiment log: `notes/generative/learning/phase_g3_experiment_log.md`
- Independent 10-fold verification audit: `notes/generative/verifier/g3_10fold_independent_verification.md`
- Component design notes: `notes/generative/{geometry/phase_g3_cell_and_registration.md,crystallography/phase_g3_prototypes_and_error_decomp.md,solver/phase_g3_decoupled_refiner_and_likelihood.md}`
- Attribution: Built on `knc6/microscopygpt-c2db-stem` (C2DB), JARVIS-Leaderboard (`abe047f2`), AtomGPT (`40fb1bdf`), JARVIS-Tools (`3b0c9d0f`), with public baseline references to BrezelSTEM (`da14c52b`) and `hackathon_2.8` (`aeca676b`).
