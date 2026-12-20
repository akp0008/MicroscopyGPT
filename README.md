# MicroscopyGPT — `CondCrystalFlowV2-FixedCellRefined` and `CrystVarPro-DualViewL1`

Physics-informed generative 3D crystal structure reconstruction (`CondCrystalFlowV2-FixedCellRefined`, `gen-atomgen` / `v2.0.0-atomgen`) and scalar lattice-`a` prediction (`CrystVarPro-DualViewL1`, frozen `v1.0.2` on `master`) for the JARVIS-Leaderboard C2DB HAADF-STEM benchmarks (`knc6/microscopygpt-c2db-stem`).

All models in both tracks are trained strictly from scratch on the C2DB STEM training split without external pretrained weights. Every predictive entry point takes only `(image, question, composition)`, keeping record identifiers excluded from model inputs.

---

## 1. Benchmark Task and Inverse Problem

The `knc6/microscopygpt-c2db-stem` dataset (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`, `3,155` train / `352` test) pairs `256 x 256` simulated HAADF-STEM images (`0.05 Å/px`, `12.80 x 12.80 Å` field of view) and chemical formulas with 2D C2DB crystal structures.

Inspection of the upstream AtomGPT/JARVIS rendering code (`STEMConv`, `Surface([0, 0, 1])`, `Spacegroup3D`) establishes four structural properties of the forward map:

1. Pixel intensities scale approximately as $Z^{1.7}$ convolved with a Gaussian point-spread function and clipped Gaussian noise, making light sublattices (H, Li, B, C, N, O) weak or invisible in heavy-element hosts.
2. `Surface([0, 0, 1])` aligns the conventional vector $a_{\text{conv}}$ along vertical image rows and the orthogonal in-plane projection along image columns, while `spglib` orders primitive orthorhombic axes as $s_a < s_b$ and in-plane monoclinic cells as $s_a > s_b$.
3. Axial glides projected along `[001]` suppress odd low-order Fourier orders along one axis and create apparent half-diagonal translations in primitive rectangular `Pmmn`/`P2_1/m` motifs.
4. Monoclinic cells whose unique axis is parallel to the vacuum normal project edge-on as 1D stripes or fall outside the `12.80 Å` frame (`max < 200`, noise-only blank frames).

---

## 2. Full-3D Generative Pipeline (`CondCrystalFlowV2-FixedCellRefined`, `v2.0.0-atomgen`)

Reconstructs full 3D VASP5/JARVIS POSCAR crystal structures (`AI-AtomGen-stem-c2db-test-rmse.csv.zip`) and extracts all six lattice scalars (`a, b, c, alpha, beta, gamma`) directly from `Poscar.from_string(prediction).atoms.lattice` (`0.000000` POSCAR-to-scalar discrepancy across all 7 archives). No `v1.0.2` scalar model bundle or external pretrained model is loaded.

1. **Factor 1 — 10-Fold Conditional 2D Cell, Multiplicity, and Vacuum Model (`src/generative/model/lattice_zmult_v3.py`)**: Deduplicates sub-pixel B-spline 2D lattice hypotheses from `src/generative/conditioning/cell_field.py` and scores them using formula-grouped Stage-0 priors, a Dual-View (Full + Rule-Free) Stage-1 ensemble over crystallographic wallpaper/motif features, Cholesky-NNLS variable-projection forward-STEM residuals (`src/generative/refinement/hypothesis_varpro.py`), and covalent packing-fraction features (`src/generative/crystal_repr/zmult_and_layer_priors.py`), a bagged Stage-2 reranker with L2 linear meta-combining, a focal `Z_mult in {1, 2, 4}` ensemble, L1 `c_vac` / lattice-residual regressors, and chemistry-only Ridge blank-frame fallbacks (`5 rep_folds + 5 group_folds`, 3-seed bagged per fold, zero polymorph lookup table).
2. **Factor 2 — 10-Fold `CondCrystalFlowV2Net` (`src/generative/model/crystal_flow_v2.py`)**: Conditional optimal-transport Riemannian flow-matching transformer on $\mathbb{T}^{2N} \times \mathbb{R}^N$ (`1,990,627` FP32 parameters/fold) conditioned on a `5 x 32 x 32` circular-ResNet periodic STEM torus field $\Phi_{\text{cell}}$, subpixel `PeakToken2D` column tokens, Pauling sublayer-shell atom priors, heteropolar pairwise bond-length priors, and high-$t$ (`t >= 0.88`) 3D bond/steric/thickness auxiliary losses. At inference, each of the 10 fold EMA models integrates 1 deterministic 28-step Heun (RK2) trajectory (`10` trajectories per crystal) in the locked consensus Top-1 cell.
3. **Frozen Refinement Policy (`FIXED-CELL REFINED`, `src/generative/refinement/structure_refiner.py`)**: Screens the `10` flow trajectories and refines the top `4` candidates in 3D `(u_i, v_i, Delta_z_i)` under a differentiable `Surface([0, 0, 1]) + STEMConv` forward HAADF-STEM residual plus covalent-bond and Pauling steric energy with `(a, b, gamma)` locked (`refine_lattice=False`, `0.000000 Å` drift).

### 2.1 Training-Split Validation Results (Official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`)

All model design and policy selection were performed strictly inside `dev_train_ids` (`n = 2,766`, `data/splits/splits_v1.json`). Scalar `a` on `audit_ids` (`n = 389`) and official `test` (`n = 352`) was evaluated once post-freeze during the earlier `v1.0.2` scalar study, so neither partition is described as untouched; official test targets were never opened or scored during this generative study. Validation numbers below are training-split results and are not presented as head-to-head comparisons against external test-split scores. Penalized `rms_dist` (`unmatched = 1.0`) is reported as an additional non-leaderboard diagnostic alongside the official `rebuild.py` matched `rms_dist`.

| Validation Partition / Policy | `n` | Syntactic Valid | Physical Valid (OvLp `<0.70`) | Exact `Z_mult` | `StructureMatcher` Match | Matched `rms_dist` (med) | Matched Cart. RMSD | Non-Leaderboard Diag. Pen. `rms` | `a` MAE (`4dp`) | `b` MAE | `c` MAE | `gamma` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_train` `rep_folds` `RAW` | `2,766` | `100.00%` | `48.55%` (`51.45%`) | `99.24%` | `95.91%` | `0.2296` (`0.2260`) | `0.9157 Å` | `0.2611` | `0.00980 Å` (`0.0098`) | `0.02134 Å` | `0.4622 Å` | `0.465°` |
| **`dev_train` `rep_folds` `FIXED-CELL REFINED`** | `2,766` | **`100.00%`** | **`98.99%`** (`1.01%`) | **`99.24%`** | **`95.95%`** | **`0.1885`** (`0.2011`) | **`0.7472 Å`** | `0.2214` | **`0.00980 Å`** (`0.0098`) | **`0.02134 Å`** | `0.5808 Å` | **`0.465°`** |
| `dev_train` `group_folds` `RAW` | `2,766` | `100.00%` | `48.30%` (`51.70%`) | `99.35%` | `95.84%` | `0.2328` (`0.2286`) | `0.9309 Å` | `0.2647` | `0.00858 Å` (`0.0086`) | `0.01959 Å` | `0.4689 Å` | `0.473°` |
| **`dev_train` `group_folds` `FIXED-CELL REFINED`** | `2,766` | **`100.00%`** | **`99.28%`** (`0.72%`) | **`99.35%`** | **`95.81%`** | **`0.1931`** (`0.2050`) | **`0.7650 Å`** | `0.2269` | **`0.00858 Å`** (`0.0086`) | **`0.01959 Å`** | `0.5725 Å` | **`0.473°`** |
| Secondary post-freeze check (`audit_ids`, frozen 10-fold bundle) | `389` | `100.00%` | `99.49%` (`0.51%`) | `99.49%` | `95.12%` | `0.1899` (`0.2065`) | `0.7431 Å` | `0.2294` | `0.00889 Å` (`0.0089`) | `0.01396 Å` | `0.6120 Å` | `0.432°` |

Unified Python-3.12 Factor-1 v3 standalone 10-fold OOF (`3` bags/fold): `rep_folds` `a MAE = 0.00920 Å` (`99.24%` `Z_mult`, `35/35` on `Z_mult = 4`), `group_folds` `a MAE = 0.00909 Å` (`99.28%` `Z_mult`, `35/35` on `Z_mult = 4`). On the Fold-0 5-way generator contribution ablation (`n = 556`, identical cells), `CondCrystalFlowV2 + FIXED-CELL REFINED` reaches `96.40%` match rate (`536/556`), `1.44%` overlap, `0.1946` matched `rms_dist`, and `0.5837 Å` `c` MAE versus `88.13%` match (`490/556`), `12.23%` overlap, `0.2030` matched `rms_dist`, and `1.0719 Å` `c` MAE for the non-neural Peak Heuristic coupled to the identical 3D refiner (and `62.23%` match / `0.3471` `rms_dist` for untrained flow weights).

Full analysis and independent verification audits are in:
- `notes/generative/method_and_validation_report.md`
- `notes/generative/learning/g2_report.md`
- `notes/generative/verifier/g2_10fold_independent_verification.md`
- `notes/generative/verifier/split_history_and_protocol.md`
- `notes/generative/verifier/accepted_submission_conventions.md`

### 2.2 Clean-Checkout Generative Inference Reproduction (All 7 Archives, 352 Official Test Images)

```bash
git clone -b v2.0.0-atomgen https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-generative.txt

# Downloads & SHA256-verifies condcrystalflow_v2_bundle.pkl.gz (558.22 MiB) and
# pinned HF test inputs (projecting ONLY id, image, question), then runs 10-fold inference:
bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_archives

# Target-free verification of all 7 archives (352/352 Poscar.from_string parseable,
# 0.000000 POSCAR-to-scalar discrepancy, and parity against frozen contribution archives):
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_gen_archives \
  --reference-dir contributions/iitr_physics_condcrystalflow
```

- **Measured Inference Runtime (`352` test images)**: `193.06 s` on GPU (`Intel Xeon Gold 6154` 24 CPU workers + `NVIDIA Quadro P2200` 5 GiB FP32, `< 250 MiB` VRAM); `246.88 s` pure CPU (`--device cpu`, `24` CPU workers).
- **Standalone Contribution Script**: `contributions/iitr_physics_condcrystalflow/run.sh` runs both in-checkout and standalone inside `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/` (supporting `CONDCRYSTALFLOW_BUNDLE_URL="file:///..."` for local clean-checkout verification prior to release upload).
- **Full Generative Training Reproduction from Scratch**:
  ```bash
  bash scripts/generative/reproduce_generative_training.sh --isolated-workdir /tmp/repro_gen_train
  ```
  Generates every prerequisite cache strictly from `scripts/prepare_dataset.py --split train` in dependency order without relying on pre-existing workspace `.pkl` files (`~16.6 min` Factor-1 v3 + `~2.5 h` 10-fold GPU `CondCrystalFlowV2Net` + `~1.4 min` bundle packing; `~4 GiB` disk).

---

## 3. Immutable `v1.0.2` Scalar Lattice-`a` Pipeline (`CrystVarPro-DualViewL1`)

All 17 frozen `v1.0.2` artifacts (`master` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`, PR #55, `contributions/iitr_physics_crystvarpro/`, `requirements.txt`, `requirements-inference.txt`, `requirements-train.txt`, and `src/{geometry,crystallography,solver,learning,verifier,data_interface}/`) remain completely unmodified.

| `CrystVarPro-DualViewL1` Evaluation Split (`v1.0.2`, scalar `a` only) | `n` | Unrounded MAE (Å) | Official 4dp MAE | `<= 0.01 Å` | `<= 0.05 Å` |
|---|---:|---:|---:|---:|---:|
| `dev_train` OOF (`rep_folds` / `group_folds`) | `2,766` | `0.00817` / `0.00853` | `0.0082` / `0.0085` | `98.0%` / `98.0%` | `98.8%` / `98.9%` |
| One-time post-freeze internal audit (`audit_ids`) | `389` | `0.00658` | `0.0066` | `98.5%` | `99.2%` |
| Post-freeze local `rebuild.py` test evaluation (PR #55) | `352` | `0.00830` | `0.0083` | `98.0%` | `98.6%` |

Reproduce `v1.0.2` inference (`578.05 s` CPU) via `bash scripts/make_submission.sh /tmp/repro_test.csv.zip` and `v1.0.2` training (`1,799.14 s` CPU) via `bash scripts/reproduce_training.sh --isolated-workdir /tmp/repro_train_workdir`. See `notes/validation_and_error_analysis.md` and `notes/code_and_reproduction_notes.md` for full details.

---

## 4. Known Limitations

1. **Primitive-Cell Reduction Ambiguity**: Under `pymatgen` `StructureMatcher(primitive_cell=True)`, `55%–58%` of remaining unmatched 3D structures already have the exact unit-cell multiplicity `Z_mult` and lattice, but differ in primitive-cell atom count when subtle symmetry-breaking distortions reduce differently between prediction and reference.
2. **`c`-Axis Vacuum Uncertainty**: Fixed-cell refinement with `update_c_vacuum=True` resets cell height using a fixed nominal vacuum heuristic rather than Factor-1 v3's `0.28 Å`-MAE `c_vac` regressor, yielding `c` MAE `~0.57–0.61 Å`.
3. **Per-Fold Flow Training Budget**: All 10 GPU flow folds were trained for `180` epochs (`6,300` AdamW steps/fold, OT-CFM loss `0.190–0.204`); longer schedules (`20,000+` steps) with EMA weights remain an open direction for lowering matched `rms_dist` below `0.15`.
4. **Simulated-Renderer Specificity**: The HAADF-STEM forward model, `0.05 Å/px` scale, `Surface([0, 0, 1])` orientation, and $Z^{1.7}$ contrast model are specific to the AtomGPT/JARVIS C2DB simulated STEM benchmark.

---

## 5. Attribution and Upstream References

- **Dataset**: `knc6/microscopygpt-c2db-stem` (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`, C2DB).
- **JARVIS-Leaderboard**: `https://github.com/atomgptlab/jarvis_leaderboard` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`.
- **AtomGPT**: `https://github.com/atomgptlab/atomgpt` @ `40fb1bdf0037997e5cd35cdb4bb1d2b43fd88b8d`.
- **JARVIS-Tools**: `https://github.com/usnistgov/jarvis` @ `3b0c9d0f0c15759135de857dbc93e010db01eb29`.
- **BrezelSTEM**: `https://github.com/OHANAN1/mic-hackathon_brezelstem` @ `da14c52b9129819ad6b830b7e4a4fffcf4068e77`.
- **Hackathon 2.8**: `https://github.com/zyzou8/hackathon_2.8` @ `aeca676bd8cad61a7613e0e958acfabe8d5f3c45`.
