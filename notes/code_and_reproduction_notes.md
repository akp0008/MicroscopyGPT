# Code Provenance, Frozen-Module Audit, and Reproduction Notes

This document records the exact relationship between frozen model artifacts, packaging revisions, code-verified properties of the upstream STEM rendering pipeline versus empirically calibrated descriptors, verified versus supported runtime environments, and stale comments/docstrings inside the immutable `src/` modules.

---

## 1. Release Lineage and Immutable Artifact Checksums

The scientific code, serialized 10-fold model bundle, and 352-record test prediction archive were frozen prior to official test evaluation and have not been modified in subsequent packaging or documentation commits.

| Revision / Artifact | Identifier / Path | SHA256 / Commit SHA | Role |
|---|---|---|---|
| Frozen scientific commit | Tag `v1.0.0-frozen-science` | `988c9e465b0d51157e9288a56e36e93ddd26b5f7` | Original pre-scoring commit freezing all 16 predictive modules under `src/`, split definitions, validation reports, and `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`. |
| Model release asset | GitHub Release `v1.0.0` (`phase3_model_bundle.pkl`, `332,128,023` bytes) | `968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900` | Sole fitted artifact required for inference (`src/learning/outputs/phase3_model_bundle.pkl`), containing all 10 fold models (`5 rep + 5 group`), priors, polymorph tables, special-regime models, and calibrators. |
| Initial packaging tag | Tag `v1.0.1` | `de7282617df9d0d712dd4ef0a5f0839bd7ff9f50` | Added clean-checkout bundle/dataset downloaders, target-free prediction verifier, split requirements files, and optional `jarvis-tools` import guard in `src/crystallography/__init__.py`. |
| Packaging & documentation correction | Tag `v1.0.2` (head of `master`) | Layered atop `v1.0.1` (exact SHA recorded at release) | Fixes clean-checkout training-reproduction lineage (`scripts/run_solver_dev_merge.py`, `scripts/reproduce_training.sh`, `scripts/prepare_dataset.py --split train`), adds this audit note, and revises repository documentation. |
| Frozen prediction archive | `contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip` | `a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446` | 352 canonical test predictions (`id,prediction`, `5,380` bytes), preserved byte-for-byte across `v1.0.0-frozen-science`, `v1.0.0`, `v1.0.1`, and `v1.0.2`. |
| Pinned HuggingFace dataset | `knc6/microscopygpt-c2db-stem` | `0db756fb10712364f3f870e17dea2ae18442ee37` | `data/test-00000-of-00001.parquet` (`201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d`); `data/train-00000-of-00001.parquet` (`f42c8853b99fac8c1d114baa1621f220171a6e4ee7967cf0b0ce5538df2cdddd`). |

The full list of 16 frozen `src/` Python files and their SHA256 digests is recorded in `notes/verifier/frozen_code_and_bundle_sha256.json`.

---

## 2. Exact Renderer Properties vs. Calibrated Heuristic Rules

To keep physical claims precise, the pipeline separates deterministic properties verified directly in the upstream AtomGPT/JARVIS rendering code from physics-informed heuristic rules and thresholds calibrated on `dev_train_ids` (`n = 2,766`).

### 2.1 Code-Verified Properties of the Upstream Forward Renderer

Inspected directly in `jarvis.analysis.stem.convolution_apprx.STEMConv`, `jarvis.analysis.defects.surface.Surface`, `jarvis.analysis.structure.spacegroup.Spacegroup3D`, and `atomgpt`:

1. **Fixed Spatial Calibration**: Simulated STEM images are rendered on a `256 x 256` pixel grid at `0.05 Å/px` (`12.80 x 12.80 Å` field of view), with pixel intensities proportional to atomic-number scattering power `Z^1.7` convolved with a Gaussian point-spread function (`sigma` calibrated on `dev_train` together with `expected_clipped_gaussian(var=0.02)` and `blur_sigma=1.0`).
2. **Axis-to-Image Alignment**: `Surface([0, 0, 1])` places the conventional cell vector `a_conv` along the vertical image rows (`s_a`) and the orthogonal in-plane projection along image columns (`s_b`).
3. **Conventional Cell Axis Sorting (`spglib` / `Spacegroup3D`)**: Primitive orthorhombic cells sort in-plane axes with `s_a < s_b`, whereas in-plane monoclinic unique-axis conventions (`P2_1/m`, 1T') sort with `s_a > s_b`. Out-of-plane monoclinic unique axes aligned with the vacuum direction cause `Surface([0, 0, 1])` to project the 2D slab edge-on (`is_edge_on_stripe`) or outside the field of view (`is_low_signal`, pure-noise frames with `max < 200`).
4. **Axial-Glide Projection Extinctions**: Projecting 3D atomic coordinates along `[001]` creates apparent half-diagonal `n`-glide translations in primitive rectangular `Pmmn` / `P2_1/m` motifs and suppresses odd low-order Fourier components `(1, 0)` vs `(0, 1)` along the glide axis, producing measurable asymmetry in the folded `32 x 32` 2D FFT and 1D marginal profiles.
5. **Caption Quantization**: Across all `3,155` training records in `knc6/microscopygpt-c2db-stem`, the formatted caption lattice lengths `a, b, c` are rounded to two decimal places (`"{0:.2f}"`), and all `3,155` ground-truth `"train"` values in `c2db_stem_a.json` match the 2-decimal caption values to `0.000000 Å`.

### 2.2 Physics-Informed Heuristic Rules and Calibrated Descriptors

The following thresholds and prototype detectors in `src/crystallography/motif_and_rules.py` and `src/learning/special_regimes.py` are physically motivated heuristics calibrated on `dev_train_ids` (`n = 2,766`), not exact crystallographic theorems:

- **Steric covalent-radius floor**: `cryst_steric_min_a = max(2.38 Å, 1.35 * r_cov,max)` (used to flag dense projected sub-grids and suppress unphysical `/sqrt(2)` or `/sqrt(3)` rule reductions; checked for zero false violations across `dev_train_ids`).
- **Square-`AB` rocksalt vs. `P4/mmm` discrimination**: folded unit-cell midpoint intensity `edge_mid` threshold separating flat 2-column `AB` rocksalt cells from `P4/mmm` cells.
- **Near-square centered-rhombus branch**: requires skewed motif fourfold correlation `rs_c4 < 0.960` so near-square `a != b` cells are not misassigned to the centered-rhombus `p1` branch.
- **Primitive axis lower-bound guard**: restricts `s_a, s_b >= p1 - 0.05` clamping to `p1 < 1.8 * min(s_a_raw, s_b_raw)` and forbids shrinking `s_a, s_b` below `cryst_steric_min_a`.
- **Covalent area packing and low-`Delta Z` `2x2` supercell indicator**: compares `cov_area_reduced_A2` and `n_atoms_reduced_formula` against primitive cell area and solver active column count to flag pseudo-isoelectronic heavy-element `AB3` supercells.
- **Element-order-invariant prototype indicators**: stoichiometry/group checks for Group-9 `d^7` `MX2` dimers, `P4/nmm` `ABC` checkerboards, `ABC4` `2x1` alloys, and `M4X4Y4` transition-metal chalcohalide edge-on/blank regimes.
- **Bayes-optimal grid decoding**: `posterior_grid_l1_optimal` selects the point on the `0.01 Å` grid that minimizes expected absolute error under the fitted candidate-mixture distribution (Laplace components centered on deduplicated candidate modes plus a fallback component), rather than assuming exact Bayesian calibration of the true data-generating posterior.

---

## 3. Verified vs. Supported Environments and Measured Runtimes

### 3.1 Actual Verified Host Environment

All frozen training, validation, locked internal audit (`n = 389`), post-freeze local `rebuild.py` test evaluation (`n = 352`), and isolated clean-checkout inference verification were executed on:

- **Hardware**: `Intel(R) Xeon(R) Gold 6154 CPU @ 3.00GHz` (72 vCPUs, 377 GiB RAM, CPU-only, Linux `x86_64`, Ubuntu `5.15.0-139-generic`).
- **Primary Python Environment (`/usr/bin/python3.8`)**:
  - `Python 3.8.10`
  - `numpy==1.24.1`, `scipy==1.10.1`, `scikit-learn==1.3.2`, `pandas==1.5.2`, `Pillow==7.0.0`, `ase==3.22.1`.
- **Parquet Extraction Fallback on Host**: Because `/usr/bin/python3.8` on this host does not have `pyarrow` installed, `scripts/prepare_dataset.py` automatically delegates column-projected Parquet reading (`columns=["id", "image", "question"]` for test) to the host Python environment with `pyarrow` (`Python 3.12.11`, `pyarrow==21.0.0`) when native `pyarrow` is absent.

### 3.2 Broader Supported Environments

- **Standard Virtual Environments (`Python 3.8–3.11`)**: Installing `pip install -r requirements-inference.txt` (or `requirements-train.txt`) in a `Python 3.8–3.11` virtual environment provides `pyarrow>=10.0.0` natively in-process alongside `scikit-learn==1.3.2` and `Pillow>=7.0.0,<11.0.0`.
- **Serialization Constraint**: Loading the frozen `phase3_model_bundle.pkl` requires `scikit-learn==1.3.2` so serialized `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` trees unpickle cleanly and evaluate identically.
- **Optional Phase 1 Exploratory Scripts**: `src/crystallography/transform_chain.py` (used only in Phase 1 exploratory forward-rendering analysis, not in inference or Phase 3 training) imports `jarvis-tools` and `spglib`. In `v1.0.1`, `src/crystallography/__init__.py` wrapped this import in `try/except ImportError` so clean-checkout inference and Phase 3 training require only the packages listed in `requirements-inference.txt` / `requirements-train.txt`.

### 3.3 Measured Runtimes (CPU-Only)

- **352-Image Feature Extraction Only (`extract_phase2_batch`, 32 workers)**: `24.86 s` (geometry + crystallography + forward VarPro/BIC solver).
- **352-Image Full 10-Fold Inference (`scripts/make_submission.sh`)**: `578.05 s` in workspace (`591.95 s` in clean-checkout `/tmp/clean_checkout_verify` including live bundle/parquet verification; `~1.64–1.68 s/image` dominated by sequential 10-fold scoring across all 10 serialized ensembles).
- **389-Image Locked Internal Audit (`run_freeze_audit.py`)**: `657.25 s` (`1.69 s/image`).
- **Full 6-Stage Clean-Checkout Training Reproduction (`scripts/reproduce_training.sh --isolated-workdir`, `notes/solver/clean_training_repro_audit.json`)**: `1,799.14 s` (`~30.0 min` total, `0` derived caches, `0` test files, `0` `audit_ids` in bundle bytes):
  - `[0/6]` `scripts/prepare_dataset.py --split train` (pre-extracted train split verified against `SHA256=f42c8853...`): `0.29 s`
  - `[1/6]` `src.learning.build_splits`: `13.40 s` (exact match to `data/splits/splits_v1.json`)
  - `[2/6]` `src.learning.extract_dev_features`: `9.38 s`
  - `[3/6]` `src.geometry.phase2_candidates`: `141.78 s`
  - `[4/6]` `src.crystallography.motif_and_rules`: `23.36 s`
  - `[5/6]` `scripts/run_solver_dev_merge.py --workers 32`: `106.52 s` (`summary (2766 x 178)` and `candidates (69003 x 106)` reproduced with `0.0` non-runtime discrepancy)
  - `[6/6]` `src.learning.phase3_selector` (`10` folds: `5 rep + 5 group`): `1,504.41 s` (`max_abs_diff = 0.0 Å` across all `2,766` OOF predictions — `rep = 0.008167 Å`, `group = 0.008525 Å` — and `max_abs_diff = 0.0 Å` against the frozen workspace bundle across an 18-sample `dev_train` live-inference comparison; serialized pickle SHA256 differs only due to run metadata).

---

## 4. Audit of Stale Comments, Docstrings, and Naming in Frozen `src/` Modules

The 16 Python files recorded in `notes/verifier/frozen_code_and_bundle_sha256.json` are held strictly immutable to preserve cryptographic provenance. During the `v1.0.2` audit, the following benign naming artifacts and stale comments inside those frozen modules were identified and are documented here rather than modifying frozen source files:

1. **`src/learning/infer_pipeline.py`**:
   - Primary class is named `Phase2Predictor` (re-exported as `Phase3Predictor = Phase2Predictor`) for backward compatibility with Phase 2 interfaces; at runtime it inspects `bundle["version"]` and executes the 10-fold Phase 3 path (`phase3_features.py`, `P3_STAGE0_SUM_COLS`, `PolymorphPriorLookup`) whenever `version.startswith("phase3_")`.
   - Line 9 docstring states `running 352 images in <30s on CPU`, which reflects the 32-worker extraction stage (`24.86 s`) rather than full sequential 10-fold ensemble scoring (`578–592 s`).
2. **`src/learning/phase3_selector.py`**:
   - Defines `train_full_bundle(train_records, output_path)` (lines 1074–1183) with a docstring referring to post-freeze `run.sh`. The frozen submitted bundle `phase3_model_bundle.pkl` was trained exclusively on locked `dev_train_ids` (`n = 2,766`) via `python3 -m src.learning.phase3_selector` (keeping `audit_ids` completely untouched), and `train_full_bundle` is unused in both inference and training reproduction.
   - Module comments use developmental shorthand (`Law (a)-(d)`, `"Universal steric covalent-radius floor"`) and internal development-log cross-references; Section 2 above states the exact status of each calibrated heuristic.
3. **`src/solver/phase2_pipeline.py`**:
   - Live inference entry points (`extract_phase2_candidates_and_solver_features`, `extract_phase2_batch`) retain `phase2_` names while executing the full Phase 3 crystallographic descriptors and solver cross-ratios.
   - The CLI option `--stage all` (lines 1012–1021) invokes `build_phase2_dev_merged()` with default `cryst_pkl_path="src/crystallography/outputs/phase2_dev_cryst_features.pkl"`, which does not exist in a clean checkout because `src/crystallography/motif_and_rules.py` writes `phase3_dev_cryst_features.pkl`. Clean-checkout training reproduction (`scripts/reproduce_training.sh`) therefore calls `scripts/run_solver_dev_merge.py`, which explicitly passes `cryst_pkl_path="src/crystallography/outputs/phase3_dev_cryst_features.pkl"` before executing `build_phase3_dev_merged()`.
   - Docstrings retain internal development labels for the forward-model VarPro stage and geometry module.
4. **`src/data_interface/loader.py`**:
   - Line 20 docstring notes that raw test Parquet resides in `data/raw/_quarantine_do_not_read/`. In a clean checkout, `scripts/prepare_dataset.py --split test` fetches the pinned HuggingFace test Parquet into that path, verifies its SHA256, and projects only `["id", "image", "question"]` into `data/raw/extracted/test_inputs.jsonl` and `test_images/*.png` without reading `answer` or `messages`.
5. **`src/crystallography/motif_and_rules.py`**, **`src/geometry/phase2_candidates.py`**, **`src/solver/cell_evaluator.py`**, **`src/learning/phase2_features.py`**, **`src/learning/phase2_selector.py`**, **`src/learning/phase3_features.py`**, and **`src/learning/special_regimes.py`**:
   - Comments retain internal development-log cross-references, module author tags, and shorthand (`Law (a)-(d)` for the calibrated heuristic indicators). None of these comments affect runtime computation; Section 2 above provides the exact distinction between renderer properties and calibrated heuristic thresholds.
