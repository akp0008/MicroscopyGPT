# MicroscopyGPT: Crystal Structure and Lattice Reconstruction from Simulated HAADF-STEM

Software for reconstructing 2D crystal structures and lattice parameters from simulated high-angle annular dark-field scanning transmission electron microscopy (HAADF-STEM) micrographs and chemical formulas on the JARVIS-Leaderboard C2DB STEM benchmarks (`knc6/microscopygpt-c2db-stem`).

## 1. Overview and Inputs

This repository maintains two self-contained models trained from scratch on the C2DB STEM training set (`3,155` training records, `352` test records, HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`):

- Full 3D crystal reconstruction (`CondCrystalFlowV3`, `model_name: CondCrystalFlowV3-DualPoolRefV3`, branch [`gen-atomgen`](https://github.com/akp0008/MicroscopyGPT/tree/gen-atomgen), tag [`v3.0.1-atomgen`](https://github.com/akp0008/MicroscopyGPT/tree/v3.0.1-atomgen), [JARVIS-Leaderboard PR #57](https://github.com/atomgptlab/jarvis_leaderboard/pull/57)): Predicts complete 3D crystal structures in VASP5 `POSCAR` format (`AI-AtomGen-stem-c2db-test-rmse`) and extracts all six lattice scalar archives (`a, b, c, alpha, beta, gamma`) directly from the lattice vectors of those generated structures.
- Scalar lattice-`a` regression (`CrystVarPro-DualViewL1`, preserved on branch `master` at tag [`v1.0.2`](https://github.com/akp0008/MicroscopyGPT/tree/v1.0.2), [JARVIS-Leaderboard PR #55](https://github.com/atomgptlab/jarvis_leaderboard/pull/55)): Predicts the scalar in-plane lattice constant `a` (`AI-AtomGen-stem_a-c2db-test-mae`).

At inference time, both pipelines take only two inputs per crystal:
1. A `256 x 256` grayscale simulated HAADF-STEM image rendered at `0.05` angstrom/pixel (`12.80 x 12.80` angstrom field of view).
2. The reduced chemical composition supplied in the benchmark prompt.

## 2. Forward Model and Reconstruction Methods

In the upstream AtomGPT and JARVIS simulation pipeline (`Surface([0, 0, 1])` followed by `STEMConv`), atomic columns projected along `[001]` contribute Gaussian-convolved intensities proportional to `Z^1.7` plus clipped noise, rendering light elements (H, Li, B, C, N, O) faint or invisible in heavy-element hosts. Conventional `[001]` surface construction aligns lattice vector `a` along vertical image rows and the orthogonal in-plane projection along image columns, while axial glides extinguish odd low-order Fourier reflections and out-of-plane monoclinic cells can project edge-on as 1D stripes or fall outside the `12.80` angstrom window.

### Full 3D Crystal Reconstruction (`gen-atomgen` / `v3.0.1-atomgen`)

1. In-plane cell and formula multiplicity (`Z_mult`): Candidate 2D periodic cells are proposed by subpixel B-spline autocorrelation, Fourier peak detection, and real-space column geometry. A 10-fold ensemble scores each candidate cell and estimates the number of reduced formula units per cell `Z_mult` using wallpaper symmetry descriptors, sublattice peak-intensity ratios compared against `Z^1.7` stoichiometry, covalent packing fractions, and forward-STEM reconstruction residuals (including 3D Bayesian information criterion reranking on ambiguous cells).
2. `SO(3)`-aligned conditional flow matching: Candidate 3D atomic motifs are generated over periodic in-plane fractional coordinates `(u, v)` on the 2-torus and out-of-plane buckling heights `Delta_z` in angstroms. Training targets are aligned to the unit-cell STEM field under proper 3D rotations (`det(T) = -1` 2D reflections paired with `Delta_z -> -Delta_z` to preserve chirality), and trajectories are bridged from anonymous-stoichiometry crystallographic symmetry modes and deconvolved `Z^1.7` column positions.
3. Decoupled coordinate refinement and slab height `c`: Candidate structures undergo radiometric-visibility-weighted forward-STEM alignment in `(u, v)` followed by heteropolar covalent coordination relaxation and Bragg-extinction-gated centering/glide projection in `Delta_z`, with `(a, b, gamma)` held fixed and out-of-plane cell length `c` estimated by L1 regression over predicted slab thickness and composition descriptors.

### Scalar Lattice-`a` Pipeline (`master` / `v1.0.2`)

The preserved `v1.0.2` scalar pipeline (`src/geometry`, `src/crystallography`, `src/solver`, `src/learning`) evaluates subpixel 2D lattice candidates with four-quadrant Cholesky nonnegative least-squares variable projection (`Z^1.7` Gaussian PSF), combines a full descriptor view with a rule-free formula-grouped view to disambiguate `a` versus `b` axis assignment and centering multiplicity, applies linear covalent-radius scaling on noise-only blank frames and edge-on `1:1:1` transition-metal chalcohalide stripes, and decodes the minimum-expected-L1 estimate on the `0.01` angstrom target grid.

## 3. Evaluation Protocol and Results

Model development and selection were conducted on the `2,766`-structure development subset (`dev_train_ids` in `data/splits/splits_v1.json`) under two 5-fold cross-validation schemes: stratified CV grouping near-duplicate micrographs (`rep_folds`) and formula-disjoint CV with unseen reduced formulas in every validation fold (`group_folds`). The remaining `389`-structure training subset (`audit_ids`) and the `352`-structure official test split were evaluated once post-freeze during the `v1.0.2` scalar study and an earlier generative checkpoint (`v2.0.0-atomgen`), and were not used to train or tune `CondCrystalFlowV3`. Test-split figures below were computed locally with the official evaluator (`jarvis_leaderboard/rebuild.py`) and await maintainer validation.

Metrics: `Match` is the fraction of structures matched by `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` (`352/352` test `POSCAR` outputs parse cleanly with positive volume); `Matched RMSD` is the official `StructureMatcher` normalized root-mean-square displacement averaged over matched structures; lattice parameter errors are mean absolute errors (MAE).

| Release / Split | `n` | Match | Matched RMSD (Med) | `a` MAE (Å) | `a <= 0.01` Å | `b` MAE (Å) | `c` MAE (Å) | `gamma` MAE (°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CondCrystalFlowV3` — 5-fold stratified CV (`dev_train`) | `2,766` | `97.69%` | `0.0683` (`0.0402`) | `0.0079` | `91.1%` | `0.0194` | `0.2853` | `0.4624` |
| `CondCrystalFlowV3` — 5-fold formula-disjoint CV (`dev_train`) | `2,766` | `97.51%` | `0.0714` (`0.0447`) | `0.0074` | `90.6%` | `0.0191` | `0.2838` | `0.4826` |
| `CondCrystalFlowV3` — secondary training audit subset | `389` | `98.20%` | `0.0752` (`0.0411`) | `0.0089` | `90.75%` (`353/389`) | `0.0211` | `0.2832` | `0.4961` |
| `CondCrystalFlowV3` — local official-evaluator test (`PR #57`) | `352` | `99.15%` (`349/352`) | `0.0577` (`0.0350`) | `0.0031` | `98.86%` (`348/352`) | `0.0240` | `0.2784` | `0.3580` |
| `CrystVarPro-DualViewL1` (`v1.0.2`, scalar `a` only) — `rep` / `group` CV | `2,766` | — | — | `0.0082` / `0.0085` | `98.0%` / `98.0%` | — | — | — |
| `CrystVarPro-DualViewL1` (`v1.0.2`, scalar `a` only) — audit / local test (`PR #55`) | `389` / `352` | — | — | `0.0066` / `0.0083` | `98.5%` / `98.0%` | — | — | — |

For `CondCrystalFlowV3` on the test split, `alpha` and `beta` MAEs are `0.0000` deg and covalent-overlap incidence (`d < 0.70` sum of covalent radii) is `0.28%` (`1/352`, with `0.00%–0.14%` across `dev_train` and `audit_ids`). Supporting ablation logs and error analyses are available in `notes/generative/method_and_validation_report.md` (on `gen-atomgen`) and `notes/validation_and_error_analysis.md` (on `master`).

## 4. Installation and Reproduction

### Full 3D Crystal Reconstruction (`v3.0.1-atomgen`, All 7 AtomGen Archives)

Tag `v3.0.1-atomgen` is an editorial documentation release using the frozen `v3.0.0-atomgen` model bundle (`condcrystalflow_v3_bundle.pkl.gz`, `619,079,391` bytes, `SHA256: da35ef980bdf4707216bb52dc393c2cb6efd592408df63b379b8dc9be3c1ddd4`).

```bash
git clone -b v3.0.1-atomgen https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-generative.txt

bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_v3
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_gen_v3 \
  --reference-dir contributions/iitr_physics_condcrystalflow
```

To retrain all 10 folds of the 3D generative pipeline from scratch on the training split:

```bash
bash scripts/generative/reproduce_generative_training.sh --isolated-workdir /tmp/repro_gen_train_v3
```

### Preserved Scalar Lattice-`a` Pipeline (`v1.0.2`)

Tag `v1.0.2` (`77097b9a9360737e5ada0f554ae020dc277bb5f5`) downloads `phase3_model_bundle.pkl` from Release `v1.0.0` (`SHA256: 968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900`):

```bash
git clone -b v1.0.2 https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-inference.txt

bash scripts/make_submission.sh /tmp/repro_test.csv.zip
python3 scripts/verify_frozen_predictions.py \
  --candidate /tmp/repro_test.csv.zip \
  --reference contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip
```

Full scalar training from scratch: `pip install -r requirements-train.txt && bash scripts/reproduce_training.sh --isolated-workdir /tmp/repro_train_workdir`.

## 5. Hardware and Runtime Requirements

- `CondCrystalFlowV3` (`v3.0.1-atomgen`): Verified on Linux `x86_64` with Python `3.12.11` (`torch==2.4.0`, `scikit-learn==1.7.2`, `numpy==1.26.4`, `scipy==1.16.2`, `jarvis-tools==2025.5.30`, `pymatgen==2025.10.7`), Intel Xeon Gold 6154 CPU (`24` workers), and NVIDIA Quadro P2200 GPU (`5` GiB FP32, `< 250` MiB VRAM used). End-to-end inference across all `352` test micrographs takes `157.76 s` with GPU acceleration and `216.15 s` on CPU alone (`--device cpu`); disk footprint is `~650` MiB including the `590.4` MiB compressed model bundle.
- `CrystVarPro-DualViewL1` (`v1.0.2`): Verified on CPU with Python `3.8–3.11` (`scikit-learn==1.3.2`, `numpy==1.24.1`, `scipy==1.10.1`, `pyarrow>=10.0.0`). End-to-end CPU inference across `352` test micrographs takes `~585 s` (`~30` min for full 10-fold training from scratch).

## 6. Limitations, References, and Attribution

- Rectangular projection symmetry ties: Certain orthorhombic `Pmmn` and monoclinic `P2_1/c` 2D slabs exhibit identical `[001]` HAADF-STEM projection symmetry along `a` and `b`, leaving an intrinsic 2D axis-ordering ambiguity without tilt-series data.
- Primitive-cell reduction sensitivity: Small coordinate perturbations or `Z_mult` errors (`< 0.8%` on `dev_train`) can prevent `pymatgen` primitive-cell reduction from matching centered supercells even when projected column positions agree.
- Simulated-micrograph calibration: Pixel scale (`0.05` angstrom/px), `[001]` zone-axis alignment, and Gaussian `Z^1.7` contrast assumptions reflect the AtomGPT/JARVIS C2DB simulation setup and require recalibration for experimental STEM images with scan drift or mistilt.

Preserved repository tags: `v1.0.0-frozen-science` (`988c9e46`), `v1.0.2` (`77097b9a`, scalar PR #55), `v2.0.0-atomgen` (`99de1c15`, initial generative release), `v3.0.0-atomgen` (`b8d1ec4e`, frozen 3D generative bundle release), and `v3.0.1-atomgen` (`5097c1bf`, `gen-atomgen` editorial documentation release).

Built on the `knc6/microscopygpt-c2db-stem` dataset (C2DB), JARVIS-Leaderboard (`abe047f2`), AtomGPT (`40fb1bdf`), and JARVIS-Tools (`3b0c9d0f`), with baseline comparisons referencing BrezelSTEM (`da14c52b`) and `hackathon_2.8` (`aeca676b`).
