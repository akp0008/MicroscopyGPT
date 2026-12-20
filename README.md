# MicroscopyGPT

Physics-informed 3D crystal structure reconstruction (`CondCrystalFlowV3`, `model_name: CondCrystalFlowV3-DualPoolRefV3`) and scalar lattice-parameter prediction (`CrystVarPro-DualViewL1`) for the C2DB simulated HAADF-STEM benchmark (`knc6/microscopygpt-c2db-stem`).

## 1. Overview and Inputs

This repository reconstructs complete 3D crystal structures in VASP5/JARVIS `POSCAR` format from simulated 2D high-angle annular dark-field scanning transmission electron microscopy (HAADF-STEM) micrographs and reduced chemical formulas. All six lattice parameters (`a`, `b`, `c`, `alpha`, `beta`, `gamma`) are read directly from each generated `POSCAR` structure via `jarvis.io.vasp.inputs.Poscar.from_string`, producing a self-consistent seven-archive prediction set for the JARVIS-Leaderboard C2DB `AI/AtomGen` benchmark (`352` test micrographs).

Inference requires only two inputs per crystal:
- a `256 x 256` 8-bit grayscale simulated HAADF-STEM micrograph at `0.05` Å/px (`12.80 x 12.80` Å field of view), and
- the reduced chemical formula supplied in the benchmark prompt.

Record identifiers are excluded from all predictive steps, and all model weights are trained from scratch on the C2DB STEM training split (`knc6/microscopygpt-c2db-stem`, HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`) without external pretrained weights.

## 2. Method

Inspection of the benchmark rendering pipeline (`STEMConv`, `Surface([0, 0, 1])`, `Spacegroup3D`) shows four physical constraints of the inverse problem:
1. Atomic column intensities scale approximately as $Z^{1.7}$ convolved with a Gaussian point-spread function and clipped noise, leaving light sublattices (H, Li, B, C, N, O) weak or obscured in heavy-element hosts.
2. `Surface([0, 0, 1])` places the conventional vector $a_{\text{conv}}$ along image rows and the orthogonal in-plane projection along columns, while `spglib` orders primitive orthorhombic axes as $s_a < s_b$ and in-plane monoclinic cells as $s_a > s_b$.
3. Projected axial glides extinguish odd low-order Fourier reflections along one axis and create half-diagonal apparent translations in primitive rectangular `Pmmn` and `P2_1/m` cells.
4. Monoclinic cells whose unique axis is parallel to the slab normal appear either as 1D edge-on stripes or as noise-only blank frames (`max < 200`).

```mermaid
flowchart LR
    IN["Input: 256x256 STEM Image + Formula"] --> S1["Stage 1: 2D Cell & Multiplicity<br/>10-fold periodicity ranking + square/edge-on/3D-BIC arbiters"]
    S1 --> FLD["Periodic 5-Channel Cell Field & Deconvolved Z^1.7 Peaks"]
    S1 --> MODES["Anonymous-Stoichiometry Wyckoff & Centering Modes (<= 6)"]
    S1 --> CREGR["10-Fold L1 Slab-Height Regressor"]
    FLD --> S2["Stage 2: SO(3)-Aligned Conditional Flow Matching<br/>10 fold models: 8 mode-bridged + 2 Z^1.7 column-bridged Heun ODE draws"]
    MODES --> S2
    S2 --> S3["Stage 3: Decoupled Dual-Pool Refinement<br/>Independent flow (top-3) & Wyckoff (top-2) 3-stage refinement"]
    MODES --> S3
    S3 --> OUT["Locked In-Plane Cell + Blended Slab c -> POSCAR & 6 Lattice Scalars"]
    CREGR --> OUT
```

The reconstruction pipeline factors the 3D crystal into three stages:

1. **2D Lattice and Formula-Unit Multiplicity (`Z_mult`) Estimation**: Sub-pixel B-spline periodicity hypotheses are extracted from the micrograph, deduplicated, and ranked by a 10-fold ensemble (`5` stratified folds and `5` formula-disjoint folds, `3` bags per fold) combining formula-grouped chemical/image priors, crystallographic symmetry and glide descriptors, variable-projection (Cholesky-NNLS) forward-STEM residuals, and covalent packing compatibility to predict `(a, b, gamma, Z_mult)` with `Z_mult in {1, 2, 4}`. Three targeted fold-trained arbiters resolve remaining cell ambiguities: linear covalent-radii scaling for edge-on monoclinic `1:1:1` transition-metal chalcohalide stripes, a both-direction square-scale binary classifier (`a/sqrt(2)` and `a*sqrt(2)` or `2x`, triggered at probability `>= 0.82`) using sublattice intensity ratios $I_2/I_1$ versus $(Z_2/Z_1)^{1.7}$ and C-centering correlation, and 3D forward-STEM competing-cell BIC reranking on uncertain top-view cells (`prob_cell < 0.72`, `BIC margin > 0.20`).
2. **SO(3)-Aligned Conditional Flow Matching**: Training structures are registered to the brightest-peak-anchored periodic unit-cell field over exact 2D lattice isometries while flipping out-of-plane coordinates (`dz -> -dz`) whenever `det(T) == -1` to preserve proper 3D chirality. A `1.997M`-parameter conditional transformer on $\mathbb{T}^{2N} \times \mathbb{R}^N$ is trained with a three-component base distribution: `65%` fold-nested out-of-formula Wyckoff/centering modes (keyed by anonymous stoichiometry, `Z_mult`, and 2D crystal system rather than formula strings), `25%` deconvolved $Z^{1.7}$ mass-conservation column anchors (placing low-visibility light atoms on periodic Voronoi hollow sites), and `10%` wide exploration. The network uses a time-gated `3 x 3` periodic torus stencil and per-atom normalized steric repulsion alongside heteropolar bond-length and slab-thickness auxiliary losses. At inference, the 10 fold EMA models integrate `8` mode-bridged and `2` column-bridged 28-step Heun trajectories per crystal using deterministic seeds derived from `SHA256(image_bytes | composition | fold_idx)`.
3. **Decoupled Dual-Pool Refinement and Slab-Height Blending**: A three-stage decoupled refiner optimizes visibility-SNR-weighted in-plane atomic positions against a differentiable HAADF-STEM forward model, then optimizes 3D heteropolar coordination and buckling (`Delta_z`), followed by Bragg-SNR-gated centering/glide symmetry projection while preserving slab height. On blank or edge-on frames, anonymous-stoichiometry Wyckoff modes are refined directly to maintain exact centering; on top-view frames, the neural flow pool (`top-3`) and Wyckoff pool (`top-2`) are refined independently, selecting Wyckoff only if it resolves a steric violation or lowers converged physics energy by `> 0.35`. The in-plane lattice `(a, b, gamma)` stays locked to the Stage-1 calibrated cell, and cell height `c` blends `0.60` of a 10-fold L1 `HistGradientBoostingRegressor` with `0.40` of a dual-head slab-vacuum tree model, bounded below by `h_slab + 11.5` Å.

## 3. Results

All model architecture choices, arbiter thresholds, and refinement policies were selected on the `2,766`-structure development subset of the training split (`data/splits/splits_v1.json`) using both 5-fold stratified CV (`rep_folds`, grouping near-duplicate images) and 5-fold formula-disjoint CV (`group_folds`, 0% formula overlap between train and validation folds).

Evaluation history: scalar lattice parameter `a` on the `389`-structure training audit subset (`audit_ids`) and the `352`-structure official test split was evaluated once after freezing during our earlier scalar-only study (`v1.0.2`, PR #55), and full-3D predictions were evaluated once after freezing for an earlier generative checkpoint (`v2.0.0-atomgen`). Neither split was used to select or tune `CondCrystalFlowV3`. The test-split numbers below were obtained locally with the official `jarvis_leaderboard/rebuild.py` evaluator and await maintainer validation.

3D structure accuracy is measured with `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`. Covalent overlap reports the fraction of parseable structures with any pair closer than `0.70` times the sum of covalent radii.

| Evaluation Split | `n` | Match Coverage | Matched Norm. RMSD (med) | Covalent Overlap | `a` MAE (Å) | `b` MAE (Å) | `c` MAE (Å) | `gamma` MAE (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stratified 5-fold CV (`rep_folds`, single unrefined flow draw) | `2,766` | `96.31%` (`2,664`) | `0.1063` (`0.0664`) | `3.83%` | `0.0079` | `0.0194` | `0.2857` | `0.462` |
| Stratified 5-fold CV (`rep_folds`, locked dual-pool refinement) | `2,766` | `97.69%` (`2,702`) | `0.0683` (`0.0402`) | `0.11%` | `0.0079` | `0.0194` | `0.2853` | `0.462` |
| Formula-disjoint 5-fold CV (`group_folds`, single unrefined draw) | `2,766` | `96.13%` (`2,659`) | `0.1022` (`0.0700`) | `3.07%` | `0.0074` | `0.0190` | `0.2800` | `0.483` |
| Formula-disjoint 5-fold CV (`group_folds`, locked dual-pool refinement) | `2,766` | `97.51%` (`2,697`) | `0.0714` (`0.0447`) | `0.14%` | `0.0074` | `0.0191` | `0.2838` | `0.483` |
| Secondary training audit subset (`audit_ids`, frozen 10-fold bundle) | `389` | `98.20%` (`382`) | `0.0752` (`0.0411`) | `0.00%` | `0.0089` | `0.0211` | `0.2832` | `0.496` |
| Official test split (local `rebuild.py`, awaiting maintainer validation) | `352` | `99.15%` (`349`) | `0.0577` (`0.0350`) | `0.28%` | `0.0031` | `0.0240` | `0.2784` | `0.358` |

Across the `352` official test micrographs, all `352` generated `POSCAR` files parse cleanly with positive cell volume, `348/352` (`98.86%`) fall within `0.01` Å on `a`, `351/352` (`99.72%`) fall within `0.05` Å on `a`, and `alpha` and `beta` MAEs are `0.0000` deg. On `rep_folds` and `group_folds`, neural flow draws win `96.1%` and `95.9%` of structures respectively; detailed component ablations, per-fold tables, and archive checksums are in [notes/generative/method_and_validation_report.md](notes/generative/method_and_validation_report.md) and [notes/generative/learning/phase_g3_experiment_log.md](notes/generative/learning/phase_g3_experiment_log.md).

## 4. Installation and Reproduction

Tag `v3.0.1-atomgen` is an editorial documentation and comment release that uses the immutable fitted 10-fold bundle published under `v3.0.0-atomgen` (`condcrystalflow_v3_bundle.pkl.gz`, `SHA256: da35ef980bdf4707216bb52dc393c2cb6efd592408df63b379b8dc9be3c1ddd4`).

To reproduce all seven test archives from a clean checkout:

```bash
git clone -b v3.0.1-atomgen https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-generative.txt

# Downloads and SHA256-verifies condcrystalflow_v3_bundle.pkl.gz and pinned test inputs,
# then generates all 7 CSV-ZIP archives for the 352 test micrographs:
bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_v3

# Checks 352/352 POSCAR parseability, POSCAR-to-scalar consistency, and archive parity:
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_gen_v3 \
  --reference-dir contributions/iitr_physics_condcrystalflow
```

The standalone JARVIS-Leaderboard entry point `contributions/iitr_physics_condcrystalflow/run.sh` runs the same reproduction both in-checkout and standalone inside `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/`.

To retrain all 10 folds and rebuild `condcrystalflow_v3_bundle.pkl.gz` from scratch using only the training split:

```bash
bash scripts/generative/reproduce_generative_training.sh --isolated-workdir /tmp/repro_gen_train_v3
```

## 5. Hardware and Runtime Requirements

- Tested software environment: `Python 3.12.11`, `torch==2.4.0`, `numpy==1.26.4`, `scipy==1.16.2`, `scikit-learn==1.7.2`, `pandas==2.3.3`, `Pillow==11.3.0`, `ase==3.26.0`, `jarvis-tools==2025.5.30`, `pymatgen==2025.10.7`, `pyarrow==21.0.0` (pinned in [requirements-generative.txt](requirements-generative.txt)).
- Tested host: `Intel Xeon Gold 6154` (`24` CPU workers used) with an `NVIDIA Quadro P2200` (`5` GiB VRAM, FP32; `< 250` MiB VRAM required).
- Measured inference wall time (`352` test micrographs): `157.76` s on GPU + 24 CPU workers; `216.15` s on CPU alone (`--device cpu`, 24 workers; `0.0` max scalar difference and matching SHA256 on all six scalar archives relative to GPU).
- Memory and disk: `~2.5` GiB RAM single-worker (`~18-24` GiB with 24 workers); `590.4` MiB compressed model bundle (`~1.2` GiB total for clean inference checkout; `~4` GiB for full training reproduction from scratch).

## 6. Limitations, References, and Attribution

1. **2D Rectangular Projection Ambiguity**: Roughly ten orthorhombic `Pmmn` and monoclinic `P2_1/c` rectangular slabs in the development set have identical 2D `[001]` HAADF-STEM projection symmetry along `a` and `b`, imposing a 2D axis-labeling floor without out-of-plane tilt information.
2. **Residual Primitive-Cell Reduction Mismatches**: Unit-cell multiplicity `Z_mult` is exact on `99.20%` (`rep_folds`) and `99.35%` (`group_folds`) of development crystals; the remaining `~2.3-2.5%` unmatched structures consist primarily of `0.8%` `Z_mult` errors and minor distortions that change `pymatgen`'s primitive-cell reduction.
3. **Simulated-Micrograph Specificity**: The `0.05` Å/px calibration, `Surface([0, 0, 1])` alignment, and $Z^{1.7}$ contrast model are specific to the simulated C2DB HAADF-STEM benchmark and require recalibration for experimental electron micrographs.

Preserved release tags:
- `v1.0.2` (`77097b9a9360737e5ada0f554ae020dc277bb5f5`, JARVIS-Leaderboard PR #55): frozen scalar lattice-`a` pipeline (`CrystVarPro-DualViewL1`, `0.0083` Å test MAE; all 17 frozen files remain unmodified).
- `v2.0.0-atomgen` (`99de1c155767fd9437725ac12cc157b16bb4ba95`): initial 7-archive full-3D generative checkpoint (`CondCrystalFlowV2-FixedCellRefined`).
- `v3.0.0-atomgen` (`b8d1ec4e2b5ce8155a93515ae2a6869f48433358`): fitted `CondCrystalFlowV3` release bundle and 7-archive submission.

Attribution and upstream references:
- Dataset: `knc6/microscopygpt-c2db-stem` (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`, derived from C2DB).
- JARVIS-Leaderboard (`https://github.com/atomgptlab/jarvis_leaderboard` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`), AtomGPT (`40fb1bdf0037997e5cd35cdb4bb1d2b43fd88b8d`), and JARVIS-Tools (`3b0c9d0f0c15759135de857dbc93e010db01eb29`).
- Public baseline references: BrezelSTEM (`da14c52b9129819ad6b830b7e4a4fffcf4068e77`) and `hackathon_2.8` (`aeca676bd8cad61a7613e0e958acfabe8d5f3c45`).
