# MicroscopyGPT

Pure-neural conditional 3D crystal structure generation (`CrystalFlowNet-V4.0`, `model_name: CrystalFlowNet-V4.0-PureNeural`) for the C2DB simulated HAADF-STEM benchmark (`knc6/microscopygpt-c2db-stem`), with historical releases (`v1.0.2`, `v2.0.0-atomgen`, `v3.0.1-atomgen`) preserved on their respective tags.

## 1. Overview and Inputs

This repository reconstructs complete 3D crystal structures in VASP5/JARVIS `POSCAR` format from simulated 2D high-angle annular dark-field scanning transmission electron microscopy (HAADF-STEM) micrographs and reduced chemical formulas. All six scalar lattice parameters (`a`, `b`, `c`, `alpha`, `beta`, `gamma`) are extracted directly from each generated `POSCAR` structure via `jarvis.io.vasp.inputs.Poscar.from_string`, producing a self-consistent seven-archive prediction suite for the JARVIS-Leaderboard C2DB `AI/AtomGen` benchmark (`352` test micrographs).

Inference reads only two inputs per crystal:
- a `256 x 256` 8-bit grayscale simulated HAADF-STEM micrograph at `0.05` Å/px (`12.80 x 12.80` Å field of view), and
- the reduced chemical formula supplied in the benchmark prompt.

Record identifiers are excluded from all predictive modules. Every learned component in `CrystalFlowNet-V4.0` is a PyTorch `torch.nn.Module` neural network trained from scratch on ground-truth structures and micrographs from the C2DB STEM training split (`knc6/microscopygpt-c2db-stem`, HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`), with zero gradient-boosted or decision-tree models, zero k-NN or empirical formula-target lookup dictionaries, zero stored structural template banks, zero distillation from earlier pipelines, and zero external pretrained weights.

## 2. Pure-Neural Method (`CrystalFlowNet-V4.0`)

```mermaid
flowchart LR
    IN["Input: 256x256 STEM Image + Formula"] --> ANALYT["Analytical Image & Periodic-Table Conditioning<br/>4-ch spatial-spectral tensor, cluster-deduplicated 2D proposals, periodic-table constants"]
    ANALYT --> S1["Stage 1: Multi-Expert NeuralCellMultiplicityNet + BlankCompPriorV3.2 (PyTorch nn.Module)<br/>Orientation-preserving CNN + Set-Transformer PoE + subpixel cluster displacement pooling"]
    S1 --> FLD["Brightest-Peak 5-Channel Unit-Cell Field (5x32x32) & Deconvolved Z^1.7 Peaks"]
    FLD --> INIT["Stage 2a: NeuralPolymorphModeInitializer (PyTorch nn.Module)<br/>K = 6 learned 3D polymorph mode heads & mode probabilities"]
    INIT --> FLOW["Stage 2b: NeuralCrystalFlowTransformer (PyTorch nn.Module)<br/>SO(3)-aligned Heun RK2 ODE flow matching on T^(2N) x R^N"]
    FLOW --> REF["Stage 3a: Template-Free Forward-STEM & Coordination Refinement<br/>Refines neural-sampled draws only; locked in-plane lattice"]
    REF --> SLABC["Stage 3b: NeuralSlabCNet (PyTorch nn.Module)<br/>Neural slab-height c prediction -> POSCAR & 6 lattice scalars"]
```

The generative pipeline consists of four PyTorch neural stages coupled with deterministic analytical image measurements and template-free forward-STEM refinement:

1. **Analytical Conditioning and Periodic-Table Chemistry**: Deterministic image preprocessing extracts an orientation-preserving 4-channel tensor (`[norm_stem, matched_filtered_stem, log_fft_power_centered, autocorr_2d_centered]`), sub-pixel B-spline 2D periodicity proposals deduplicated into metric equivalence clusters (`(0.014 Å, 1.5 deg)`), Fourier phase/glide/sublattice observables, shift-invariant 2D plane-group residuals, and variable-projection forward-STEM residuals. Chemical formulas are encoded purely from periodic-table atomic constants (`Z`, $Z^{1.7}$, period, group, orbital block, Cordero covalent radius, Shannon ionic radius, Pauling electronegativity, and Zintl-Klemm valence balance).
2. **Multi-Expert 2D Cell, Multiplicity, and Stoichiometry-Gated Regime Prior Networks (`NeuralCellMultiplicityNet` `V1`/`V2`/`V3`/`V3.1` and `BlankCompPriorV3.2`, `torch.nn.Module`)**: Orientation-preserving 2D ResNet + 1D directional row/column strip encoders (`Surface([0, 0, 1])` row = $a_{\text{conv}}$, col = $b_{\perp}$), periodic-table `CompositionSetTransformer` encoders, and pairwise-geometry-biased candidate Set-Transformers predict cluster-level candidate posteriors $\log p_\theta(h_m \mid I, C)$, conditional formula-unit multiplicity $\log p_\theta(Z_{\text{mult}} \in \{1, 2, 4\} \mid I, C, h_m)$, and expert-folded sub-pixel cluster displacements (`poe_dab`) via a pure-neural Product-of-Experts, paired with stoichiometry-gated Laplace-calibrated `NeuralCompRegimePriorNet` (`V3.1 + V3.2`) modules for low-signal blank (`max < 200`) and 1D edge-on stripe micrographs.
3. **Multi-Mode Polymorph Initializer and `SO(3)` Crystal Flow Transformer (`NeuralMultiModeCrystalFlowModel`, `torch.nn.Module`)**: Training targets are aligned to the brightest-peak unit-cell field `Phi_cell (5, 32, 32)` over proper 3D rotations (`dz -> -dz` whenever `det(T_2D) == -1`). Replacing stored prototype banks, `NeuralPolymorphModeInitializer` predicts `K = 6` diverse initial 3D motif anchors `(u_0^(k), v_0^(k), dz_0^(k))`, mode probabilities, and mode latent vectors trained via Winner-Takes-All species-matched periodic optimal-transport loss and mode-utilization entropy regularization. `NeuralCrystalFlowTransformer` integrates 28-step Heun (RK2) ODE trajectories on $\mathbb{T}^{2N} \times \mathbb{R}^N$ from neural mode anchors and analytical deconvolved $Z^{1.7}$ column / periodic Voronoi hollow-site anchors using a time-gated `3 x 3` periodic torus stencil and analytical Schomaker-Stevenson/Zintl-Klemm pairwise distance features, seeded deterministically from `SHA256(image_bytes | composition | fold_idx)`.
4. **Template-Free Forward-STEM Refinement and Neural Slab-`c` Network (`NeuralSlabCNet`, `torch.nn.Module`)**: Generated neural draws are refined without external structural templates via decoupled visibility-SNR-weighted forward-STEM `(u, v)` alignment and clash-gated 3D coordination relaxation while keeping the Stage-1 `(a, b, gamma)` lattice fixed (`0.000000` Å drift) and anchoring to the learned neural mode prior (`prior_weight = 0.75`). `NeuralSlabCNet` predicts out-of-plane cell length `c` (`>= h_slab + 11.5` Å) from composition tokens, outer/inner sublayer embeddings, and slab thickness.

Automated static AST, transitive-import, and serialized checkpoint verification (`src/neural_gen/compliance/verify_neural_eligibility.py`) confirms zero `scikit-learn`/GBDT/tree/k-NN imports or objects and zero stored training coordinate templates across all inference modules and `.pt` checkpoints.

## 3. Validation Protocol and Results

All pure-neural architectures, hyperparameters, and refinement settings were developed and evaluated on the `2,766`-structure development subset of the training split (`data/splits/splits_v1.json`) under two distinct 5-fold cross-validation partitions:
- **Stratified 5-fold CV (`rep_folds`, `n = 2,766`)**: stratified across structural regimes while grouping near-duplicate micrographs.
- **Formula-disjoint 5-fold CV (`group_folds`, `n = 2,766`)**: `0%` chemical-formula overlap between training and validation folds.

Because `rep_folds` and `group_folds` are two distinct 5-fold partitions of the same `2,766`-structure development set rather than disjoint datasets, out-of-fold metrics on `rep_folds` and `group_folds` are reported strictly separately below (showing both exact unrounded 5-decimal values and official 4-decimal `[4dp]` rounded values, and separating strictly nested fold-out hyperparameter selection from fixed-policy evaluation) and are never averaged together into a combined CV score.

Stage-1 pure-neural 2D cell and multiplicity out-of-fold performance (`n = 2,766` per CV scheme, reported separately):
- **Stratified 5-fold CV (`rep_folds`, `n = 2,766`)**: strictly nested fold-out OOF `a` MAE `0.00915` Å (`0.0092` Å `[4dp]`), fixed-policy OOF `a` MAE `0.00905` Å (`0.0090` Å `[4dp]`), `b` MAE `0.02120` Å (`0.0212` Å `[4dp]`), `gamma` MAE `0.4078` deg (`0.4078` deg `[4dp]`), `Z_mult` exact accuracy `2,751/2,766 (99.46%)`.
- **Formula-disjoint 5-fold CV (`group_folds`, `n = 2,766`, unseen formulas)**: strictly nested fold-out OOF `a` MAE `0.00974` Å (`0.0097` Å `[4dp]`), fixed-policy OOF `a` MAE `0.00893` Å (`0.0089` Å `[4dp]`), `b` MAE `0.01945` Å (`0.0195` Å `[4dp]`), `gamma` MAE `0.3821` deg (`0.3821` deg `[4dp]`), `Z_mult` exact accuracy `2,751/2,766 (99.46%)`.

Historical evaluation record: the `389`-structure secondary training audit subset (`audit_ids`) and the `352`-structure official test split were evaluated once after freezing during an earlier scalar lattice-`a` study (`v1.0.2`, PR #55) and earlier generative releases (`v2.0.0-atomgen`, `v3.0.1-atomgen`), and were not used to train, select, or tune `CrystalFlowNet-V4.0`. Test-split metrics below are computed locally with the official `jarvis_leaderboard/rebuild.py` evaluator on the frozen `CrystalFlowNet-V4.0` bundle and await maintainer validation.

3D structure accuracy is measured with `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`. Covalent overlap reports the count and fraction of structures with any interatomic pair closer than `0.70` times the sum of covalent radii. Table entries report exact 5-decimal values followed by `[4dp]` official rounding in brackets.

| Evaluation Split | `n` | Match Coverage | Matched Norm. RMSD (`[4dp]` / med) | Covalent Overlap | `a` MAE, Å (`[4dp]`) | `b` MAE, Å (`[4dp]`) | `c` MAE, Å (`[4dp]`) | `gamma` MAE, deg (`[4dp]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stratified 5-fold CV (`rep_folds`, raw neural flow) | `2,766` | `2,681/2,766 (96.93%)` | `0.07762 [0.0776] / 0.0289` | `307/2,766 (11.10%)` | `0.00915 [0.0092]` | `0.02120 [0.0212]` | `0.17648 [0.1765]` | `0.4078 [0.4078]` |
| Stratified 5-fold CV (`rep_folds`, physics-refined neural flow) | `2,766` | `2,683/2,766 (97.00%)` | `0.07358 [0.0736] / 0.0280` | `15/2,766 (0.54%)` | `0.00915 [0.0092]` | `0.02120 [0.0212]` | `0.18256 [0.1826]` | `0.4078 [0.4078]` |
| Formula-disjoint 5-fold CV (`group_folds`, raw neural flow) | `2,766` | `2,682/2,766 (96.96%)` | `0.07719 [0.0772] / 0.0296` | `296/2,766 (10.70%)` | `0.00974 [0.0097]` | `0.01945 [0.0195]` | `0.17685 [0.1769]` | `0.3821 [0.3821]` |
| Formula-disjoint 5-fold CV (`group_folds`, physics-refined neural flow) | `2,766` | `2,685/2,766 (97.07%)` | `0.07295 [0.0730] / 0.0283` | `14/2,766 (0.51%)` | `0.00974 [0.0097]` | `0.01945 [0.0195]` | `0.18357 [0.1836]` | `0.3821 [0.3821]` |
| Official test split (local `rebuild.py`, awaiting maintainer validation) | `352` | `339/352 (96.31%)` | `0.06368 [0.0637] / 0.0258` | `1/352 (0.28%)` | `0.01861 [0.0186]` | `0.00742 [0.0074]` | `0.16790 [0.1679]` | `0.3352 [0.3352]` |

Across all `352` official test micrographs, `352/352` generated `POSCAR` structures parse via `jarvis.io.vasp.inputs.Poscar.from_string` with positive cell volume and `0.000000` POSCAR-to-scalar discrepancy across all six scalar archives (`alpha` and `beta` MAEs `0.00000` deg). Detailed architecture diagnostics and ablations are recorded in [notes/neural_gen/experiment_log.md](notes/neural_gen/experiment_log.md), [notes/neural_gen/geometry_conditioning.md](notes/neural_gen/geometry_conditioning.md), [notes/neural_gen/analytical_crystallography.md](notes/neural_gen/analytical_crystallography.md), [notes/neural_gen/physics_refinement.md](notes/neural_gen/physics_refinement.md), and [notes/neural_gen/requirements_and_compliance.md](notes/neural_gen/requirements_and_compliance.md).

## 4. Installation and Clean-Checkout Reproduction

Frozen pure-PyTorch bundle asset (`v4.0.0-neural`): `crystalflownet_v4_neural_bundle.pt.gz` (`860,302,316` bytes, `SHA256: 83377535bcb5c27ca9225374be26484e1983694fa912302f553d9f712e070274`).

```bash
git clone -b v4.0.0-neural https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-neural.txt

# Verify pure-neural compliance (zero sklearn/GBDT/tree/template references):
python3 src/neural_gen/compliance/verify_neural_eligibility.py --strict-prose

# Download & SHA256-verify crystalflownet_v4_neural_bundle.pt.gz and pinned test inputs,
# then regenerate all 7 CSV-ZIP archives for the 352 test micrographs:
bash scripts/neural_gen/make_neural_submission.sh /tmp/repro_neural_v4

# Verify 352/352 POSCAR parseability, POSCAR-to-scalar self-consistency, and archive parity:
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_neural_v4 \
  --reference-dir contributions/iitr_physics_condcrystalflow
```

Full neural training from scratch on the development split:

```bash
python3 scripts/neural_gen/run_complete_neural_pipeline.py --workers 24
```

## 5. Hardware and Software Environment

- Software (`requirements-neural.txt`, zero `scikit-learn`): `Python 3.12.11`, `torch==2.4.0`, `numpy==1.26.4`, `scipy==1.16.2`, `pandas==2.3.3`, `Pillow==11.3.0`, `ase==3.26.0`, `jarvis-tools==2025.5.30`, `pymatgen==2025.10.7`, `pyarrow==21.0.0`.
- Hardware: `Intel Xeon Gold 6154` (`24` CPU workers) + `NVIDIA Quadro P2200` (`5` GiB FP32 VRAM); `--device cpu` execution is also supported.
- Inference runtime (`352` test micrographs): `184.93` s end-to-end.

## 6. Limitations, Preserved Tags, and Attribution

1. **2D Rectangular Projection Ambiguity**: A small subset of orthorhombic `Pmmn`/`Pmna` and monoclinic rectangular slabs share identical 2D `[001]` projection symmetries under opposite `a > b` versus `a < b` C2DB settings, imposing an axis-assignment ambiguity floor from single-projection micrographs.
2. **Simulated-Micrograph Calibration**: The `0.05` Å/px pixel scale, `Surface([0, 0, 1])` orientation convention, and $Z^{1.7}$ contrast model correspond to the simulated C2DB HAADF-STEM benchmark and require recalibration for experimental STEM data.

Preserved historical tags:
- `v1.0.2` (`77097b9a9360737e5ada0f554ae020dc277bb5f5`, PR #55): scalar lattice-`a` study (`CrystVarPro-DualViewL1`).
- `v2.0.0-atomgen` (`99de1c155767fd9437725ac12cc157b16bb4ba95`): initial 7-archive 3D checkpoint.
- `v3.0.0-atomgen` (`b8d1ec4e2b5ce8155a93515ae2a6869f48433358`) / `v3.0.1-atomgen` (`5097c1bf46399d9529827a004b4180268cb085c4`): hybrid flow + prototype-bank checkpoint superseded by pure-neural `v4.0.0-neural`.

Attribution:
- Dataset: `knc6/microscopygpt-c2db-stem` (`0db756fb10712364f3f870e17dea2ae18442ee37`, C2DB), JARVIS-Leaderboard (`atomgptlab/jarvis_leaderboard`), JARVIS-Tools, AtomGPT, BrezelSTEM, and `hackathon_2.8`.
