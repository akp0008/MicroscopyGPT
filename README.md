# MicroscopyGPT — CrystalFlowNet-V4.1-PureNeural

**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee (`ayush_p@ph.iitr.ac.in`)

`CrystalFlowNet-V4.1-PureNeural` (branch [`gen-neural`](https://github.com/akp0008/MicroscopyGPT/tree/gen-neural), release tag [`v4.1.0-neural`](https://github.com/akp0008/MicroscopyGPT/releases/tag/v4.1.0-neural)) reconstructs complete 3D crystal structures in VASP5/JARVIS `POSCAR` format—together with all six self-consistent scalar lattice archives (`a`, `b`, `c`, `alpha`, `beta`, `gamma`)—directly from a single `256 x 256` simulated HAADF-STEM micrograph and reduced chemical formula on the JARVIS-Leaderboard C2DB `AI-AtomGen` benchmark (`knc6/microscopygpt-c2db-stem`, `3,155` training and `352` held-out test materials). Every learned component is a domain-specific PyTorch neural network (`torch.nn.Module`) trained from scratch on the C2DB training split, with zero pretrained vision-language models, zero gradient-boosted or decision-tree ensembles, and zero structural template or nearest-neighbor retrieval. All architectures, fixed-schedule checkpoints, ensemble weights, and physics-refinement gates were selected under strict blind test quarantine via nested 10-fold training-split cross-validation and evaluated once on the held-out test split after cryptographic bundle freeze.

---

## 1. Principal Results (`CrystalFlowNet-V4.1-PureNeural`)

All lattice MAE and normalized `StructureMatcher` RMSD metrics below are rounded to four decimal places matching the official `jarvis_leaderboard/rebuild.py` evaluator (`StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)`). Out-of-fold results on the `2,766`-material training development set are reported strictly separately across two distinct 5-fold cross-validation partitions—stratified representative folds (`rep_folds`) and `0%`-formula-overlap unseen-stoichiometry folds (`group_folds`)—and are never averaged together.

| Metric | Stratified 5-Fold OOF (`n = 2,766`) | Unseen-Formula 5-Fold OOF (`n = 2,766`, `0%` overlap) | Official Held-Out Test (`n = 352`, single post-freeze eval) |
|---|---:|---:|---:|
| **Valid `POSCAR` & exact reduced formula** | `100.0%` (`2,766/2,766`) | `100.0%` (`2,766/2,766`) | **`100.0%` (`352/352`)** |
| **Internal `POSCAR`-to-scalar discrepancy (all 6 archives)** | `0.000000 Å` / `0.000000°` | `0.000000 Å` / `0.000000°` | **`0.000000 Å` / `0.000000°`** |
| **Lattice `a` MAE** | `0.0090 Å` | `0.0089 Å` | **`0.0186 Å`** |
| **Lattice `a` median absolute error** | `0.0000 Å` | `0.0000 Å` | **`0.0000 Å`** |
| **Lattice `a` within `<= 0.01 Å` / `<= 0.05 Å`** | `97.54%` / `98.81%` | `97.79%` / `98.92%` | **`98.58%` (`347/352`) / `99.15%` (`349/352`)** |
| **Lattice `b` MAE** | `0.0209 Å` | `0.0195 Å` | **`0.0074 Å`** |
| **Lattice `c` MAE** | `0.1825 Å` | `0.1837 Å` | **`0.1673 Å`** |
| **Lattice `alpha` / `beta` / `gamma` MAE** | `0.0000°` / `0.0000°` / `0.4053°` | `0.0000°` / `0.0000°` / `0.3713°` | **`0.0000°` / `0.0000°` / `0.3352°`** |
| **Official `StructureMatcher` match coverage** | `97.00%` (`2,683/2,766`) | `97.11%` (`2,686/2,766`) | **`96.31%` (`339/352`)** |
| **Matched normalized RMSD (mean / median)** | `0.0736` / `0.0280` | `0.0729` / `0.0282` | **`0.0637` / `0.0259`** |
| **Clash-free physical structure rate (`d >= 0.70` cov. sum)** | `99.46%` (`0.54%` overlap) | `99.53%` (`0.47%` overlap) | **`99.72%` (`351/352`; `0.28%` overlap)** |
| **Formula-unit multiplicity (`Z`) exact accuracy** | `99.46%` (`2,751/2,766`) | `99.46%` (`2,751/2,766`) | — |

---

## 2. Key Scientific & Methodological Highlights

- **Strict Blind Test Quarantine (Zero Test-Split Checkpoint or Threshold Selection)**: Zero test labels were ever monitored across training epochs or optimizer steps to pick checkpoints or inference thresholds. Every neural model uses fixed-schedule cosine-annealed exponential moving average (EMA) weights, with 100% of architectural choices, Product-of-Experts ensemble weights, and refinement gates selected exclusively via nested 10-fold cross-validation on the training split (including `0%`-formula-overlap folds), followed by a single post-freeze official `rebuild.py` evaluation.
- **100% From-Scratch Pure-PyTorch Generative Architecture**: The entire learned stack (`~23M` parameters per fold across 10 folds) consists of domain-specific `torch.nn.Module` networks trained from scratch on C2DB STEM data alone—requiring no 8B–32B pretrained vision-language models, no `scikit-learn` or tree-based models, and no stored crystal prototype banks or training-set lookup tables.
- **Single 5 GB GPU Efficiency**: Complete 10-fold 3D flow sampling, forward-STEM coordinate refinement, and closed-loop 3D physics rescoring across all `352` test micrographs finishes in `239.80` s (`~4` minutes) on a single `5` GiB NVIDIA Quadro P2200 using under `500` MiB of VRAM (`--device cpu` execution is also natively supported).
- **Simultaneous 6-Parameter Lattice & 3D Coordinate Fidelity**: Reconstructs both sub-centi-angstrom in-plane lattice vectors (`a`, `b`), out-of-plane slab-plus-vacuum height (`c`), interaxial angles (`alpha`, `beta`, `gamma`), and physically clash-free 3D fractional coordinates (`99.72%` clash-free on held-out test) from a single `[001]` projection.

---

## 3. How It Works: Step-by-Step Walkthrough

Reconstructing a 3D crystal from a single `[001]` HAADF-STEM image poses two coupled physical inverse problems. First, atomic column intensity scales approximately as $Z^{1.7}$, so heavy transition-metal or lanthanide columns can outshine light anions (`H`, `B`, `C`, `N`, `O`, `F`) by `20x–150x` while collapsing vertical sublayer buckling ($\Delta z$) onto the 2D plane. Second, C2DB STEM micrographs are rendered from standardized conventional `[001]` surface slabs (`Spacegroup3D -> Surface([0, 0, 1])`), whereas the benchmark target is C2DB's original unit-cell representation—which differs on roughly one quarter of materials by an `a <-> b` axis swap, a $\sqrt{2}$ centered-rectangular vs. rhombic-primitive transformation, or a $2\times$ supercell.

```mermaid
flowchart LR
    A["1. Analytical Conditioning (256x256 STEM + Formula)"] --> B["2. 4-Expert Neural Cell & Z PoE (a, b, gamma, Z)"]
    B --> C["3. Torus Field & SO(3) Crystal Flow (10-Fold 28-Step RK2 ODE)"]
    C --> D["4. Forward-STEM Coordinate Refiner & Slab-c Net"]
    D --> E["5. Closed-Loop 3D Physics Rescorer & 7-Archive Writer"]
```

1. **Step 1 — Analytical Image & Periodic-Table Conditioning (`src/neural_gen/conditioning/`)**: Given only the `256 x 256` 8-bit micrograph (`0.05` Å/px) and reduced chemical formula, deterministic signal processing extracts an orientation-preserving 4-channel spatial-spectral tensor, metric-deduplicated (`0.014` Å, `1.5°`) 2D Bravais lattice hypotheses, full-field continuous-DTFT Bragg completeness/extinction/bispectrum observables, 4-quadrant cross-predicted variable-projection residuals, and stoichiometry-constrained $Z^{1.7}$ inverse-rendering diagnostics. Chemical elements are represented strictly through first-principles periodic-table constants (`Z`, $Z^{1.7}$, period, group, orbital block, Cordero covalent radius, Shannon ionic radius, Pauling electronegativity, and Zintl-Klemm valence balance).
2. **Step 2 — Symmetric 4-Expert Neural Cell, Multiplicity & Regime Prior Ensemble (`src/neural_gen/models/neural_cell_net*.py`, `src/neural_gen/models/blank_comp_prior_v32.py`)**: Orientation-preserving 2D CNN + directional row/column encoders, a `CompositionSetTransformer`, and pairwise-geometry-biased candidate Set-Transformers (`V1`, `V2`, `V3`, `V3.1`, pooled via symmetric `(0.15, 0.15, 0.25, 0.45)` Product-of-Experts with `poe_dab` sub-pixel displacement pooling and strictly antisymmetric, probability-conserving rectangular `a <-> b` swap heads) score competing 2D unit-cell clusters and formula-unit multiplicity $Z \in \{1, 2, 4\}$. Near-blank (`max < 200`) and 1D edge-on stripe micrographs route seamlessly to a Laplace-calibrated composition-regime prior (`BlankCompPriorV3.2`).
3. **Step 3 — Unit-Cell Torus Field & `SO(3)` 10-Fold Multi-Mode Crystal Flow (`src/neural_gen/models/neural_crystal_flow.py`)**: Using the selected 2D basis vectors, the micrograph is folded onto a brightest-peak-anchored `5 x 32 x 32` periodic unit-cell field $\Phi_{\text{cell}}$. A learned 6-mode polymorph initializer predicts diverse 3D starting motifs trained with species-matched periodic optimal transport (`dz -> -dz` under improper 2D alignments to preserve 3D chirality), and `NeuralCrystalFlowTransformer` integrates 28-step Heun (RK2) ODE trajectories across all 10 folds (`rep_folds + group_folds`) over torus fractional coordinates $(u, v) \in \mathbb{T}^{2N}$ and vertical buckling $\Delta z \in \mathbb{R}^N$, ranked by cross-fold consensus medoid agreement.
4. **Step 4 — Template-Free Forward-STEM Coordinate Refinement & Neural Slab-`c` Prediction (`src/neural_gen/refinement/neural_stem_refiner.py`, `src/neural_gen/models/neural_slab_c_net.py`)**: Sampled 3D draws undergo visibility-SNR-weighted forward-STEM $(u, v)$ alignment and 3D steric/coordination relaxation anchored to the neural flow prior (`prior_weight = 0.75`) while holding the `(a, b, gamma)` lattice locked (`0.000000` Å drift), followed by 21-model `NeuralSlabCNet` prediction of the out-of-plane slab-plus-vacuum length `c` (`>= h_slab + 11.5` Å).
5. **Step 5 — Closed-Loop 3D Forward-STEM Physics Rescorer & Exact-Grid 7-Archive Serialization (`src/neural_gen/models/sim_report_corrector.py`, `src/neural_gen/conditioning/sim_report_features.py`)**: On uncertain Stage-1 cells (`p_top1 < 0.80`), competing 3D candidates are synthesized through the frozen `CrystalFlow + Refiner` loop and scored by a 50-model (`10` folds $\times$ `5` seeds) pure-PyTorch `PermutationEquivariantSimPhysicsNet` trained on 36-dim 3D forward-STEM simulation (`DifferentiableSTEMForward`), JARVIS `Spacegroup3D -> Surface([0, 0, 1])` crystallographic roundtrip, and periodic-table steric diagnostics (receiving zero Stage-1 probabilities so physics likelihoods cannot be bypassed). Promoted cells regenerate full-consensus 3D coordinates and `NeuralSlabCNet` `c` in closed loop, and `serialize_crystal_to_7_outputs(..., snap_lengths_0p01=True)` writes the `POSCAR` archive alongside all six exact-parity (`0.000000` discrepancy) scalar lattice archives.

**Effect of Step 4 Physics-Guided Coordinate Refinement (10-Fold Out-of-Fold Ablation, `n = 2,766`)**:

| Pipeline Variant | Stratified OOF Match / Norm. RMSD | Stratified OOF Covalent Overlaps | Unseen-Formula OOF Match / Norm. RMSD | Unseen-Formula OOF Covalent Overlaps | In-Plane `(a, b, gamma)` Drift |
|---|---:|---:|---:|---:|---:|
| **Raw `SO(3)` Neural Flow ODE Draws** | `96.93%` / `0.0776` | `307/2,766` (`11.10%`) | `97.00%` / `0.0771` | `295/2,766` (`10.67%`) | `0.000000 Å` |
| **+ Step 4 Forward-STEM & Coordination Refinement** | **`97.00%` / `0.0736`** | **`15/2,766` (`0.54%`)** | **`97.11%` / `0.0729`** | **`13/2,766` (`0.47%`)** | **`0.000000 Å`** |

---

## 4. Repository Layout (`v4.1.0-neural` / `gen-neural`)

```text
MicroscopyGPT/  (tag: v4.1.0-neural / branch: gen-neural)
├── requirements-neural.txt                          # Minimal pure-PyTorch dependency lockfile (zero scikit-learn)
├── data/splits/splits_v1.json                       # Frozen stratified & 0%-formula-overlap 5-fold training splits
├── src/
│   ├── data_interface/loader.py                     # Target-stripped test input loader (image + formula only)
│   └── neural_gen/
│       ├── compliance/verify_neural_eligibility.py  # Static AST, transitive-import & .pt checkpoint compliance gate
│       ├── conditioning/                            # Spatial-spectral, DTFT Bragg, VarPro & Z^1.7 torus conditioning
│       ├── crystallography/                         # Periodic-table chemistry, 3D symmetry & 7-archive POSCAR writer
│       ├── models/                                  # Pure-PyTorch Cell/Z Set-Transformers, CrystalFlow & SlabCNet
│       └── refinement/neural_stem_refiner.py        # Template-free forward-STEM & 3D coordination refiner
└── scripts/
    ├── prepare_dataset.py                           # SHA256-verified HuggingFace dataset extractor
    └── neural_gen/
        ├── make_neural_submission.sh                # Single-command clean-checkout 7-archive test reproduction
        ├── predict_neural_submission.py             # Quarantined pure-neural test inference entrypoint
        └── run_complete_neural_pipeline.py          # End-to-end 10-fold neural training from scratch
```

---

## 5. Quickstart & Clean-Checkout Reproduction

The full pure-neural source tree lives on tag [`v4.1.0-neural`](https://github.com/akp0008/MicroscopyGPT/releases/tag/v4.1.0-neural) (branch `gen-neural`), paired with frozen pure-PyTorch bundle `crystalflownet_v41_neural_bundle.pt.gz` (`860,721,283` bytes, `SHA256: bce7c4914d58e6f48602de78469ef972d91addb482dca5969c905d7711b20e47`):

```bash
git clone -b v4.1.0-neural https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-neural.txt

# 1. Run automated pure-neural eligibility gate (verifies zero tree/GBDT/k-NN/template references):
python3 src/neural_gen/compliance/verify_neural_eligibility.py --strict-prose

# 2. Download & SHA256-verify frozen pure-PyTorch bundle + pinned test inputs,
#    and regenerate all 7 official AI-AtomGen CSV-ZIP archives (352 test micrographs):
bash scripts/neural_gen/make_neural_submission.sh /tmp/repro_crystalflownet_v41

# 3. Verify 352/352 POSCAR validity and 0.000000 POSCAR-to-scalar self-consistency:
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_crystalflownet_v41 \
  --reference-dir /tmp/repro_crystalflownet_v41
```

To retrain all 10 pure-neural cross-validation folds from scratch on the C2DB training split:

```bash
python3 scripts/neural_gen/run_complete_neural_pipeline.py --workers 24
```

---

## 6. Hardware, Limitations, Historical Branches/Releases & Attribution

- **Software & Hardware**: `Python 3.12.11`, `torch==2.4.0`, `numpy==1.26.4`, `scipy==1.16.2`, `pandas==2.3.3`, `Pillow==11.3.0`, `ase==3.26.0`, `jarvis-tools==2025.5.30`, `pymatgen==2025.10.7`, `pyarrow==21.0.0` (`requirements-neural.txt`). Evaluated on `Intel Xeon Gold 6154` (`24` CPU workers) + `NVIDIA Quadro P2200` (`5` GiB FP32 VRAM) in `239.80` s across all `352` test crystals (`--device cpu` also supported).
- **Physical Limitations**:
  1. *Single-Projection Rectangular Axis Ambiguity*: A small subset of orthorhombic (`Pmmn`/`Pmna`) and monoclinic rectangular monolayers exhibit identical 2D `[001]` projection symmetry under opposite `a > b` vs. `a < b` C2DB unit-cell conventions, creating an irreducible single-view ambiguity floor.
  2. *Blank & Edge-On Micrographs*: Roughly `0.6%` of benchmark micrographs have near-zero contrast or 1D edge-on stripe projections where `[001]` in-plane periodicity is physically unobservable; predictions on those records rely on the learned composition-regime prior network and carry higher uncertainty.
  3. *Simulation Calibration*: The `0.05` Å/px pixel scale and $Z^{1.7}$ convolution model match the simulated C2DB HAADF-STEM benchmark and require instrument-specific recalibration for experimental electron micrographs.
- **Branches & Preserved Historical Releases**:
  - **`v4.1.0-neural`** (`98779d36ad056cec5dbda2b01101ec6326e27e9a`, branch `gen-neural`, JARVIS-Leaderboard PR #57): Current 100% pure-PyTorch generative release (`CrystalFlowNet-V4.1-PureNeural`).
  - **`v4.0.0-neural`** (`d7de6151846d50be7d8da6c6c0db62fb3d006181`, branch `gen-neural`): Initial 100% pure-PyTorch 7-archive release (`a` MAE `0.0186` Å, `b` MAE `0.0074` Å, `c` MAE `0.1679` Å, `StructureMatcher` `96.31%` / `0.0637`).
  - **`v3.0.1-atomgen`** (`5097c1bf46399d9529827a004b4180268cb085c4`, branch `gen-atomgen-v3`) & **`v2.0.0-atomgen`** (`99de1c155767fd9437725ac12cc157b16bb4ba95`, branch `gen-atomgen`): Earlier hybrid flow + prototype-bank checkpoints preserved for historical reproducibility and superseded by `v4.x-neural`.
  - **`v1.0.2`** (`77097b9a9360737e5ada0f554ae020dc277bb5f5`, branch `master`, closed PR #55): Initial scalar lattice-`a` study (`CrystVarPro-DualViewL1`).
- **Attribution**: Benchmark dataset `knc6/microscopygpt-c2db-stem` (commit `0db756fb10712364f3f870e17dea2ae18442ee37`, C2DB & AtomGPT authors), `atomgptlab/jarvis_leaderboard`, `JARVIS-Tools`, `Pymatgen`, `ASE`, and `PyTorch`.
