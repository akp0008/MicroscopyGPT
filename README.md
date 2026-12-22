# CrystalFlowNet

Crystal structure reconstruction from STEM images

CrystalFlowNet reconstructs periodic crystal structures from simulated STEM images and chemical formulas. It measures image periodicity, resolves competing unit-cell conventions with a neural model, and generates atomic coordinates using conditional flow matching. Forward STEM simulation refines the generated structures. On the 352-image C2DB test split, it achieves lattice-a and lattice-b mean absolute errors of 0.0031 Å and 0.0042 Å, respectively.

This repository contains the training and inference implementation for `iitr_physics_condcrystalflow` on the seven `AI-AtomGen` C2DB STEM benchmarks of [JARVIS-Leaderboard](https://github.com/atomgptlab/jarvis_leaderboard) (dataset [`knc6/microscopygpt-c2db-stem`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem), 3,155 training and 352 test structures; Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, `ayush_p@ph.iitr.ac.in`). Results were computed locally with the official evaluator (`jarvis_leaderboard/rebuild.py`) and await maintainer validation.

## Method

For each test item, the model takes a `256 x 256` grayscale simulated HAADF-STEM micrograph (`0.05` Å/px) and the reduced chemical formula, outputs a 3D slab structure in VASP `POSCAR` format (`alpha = beta = 90°`), and extracts all six scalar lattice parameters (`a`, `b`, `c`, `alpha`, `beta`, `gamma`) directly from that `POSCAR`.

Reconstructing a crystal from a single `[001]` projection involves two physical ambiguities. First, a 2D periodic image admits several valid unit-cell descriptions: micrographs are rendered from standardized `[001]` surface slabs, whereas C2DB reference cells can differ by an in-plane axis swap (`a` versus `b`), a transformation between centered-rectangular and primitive-rhombic bases, an oblique shear, or a supercell multiple. Second, HAADF-STEM column brightness scales approximately as $Z^{1.7}$ with atomic number $Z$, leaving light anions faint beside heavy cations while integrating out vertical positions along the beam axis.

To separate periodicity measurement from basis choice, the first stage estimates 2D translation vectors from overlap-normalized autocorrelation and continuous discrete-time Fourier phase regression, retaining the 1D along-stripe repeat on edge-on views. From the primitive 2D lattice, it enumerates symmetry-related candidate unit cells—covering axis swaps, centered-rectangular and primitive-rhombic transforms, unimodular shears, and superlattice or sublattice scalings—and computes Bragg extinction, mirror/glide symmetry, and $Z^{1.7}$ column-projection descriptors for each candidate.

The second stage selects the unit-cell representation and formula-unit multiplicity $Z \in \{1, 2, 4\}$ subject to $2 \le Z \cdot n_{\text{red}} \le 12$, where $n_{\text{red}}$ is the reduced-formula atom count. A pairwise neural ranking ensemble compares candidate cells using orientation-preserving image features, periodic-table element embeddings, and antisymmetric pairwise comparisons, choosing the cell and multiplicity that minimize expected $L_1$ lattice error. On near-blank frames with negligible image contrast (`max < 200` on `[0, 255]`), a companion composition-and-regime network predicts the cell lengths, angle family, and multiplicity from stoichiometry, anchoring to the 1D stripe period when available.

Given the selected in-plane basis $(a, b, \gamma)$ and multiplicity $Z$, the third stage folds the micrograph across unit-cell repeats onto a five-channel `32 x 32` periodic field with subpixel peak positions. Conditioned on this folded field, cell geometry, and elemental descriptors, a multi-mode initializer and a conditional flow-matching transformer integrate 28-step second-order Heun ODE trajectories across 10 cross-validation models over periodic fractional coordinates $(u, v) \in [0, 1)^{2N}$ and zero-mean vertical offsets $\Delta z \in \mathbb{R}^N$. Candidate draws are ordered by cross-fold 3D medoid consensus, and a companion network predicts the slab-plus-vacuum height `c` ($\ge h_{\text{slab}} + 11.5$ Å); because vertical coordinates are projected out in a single `[001]` view, $\Delta z$ and `c` are inferred from learned chemical and geometric distributions.

In the final stage, candidate 3D structures are refined against a differentiable $Z^{1.7}$ forward-STEM simulator with bond-valence and steric terms at fixed $(a, b, \gamma)$. Coordinate updates are weighted by $(Z_i / Z_{\max})^{1.7}$ so bright heavy-atom columns align with observed image peaks while faint light-element sites remain anchored to the flow-generated geometry before writing the final `POSCAR` and scalar archives.

## Results

Scores below follow `jarvis_leaderboard/rebuild.py` (`Poscar.from_string` and `pymatgen` `StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)`, rounded to four decimal places). `StructureMatcher` RMSD is normalized by $(V / N)^{1/3}$ and averaged over matched structures, with match coverage shown beside it. Training-split 5-fold out-of-fold results (`n = 3,155`) are reported separately for stratified folds (grouped by near-duplicate structures) and formula-disjoint folds (`0%` reduced-formula overlap between training and validation folds).

| Metric | Stratified 5-fold OOF (`n = 3,155`) | Formula-disjoint 5-fold OOF (`n = 3,155`) | Held-out test (`n = 352`, local `rebuild.py`) |
|---|---:|---:|---:|
| Parseable `POSCAR` and exact reduced formula | 100.0% (`3,155/3,155`) | 100.0% (`3,155/3,155`) | 100.0% (`352/352`) |
| `POSCAR`-to-scalar discrepancy (6 archives) | 0.000000 Å / 0.000000° | 0.000000 Å / 0.000000° | 0.000000 Å / 0.000000° |
| Lattice `a` MAE (`stem_a`) | 0.0087 Å | 0.0101 Å | 0.0031 Å |
| Lattice `a` median absolute error | 0.0000 Å | 0.0000 Å | 0.0000 Å |
| Lattice `a` within `<= 0.01` Å / `<= 0.05` Å | 97.81% / 98.80% | 97.62% / 98.80% | 99.43% (`350/352`) / 99.72% (`351/352`) |
| Lattice `b` MAE (`stem_b`) | 0.0193 Å | 0.0181 Å | 0.0042 Å |
| Lattice `c` MAE (`stem_c`) | 0.1874 Å | 0.1832 Å | 0.1516 Å |
| Lattice `alpha` / `beta` / `gamma` MAE | 0.0000° / 0.0000° / 0.3189° | 0.0000° / 0.0000° / 0.3170° | 0.0000° / 0.0000° / 0.2813° |
| `StructureMatcher` match coverage | 96.29% (`3,038/3,155`) | 96.42% (`3,042/3,155`) | 96.02% (`338/352`) |
| Matched normalized RMSD (`stem`, mean / median) | 0.0719 / 0.0268 | 0.0716 / 0.0276 | 0.0648 / 0.0249 |
| Covalent-overlap rate (`d < 0.70` covalent-radii sum) | 3.83% | 3.39% | 3.41% (`12/352`) |
| Formula-unit multiplicity (`Z`) accuracy | 99.37% | 99.52% | — |

## Training

All neural models are trained from scratch on the `3,155` C2DB structures in the `knc6/microscopygpt-c2db-stem` training split (`0db756fb10712364f3f870e17dea2ae18442ee37`), without tree ensembles, external foundation models, or training-structure lookup. The unit-cell ranking networks and composition-prior network (`50` checkpoints across five stratified and five formula-disjoint folds) were fit on all `3,155` training structures, while the 10-fold coordinate flow models (`10` checkpoints) and slab `c`-axis networks (`21` checkpoints) were fit on 10 folds of the `2,766`-structure development subset and evaluated out-of-sample on the remaining `389` training structures. Model development and selection used the training split; earlier releases were evaluated on the official test set, and the current checkpoint was frozen prior to its test evaluation. Architecture dimensions, training losses, and release notes are in [`docs/method.md`](docs/method.md).

## Reproduction

`scripts/run_inference.sh` automatically downloads and verifies by SHA-256 the checkpoint bundle `crystalflownet_v5_neural_bundle.pt.gz` (`423,648,912` bytes, `SHA256: 54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53`) and the 352 test inputs (`id`, `image`, `question`), writing the seven `AI-AtomGen-stem*-c2db-test-*.csv.zip` archives (`id,prediction` CSVs inside each ZIP):

```bash
git clone -b v5.0.1 https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements.txt

bash scripts/run_inference.sh /tmp/crystalflownet_out

python3 scripts/verify_archives.py \
  --candidate-dir /tmp/crystalflownet_out \
  --reference-dir contributions/iitr_physics_condcrystalflow \
  --allow-nonexact-poscar --allow-nonexact-sha --scalar-tol 0.05
```

Inference across all `352` test images took `297.09` s on an `Intel Xeon Gold 6154` (`24` CPU workers) with one `5` GiB `NVIDIA Quadro P2200` GPU (`Python 3.12.11`, `torch==2.4.0`; `--device cpu` is also supported). In a clean-checkout rerun on the same GPU, all six scalar archives (`stem_a`, `stem_b`, `stem_c`, `stem_alpha`, `stem_beta`, `stem_gamma`) matched `contributions/iitr_physics_condcrystalflow` bit-for-bit by SHA-256, while floating-point ODE integration and coordinate refinement produce minor coordinate differences in the `POSCAR` archive (`352/352` parseable, `0.000000` discrepancy with the extracted scalars).

### Training from scratch

```bash
python3 scripts/prepare_dataset.py --split all
python3 scripts/extract_features.py --workers 24
python3 scripts/build_cell_fields.py --workers 24
python3 scripts/train.py --workers 24
```

## Repository layout

```text
requirements.txt                                 Python dependencies
docs/method.md                                   Architecture, loss equations, and evaluation history
data/splits/c2db_splits.json                     5-fold stratified and formula-disjoint training splits
contributions/iitr_physics_condcrystalflow/      Submitted .csv.zip archives, metadata.json, and run.sh
src/crystalflownet/data/                         Dataset loader (exposes image and formula on test)
src/crystalflownet/geometry/                     2D periodicity estimation and cell candidate generation
src/crystalflownet/crystallography/              Symmetry, basis-convention descriptors, and POSCAR writer
src/crystalflownet/conditioning/                 Folded unit-cell fields and stoichiometric projections
src/crystalflownet/models/                       Cell rankers, composition prior, flow, and c-axis models
src/crystalflownet/simulation/                   Differentiable forward-STEM renderer and coordinate refiner
src/crystalflownet/evaluation/                   StructureMatcher and lattice evaluation utilities
scripts/                                         Dataset preparation, training, inference, and verification
```
