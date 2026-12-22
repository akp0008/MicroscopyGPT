# MicroscopyGPT — CrystalFlowNet-V5

Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee (`ayush_p@ph.iitr.ac.in`)

This repository contains `CrystalFlowNet-V5` (branch [`gen-neural`](https://github.com/akp0008/MicroscopyGPT/tree/gen-neural), tag [`v5.0.0-neural`](https://github.com/akp0008/MicroscopyGPT/releases/tag/v5.0.0-neural)), submitted as `iitr_physics_condcrystalflow` to the seven `AI-AtomGen` C2DB STEM benchmarks of [JARVIS-Leaderboard](https://github.com/atomgptlab/jarvis_leaderboard). From a `256 x 256` simulated HAADF-STEM image and the reduced chemical formula ([`knc6/microscopygpt-c2db-stem`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem), `3,155` training and `352` test structures), the model outputs the 3D crystal structure as a VASP5/JARVIS `POSCAR` together with the six lattice parameters (`a`, `b`, `c`, `alpha`, `beta`, `gamma`).

All learned components are PyTorch neural networks (`torch.nn.Module`) trained from scratch on the C2DB training split, with no pretrained vision-language models, gradient-boosted trees, `scikit-learn` estimators, structural template banks, or nearest-neighbor training-set lookups. On the 352-structure test split, local evaluation with the official scoring routine gives lattice-`a` MAE `0.0031 Å` (below the `0.01 Å` threshold) and lattice-`b` MAE `0.0042 Å`.

## Evaluation history

Model development and selection used the training split. Earlier releases were evaluated on the official test set; v5.0 was frozen before its own test evaluation. Results were computed locally with the official evaluator and await maintainer validation.

Before fitting the final 10-fold Stage-1 ensemble across all `3,155` training structures, architecture and feature changes were checked on 5-fold cross-validation over `dev_train` (`n = 2,766`) and out-of-sample on the held-aside `audit_ids` subset of the training split (`n = 389`, `a` MAE `0.0031` Å before full-split fitting vs. `0.0203` Å in `v4.1`). The 10-fold Stage-1 orbit rankers and BlankEdgeNet were trained across all 3,155 training structures; the 10-fold 3D coordinate flow and 21-model SlabCNet checkpoints were trained on the 2,766-structure dev_train split (evaluated out-of-fold on dev_train and out-of-sample across all 10 folds on audit_ids, n = 389).

## Results

Scores follow `jarvis_leaderboard/rebuild.py` (`Poscar.from_string` and `StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)`, rounded to four decimal places; normalized RMSD is averaged over matched structures only). Stratified (`rep_folds`) and formula-disjoint (`group_folds`, `0%` formula overlap) 5-fold out-of-fold results are listed separately.

| Metric | Stratified 5-fold OOF (`n = 3,155`) | Formula-disjoint 5-fold OOF (`n = 3,155`) | Held-out test (`n = 352`, local `rebuild.py`) |
|---|---:|---:|---:|
| Valid `POSCAR` and exact reduced formula | 100.0% (`3,155/3,155`) | 100.0% (`3,155/3,155`) | 100.0% (`352/352`) |
| `POSCAR`-to-scalar discrepancy (6 archives) | 0.000000 Å / 0.000000° | 0.000000 Å / 0.000000° | 0.000000 Å / 0.000000° |
| Lattice `a` MAE (`stem_a`) | 0.0087 Å | 0.0101 Å | 0.0031 Å |
| Lattice `a` median absolute error | 0.0000 Å | 0.0000 Å | 0.0000 Å |
| Lattice `a` within `<= 0.01` Å / `<= 0.05` Å | 97.81% / 98.80% | 97.62% / 98.80% | 99.43% (`350/352`) / 99.72% (`351/352`) |
| Lattice `b` MAE (`stem_b`) | 0.0193 Å | 0.0181 Å | 0.0042 Å |
| Lattice `c` MAE (`stem_c`) | 0.1874 Å | 0.1832 Å | 0.1516 Å |
| Lattice `alpha` / `beta` / `gamma` MAE | 0.0000° / 0.0000° / 0.3189° | 0.0000° / 0.0000° / 0.3170° | 0.0000° / 0.0000° / 0.2813° |
| `StructureMatcher` match rate | 96.29% (`3,038/3,155`) | 96.42% (`3,042/3,155`) | 96.02% (`338/352`) |
| Matched normalized RMSD (`stem`, mean / median) | 0.0719 / 0.0268 | 0.0716 / 0.0276 | 0.0648 / 0.0249 |
| Clash-free rate (`d >= 0.70` covalent sum) | 96.17% | 96.61% | 96.59% (`340/352`) |
| Formula-unit multiplicity (`Z`) accuracy | 99.37% | 99.52% | — |

## Method

1. Overlap-normalized 2D autocorrelation ($C^2$ cubic B-spline ZNCC refinement) and multi-harmonic continuous-DTFT phase regression estimate the primitive translation vectors of the `256 x 256` micrograph (`0.05` Å/px) and expand its unimodular and superlattice equivalence orbit (`identity`, `a <-> b` swap, $\sqrt{2}$ centered-rectangular vs. primitive-rhombic, `C`-centered half-shears, $2\times$ supercells, $1/2$ subcells, `det=2` orthohexagonal, and $\sqrt{3}$ hexagonal transforms), retaining along-stripe 1D periodicity $L_{\parallel}$ on edge-on projections (`src/neural_gen/conditioning/`).
2. A two-family PyTorch Product-of-Experts ensemble (`0.75` `V5PairwiseResMLPNet` + `0.25` `V5PLEFTOrbitNet`, conditioned on `V5BlankEdgeNet`) with piecewise-linear numerical embeddings, SwiGLU Feature-Tokenizer attention, antisymmetric pairwise tournament heads, and 2D/1D convolutional encoders scores candidate cells and legal multiplicities $Z \in \{1, 2, 4\}$ ($2 \le Z \cdot n_{\text{red}} \le 12$), decoding via minimum-expected-$L_1$ risk (near-blank images decode directly from `V5BlankEdgeNet`).
3. The micrograph is folded onto a `5 x 32 x 32` periodic unit-cell field $\Phi_{\text{cell}}$, and `NeuralCrystalFlowTransformer` integrates 28-step Heun (RK2) ODE trajectories across 10 folds over $(u, v) \in \mathbb{T}^{2N}$ and $\Delta z \in \mathbb{R}^N$.
4. Sampled 3D structures undergo $(Z / Z_{\max})^{1.7}$-weighted forward-STEM coordinate refinement with co-columnar pre-snapping and translational anti-collapse checking (`src/neural_gen/refinement/`), `NeuralSlabCNet` predicts `c`, and `serialize_crystal_to_7_outputs` writes the seven archives with `0.000000` internal lattice discrepancy.

## Reproducing the submitted files

The neural source tree is on tag [`v5.0.0-neural`](https://github.com/akp0008/MicroscopyGPT/releases/tag/v5.0.0-neural) (commit `fab2527c224d82d4bcadbfbe963080002c430b1e`, branch `gen-neural`), paired with checkpoint bundle `crystalflownet_v5_neural_bundle.pt.gz` (`423,648,912` bytes, `SHA256: 54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53`):

```bash
git clone -b v5.0.0-neural https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-neural.txt

# 1. Automated dependency and checkpoint check (verifies no GBDT/tree/sklearn imports or template lookups):
python3 src/neural_gen/compliance/verify_neural_eligibility.py --strict-prose

# 2. Download the checkpoint bundle and test inputs, and regenerate all 7 AI-AtomGen .csv.zip files:
bash scripts/neural_gen/make_neural_submission.sh /tmp/repro_crystalflownet_v5

# 3. Compare the regenerated files against the committed submission files in contributions/iitr_physics_condcrystalflow:
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_crystalflownet_v5 \
  --reference-dir contributions/iitr_physics_condcrystalflow \
  --allow-nonexact-poscar --allow-nonexact-sha --scalar-tol 0.05
```

On clean-checkout re-execution on the same GPU, `5 of 7` inner CSVs (`stem_a`, `stem_b`, `stem_alpha`, `stem_beta`, `stem_gamma`) match the committed archives in `contributions/iitr_physics_condcrystalflow` bit-for-bit by SHA-256; the remaining archives (`POSCAR` coordinates and `c`-axis predictions from floating-point ODE/refinement) agree within `--scalar-tol 0.05` with `352/352` valid `POSCAR` rows and `0.000000` internal `POSCAR`-to-scalar discrepancy.

To retrain all 10 cross-validation folds from scratch on the C2DB training split:

```bash
python3 scripts/neural_gen/train_v5_3155_10fold.py --workers 24
```

## Hardware, limitations, and release history

Inference across all `352` test micrographs took `297.09` s on an `Intel Xeon Gold 6154` (`24` CPU workers) and one `5` GiB `NVIDIA Quadro P2200` GPU (`Python 3.12.11`, `torch==2.4.0`; `--device cpu` is also supported). Single `[001]` projections leave a residual axis-ordering ambiguity on weak-anion rectangular/monoclinic monolayers; accuracy is lower on the `~0.6%` near-blank or 1D edge-on images; and the `0.05` Å/px $Z^{1.7}$ imaging model would need recalibration for experimental STEM micrographs.

Preserved tags: `v5.0.0-neural` (`fab2527c224d82d4bcadbfbe963080002c430b1e`, branch `gen-neural`), `v4.1.0-neural` (`98779d36ad`), `v4.0.0-neural` (`d7de615184`), `v3.0.1-atomgen` (`5097c1bf46`), `v2.0.0-atomgen` (`99de1c1557`), and `v1.0.2` (`77097b9a93`). Dataset: `knc6/microscopygpt-c2db-stem` (`0db756fb10712364f3f870e17dea2ae18442ee37`).
