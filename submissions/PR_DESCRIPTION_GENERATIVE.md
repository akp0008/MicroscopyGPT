# JARVIS-Leaderboard Pull Request Description (Full-3D Generative Contribution — `v3.0.0-atomgen`)

- **Target Repository / Base Branch**: `atomgptlab/jarvis_leaderboard` -> `develop` (PR #57)
- **Contribution Directory**: `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/`
- **Benchmarks (`7` self-consistent `AI/AtomGen` C2DB STEM archives, `352` official test predictions each)**:
  - `AI-AtomGen-stem-c2db-test-rmse.csv.zip` (3D VASP5/JARVIS POSCAR)
  - `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`
  - `AI-AtomGen-stem_b-c2db-test-mae.csv.zip`
  - `AI-AtomGen-stem_c-c2db-test-mae.csv.zip`
  - `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip`
  - `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip`
  - `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip`

---

## PR Title

```
Add CondCrystalFlowV3-DualPoolRefV3 generative 3D structure contribution for AI-AtomGen C2DB STEM
```

## PR Body (`v3.0.0-atomgen`)

```markdown
## Summary
Submits **CondCrystalFlowV3-DualPoolRefV3** (`v3.0.0-atomgen`), a physics-informed conditional flow-matching 3D crystal structure generation pipeline for the MicroscopyGPT / C2DB HAADF-STEM `AI/AtomGen` benchmarks (`knc6/microscopygpt-c2db-stem`, `352` official test micrographs).

All seven `.csv.zip` archives (`id,prediction`, `352` rows each) are generated from a single 3D structure model: all six lattice scalar archives (`a, b, c, alpha, beta, gamma`) are read directly from `Poscar.from_string(prediction).atoms.lattice` (`0.000000` POSCAR-to-scalar discrepancy; `352/352` parseable with positive cell volume). All components are trained from scratch on the C2DB STEM training split without external pretrained weights or the `v1.0.2` scalar bundle, taking only `(image, question/composition)` and excluding record IDs from model inputs.

### Method (`CondCrystalFlowV3-DualPoolRefV3`)
- **Stage 1 — Factor-1 v4 C5 Discrete Cell & Multiplicity**: Ensembles 10 bagged Factor-1 v3 fold models (`5 rep_folds + 5 group_folds`, 3 bags/fold) and applies three targeted fold-trained arbiters: covalent-radii scaling for edge-on `M4X4Y4` stripes, a both-direction `SquareScaleArbiter` (`a/sqrt(2)` and `a*sqrt(2)`/`2x`, `p_flip >= 0.82`) over `cell_field_v3` sublattice-contrast and C-centering observables, and 3D forward-STEM competing-cell BIC reranking (`prob_cell < 0.72`, `bic_margin > 0.20`) on uncertain top-view cells.
- **Stage 2 — 10-Fold SO(3)-Aligned Mode-and-Column-Bridged `ColumnModeFlowV3` (`1,997,296` FP32 params/fold)**: Trained on proper `SO(3)`-registered slabs (`det(T) == -1` flips `dz -> -dz`) with a 3-component physics bridge (`65%` fold-nested out-of-formula `WyckoffPrototypeBankV3` mode without formula lookup, `25%` $Z^{1.7}$ mass-conservation column anchor, `10%` wide exploration), brightest-peak 5-channel `Phi_cell` + `PeakToken2D`, and size-invariant steric repulsion. At inference, the 10 fold EMA models generate `8` mode-bridged + `2` column-bridged 28-step Heun trajectories per crystal.
- **Stage 3 — Balanced Dual-Pool Decoupled Refinement (`DualPool_RefV3`) & Blended Slab-`c`**: Refines the neural flow pool (`top_m = 3`) and Wyckoff pool (`top_m = 2`) independently via decoupled 3-stage refinement (visibility-SNR Stage-1 STEM, clash-gated Stage-2 `Delta_z`, Bragg-SNR-gated centering/glide projection), routing blank/edge-on frames directly to Wyckoff and accepting Wyckoff on top-view frames only when it rescues steric validity or improves converged energy by `> 0.35`. Locks `(a, b, gamma)` to Factor-1's calibrated Top-1 cell (`0.000000 Å` drift) and reconstructs `c` via `0.60 * DirectSlabCRegressorV3 + 0.40 * predict_slab_c` (clamped `>= h_slab + 11.5 Å`).

### Training-Split Selection Evidence (`v2.0.0-atomgen` -> `v3.0.0-atomgen`, Official `pymatgen` `StructureMatcher`)
All design choices and freeze decisions were made strictly inside `dev_train_ids` (`n = 2,766`). Scalar `a` on `audit_ids` (`n = 389`) and official `test` (`n = 352`) was evaluated once post-freeze during `v1.0.2`, and `v2.0.0-atomgen` was checked once post-freeze on `audit_ids`; official test targets were not opened during `v3` development. Training-split validation figures below are not presented as head-to-head comparisons against external test-split scores.

| Validation Partition (`Official pymatgen`) | `n` | Version | Physical Valid (OvLp) | Exact `Z_mult` | `StructureMatcher` Match | Matched `rms_dist` (med) | Cart. RMSD | Diag. Pen. `rms` | `a` MAE | `b` MAE | `c` MAE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_train` `rep_folds` | `2,766` | `v2.0.0-atomgen` | `98.99%` (`1.01%`) | `99.24%` | `95.95%` (`2,654`) | `0.1885` (`0.2011`) | `0.7472 Å` | `0.2214` | `0.00980 Å` | `0.02134 Å` | `0.5808 Å` |
| `dev_train` `rep_folds` | `2,766` | **`v3.0.0-atomgen`** | **`99.89%` (`0.11%`)** | **`99.20%`** | **`97.69%` (`2,702`)** | **`0.0683` (`0.0402`)** | **`0.2614 Å`** | **`0.0899`** | **`0.00790 Å`** | **`0.01943 Å`** | **`0.2853 Å`** |
| `dev_train` `group_folds` (100% unseen formulas) | `2,766` | `v2.0.0-atomgen` | `99.28%` (`0.72%`) | `99.35%` | `95.81%` (`2,650`) | `0.1931` (`0.2050`) | `0.7650 Å` | `0.2269` | `0.00858 Å` | `0.01959 Å` | `0.5725 Å` |
| `dev_train` `group_folds` (100% unseen formulas) | `2,766` | **`v3.0.0-atomgen`** | **`99.86%` (`0.14%`)** | **`99.35%`** | **`97.51%` (`2,697`)** | **`0.0714` (`0.0447`)** | **`0.2759 Å`** | **`0.0946`** | **`0.00741 Å`** | **`0.01907 Å`** | **`0.2838 Å`** |
| Secondary post-freeze check (`audit_ids`, frozen bundle) | `389` | `v2.0.0-atomgen` | `99.49%` (`0.51%`) | `99.49%` | `95.12%` (`370`) | `0.1899` (`0.2065`) | `0.7431 Å` | `0.2294` | `0.00889 Å` | `0.01396 Å` | `0.6120 Å` |
| Secondary post-freeze check (`audit_ids`, frozen bundle) | `389` | **`v3.0.0-atomgen`** | **`100.00%` (`0.00%`)** | **`99.23%`** | **`98.20%` (`382`)** | **`0.0752` (`0.0411`)** | **`0.2804 Å`** | **`0.0919`** | **`0.00889 Å`** | **`0.02113 Å`** | **`0.2832 Å`** |

Unrefined single-draw neural output (`v3 RAW_nopush`, zero refiner/push) already reduces raw covalent overlap `13.4x–16.8x` (`51.45% -> 3.83%` on `rep_folds`, `51.70% -> 3.07%` on `group_folds`) and reaches `96.31% / 96.13%` match rate and `0.1063 / 0.1022` `rms_dist`.

### Runtime, Hardware, and Clean-Checkout Reproduction
- **Measured Inference Runtime (`352` official test images)**:
  - GPU (`Intel Xeon Gold 6154` 24 CPU workers + `NVIDIA Quadro P2200` 5 GiB FP32, `< 250 MiB` VRAM): `157.76 s` end-to-end.
  - Pure CPU (`Intel Xeon Gold 6154` 24 CPU workers, `--device cpu`): `216.15 s` end-to-end (`0.0` max scalar difference and exact SHA256 match on all 6 lattice scalar archives vs. GPU).
- **Clean-Checkout Reproduction**:
```bash
git clone -b v3.0.0-atomgen https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-generative.txt
bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_v3
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_gen_v3 \
  --reference-dir contributions/iitr_physics_condcrystalflow
```
(`jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/run.sh` runs this reproduction standalone at pinned ref `v3.0.0-atomgen`. Full training reproduction from scratch is provided in `scripts/generative/reproduce_generative_training.sh`.)

### Source, Release Asset, and Frozen Checksums (`v3.0.0-atomgen`)
- **Public Source Repository**: `https://github.com/akp0008/MicroscopyGPT` (`v3.0.0-atomgen`; previous tags `v1.0.2` and `v2.0.0-atomgen` preserved)
- **Model Bundle Release Asset**: `https://github.com/akp0008/MicroscopyGPT/releases/download/v3.0.0-atomgen/condcrystalflow_v3_bundle.pkl.gz` (`619,079,391` bytes, `SHA256: da35ef980bdf4707216bb52dc393c2cb6efd592408df63b379b8dc9be3c1ddd4`)
- **Pinned Dataset (`knc6/microscopygpt-c2db-stem`) Commit SHA**: `0db756fb10712364f3f870e17dea2ae18442ee37`
- **Frozen 7-Archive ZIP SHA256s**:
  - `AI-AtomGen-stem-c2db-test-rmse.csv.zip`: `89329588fc6165bd7b213dbe6af211ee82e8282e6beebc99c8f9bb877536f996`
  - `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`: `ce880210682e52d23c35eb6fdce0dcdcae702515dc73cadcdbea8d1411dfeefb`
  - `AI-AtomGen-stem_b-c2db-test-mae.csv.zip`: `bb00eec5f350a31c8c73b960b48b8edf102e9dd50adb7c74725da829a2e4d357`
  - `AI-AtomGen-stem_c-c2db-test-mae.csv.zip`: `33b52b873db7acce8548d6225eeee644e7af9e932ecf5e623e84808102693cd8`
  - `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip`: `28f6a94d80adcb25803fe34f869517684b308f8d514f840e59ed5409ade9826e`
  - `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip`: `954bb0dac0193b35ba24aafd916bccc2746dba95e4a116bd12875d86b5f711c4`
  - `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip`: `bdcedc7599be70f4ba1aaefb8252cc59797fb3a212cc6732c9524570cccd1866`

### Attribution
Built on the `knc6/microscopygpt-c2db-stem` dataset (C2DB), JARVIS-Leaderboard, JARVIS-Tools, and AtomGPT, with public baseline references to BrezelSTEM and `hackathon_2.8`.
```
