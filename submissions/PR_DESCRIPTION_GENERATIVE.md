# JARVIS-Leaderboard Pull Request Description (`v3.0.1-atomgen`)

- Target Repository / Base Branch: `atomgptlab/jarvis_leaderboard` -> `develop` (PR #57)
- Contribution Directory: `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/`
- Title: `Add conditional flow-matching crystal reconstruction for C2DB STEM`

## PR Body

```markdown
## Overview

This pull request submits `CondCrystalFlowV3` (`model_name: CondCrystalFlowV3-DualPoolRefV3`, `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/`) for the seven `AI/AtomGen` C2DB HAADF-STEM crystal-structure reconstruction benchmarks (`352` test micrographs).

Principal test-split results (local results obtained with the official evaluator `jarvis_leaderboard/rebuild.py`, awaiting maintainer validation):

- Lattice-`a` MAE (`AI-AtomGen-stem_a-c2db-test-mae.csv.zip`): `0.0031` angstrom (`348/352`, or `98.86%`, within `0.01` angstrom)
- Matched normalized structural RMSD (`AI-AtomGen-stem-c2db-test-rmse.csv.zip`): `0.0577` (median `0.0350`)
- Structure-match coverage: `349/352`, or `99.15%`, under `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`
- Remaining lattice parameter MAEs: `b` `0.0240` angstrom, `c` `0.2784` angstrom, `alpha` `0.0000` deg, `beta` `0.0000` deg, `gamma` `0.3580` deg

The model reconstructs complete 3D crystal structures (`POSCAR`) from each `256 x 256` simulated HAADF-STEM micrograph and supplied chemical composition. All six scalar lattice archives (`a, b, c, alpha, beta, gamma`) are extracted directly from the lattice vectors of those generated `POSCAR` structures (`352/352` parseable by `jarvis.io.vasp.inputs.Poscar.from_string` with positive cell volume).

## Method

1. In-plane lattice and multiplicity estimation: Candidate 2D periodic cells are extracted from subpixel image autocorrelation and Fourier/real-space peak geometry, then scored with a 10-fold ensemble using crystallographic motif descriptors, sublattice intensity ratios relative to `Z^1.7` HAADF column contrast, and forward-STEM reconstruction residuals to estimate `(a, b, gamma)` and the unit-cell formula multiplicity `Z_mult`.
2. Conditional flow matching in 3D fractional and buckling coordinates: A 10-fold transformer velocity field trained on proper `SO(3)`-aligned slab targets (`det(T) = -1` in-plane reflections paired with `Delta_z -> -Delta_z`) integrates periodic in-plane coordinates `(u, v)` and out-of-plane atomic heights `Delta_z` from a mixture of anonymous-stoichiometry symmetry modes and deconvolved `Z^1.7` atomic-column anchors conditioned on the unit-cell STEM field.
3. Decoupled forward-STEM and coordination refinement: Candidate 3D structures are refined in two decoupled coordinate stages—radiometric-visibility-weighted forward-STEM alignment in `(u, v)` followed by heteropolar covalent coordination relaxation and Bragg-extinction-gated centering/glide projection in `Delta_z`—while keeping the estimated in-plane lattice fixed and combining with a regression-estimated slab height `c`.

## Training and Evaluation Protocol

All model components were trained from scratch on the `2,766`-structure development partition of the C2DB STEM training set (`knc6/microscopygpt-c2db-stem` @ `0db756fb10712364f3f870e17dea2ae18442ee37`):

- 5-fold stratified cross-validation (`n = 2,766`): `97.69%` `StructureMatcher` match (`2,702/2,766`), `0.0683` matched normalized RMSD (median `0.0402`), `0.0079` angstrom `a` MAE, `0.0194` angstrom `b` MAE, `0.2853` angstrom `c` MAE.
- 5-fold formula-disjoint cross-validation (`n = 2,766`, unseen chemical formulas in every validation fold): `97.51%` `StructureMatcher` match (`2,697/2,766`), `0.0714` matched normalized RMSD (median `0.0447`), `0.0074` angstrom `a` MAE, `0.0191` angstrom `b` MAE, `0.2838` angstrom `c` MAE.

The remaining `389`-structure training audit subset (`98.20%` match, `0.0752` matched normalized RMSD, `0.0089` angstrom `a` MAE) and the official test split were evaluated once during an earlier scalar lattice-`a` study (`v1.0.2`, PR #55) and an earlier generative checkpoint, and were not used to select or tune this model.

## Source, Release Asset, Runtime, and Reproduction

- Source repository: `https://github.com/akp0008/MicroscopyGPT` (tag `v3.0.1-atomgen`, editorial documentation release using the frozen `v3.0.0-atomgen` model bundle)
- Model bundle release asset: `https://github.com/akp0008/MicroscopyGPT/releases/download/v3.0.0-atomgen/condcrystalflow_v3_bundle.pkl.gz` (`619,079,391` bytes, `SHA256: da35ef980bdf4707216bb52dc393c2cb6efd592408df63b379b8dc9be3c1ddd4`)
- Measured runtime (`352` test micrographs, `24` CPU workers): `157.76 s` end-to-end on Intel Xeon Gold 6154 + NVIDIA Quadro P2200 (5 GiB FP32); `216.15 s` end-to-end on CPU alone (`--device cpu`).

Clean-checkout reproduction:

```bash
git clone -b v3.0.1-atomgen https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-generative.txt
bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_v3
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_gen_v3 \
  --reference-dir contributions/iitr_physics_condcrystalflow
```

(`jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/run.sh` runs this reproduction standalone from a fresh clone at tag `v3.0.1-atomgen`, and `scripts/generative/reproduce_generative_training.sh` reproduces full training from the C2DB STEM training split.)

## Attribution

Built on `knc6/microscopygpt-c2db-stem` (C2DB), JARVIS-Leaderboard, JARVIS-Tools, and AtomGPT, with baseline comparisons referencing BrezelSTEM and `hackathon_2.8`.
```
