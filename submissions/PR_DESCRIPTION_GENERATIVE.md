# JARVIS-Leaderboard Pull Request Description (Full-3D Generative Contribution)

- **Target Repository / Base Branch**: `atomgptlab/jarvis_leaderboard` -> `develop`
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
Add CondCrystalFlowV2-FixedCellRefined generative 3D structure contribution for AI-AtomGen C2DB STEM
```

## PR Body (`v2.0.0-atomgen`)

```markdown
## Summary
Submits **CondCrystalFlowV2-FixedCellRefined**, a standalone conditional Riemannian flow-matching 3D crystal structure generation pipeline for the MicroscopyGPT / C2DB HAADF-STEM `AI/AtomGen` benchmarks (`knc6/microscopygpt-c2db-stem`, `352` official test micrographs).

Following the full-structure `AtomGen` eligibility guidance clarified on PR #54 and the 7-archive layout used by merged C2DB STEM contributions, this contribution provides all seven `.csv.zip` archives (`id,prediction`, `352` rows each). All six lattice scalar archives (`a, b, c, alpha, beta, gamma`) are extracted directly from `Poscar.from_string(prediction).atoms.lattice` of the generated 3D POSCAR strings (`0.000000` POSCAR-to-scalar discrepancy across all 352 test items; `352/352` parseable by `jarvis.io.vasp.inputs.Poscar.from_string` with positive cell volume).

### Method (`CondCrystalFlowV2-FixedCellRefined`)
- **Trained strictly from scratch, zero external pretrained weights**: Every predictive entry point takes only `(image, question/composition)` and excludes record identifiers from all model logic. Zero `v1.0.2` scalar bundles or external pretrained foundation models are loaded, and official test targets were never opened or scored during development or packaging.
- **Factor 1 — 10-Fold Conditional 2D Cell, Multiplicity, and Vacuum Model**: Proposes deduplicated sub-pixel B-spline 2D lattice hypotheses from `(I, C)` and scores them with a formula-grouped Stage-0 prior, a balanced Dual-View (Full + Rule-Free) Stage-1 ensemble over crystallographic wallpaper/motif descriptors, Cholesky-NNLS variable-projection forward-STEM residuals, and covalent packing-fraction features, a bagged Stage-2 reranker with L2 linear meta-combining, a focal `Z_mult in {1, 2, 4}` ensemble, and L1 `c_vac` / sub-`0.05 Å` lattice residual regressors (`5 rep_folds + 5 group_folds`, 3-seed bagged per fold, zero polymorph lookup table).
- **Factor 2 — 10-Fold `CondCrystalFlowV2Net` (`1,990,627` FP32 parameters/fold)**: Conditional optimal-transport flow-matching transformer on $\mathbb{T}^{2N} \times \mathbb{R}^N$ conditioned on a `5 x 32 x 32` circular-ResNet periodic STEM torus field $\Phi_{\text{cell}}$, subpixel `PeakToken2D` column tokens, Pauling sublayer-shell atom priors, heteropolar pairwise bond-length priors, and high-$t$ 3D bond/steric/thickness auxiliary losses. At inference, each of the 10 fold EMA models draws 1 deterministic 28-step Heun (RK2) trajectory (`10` trajectories per crystal) in the locked consensus Top-1 cell.
- **Fixed-Cell Forward-STEM + 3D Bond Refinement (`FIXED-CELL REFINED`)**: Screens the `10` flow trajectories and refines the top `4` candidates in 3D atomic coordinates `(u_i, v_i, Delta_z_i)` under a differentiable `Surface([0, 0, 1]) + STEMConv` forward HAADF-STEM residual plus covalent-bond and Pauling steric energy with the in-plane lattice `(a, b, gamma)` locked (`refine_lattice=False`, `0.000000 Å` drift).

### Training-Split Validation Summary (Official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`)
All model selection and refinement-policy decisions were made strictly on `dev_train_ids` (`n = 2,766`). Note that `dev_train` and secondary `audit_ids` results are training-split validation figures and are not claimed as head-to-head comparisons against external test-split scores. Scalar `a` on `audit_ids` (`n = 389`) and official `test` (`n = 352`) was evaluated once during our earlier `v1.0.2` scalar study, so neither split is described as untouched; official test targets remain strictly unopened in this generative work.

- **Full 5-fold representative OOF (`dev_train` `rep_folds`, `n = 2,766`, `FIXED-CELL REFINED`)**:
  - Syntactic validity: `100.00%` (`2,766/2,766`); physical validity (all 5 checks including covalent overlap `< 0.70*(r_i+r_j)` and $d_{\min} \ge 0.5\text{ Å}$): `98.99%` (`1.01%` overlap, down `51x` from `51.45%` unrefined).
  - Exact reduced stoichiometry: `100.00%`; exact unit-cell $Z_{\text{mult}}$: `99.24%` (`35/35` on $Z_{\text{mult}}=4$).
  - `StructureMatcher` match rate: `95.95%` (`2,654/2,766`); official matched `rms_dist`: `0.1885` (median `0.2011`); matched Cartesian RMSD: `0.7472 Å` (`26.07% <= 0.25 Å`); additional non-leaderboard diagnostic penalized `rms_dist` (`miss=1.0`): `0.2214`.
  - Generated-POSCAR lattice MAEs: `a = 0.0098 Å` (`0.00980 Å`, `90.93% <= 0.01 Å`, `98.70% <= 0.05 Å`; unified Python-3.12 Factor-1 v3 `0.00920 Å`), `b = 0.0213 Å`, `c = 0.5808 Å`, `alpha = 0.0000°`, `beta = 0.0000°`, `gamma = 0.4646°`.
- **Full 5-fold unseen-formula OOF (`dev_train` `group_folds`, `n = 2,766`, 100% unseen formulas, `FIXED-CELL REFINED`)**:
  - Syntactic validity: `100.00%`; physical validity: `99.28%` (`0.72%` overlap, down `72x` from `51.70%` unrefined).
  - Exact unit-cell $Z_{\text{mult}}$: `99.35%` (`35/35` on $Z_{\text{mult}}=4$).
  - `StructureMatcher` match rate: `95.81%` (`2,650/2,766`); official matched `rms_dist`: `0.1931` (median `0.2050`); matched Cartesian RMSD: `0.7650 Å`; additional non-leaderboard diagnostic penalized `rms_dist`: `0.2269`.
  - Generated-POSCAR lattice MAEs: `a = 0.0086 Å` (`0.00858 Å`, `90.53% <= 0.01 Å`, `98.70% <= 0.05 Å`; unified Python-3.12 Factor-1 v3 `0.00909 Å`), `b = 0.0196 Å`, `c = 0.5725 Å`, `alpha = 0.0000°`, `beta = 0.0000°`, `gamma = 0.4729°`.
- **Fold-0 5-Way Generator Contribution Ablation (`rep_folds` Fold 0, `n = 556`, identical cells)**:
  - Untrained Flow: `62.23%` match, `rms_dist = 0.3471`, `78.96%` overlap.
  - Pure Geometric Peak Heuristic + identical 3D Refinement (zero neural weights): `88.13%` match (`490/556`), `rms_dist = 0.2030`, `12.23%` overlap, `c` MAE `1.0719 Å`.
  - Trained `CondCrystalFlowV2` + `FIXED-CELL REFINED`: `96.40%` match (`536/556`, `+8.27 pp` / `+46` crystals over Peak Heuristic), `rms_dist = 0.1946`, `1.44%` overlap (`8.5x` lower), `a` MAE `0.00982 Å`, `c` MAE `0.5837 Å`.
- **Secondary Post-Freeze Full-3D Train-Split Check (`audit_ids`, `n = 389`, frozen 10-fold bundle)**:
  - Syntactic validity `100.00%`, physical validity `99.49%` (`0.51%` overlap), exact $Z_{\text{mult}}$ `99.49%`, `StructureMatcher` match `95.12%` (`370/389`), matched `rms_dist = 0.1899`, Cartesian RMSD `0.7431 Å`, `a` MAE `0.0089 Å` (`0.00889 Å`), `b = 0.0140 Å`, `c = 0.6120 Å`, `gamma = 0.4319°`.

### Runtime, Hardware, and Clean-Checkout Reproduction
- **Measured Inference Runtime (`352` official test images)**:
  - GPU (`Intel Xeon Gold 6154` 24 workers + `NVIDIA Quadro P2200` 5 GiB FP32, `< 250 MiB` VRAM): `193.06 s` end-to-end.
  - Pure CPU (`Intel Xeon Gold 6154` 24 workers, `--device cpu`): `246.88 s` end-to-end.
- **Clean-Checkout Reproduction Command**:
```bash
git clone -b v2.0.0-atomgen https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-generative.txt
bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_archives
python3 scripts/generative/verify_generative_archives.py \
  --candidate-dir /tmp/repro_gen_archives \
  --reference-dir contributions/iitr_physics_condcrystalflow
```
(`jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/run.sh` runs this reproduction standalone at pinned ref `v2.0.0-atomgen`. Full training from scratch strictly on the training split is reproducible via `bash scripts/generative/reproduce_generative_training.sh --isolated-workdir /tmp/repro_gen_train`.)

### Source, Release Asset, and Frozen Checksums
- **Public Source Repository**: `https://github.com/akp0008/MicroscopyGPT`
- **Model Bundle Release Asset (`v2.0.0-atomgen`)**: `https://github.com/akp0008/MicroscopyGPT/releases/download/v2.0.0-atomgen/condcrystalflow_v2_bundle.pkl.gz` (`585,334,131` bytes, `SHA256: f9c0ca613e69cdd076424142d20f98778ca5f49385bc34978fdd8f2437943792`)
- **Pinned Dataset (`knc6/microscopygpt-c2db-stem`) Commit SHA**: `0db756fb10712364f3f870e17dea2ae18442ee37`
- **Frozen 7-Archive ZIP SHA256s**:
  - `AI-AtomGen-stem-c2db-test-rmse.csv.zip`: `364f3c0be858229deb47db4a78ba620865af4a037c80ee4d5665ead957d09670`
  - `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`: `b2d23b6882d2b1ac956c66016cb1434c29c9caa7b4507431ee25e18cfeee8735`
  - `AI-AtomGen-stem_b-c2db-test-mae.csv.zip`: `2d0a8a0311f0c87c2875da2d07b1ad26ace4e73e2b2a952d210770bb8a12cfa9`
  - `AI-AtomGen-stem_c-c2db-test-mae.csv.zip`: `4aca1561d92e9762513d478382605a4ff5f6f01ec103b343d861e85ca493b27b`
  - `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip`: `28f6a94d80adcb25803fe34f869517684b308f8d514f840e59ed5409ade9826e`
  - `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip`: `954bb0dac0193b35ba24aafd916bccc2746dba95e4a116bd12875d86b5f711c4`
  - `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip`: `cf9e3da0a9b2a15d2b96ac3af68cf1e14710e320ae8e8d842bf641745bae94b0`

### Attribution
Built on the `knc6/microscopygpt-c2db-stem` dataset (C2DB), JARVIS-Leaderboard, JARVIS-Tools, and AtomGPT, with public baseline references to BrezelSTEM and `hackathon_2.8`.
```
