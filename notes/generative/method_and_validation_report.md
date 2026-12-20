# CondCrystalFlowV3: Method, Validation, and Packaging Reference

## 1. Overview

`CondCrystalFlowV3` (`model_name: CondCrystalFlowV3-DualPoolRefV3`) is a 3D crystal structure reconstruction pipeline for the C2DB simulated HAADF-STEM benchmark (`knc6/microscopygpt-c2db-stem`, HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`; `3,155` training and `352` test micrographs).

From a `256 x 256` 8-bit grayscale simulated HAADF-STEM image $I$ (`0.05` Å/px, `12.80 x 12.80` Å field of view) and the supplied reduced chemical formula $C$, the pipeline generates a 3D VASP5/JARVIS Direct `POSCAR` structure (`AI-AtomGen-stem-c2db-test-rmse.csv.zip`) and extracts all six lattice parameters `(a, b, c, alpha, beta, gamma)` directly from `Poscar.from_string(poscar).atoms.lattice` (`0.000000` POSCAR-to-scalar discrepancy across all seven archives). All neural and statistical components are trained from scratch on the `2,766`-structure development subset (`dev_train_ids`) without external pretrained weights or the earlier `v1.0.2` scalar model bundle.

## 2. Data Splits and Evaluation History

All architecture design, arbiter thresholds, bridge mixing ratios, and refinement policy decisions were selected inside `dev_train_ids` (`n = 2,766`, [splits_v1.json](../../data/splits/splits_v1.json)) across 10 folds:
- `rep_folds`: 5-fold stratified CV by anisotropy and lattice range, grouping near-duplicate images into the same fold.
- `group_folds`: 5-fold formula-disjoint CV grouped by canonical reduced chemical formula (`0%` train/validation formula overlap per fold).

During our earlier scalar lattice-`a` study (`v1.0.2`, `master` @ `77097b9a`, PR #55), scalar `a` was evaluated once post-freeze on the remaining `389`-structure training audit subset (`audit_ids`) and on the `352`-structure official test split. During `v2.0.0-atomgen` (`99de1c15`), full-3D predictions were evaluated once post-freeze on `audit_ids` and the official test split. Neither `audit_ids` nor the official test split was used to select or tune `CondCrystalFlowV3`. Test inference loads only `["id", "image", "question"]` via `src/data_interface/loader.py::load_test_inputs()` and excludes record identifiers from all predictive functions. Official test metrics below were obtained locally with `jarvis_leaderboard/rebuild.py` after freezing the bundle and await maintainer validation.

## 3. Method Architecture

```mermaid
flowchart TD
    IN["256x256 STEM Image + Reduced Formula"] --> F1["10-Fold 2D Cell & Multiplicity Proposer<br/>(Factor-1 v3: 5 rep + 5 group folds, 3 bags/fold)"]
    F1 --> ARB["Targeted Cell Arbiters<br/>Edge-On M4X4Y4 Scaling | Square-Scale Arbiter (p >= 0.82) | 3D BIC Reranker (p0 < 0.72, dBIC > 0.20)"]
    ARB --> PHI["Brightest-Peak 5-Channel Periodic Cell Field & Z^1.7 Peak Tokens"]
    ARB --> WB["Anonymous-Stoichiometry Wyckoff & Centering Modes (<= 6)"]
    ARB --> DC["10-Fold L1 Slab-Height Regressor (3-Bag HGB)"]
    PHI --> FLOW["10-Fold SO(3) ColumnModeFlowV3 (1.997M params/fold)<br/>8 Mode-Bridged + 2 Column-Bridged Heun ODE Draws (28 steps)"]
    WB --> FLOW
    FLOW --> DP["Decoupled Dual-Pool Refinement (refiner_v3)<br/>Independent Top-3 Flow vs Top-2 Wyckoff, energy margin d = 0.35"]
    WB --> DP
    DP --> LOCK["Locked In-Plane Cell (a, b, gamma) + Blended Slab c<br/>c = max(0.60 DirectSlabC + 0.40 predict_slab_c, h_slab + 11.5 A)"]
    DC --> LOCK
    LOCK --> OUT["VASP5 POSCAR + 6 Poscar.from_string Lattice Scalars"]
```

A 2D monolayer is represented as $\mathcal{S} = (Z_{\text{mult}}, \mathbf{L} = (a, b, c, 90^\circ, 90^\circ, \gamma), \{(s_i, u_i, v_i, \Delta z_i)\}_{i=1}^{N})$, with unit-cell multiplicity $Z_{\text{mult}} \in \{1, 2, 4\}$, periodic fractional coordinates $(u_i, v_i) \in \mathbb{T}^2$, and zero-mean out-of-plane buckling $\Delta z_i \in \mathbb{R}$.

### 3.1 Stage 1: 2D Cell, Multiplicity, and Targeted Cell Arbitration
- **Base Proposer (`lattice_zmult_v3.py`)**: Deduplicates sub-pixel B-spline 2D lattice hypotheses (`cell_field.py`) and scores them with 10 bagged fold models (`30` members total) combining formula-grouped Stage-0 priors, Dual-View (Full and Rule-Free) Stage-1 scorers over crystallographic wallpaper/symmetry descriptors, Cholesky-NNLS variable-projection forward-STEM residuals (`hypothesis_varpro.py`), covalent packing features (`zmult_and_layer_priors.py`), bagged Stage-2 rerankers, focal `Z_mult` classifiers, and chemistry-only Ridge fallbacks for noise-only blank frames.
- **Targeted Arbiters (`cell_arbiters_v4.py`, `cell_field_v3.py`, `refiner_v3.py`)**: Global concatenation of 63 Fourier/sublattice observables into a 552-dim multiclass tree diluted specialized symmetry cues (`0.01069 / 0.00913` Å vs. `0.00980 / 0.00858` Å). Keeping the base proposer lean and adding three targeted fold-trained arbiters resolved the dominant discrete-cell failures:
  1. *Edge-on `1:1:1` transition-metal chalcohalide (`M4X4Y4`) scaling*: linear covalent-radii scaling when `is_edge_on_stripe` and `b_vis > 1.5` Å (`gamma = 119` deg).
  2. *Both-direction square-scale arbiter*: binary ensemble (`L2-LogReg + ExtraTrees + shallow HGB`) over competing `a/sqrt(2)` and `a*sqrt(2)`/`2x` square pairs using secondary-to-primary sublattice intensity ratios $I_2/I_1$ versus $(Z_2/Z_1)^{1.7}$, full-torus `(0.5, 0.5)` C-centering correlation, odd-$(h+k)$ power fraction, and packing feasibility (standalone OOF `ROC-AUC = 0.9999 / 1.0000`, `0` false flips across `5,532` decisions at `p_flip >= 0.82`).
  3. *3D forward-STEM competing-cell BIC reranker*: evaluated on uncertain top-view cells (`prob_cell < 0.72`, `< 0.7%` of crystals), promoting a distinct cell in `top_k[:3]` when 3D forward-STEM BIC improves by `> 0.20`.

### 3.2 Stage 2: SO(3)-Aligned Mode-and-Column-Bridged Flow Matching
- **Proper `SO(3)` Registration (`wyckoff_and_prototypes_v3.py`)**: Aligns training slabs to the brightest-peak-anchored periodic cell field over 2D lattice isometries while flipping `dz -> -dz` whenever `det(T) == -1` (`1,040 / 2,766` slabs), preserving 3D chirality and preventing bimodal `±Delta_z` cancellation.
- **Anonymous-Stoichiometry Wyckoff Mode Bank (`WyckoffPrototypeBankV3`)**: Templates are keyed by `(anonymous_stoichiometry, Z_mult, 2D_crystal_system)` and ordered by chemical roles (electronegativity, covalent radius, multiplicity) rather than chemical formula strings.
- **Three-Component Physics Bridge (`column_mode_flow_v3.py`, `1,997,296` FP32 params/fold)**: Trained inside each outer fold using 5-fold formula-disjoint inner-OOF Wyckoff mode pools (`65%` Wyckoff mode bridge, `25%` deconvolved $Z^{1.7}$ mass-conservation column anchor with Voronoi hollow placement for light atoms `Z^1.7 / Z_max^1.7 < 0.14`, `10%` wide exploration). Retains the brightest-peak 5-channel `Phi_cell` and `PeakToken2D (integrated_z17_frac)` (controlled ablation showed 8-channel `Phi_cell_v3` degraded flow accuracy by dropping `integrated_z17_frac` and shifting origin gauge), uses a time-gated `3 x 3` periodic torus stencil, and normalizes steric clash loss per atom (`sum(clash^2)/N + 0.5 * max(clash^2)`). At inference, folds `0..7` draw mode-bridged 28-step Heun trajectories, fold `8` draws a column-bridged trajectory, and fold `9` draws an exploration trajectory, seeded from `SHA256(image_bytes | composition | fold_idx | seed)`.

### 3.3 Stage 3: Decoupled Dual-Pool Refinement and Blended Slab-`c`
- **Decoupled Three-Stage Refiner (`refiner_v3.py`)**: Optimizes visibility-SNR-weighted in-plane coordinates against the differentiable HAADF-STEM forward model (Stage 1), then clash-gated 3D heteropolar coordination and buckling (Stage 2), followed by Bragg-SNR-gated centering/glide symmetry projection while preserving `c`.
- **Dual-Pool Selection (`pipeline_v3.py`)**: Flat screening of flow and Wyckoff candidates in one `top_m = 3` queue let unrefined analytical templates crowd out STEM-adapted flow draws (`75–80%` Stage-0 wins), lowering `group_folds` match coverage from `97.07%` (`FlowOnly`) to `96.38%` (`FlatJoint`). Refining flow (`top_m = 3`) and Wyckoff (`top_m = 2`) pools independently—routing blank/edge-on frames directly to Wyckoff to preserve centering, and accepting Wyckoff on top-view frames only when it resolves a steric violation or lowers converged energy by `> 0.35`—improves both match coverage and RMSD on all 10 folds.
- **In-Plane Lattice Lock and Blended Slab Height**: Locks `(a, b, gamma)` to the Stage-1 calibrated cell (`0.000000` Å drift) and computes $c = \operatorname{round}(\max(0.60\,c_{\text{direct}} + 0.40\,c_{\text{bank}},\, h_{\text{slab}} + 11.5), 2)$ from the 10-fold median of `DirectSlabCRegressorV3` and `WyckoffPrototypeBankV3.predict_slab_c`.

## 4. Validation and Benchmark Results

All 3D structure evaluations use `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`. Penalized `rms_dist` (`unmatched = 1.0`) is reported as an auxiliary diagnostic alongside the official matched `rms_dist`.

### 4.1 10-Fold Out-of-Fold Cross-Validation (`dev_train_ids`, `n = 2,766` per scheme)

| Scheme / Version / Policy (`n = 2,766`) | Syntactic Valid | Physical Valid | Covalent Overlap | Exact `Z_mult` | Match Coverage | Matched `rms_dist` (med) | Cart. RMSD | Diag. Pen. `rms` | `a` MAE | `b` MAE | `c` MAE | `gamma` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rep_folds` `v2` `RAW` | `100.00%` | `48.55%` | `51.45%` | `99.24%` | `95.91%` (`2,653`) | `0.2296` (`0.2260`) | `0.9157 Å` | `0.2611` | `0.00980 Å` | `0.02134 Å` | `0.4622 Å` | `0.465°` |
| `rep_folds` `v2` `FIXED-CELL REFINED` | `100.00%` | `98.99%` | `1.01%` | `99.24%` | `95.95%` (`2,654`) | `0.1885` (`0.2011`) | `0.7472 Å` | `0.2214` | `0.00980 Å` | `0.02134 Å` | `0.5808 Å` | `0.465°` |
| `rep_folds` `v3` `RAW_nopush` (1 draw, unrefined) | `100.00%` | `96.17%` | `3.83%` | `99.20%` | `96.31%` (`2,664`) | `0.1063` (`0.0664`) | `0.4191 Å` | `0.1393` | `0.00790 Å` | `0.01940 Å` | `0.2857 Å` | `0.462°` |
| `rep_folds` `v3` `FlowOnly_RefV3` | `100.00%` | `99.89%` | `0.11%` | `99.20%` | `97.14%` (`2,687`) | `0.0700` (`0.0407`) | `0.2679 Å` | `0.0966` | `0.00795 Å` | `0.01944 Å` | `0.2855 Å` | `0.462°` |
| `rep_folds` `v3` `FlatJoint_RefV3` | `100.00%` | `99.93%` | `0.07%` | `99.20%` | `96.89%` (`2,680`) | `0.0706` (`0.0415`) | `0.2800 Å` | `0.0995` | `0.00789 Å` | `0.01941 Å` | `0.2936 Å` | `0.462°` |
| `rep_folds` `v3` `DualPool_RefV3` (locked) | `100.00%` | `99.89%` | `0.11%` | `99.20%` | `97.69%` (`2,702`) | `0.0683` (`0.0402`) | `0.2614 Å` | `0.0899` | `0.00795 Å` | `0.01943 Å` | `0.2853 Å` | `0.462°` |
| `group_folds` `v2` `RAW` | `100.00%` | `48.30%` | `51.70%` | `99.35%` | `95.84%` (`2,651`) | `0.2328` (`0.2286`) | `0.9309 Å` | `0.2647` | `0.00858 Å` | `0.01959 Å` | `0.4689 Å` | `0.473°` |
| `group_folds` `v2` `FIXED-CELL REFINED` | `100.00%` | `99.28%` | `0.72%` | `99.35%` | `95.81%` (`2,650`) | `0.1931` (`0.2050`) | `0.7650 Å` | `0.2269` | `0.00858 Å` | `0.01959 Å` | `0.5725 Å` | `0.473°` |
| `group_folds` `v3` `RAW_nopush` (1 draw, unrefined) | `100.00%` | `96.93%` | `3.07%` | `99.35%` | `96.13%` (`2,659`) | `0.1022` (`0.0700`) | `0.4045 Å` | `0.1369` | `0.00741 Å` | `0.01901 Å` | `0.2800 Å` | `0.483°` |
| `group_folds` `v3` `FlowOnly_RefV3` | `100.00%` | `99.89%` | `0.11%` | `99.35%` | `97.07%` (`2,685`) | `0.0727` (`0.0452`) | `0.2805 Å` | `0.0998` | `0.00749 Å` | `0.01907 Å` | `0.2839 Å` | `0.483°` |
| `group_folds` `v3` `FlatJoint_RefV3` | `100.00%` | `99.93%` | `0.07%` | `99.35%` | `96.38%` (`2,666`) | `0.0745` (`0.0455`) | `0.2955 Å` | `0.1080` | `0.00741 Å` | `0.01904 Å` | `0.2916 Å` | `0.483°` |
| `group_folds` `v3` `DualPool_RefV3` (locked) | `100.00%` | `99.86%` | `0.14%` | `99.35%` | `97.51%` (`2,697`) | `0.0714` (`0.0447`) | `0.2759 Å` | `0.0946` | `0.00750 Å` | `0.01907 Å` | `0.2838 Å` | `0.483°` |

*(Locking `(a, b, gamma)` directly to Stage 1's calibrated proposal in `pipeline_v3.py` and `predict_generative_submission.py` removes the `0.01` Å uncalibrated pixel-vector drift present in pre-fix `DualPool_RefV3`, restoring `0.00790 / 0.00741` Å `a` MAE.)*

### 4.2 Component Ablation Summary
- **Discrete cell arbiters (`n = 2,766` x 2)**: Base Factor-1 v3 (`0.00980 / 0.00858` Å) -> plus square-scale arbiter (`p_flip >= 0.82`) and edge-on `M4X4Y4` scaling (`0.00837 / 0.00787` Å) -> plus 3D competing-cell BIC reranker (`p0 < 0.72`, `BIC margin > 0.20`, `0.00790 / 0.00741` Å).
- **Flow bridging (`rep_folds` Fold 0, `n = 556`)**: `v2` unrefined (`51.80%` overlap, `0.2320` RMSD) -> $Z^{1.7}$ column-bridged (`25.36%` overlap, `0.1558` RMSD) -> SO(3) mode-and-column-bridged (`4.14%` overlap, `0.1091` RMSD, median `0.0595`); after `refiner_v3`, neural-only `FlowOnly_RefV3` (`0.0643` RMSD, median `0.0370`, `c` MAE `0.2847` Å) outperforms template-only `Wyckoff6 + refiner_v3` (`0.0683` RMSD, median `0.0414`, `c` MAE `0.3363` Å).
- Detailed experiment logs and independent verification audit: [phase_g3_experiment_log.md](learning/phase_g3_experiment_log.md), [g3_10fold_independent_verification.md](verifier/g3_10fold_independent_verification.md).

### 4.3 Post-Freeze Secondary Audit (`audit_ids`, `n = 389`) and Local Official Test Evaluation (`n = 352`)
- **Secondary training audit (`audit_ids`, `n = 389`, [post_freeze_v3_audit389_eval.json](learning/post_freeze_v3_audit389_eval.json))**: `100.00%` syntactic and `100.00%` physical validity (`0.00%` overlap, median `d_min = 2.330` Å), `99.23%` (`386/389`) exact `Z_mult`, `98.20%` (`382/389`) match coverage, matched `rms_dist = 0.0752` (median `0.0411`, Cartesian RMSD `0.2804` Å, `65.97% <= 0.25` Å, diagnostic penalized `0.0919`), `a = 0.00889` Å (`353/389` = `90.75% <= 0.01` Å), `b = 0.02113` Å, `c = 0.2832` Å, `alpha = beta = 0.0000` deg, `gamma = 0.496` deg.
- **Official test split (`n = 352`, local `jarvis_leaderboard/rebuild.py`, awaiting maintainer validation)**:
  - `AI-AtomGen-stem`: matched `rms_dist = 0.0577` (`0.057660`, median `0.0350`, `349/352` = `99.15%` match coverage, `352/352` valid `POSCAR`, `1/352` = `0.28%` covalent overlap, `0/352` with `d_min < 0.5` Å).
  - `AI-AtomGen-stem_a`: `0.0031` Å (`0.003125` Å, `348/352` = `98.86% <= 0.01` Å, `351/352` = `99.72% <= 0.05` Å).
  - `AI-AtomGen-stem_b`: `0.0240` Å (`0.024007` Å, `334/352` = `94.89% <= 0.01` Å).
  - `AI-AtomGen-stem_c`: `0.2784` Å (`0.278381` Å).
  - `AI-AtomGen-stem_alpha` / `stem_beta`: `0.0000` deg.
  - `AI-AtomGen-stem_gamma`: `0.3580` deg (`0.357957` deg).

## 5. Runtime, Footprint, and Frozen Archive Checksums

- **Environment**: `Python 3.12.11`, `torch==2.4.0`, `numpy==1.26.4`, `scipy==1.16.2`, `scikit-learn==1.7.2`, `pandas==2.3.3`, `Pillow==11.3.0`, `ase==3.26.0`, `jarvis-tools==2025.5.30`, `pymatgen==2025.10.7`, `pyarrow==21.0.0` ([requirements-generative.txt](../../requirements-generative.txt)).
- **Hardware**: `Intel Xeon Gold 6154` (`24` CPU workers) + `NVIDIA Quadro P2200` (`5` GiB VRAM, FP32, `< 250` MiB VRAM).
- **Measured Inference Runtime (`352` test micrographs)**: `157.76` s on GPU (`16.30` s bundle load + `80.53` s Stage 1 + `24.04` s Stage 2 ODE `3,520` draws + `36.89` s Stage 3 refinement); `216.15` s pure CPU (`--device cpu`, `0.0` max difference and matching SHA256 on all six scalar archives vs. GPU).
- **Frozen Model Bundle**: `condcrystalflow_v3_bundle.pkl.gz` (`590.40` MiB, `619,079,391` bytes, `SHA256: da35ef980bdf4707216bb52dc393c2cb6efd592408df63b379b8dc9be3c1ddd4`), published under GitHub Release `v3.0.0-atomgen` and unchanged by editorial tag `v3.0.1-atomgen`.

| Archive (`contributions/iitr_physics_condcrystalflow/` & `submissions/generative/`) | Bytes | Inner CSV SHA256 | Outer ZIP SHA256 |
|---|---:|---|---|
| `AI-AtomGen-stem-c2db-test-rmse.csv.zip` | `37,590` | `12bcb0c1efa7c809650407a90334e0ade166172ec7dc951cc37bcedeb4420921` | `89329588fc6165bd7b213dbe6af211ee82e8282e6beebc99c8f9bb877536f996` |
| `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` | `5,363` | `dbf3495aaed5475b0185348a850578d593864866b656360268f5f3ae8b310005` | `ce880210682e52d23c35eb6fdce0dcdcae702515dc73cadcdbea8d1411dfeefb` |
| `AI-AtomGen-stem_b-c2db-test-mae.csv.zip` | `5,601` | `8bb782b35bbdd32fa8db85f422fad8cd142f6c695a03a5f51cc3a86665df61d9` | `bb00eec5f350a31c8c73b960b48b8edf102e9dd50adb7c74725da829a2e4d357` |
| `AI-AtomGen-stem_c-c2db-test-mae.csv.zip` | `5,385` | `9e3084ba3ce7618588bf6d9d357c9e92b589e6a143708326983e440dbb9eb630` | `33b52b873db7acce8548d6225eeee644e7af9e932ecf5e623e84808102693cd8` |
| `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip` | `4,680` | `db07d33216658abf4f8ff152f81bf8293ea07b1969406923872d16f7a4965f78` | `28f6a94d80adcb25803fe34f869517684b308f8d514f840e59ed5409ade9826e` |
| `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip` | `4,678` | `db07d33216658abf4f8ff152f81bf8293ea07b1969406923872d16f7a4965f78` | `954bb0dac0193b35ba24aafd916bccc2746dba95e4a116bd12875d86b5f711c4` |
| `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip` | `4,796` | `6c354dfa186303026087d67682077614716a150d827c4b15598a524fd46f4513` | `bdcedc7599be70f4ba1aaefb8252cc59797fb3a212cc6732c9524570cccd1866` |

## 6. Attribution

Built on `knc6/microscopygpt-c2db-stem` (C2DB), JARVIS-Leaderboard (`abe047f2`), AtomGPT (`40fb1bdf`), and JARVIS-Tools (`3b0c9d0f`), with public baseline references to BrezelSTEM (`da14c52b`) and `hackathon_2.8` (`aeca676b`).
