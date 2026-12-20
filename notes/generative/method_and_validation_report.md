# CondCrystalFlowV3-DualPoolRefV3: Method, Validation, and Packaging Report

## 1. Overview and Scientific Scope

This report documents `CondCrystalFlowV3-DualPoolRefV3` (`v3.0.0-atomgen`), a self-consistent 3D crystal structure generation pipeline for the C2DB simulated HAADF-STEM benchmark (`knc6/microscopygpt-c2db-stem`, HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`; `3,155` training and `352` official test micrographs).

Given only a `256 x 256` 8-bit grayscale HAADF-STEM image $I$ (`0.05 Å/px`, `12.80 x 12.80 Å` field of view) and the chemical formula $C$ parsed from the prompt string, the pipeline reconstructs a 3D VASP5/JARVIS Direct POSCAR (`AI-AtomGen-stem-c2db-test-rmse.csv.zip`) and reads all six lattice scalars `(a, b, c, alpha, beta, gamma)` directly from `Poscar.from_string(poscar).atoms.lattice` (`0.000000` POSCAR-to-scalar discrepancy across all 7 archives). All neural and statistical components are trained from scratch on `dev_train_ids` (`n = 2,766`) without external pretrained weights or the `v1.0.2` scalar bundle.

---

## 2. Data Separation and Split-Exposure History

1. **Training-Only Selection**: All modeling choices, arbiter thresholds, flow-bridge ratios, and refinement policies were selected strictly inside `dev_train_ids` (`n = 2,766`, [splits_v1.json](../../data/splits/splits_v1.json)) across 10 folds:
   - `rep_folds` (5-fold representative CV stratified by anisotropy and lattice range, grouping near-duplicate images into the same fold).
   - `group_folds` (5-fold formula-disjoint CV grouped by reduced chemical formula; 0% train/val formula overlap per fold).
2. **Prior Exposure Disclosure**: During `v1.0.2` (`master` @ `77097b9a`), scalar `a` was evaluated once post-freeze on `audit_ids` (`n = 389`) and official `test` (`n = 352`); during `v2.0.0-atomgen` (`99de1c15`), full-3D inference was evaluated once post-freeze on `audit_ids` (`n = 389`). Accordingly, `audit_ids` is reported below strictly as a secondary post-freeze full-3D train-split check and is not described as untouched.
3. **Test-Target Quarantine**: Official test targets were not opened or scored during `v3.0.0-atomgen` development, training, or packaging. Test inference uses `src/data_interface/loader.py::load_test_inputs()`, projecting only `["id", "image", "question"]` and keeping record identifiers outside all predictive functions. Validation numbers on `dev_train_ids` and `audit_ids` are training-split results and are not presented as head-to-head comparisons against external test-split scores.

---

## 3. Method Architecture

```mermaid
flowchart TD
    IN["STEM Image I (256x256) + Reduced Formula C"] --> F1["Factor-1 v3 (10-fold x 3 bags)<br/>Calibrated Top-3 (a, b, gamma, Z_mult, c_vac)"]
    F1 --> ARB["SurgicalCellArbitersV4 + C5 3D BIC<br/>Edge-On M4X4Y4 | SquareScaleArbiter (p >= 0.82) | 3D BIC (p0 < 0.72, dBIC > 0.20)"]
    ARB --> PHI["Brightest-Peak 5-ch Phi_cell + PeakToken2D (Z^1.7 mass)"]
    ARB --> WB["Fold-Strict WyckoffPrototypeBankV3<br/>(Universal role templates, <= 6 modes, no formula lookup)"]
    ARB --> DC["10-Fold DirectSlabCRegressorV3 (3-bag L1 HGB)"]
    PHI --> FLOW["10-Fold SO(3) ColumnModeFlowV3 (1.997M params/fold)<br/>8 Mode-Bridged + 2 Column-Bridged Heun ODE Draws (28 steps)"]
    WB --> FLOW
    FLOW --> DP["DualPool_RefV3 (Decoupled 3-Stage refiner_v3)<br/>Top-3 Flow vs Top-2 Wyckoff, energy margin d = 0.35, Wyckoff on blank/edge-on"]
    WB --> DP
    DP --> LOCK["Zero-Drift In-Plane Lock (a, b, gamma) + Blended Slab c<br/>c = max(0.60 DirectSlabC + 0.40 predict_slab_c, h_slab + 11.5 A)"]
    DC --> LOCK
    LOCK --> OUT["VASP5 POSCAR + 6 Exact Poscar.from_string Lattice Scalars"]
```

A 2D monolayer is parameterized as $\mathcal{S} = (Z_{\text{mult}}, \mathbf{L} = (a, b, c, 90^\circ, 90^\circ, \gamma), \{(s_i, u_i, v_i, \Delta z_i)\}_{i=1}^{N})$, with $Z_{\text{mult}} \in \{1, 2, 4\}$, periodic fractional coordinates $(u_i, v_i) \in \mathbb{T}^2$, and zero-mean buckling $\Delta z_i \in \mathbb{R}$.

### 3.1 Stage 1: Factor-1 v4 C5 Discrete Cell and Multiplicity (`lattice_zmult_v3.py`, `cell_arbiters_v4.py`, `cell_field_v3.py`)
- **Base Proposer**: 10 bagged fold models (`30` `ConditionalLatticeZMultV3` members total) combining formula-grouped Stage-0 priors, Dual-View (Full + Rule-Free) Stage-1 scorers over wallpaper/motif descriptors, Cholesky-NNLS VarPro forward-STEM residuals (`hypothesis_varpro.py`), covalent packing features (`zmult_and_layer_priors.py`), bagged Stage-2 rerankers, focal `Z_mult` classifiers, and chemistry-only Ridge blank-frame fallbacks.
- **Targeted Surgical Arbiters (`cell_arbiters_v4.py`)**: Global concatenation of 63 `cell_field_v3` features into a 552-dim multiclass HGB diluted specialized symmetry signals (`0.01069 / 0.00913 Å` vs `0.00980 / 0.00858 Å`). Keeping Factor-1 v3 lean and adding three targeted arbiters resolved the dominant failure modes without dilution:
  1. *Edge-On `M4X4Y4` Physics Scaling* (`SpecialRegimePhysicsModel`): linear covalent-radii scaling for out-of-plane monoclinic `1:1:1` transition-metal chalcohalides (`b_vis > 1.5 Å`, `gamma = 119°`).
  2. *Both-Direction `SquareScaleArbiter`*: binary ensemble (`L2-LogReg + ExtraTrees + shallow HGB`) over `a/sqrt(2)` and `a*sqrt(2)`/`2x` square pairs using `cell_field_v3` sublattice intensity ratios $I_2/I_1$ vs $(Z_2/Z_1)^{1.7}$, full-torus `(0.5, 0.5)` C-centering correlation, odd-$(h+k)$ power fraction, and packing feasibility (standalone OOF `ROC-AUC = 0.9999 / 1.0000`, `0` false flips across `5,532` decisions at `p_flip >= 0.82`).
  3. *C5 3D Forward-STEM Competing-Cell BIC Discriminator* (`refiner_v3.py::compare_competing_cells_with_3d_render`): triggered only on uncertain top-view cells (`prob_cell < 0.72`, `< 0.7%` of crystals), promoting a distinct competing cell in `top_k[:3]` when 3D forward-STEM BIC improves by `> 0.20`.

### 3.2 Stage 2: SO(3)-Aligned Mode-and-Column-Bridged `ColumnModeFlowV3` (`column_mode_flow_v3.py`, `wyckoff_and_prototypes_v3.py`)
- **Proper `SO(3)` Target Registration**: Re-aligning training slabs under proper 3D rotations (`align_crystal_to_field_so3`, flipping `dz -> -dz` whenever 2D lattice isometry `det(T) == -1`) resolved bimodal `±Delta_z` cancellation on `1,040 / 2,766` (`37.6%`) training slabs while preserving 3D chirality.
- **Universal-Role Wyckoff Prototype Bank (`WyckoffPrototypeBankV3`)**: Encodes fold-strict templates keyed solely by `(anonymous_stoichiometry, Z_mult, 2D_crystal_system)` and sorted by universal chemical roles (electronegativity, covalent radius, multiplicity). Serialized-byte audits confirm `0` stored formula strings (`zero_formula_memorization = True`).
- **3-Component Physics Bridge and Size-Invariant Steric Loss (`1,997,296` FP32 params/fold)**: Trained strictly inside each outer fold with 5-fold inner-`GroupKFold` (formula-disjoint) Wyckoff mode pools: `65%` Wyckoff mode bridge + `25%` $Z^{1.7}$ mass-conservation column anchor + `10%` wide exploration. Retains brightest-peak 5-channel `Phi_cell` + `PeakToken2D (integrated_z17_frac)` (controlled ablation Exp D2 showed 8-channel `Phi_cell_v3` degraded flow generation by removing `integrated_z17_frac` and shifting `(0,0)` off the brightest peak) and fixes $1/(N(N-1))$ steric dilution on `N = 8..12` cells via $\frac{1}{N}\sum \text{clash}^2 + 0.5\max \text{clash}^2$.
- **10-Fold Inference Sampling**: Folds `0..7` draw mode-bridged 28-step Heun trajectories from top Wyckoff modes; fold `8` draws a $Z^{1.7}$ column-bridged trajectory; fold `9` draws a wide exploration trajectory, each seeded from `SHA256(image_bytes | composition | fold_idx | seed)`.

### 3.3 Stage 3: Balanced Dual-Pool Decoupled Refinement (`refiner_v3.py`, `pipeline_v3.py`)
- **Decoupled 3-Stage Refiner (`refiner_v3.py`)**: Replaces v2's coupled optimization with visibility-SNR-weighted Stage-1 in-plane STEM fitting, clash-gated Stage-2 3D heteropolar coordination + buckling optimization, Bragg-SNR-gated centering/glide symmetry projection, and `c_policy = "preserve"`.
- **Balanced Dual-Pool Post-Refinement (`DualPool_RefV3`)**: Flat screening of flow + Wyckoff candidates in one queue (`top_m = 3`) allowed unrefined analytical Wyckoff templates to starve neural draws (`75–80%` Stage-0 wins), reducing `group_folds` match rate from `97.07%` (`FlowOnly`) to `96.38%` (`FlatJoint`). Refining flow draws (`top_m = 3`) and Wyckoff modes (`top_m = 2`) independently—routing blank/edge-on frames directly to Wyckoff to preserve centering, and accepting Wyckoff on top-view frames only when it rescues steric validity or improves converged energy by `> 0.35`—improves both match rate and `rms_dist` on `10/10` folds.
- **Zero-Drift Lattice Lock and 10-Fold Blended Slab-`c`**: Locks `(a, b, gamma)` directly to Factor-1's calibrated Top-1 cell (`0.000000 Å` drift) and computes $c = \operatorname{round}(\max(0.60\,c_{\text{direct}} + 0.40\,c_{\text{bank}},\, h_{\text{slab}} + 11.5), 2)$ using the 10-fold median of `DirectSlabCRegressorV3` (3-bag L1 HGB on `(cell, comp, image)`) and `WyckoffPrototypeBankV3.predict_slab_c(..., dz_is_approximate=True)`.

---

## 4. Validation Results (Official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`)

### 4.1 Complete 10-Fold OOF Comparison (`dev_train_ids`, `n = 2,766` per scheme)

| Scheme / Version / Policy (`n = 2,766`) | Syntactic Valid | Physical Valid | Covalent Overlap | Exact `Z_mult` | `StructureMatcher` Match | Matched `rms_dist` (med) | Cart. RMSD | Diag. Pen. `rms` | `a` MAE | `b` MAE | `c` MAE | `gamma` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rep_folds` `v2` `RAW` | `100.00%` | `48.55%` | `51.45%` | `99.24%` | `95.91%` (`2,653`) | `0.2296` (`0.2260`) | `0.9157 Å` | `0.2611` | `0.00980 Å` | `0.02134 Å` | `0.4622 Å` | `0.465°` |
| `rep_folds` `v2` `FIXED-CELL REFINED` | `100.00%` | `98.99%` | `1.01%` | `99.24%` | `95.95%` (`2,654`) | `0.1885` (`0.2011`) | `0.7472 Å` | `0.2214` | `0.00980 Å` | `0.02134 Å` | `0.5808 Å` | `0.465°` |
| `rep_folds` `v3` `RAW_nopush` (1 draw, no refiner) | `100.00%` | `96.17%` | `3.83%` | `99.20%` | `96.31%` (`2,664`) | `0.1063` (`0.0664`) | `0.4191 Å` | `0.1393` | `0.00790 Å` | `0.01940 Å` | `0.2857 Å` | `0.462°` |
| `rep_folds` `v3` `FlowOnly_RefV3` | `100.00%` | `99.89%` | `0.11%` | `99.20%` | `97.14%` (`2,687`) | `0.0700` (`0.0407`) | `0.2679 Å` | `0.0966` | `0.00795 Å` | `0.01944 Å` | `0.2855 Å` | `0.462°` |
| `rep_folds` `v3` `FlatJoint_RefV3` | `100.00%` | `99.93%` | `0.07%` | `99.20%` | `96.89%` (`2,680`) | `0.0706` (`0.0415`) | `0.2800 Å` | `0.0995` | `0.00789 Å` | `0.01941 Å` | `0.2936 Å` | `0.462°` |
| **`rep_folds` `v3` `DualPool_RefV3` (Locked)** | **`100.00%`** | **`99.89%`** | **`0.11%`** | **`99.20%`** | **`97.69%` (`2,702`)** | **`0.0683` (`0.0402`)** | **`0.2614 Å`** | **`0.0899`** | **`0.00795 Å`** | **`0.01943 Å`** | **`0.2853 Å`** | **`0.462°`** |
| `group_folds` `v2` `RAW` | `100.00%` | `48.30%` | `51.70%` | `99.35%` | `95.84%` (`2,651`) | `0.2328` (`0.2286`) | `0.9309 Å` | `0.2647` | `0.00858 Å` | `0.01959 Å` | `0.4689 Å` | `0.473°` |
| `group_folds` `v2` `FIXED-CELL REFINED` | `100.00%` | `99.28%` | `0.72%` | `99.35%` | `95.81%` (`2,650`) | `0.1931` (`0.2050`) | `0.7650 Å` | `0.2269` | `0.00858 Å` | `0.01959 Å` | `0.5725 Å` | `0.473°` |
| `group_folds` `v3` `RAW_nopush` (1 draw, no refiner) | `100.00%` | `96.93%` | `3.07%` | `99.35%` | `96.13%` (`2,659`) | `0.1022` (`0.0700`) | `0.4045 Å` | `0.1369` | `0.00741 Å` | `0.01901 Å` | `0.2800 Å` | `0.483°` |
| `group_folds` `v3` `FlowOnly_RefV3` | `100.00%` | `99.89%` | `0.11%` | `99.35%` | `97.07%` (`2,685`) | `0.0727` (`0.0452`) | `0.2805 Å` | `0.0998` | `0.00749 Å` | `0.01907 Å` | `0.2839 Å` | `0.483°` |
| `group_folds` `v3` `FlatJoint_RefV3` | `100.00%` | `99.93%` | `0.07%` | `99.35%` | `96.38%` (`2,666`) | `0.0745` (`0.0455`) | `0.2955 Å` | `0.1080` | `0.00741 Å` | `0.01904 Å` | `0.2916 Å` | `0.483°` |
| **`group_folds` `v3` `DualPool_RefV3` (Locked)** | **`100.00%`** | **`99.86%`** | **`0.14%`** | **`99.35%`** | **`97.51%` (`2,697`)** | **`0.0714` (`0.0447`)** | **`0.2759 Å`** | **`0.0946`** | **`0.00750 Å`** | **`0.01907 Å`** | **`0.2838 Å`** | **`0.483°`** |

*(Pre-freeze zero-drift fix applied in `pipeline_v3.py` and `predict_generative_submission.py` locks `(a, b, gamma)` directly to Factor-1's calibrated Top-1 cell, restoring exact `0.00790 / 0.00741 Å` `a` MAE with `0.000000 Å` refinement drift.)*

### 4.2 Controlled Component Ablations (Summary)
- **Discrete Cell Arbiters (`n = 2,766` x 2)**: Factor-1 v3 (`0.00980 / 0.00858 Å`) -> + `SquareScaleArbiter` (`p_flip >= 0.82`) + Edge-On `M4X4Y4` (`0.00837 / 0.00787 Å`) -> + C5 3D competing-cell BIC (`p0 < 0.72`, `bic_margin > 0.20`, `0.00790 / 0.00741 Å`).
- **Flow Conditioning & Bridging (`rep_folds` Fold 0, `n = 556`)**: `v2` raw (`ovlp 51.80%`, `rms 0.2320`) -> Exp D1 Z^1.7 column-bridged (`ovlp 25.36%`, `rms 0.1558`) -> Exp D3 SO(3) mode-and-column-bridged (`ovlp 4.14%`, `rms 0.1091`, `med 0.0595`); after `refiner_v3`, pure neural `FlowOnly_RefV3` (`rms 0.0643`, `med 0.0370`, `c 0.2847 Å`) beats pure `Wyckoff6 + refiner_v3` (`rms 0.0683`, `med 0.0414`, `c 0.3363 Å`) on all structural metrics.
- **Full experiment log**: [phase_g3_experiment_log.md](learning/phase_g3_experiment_log.md); independent audit: [g3_10fold_independent_verification.md](verifier/g3_10fold_independent_verification.md).

### 4.3 Secondary Post-Freeze Check on `audit_ids` (`n = 389`)
Executed once with the frozen 10-fold `condcrystalflow_v3_bundle.pkl.gz` ([post_freeze_v3_audit389_eval.json](learning/post_freeze_v3_audit389_eval.json)):
- **Validity**: `100.00%` (`389/389`) syntactic and `100.00%` (`389/389`) physical (`0.00%` covalent overlap, `100.00%` steric `>= 0.5 Å`, median `d_min = 2.330 Å`).
- **Multiplicity & 3D Matching**: `99.23%` (`386/389`) exact `Z_mult`; `98.20%` (`382/389`, `+3.08 pp` vs `v2` `95.12%`) `StructureMatcher` match rate; matched `rms_dist = 0.0752` (median `0.0411`, P90 `0.2118`; `-60.4%` vs `v2` `0.1899`); matched Cartesian RMSD `= 0.2804 Å` (median `0.1656 Å`, `65.97% <= 0.25 Å`, `84.82% <= 0.50 Å`); diagnostic penalized `rms_dist = 0.0919`. Only `1/389` crystal failed `stol` coordinate tolerance.
- **Generated-POSCAR Lattice MAEs**: `a = 0.00889 Å` (`4dp = 0.0089`, `90.75% <= 0.01 Å`), `b = 0.02113 Å`, `c = 0.2832 Å` (`-53.7%` vs `v2` `0.6120 Å`), `alpha = 0.0000°`, `beta = 0.0000°`, `gamma = 0.496°`.

---

## 5. Runtime, Footprint, and Frozen `v3.0.0-atomgen` Checksums

### 5.1 Environment and Measured Runtimes (`352` Official Test Images)
- **Software**: `Python 3.12.11`, `torch==2.4.0`, `numpy==1.26.4`, `scipy==1.16.2`, `scikit-learn==1.7.2`, `pandas==2.3.3`, `Pillow==11.3.0`, `ase==3.26.0`, `jarvis-tools==2025.5.30`, `pymatgen==2025.10.7`, `pyarrow==21.0.0` ([requirements-generative.txt](../../requirements-generative.txt)).
- **Host Hardware**: `Intel(R) Xeon(R) Gold 6154 CPU @ 3.00GHz` (`72` vCPUs, `377 GiB` RAM) + `NVIDIA Quadro P2200` (`5 GiB` VRAM, FP32), Linux `x86_64`.
- **GPU Inference (`352` test images, `24` CPU workers + CUDA GPU)**: **`157.76 s`** end-to-end (`16.30 s` bundle load + `80.53 s` Stage-1 Factor-1 v4 C5 + Wyckoff + DirectC + `24.04 s` Stage-2 10-fold ODE `3,520` draws + `36.89 s` Stage-3 `DualPool_RefV3` and POSCAR extraction; `win = {'flow': 345, 'wyckoff': 7}`).
- **Pure-CPU Inference (`352` test images, `24` CPU workers, `--device cpu`)**: **`216.15 s`** end-to-end (`16.48 s` load + `79.78 s` Stage-1 + `81.41 s` Stage-2 CPU ODE + `38.48 s` Stage-3). All six lattice scalar archives (`stem_a`, `stem_b`, `stem_c`, `stem_alpha`, `stem_beta`, `stem_gamma`) match GPU runs with `0.0` max difference and identical SHA256.
- **Frozen Bundle (`condcrystalflow_v3_bundle.pkl.gz`)**: `590.40 MiB` (`619,079,391` bytes, `SHA256 = da35ef980bdf4707216bb52dc393c2cb6efd592408df63b379b8dc9be3c1ddd4`).

### 5.2 Frozen 7-Archive Test Checksums (`352` rows each, `0.000000` POSCAR-to-Scalar Discrepancy)

| Archive (`contributions/iitr_physics_condcrystalflow/` & `submissions/generative/`) | Bytes | Inner CSV SHA256 | Outer ZIP SHA256 |
|---|---:|---|---|
| `AI-AtomGen-stem-c2db-test-rmse.csv.zip` | `37,590` | `12bcb0c1efa7c809650407a90334e0ade166172ec7dc951cc37bcedeb4420921` | `89329588fc6165bd7b213dbe6af211ee82e8282e6beebc99c8f9bb877536f996` |
| `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` | `5,363` | `dbf3495aaed5475b0185348a850578d593864866b656360268f5f3ae8b310005` | `ce880210682e52d23c35eb6fdce0dcdcae702515dc73cadcdbea8d1411dfeefb` |
| `AI-AtomGen-stem_b-c2db-test-mae.csv.zip` | `5,601` | `8bb782b35bbdd32fa8db85f422fad8cd142f6c695a03a5f51cc3a86665df61d9` | `bb00eec5f350a31c8c73b960b48b8edf102e9dd50adb7c74725da829a2e4d357` |
| `AI-AtomGen-stem_c-c2db-test-mae.csv.zip` | `5,385` | `9e3084ba3ce7618588bf6d9d357c9e92b589e6a143708326983e440dbb9eb630` | `33b52b873db7acce8548d6225eeee644e7af9e932ecf5e623e84808102693cd8` |
| `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip` | `4,680` | `db07d33216658abf4f8ff152f81bf8293ea07b1969406923872d16f7a4965f78` | `28f6a94d80adcb25803fe34f869517684b308f8d514f840e59ed5409ade9826e` |
| `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip` | `4,678` | `db07d33216658abf4f8ff152f81bf8293ea07b1969406923872d16f7a4965f78` | `954bb0dac0193b35ba24aafd916bccc2746dba95e4a116bd12875d86b5f711c4` |
| `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip` | `4,796` | `6c354dfa186303026087d67682077614716a150d827c4b15598a524fd46f4513` | `bdcedc7599be70f4ba1aaefb8252cc59797fb3a212cc6732c9524570cccd1866` |

---

## 6. Version History and Attribution

- **`v1.0.2`** (`77097b9a`, PR #55): Scalar lattice-`a` only (`CrystVarPro-DualViewL1`).
- **`v2.0.0-atomgen`** (`99de1c15`, initial PR #57): First full-3D 7-archive pipeline (`CondCrystalFlowV2-FixedCellRefined`).
- **`v3.0.0-atomgen`** (this report, updated PR #57): Full-3D `CondCrystalFlowV3-DualPoolRefV3`.
- **Attribution**: `knc6/microscopygpt-c2db-stem` (C2DB), JARVIS-Leaderboard (`abe047f2`), AtomGPT (`40fb1bdf`), JARVIS-Tools (`3b0c9d0f`), BrezelSTEM (`da14c52b`), and `hackathon_2.8` (`aeca676b`).
