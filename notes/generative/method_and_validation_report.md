# CondCrystalFlowV2-FixedCellRefined: Method, Validation, and Packaging Report

## 1. Overview and Scientific Scope

This document describes `CondCrystalFlowV2-FixedCellRefined`, a self-consistent 3D crystal structure generation pipeline for the C2DB simulated HAADF-STEM benchmark (`knc6/microscopygpt-c2db-stem`, HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`; `3,155` training and `352` official test micrographs).

Given only a `256 x 256` 8-bit grayscale HAADF-STEM image $I$ (`0.05 Å/px`, `12.80 x 12.80 Å` field of view) and the supplied reduced chemical formula $C$ parsed from the prompt string, the pipeline generates a full 3D VASP5/JARVIS POSCAR crystal structure (`AI-AtomGen-stem-c2db-test-rmse.csv.zip`) and extracts all six lattice parameters `(a, b, c, alpha, beta, gamma)` directly from `Poscar.from_string(poscar).atoms.lattice` (`AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip`) with `0.000000` discrepancy between the serialized POSCAR and the six scalar archives.

All neural network weights and statistical components are trained strictly from scratch on the C2DB STEM training split (`dev_train_ids`, `n = 2,766`) without external pretrained foundation weights, without loading the earlier `v1.0.2` scalar-`a` model bundle, and without accessing official test targets.

---

## 2. Split-History Disclosure and Leakage Controls

1. **Prior Scalar Exposure History**: During the earlier `v1.0.2` scalar lattice-`a` study (`master` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`), scalar lattice parameter `a` was evaluated once post-freeze on both `audit_ids` (`n = 389`) and the official `test` split (`n = 352`). Accordingly, neither `audit_ids` nor `test` is described as untouched in this generative study.
2. **Training-Only Model Selection**: All generative model design, architecture ablations, hyperparameter choices, and refinement policy selection (`RAW` vs. `FIXED-CELL REFINED` vs. `GATED-SWITCH REFINED`) were performed strictly inside `dev_train_ids` (`n = 2,766`) across all 10 locked folds in [splits_v1.json](../../data/splits/splits_v1.json):
   - `rep_folds` (5-fold representative CV stratified by anisotropy and lattice range, grouping exact/near-duplicate images into the same fold).
   - `group_folds` (5-fold formula-disjoint CV grouped by reduced chemical formula so 100% of validation formulas are unseen in each fold).
3. **Quarantine of Official Test Targets**: Official test targets were never opened, inspected, or scored at any point during generative development, inference, or verification. All inference calls on the test split use `src/data_interface/loader.py::load_test_inputs()`, which projects only `["id", "image", "question"]` and keeps record identifiers strictly outside predictive functions.
4. **Evaluation Scope**: Validation metrics reported below are measured on `dev_train_ids` (`n = 2,766`) and as a secondary post-freeze full-3D check on `audit_ids` (`n = 389`). They are not presented as head-to-head comparisons against external benchmark scores evaluated on the 352-sample official test split.

---

## 3. Method Architecture

We represent a 2D monolayer crystal in its canonical slab parameterization:
$$\mathcal{S} = \Big(Z_{\text{mult}},\; \mathbf{L} = (a, b, c, 90^\circ, 90^\circ, \gamma),\; \{(s_i, u_i, v_i, \Delta z_i)\}_{i=1}^{N}\Big)$$
where $Z_{\text{mult}} \in \{1, 2, 4\}$ is the unit-cell formula multiplicity ($N = Z_{\text{mult}} \cdot N_{\text{red}} \le 12$), $(u_i, v_i) \in \mathbb{T}^2 = [0, 1)^2$ are periodic in-plane fractional coordinates, and $\Delta z_i \in \mathbb{R}$ ($\sum_i \Delta z_i = 0$) are out-of-plane buckling displacements in Ångströms decoupled from the vacuum padding $c_{\text{vac}} = c - (\max_i \Delta z_i - \min_i \Delta z_i)$.

The conditional distribution factorizes into two learned stages coupled with deterministic physics refinement:
$$p_\theta(\mathcal{S} \mid I, C) = p_\theta(H_m, Z_{\text{mult}}, c_{\text{vac}} \mid I, C) \cdot p_\theta\!\Big(\{(u_i, v_i, \Delta z_i)\}_{i=1}^N \;\Big|\; \Phi_{\text{cell}}^{(m)}, \mathcal{P}^{(m)}, \{Z_i\}_{i=1}^N, \mathbf{L}_m, Z_{\text{mult}}\Big)$$

### 3.1 Factor 1: Standalone 2D Cell, Multiplicity, and Vacuum Predictor (`src/generative/model/lattice_zmult_v3.py`)
- **Physical Hypothesis Space**: Uses [cell_field.py](../../src/generative/conditioning/cell_field.py) (`propose_2d_lattice_hypotheses`, strictly from `(I, C)`) to generate ranked 2D lattice hypotheses, filters grid artifacts, and clusters near-duplicate hypotheses within `0.012 Å` around the highest-NCC representative.
- **Formula-Blind Stage-0 and Dual-View Stage-1/Stage-2**:
  - Stage 0 fits 5-fold formula-grouped (`GroupKFold`) continuous priors (`aux_comp_a`, `aux_hgb_a`, scratch float32 `PureFloat32L1MLP`, quantiles, `b`, and cell area) with zero polymorph lookup table (`use_polymorph_prior=False`).
  - Stage 1 combines 4 Full-View scorers and 4 Rule-Free scorers over crystallographic wallpaper/motif descriptors (`90` numeric features + `22` rule/symmetry features + `13` signed axis-wallpaper alignments), Cholesky-NNLS variable-projection forward-STEM scores (`24` features from [hypothesis_varpro.py](../../src/generative/refinement/hypothesis_varpro.py)), covalent packing-fraction and sublattice multiplicity descriptors (`26` features from [zmult_and_layer_priors.py](../../src/generative/crystal_repr/zmult_and_layer_priors.py)), global image/composition statistics, and sanitized formula-blind composition priors.
  - Stage 2 combines 3-seed bagged GBDT classifiers, listwise MLPs, and an L2 `LogisticRegression` meta-combiner (`0.40` weight), plus first-principles physical guards for non-`M4X4Y4` edge-on 1D stripes and sterically packed iso-contrast `AB3` hexagonal `2x2` supercells (`cryst_needs_low_dz_2x_supercell`).
  - Multiplicity $Z_{\text{mult}} \in \{1, 2, 4\}$ is predicted by a focal-weighted GBDT ensemble subject to $Z_{\text{mult}} \cdot N_{\text{red}} \le 12$; $c_{\text{vac}}$ and sub-`0.05 Å` lattice residuals are predicted by L1 GBDT regressors; noise-only blank frames (`max < 200`) use fold-strict chemistry-only Ridge models.
- **10-Fold Consensus Ensemble**: The frozen Python-3.12 bundle contains 10 bagged fold models (`5 rep_folds + 5 group_folds`, `3` inner-shuffled bags per fold, `30` `ConditionalLatticeZMultV3` members total), averaged at the hypothesis-distribution level to decode the consensus calibrated Top-1 `(a, b, round(gamma), Z_mult, c_vac)` cell on the `0.01 Å` grid.

### 3.2 Factor 2: `CondCrystalFlowV2Net` (`src/generative/model/crystal_flow_v2.py`)
- **Periodic Gauge Alignment and Species-Grouped OT-CFM**: During training strictly inside each fold, ground-truth coordinates are aligned to the folded STEM field $\Phi_{\text{cell}}[1]$ (deconvolved $Z^{1.7}$ density) over 2D lattice isometries and periodic origin shifts. Noise trajectories $(u^{(0)}, v^{(0)}) \sim \operatorname{Uniform}([0, 1)^2)$, $\tilde{z}^{(0)} \sim \mathcal{N}(0, 1)$ are matched to target atoms within identical species via exact periodic Hungarian assignment and trained with conditional flow matching on $\mathbb{T}^{2N} \times \mathbb{R}^N$.
- **Architecture (`1,990,627` FP32 parameters per fold)**:
  - Circular-padded 2D ResNet over the `5 x 32 x 32` periodic torus STEM field $\Phi_{\text{cell}}$, emitting a `32 x 32` feature map (sampled via a `3 x 3` periodic stencil around each atom) plus `64` Fourier-tagged image tokens.
  - Subpixel column peak tokens (`PeakToken2D`) extracted from deconvolved HAADF intensity maxima.
  - 4-layer, 4-head, `d_model = 128`, `d_ff = 384` transformer combining exact 9-shift oblique periodic edge-biased atom self-attention, atom-to-image and atom-to-peak cross-attention, and AdaLN feed-forward blocks.
  - Hard-wired physical priors: Pauling electronegativity and covalent sublayer-shell priors (`compute_species_sublayer_priors`) in atom embeddings, heteropolar bond-length priors (`compute_pairwise_bond_priors`) in edge embeddings, and high-$t$ (`t >= 0.88`) differentiable 3D bond-length (`0.04`), steric repulsion (`0.08`), and slab-thickness (`0.03`) auxiliary losses.
- **Frozen 10-Fold Sampling**: At inference time, each of the 10 fold EMA models (`5 rep_folds + 5 group_folds`) integrates 1 deterministic Heun (RK2) ODE trajectory (`28` steps, `use_ema=True`, `steric_push=True`) inside the locked Factor-1 Top-1 cell using `id`-free per-image/fold seeds derived from `SHA256(image_bytes | composition | fold_idx)`, yielding `10` 3D crystal candidates per input.

### 3.3 Frozen Refinement Policy (`FIXED-CELL REFINED`)
The `10` flow trajectories are scored and the top `4` candidates are refined in 3D `(u_i, v_i, Delta_z_i)` via L-BFGS-B (`max_iter = 35`) under a differentiable forward HAADF-STEM reconstruction residual (`Surface([0, 0, 1]) + STEMConv`, using the generated species' actual $Z_i^{1.7}$ weights) plus 3D covalent-bond and Pauling steric energy ([structure_refiner.py](../../src/generative/refinement/structure_refiner.py)). The in-plane lattice `(a, b, gamma)` is strictly locked (`refine_lattice=False`, `0.000000 Å` drift) to Factor-1's calibrated Top-1 cell. The winning crystal is serialized to single-line `\n`-escaped VASP5/JARVIS Direct POSCAR, verified parseable by `Poscar.from_string`, and all six lattice scalars are read back directly from `Poscar.from_string(...).atoms.lattice`.

---

## 4. Validation Results (Official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`)

All structure evaluations use official `pymatgen` via [evaluate_structures.py](../../src/generative/evaluation/evaluate_structures.py). We distinguish syntactic validity (parseable POSCAR with positive cell volume) from physical validity (exact reduced stoichiometry, valid integer $Z_{\text{mult}}$, steric clash-free $d_{\min} \ge 0.5\text{ Å}$, covalent-overlap-free $d_{ij} \ge 0.70(r_i + r_j)$, and slab height $c \in [8, 40]\text{ Å}$). Penalized `rms_dist` (assigning `1.0` to unmatched structures) is reported strictly as an additional non-leaderboard diagnostic; the official `rebuild.py` metric averages normalized `rms_dist` over matched pairs only.

### 4.1 Standalone Factor-1 v3 10-Fold OOF (`n = 2,766` each)

| Runtime / Configuration | Split Scheme | `a` MAE (`4dp`) | `a <= 0.01 / <= 0.05 Å` | `b` MAE | `gamma` MAE | `c_vac` MAE | Exact `Z_mult` (`Z_mult=4`) | Joint Top-1 / Top-3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Phase G2 OOF (`Python 3.8`, `2` bags) | `rep_folds` | `0.00980 Å` (`0.0098`) | `90.93%` / `98.70%` | `0.02134 Å` | `0.264°` | `0.2799 Å` | `99.24%` (`35/35`) | `97.98%` / `99.35%` |
| Phase G2 OOF (`Python 3.8`, `2` bags) | `group_folds` | `0.00858 Å` (`0.0086`) | `90.53%` / `98.70%` | `0.01959 Å` | `0.274°` | `0.2776 Å` | `99.35%` (`35/35`) | `98.16%` / `99.53%` |
| **Frozen Bundle (`Python 3.12`, `3` bags)** | **`rep_folds`** | **`0.00920 Å` (`0.0092`)** | **`91.07%` / `98.73%`** | **`0.01974 Å`** | `0.276°` | `0.2797 Å` | **`99.24%` (`35/35`)** | **`97.98%` / `99.42%`** |
| **Frozen Bundle (`Python 3.12`, `3` bags)** | **`group_folds`** | **`0.00909 Å` (`0.0091`)** | **`90.53%` / `98.77%`** | **`0.02052 Å`** | **`0.231°`** | `0.2778 Å` | **`99.28%` (`35/35`)** | **`98.23%` / `99.57%`** |

### 4.2 Controlled 10-Fold Refinement Policy Comparison (`dev_train`, `n = 2,766` each)

| Scheme / Policy (`n = 2,766`) | Syntactic Valid | Physical Valid | Covalent Overlap | Exact `Z_mult` | `StructureMatcher` Match | Matched `rms_dist` (med) | Matched Cart. RMSD (`<=0.25 Å`) | Non-Leaderboard Diag. Pen. `rms` | `a` MAE (`4dp`) | `b` MAE | `c` MAE | `gamma` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rep_folds` `RAW` | `100.00%` | `48.55%` | `51.45%` | `99.24%` | `95.91%` (`2,653`) | `0.2296` (`0.2260`) | `0.9157 Å` (`7.58%`) | `0.2611` | `0.00980 Å` (`0.0098`) | `0.02134 Å` | `0.4622 Å` | `0.465°` |
| **`rep_folds` `FIXED-CELL REFINED`** | **`100.00%`** | **`98.99%`** | **`1.01%`** | **`99.24%`** | **`95.95%` (`2,654`)** | **`0.1885` (`0.2011`)** | **`0.7472 Å` (`26.07%`)** | **`0.2214`** | **`0.00980 Å` (`0.0098`)** | **`0.02134 Å`** | `0.5808 Å` | **`0.465°`** |
| `rep_folds` `GATED-SWITCH` | `100.00%` | `99.02%` | `0.98%` | `99.24%` | `96.02%` (`2,656`) | `0.1883` (`0.2011`) | `0.7463 Å` (`26.17%`) | `0.2206` | `0.00987 Å` (`0.0099`) | `0.02216 Å` | `0.5792 Å` | `0.448°` |
| `group_folds` `RAW` | `100.00%` | `48.30%` | `51.70%` | `99.35%` | `95.84%` (`2,651`) | `0.2328` (`0.2286`) | `0.9309 Å` (`7.24%`) | `0.2647` | `0.00858 Å` (`0.0086`) | `0.01959 Å` | `0.4689 Å` | `0.473°` |
| **`group_folds` `FIXED-CELL REFINED`** | **`100.00%`** | **`99.28%`** | **`0.72%`** | **`99.35%`** | **`95.81%` (`2,650`)** | **`0.1931` (`0.2050`)** | **`0.7650 Å` (`24.91%`)** | **`0.2269`** | **`0.00858 Å` (`0.0086`)** | **`0.01959 Å`** | `0.5725 Å` | **`0.473°`** |
| `group_folds` `GATED-SWITCH` | `100.00%` | `99.28%` | `0.72%` | `99.35%` | `95.73%` (`2,648`) | `0.1928` (`0.2049`) | `0.7634 Å` (`24.96%`) | `0.2272` | `0.00898 Å` (`0.0090`) | `0.02251 Å` | `0.5751 Å` | `0.505°` |

**Policy Freeze Decision**: `FIXED-CELL REFINED` was selected strictly from this `dev_train` 10-fold OOF evidence. Relative to `RAW`, it reduces covalent overlap by `51x` (`rep_folds`) and `72x` (`group_folds`), raises physical validity to `98.99%` / `99.28%`, lowers matched `rms_dist` by `17.9%` / `17.1%`, increases sub-`0.25 Å` Cartesian reconstructions by `3.4x`, and maintains `0.000000 Å` drift on `(a, b, gamma)`. Relative to `GATED-SWITCH`, it avoids degrading `a` and `b` MAEs on both CV schemes.

### 4.3 Five-Way Generator Contribution Ablation (`rep_folds` Fold 0, `n = 556`, Identical Factor-1 v3 Cells)

| Ablation Condition (`n = 556`, identical cells) | Match Rate | Matched `rms_dist` | Cart. RMSD (`<=0.10 / <=0.25 Å`) | Non-Leaderboard Diag. Pen. `rms` | Covalent Overlap | Physical Valid | `a` MAE | `c` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Untrained Flow (random weights) | `62.23%` (`346`) | `0.3471` | `1.4367 Å` (`0.00%` / `0.00%`) | `0.5937` | `78.96%` | `21.04%` | `0.00982 Å` | `1.8973 Å` |
| 2. Pure Geometric Peak Heuristic + Identical 3D Refinement | `88.13%` (`490`) | `0.2030` | `0.7939 Å` (`14.90%` / `24.49%`) | `0.2976` | `12.23%` | `87.77%` | `0.01093 Å` | `1.0719 Å` |
| 3. Trained Flow (No Image Field: `Phi_cell=0, peaks=[]`) | `96.22%` (`535`) | `0.2172` | `0.8682 Å` (`0.19%` / `1.87%`) | `0.2468` | `56.47%` | `43.53%` | `0.00982 Å` | `0.5166 Å` |
| 4. Trained Flow `RAW` (Full Image Field + Peak Tokens) | `96.58%` (`537`) | `0.2320` | `0.9239 Å` (`4.28%` / `8.01%`) | `0.2583` | `51.80%` | `48.20%` | `0.00982 Å` | `0.4425 Å` |
| **5. Trained Flow + `FIXED-CELL REFINED` (Frozen Policy)** | **`96.40%` (`536`)** | **`0.1946`** | **`0.7759 Å` (`13.99%` / `25.19%`)** | **`0.2236`** | **`1.44%`** | **`98.56%`** | **`0.00982 Å`** | `0.5837 Å` |

Relative to the non-neural Peak Heuristic coupled to the identical 3D refiner (Ablation 2), `CondCrystalFlowV2 + FIXED-CELL REFINED` adds `+8.27` percentage points in `StructureMatcher` coverage (`+46` crystals matched), reduces covalent overlap by `8.5x` (`12.23% -> 1.44%`), lowers `c` MAE by `45.5%` (`1.0719 -> 0.5837 Å`), and lowers the non-leaderboard penalized `rms_dist` diagnostic by `24.9%` (`0.2976 -> 0.2236`). Full-image conditioning (`Ablation 4` vs. `Ablation 3`) raises `RAW` sub-`0.10 Å` Cartesian accuracy `22.5x` (`0.19% -> 4.28%`), reduces `RAW` overlap (`-4.67 pp`), reduces `c` MAE (`-0.074 Å`), and provides the aligned column coordinate frame required for forward-STEM refinement.

### 4.4 Secondary Post-Freeze Check on `audit_ids` (`n = 389`)

Executed once after freezing the unified Python-3.12 10-fold bundle (`condcrystalflow_v2_bundle.pkl.gz`) with strictly reference-free inputs ([post_freeze_audit389_eval.json](../../notes/generative/learning/post_freeze_audit389_eval.json)). As disclosed in Section 2, scalar `a` on `audit_ids` was evaluated once during `v1.0.2`, so this is a secondary post-freeze full-3D train-split check rather than an untouched test evaluation:

- **Syntactic / Physical Validity**: `100.00%` (`389/389`) syntactic; `99.49%` (`387/389`) physical (`0.51%` [`2/389`] covalent overlap; `100.00%` steric clash-free $d_{\min} \ge 0.5\text{ Å}$; median $d_{\min} = 2.135\text{ Å}$).
- **Stoichiometry and Multiplicity**: `100.00%` exact reduced formula; `99.49%` (`387/389`) exact unit-cell $Z_{\text{mult}}$.
- **3D Structure Matching**: `95.12%` (`370/389`) `StructureMatcher` match rate; official matched `rms_dist = 0.1899` (median `0.2065`, P90 `0.3477`); matched Cartesian RMSD `= 0.7431 Å` (`17.03% <= 0.10 Å`, `27.03% <= 0.25 Å`, `33.51% <= 0.50 Å`); additional non-leaderboard diagnostic penalized `rms_dist = 0.2294`.
- **Generated-POSCAR Lattice MAEs**: `a = 0.00889 Å` (`4dp = 0.0089`, median `0.0000 Å`, `<= 0.01 Å = 90.75%`, `<= 0.05 Å = 99.23%`), `b = 0.01396 Å` (median `0.0000 Å`), `c = 0.6120 Å` (median `0.4571 Å`), `alpha = 0.0000°`, `beta = 0.0000°`, `gamma = 0.4319°` (median `0.0000°`).

---

## 5. Hardware, Runtime, Memory, Disk, and Verification Checksums

### 5.1 Verified Environment and Measured Runtimes (352 Official Test Images)
- **Software**: `Python 3.12.11`, `torch==2.4.0`, `numpy==1.26.4`, `scipy==1.16.2`, `scikit-learn==1.7.2`, `pandas==2.3.3`, `Pillow==11.3.0`, `ase==3.26.0`, `jarvis-tools==2025.5.30`, `pymatgen==2025.10.7`, `pyarrow==21.0.0` (pinned in [requirements-generative.txt](../../requirements-generative.txt)).
- **Host Hardware**: `Intel(R) Xeon(R) Gold 6154 CPU @ 3.00GHz` (`72` vCPUs, `377 GiB` RAM) + `NVIDIA Quadro P2200` (`5 GiB` VRAM, native FP32), Linux `x86_64`.
- **GPU Inference Runtime (`352` test images, `24` CPU workers + CUDA GPU)**: **`193.06 s`** end-to-end (`13.74 s` bundle load + `72.55 s` Stage-1 10-fold Factor-1 v3 and $\Phi_{\text{cell}}$ + `24.88 s` Stage-2 10-fold ODE `3,520` draws + `81.88 s` Stage-3 `FIXED-CELL REFINED` and `Poscar.from_string` extraction).
- **Pure-CPU Inference Runtime (`352` test images, `24` CPU workers, `--device cpu`)**: **`246.88 s`** end-to-end (`13.24 s` bundle load + `74.29 s` Stage-1 + `76.00 s` Stage-2 CPU ODE + `83.35 s` Stage-3 refinement). Across CPU vs. GPU runs, all five in-plane lattice archives (`stem_a`, `stem_b`, `stem_alpha`, `stem_beta`, `stem_gamma`) match with `max_abs_diff = 0.0` and identical SHA256; `stem_c` has mean difference `0.0053 Å` due to float32 ODE GEMM rounding.
- **Memory and Disk Footprint**:
  - Frozen compressed bundle (`condcrystalflow_v2_bundle.pkl.gz`): `558.22 MiB` (`585,334,131` bytes, `SHA256 = f9c0ca613e69cdd076424142d20f98778ca5f49385bc34978fdd8f2437943792`).
  - GPU VRAM: `< 250 MiB` FP32 during both training and inference.
  - Host RAM: `~2.5 GiB` single-worker inference; `~18–24 GiB` with `24` parallel CPU workers.
  - Disk: `~1.2 GiB` for clean inference checkout (bundle + extracted test PNGs); `~4 GiB` for isolated full training reproduction from scratch.
- **Full 10-Fold Training Wall Time**: `~16.6 min` for 30-worker 3-bag 10-fold Factor-1 v3 + `~2.5 h` for 10-fold GPU `CondCrystalFlowV2Net` (`180` epochs/fold) + `~1.4 min` bundle packing.

### 5.2 Frozen 7-Archive Test Bundle Checksums (`352` rows each, `0.000000` POSCAR-to-Scalar Discrepancy)

| Archive (`contributions/iitr_physics_condcrystalflow/` & `submissions/generative/`) | Bytes | Inner CSV SHA256 | Outer ZIP SHA256 |
|---|---:|---|---|
| `AI-AtomGen-stem-c2db-test-rmse.csv.zip` | `40,742` | `3b070555e34278e1bebf0f26be38f3780e4f5b4e5f37cc70d9f4b5f0d489efd8` | `364f3c0be858229deb47db4a78ba620865af4a037c80ee4d5665ead957d09670` |
| `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` | `5,359` | `d8b673ab1439254117a60e91d718670aa4361356e63462ab37dc0b1e441d7c7e` | `b2d23b6882d2b1ac956c66016cb1434c29c9caa7b4507431ee25e18cfeee8735` |
| `AI-AtomGen-stem_b-c2db-test-mae.csv.zip` | `5,599` | `9a85752d3db012e82433e3cffb95ee7efb1ca4fa2cb38a3fd7d36c768aeeaed5` | `2d0a8a0311f0c87c2875da2d07b1ad26ace4e73e2b2a952d210770bb8a12cfa9` |
| `AI-AtomGen-stem_c-c2db-test-mae.csv.zip` | `5,852` | `c04a414ec98d0f459fe35e71dd40e38b0e101ad88528ba12b273e895bc2f251f` | `4aca1561d92e9762513d478382605a4ff5f6f01ec103b343d861e85ca493b27b` |
| `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip` | `4,680` | `db07d33216658abf4f8ff152f81bf8293ea07b1969406923872d16f7a4965f78` | `28f6a94d80adcb25803fe34f869517684b308f8d514f840e59ed5409ade9826e` |
| `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip` | `4,678` | `db07d33216658abf4f8ff152f81bf8293ea07b1969406923872d16f7a4965f78` | `954bb0dac0193b35ba24aafd916bccc2746dba95e4a116bd12875d86b5f711c4` |
| `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip` | `4,793` | `47ab7fbd98a0220107578024aa6dd38ad5e46f170d7fd5141b5e4c5129194a40` | `cf9e3da0a9b2a15d2b96ac3af68cf1e14710e320ae8e8d842bf641745bae94b0` |

---

## 6. Known Limitations

1. **Primitive-Cell Reduction Ambiguity under `StructureMatcher(primitive_cell=True)`**: Although unit-cell multiplicity $Z_{\text{mult}}$ is exact on `99.24%` (`rep_folds`), `99.35%` (`group_folds`), and `99.49%` (`audit_ids`) of structures, `55%–58%` of remaining `StructureMatcher` misses (`62/112` on `rep_folds`, `66/116` on `group_folds`, `11/19` on `audit_ids`) have the exact unit-cell $Z_{\text{mult}}$ but differ in primitive-cell atom count because small symmetry-breaking distortions cause `pymatgen` to reduce one side to a smaller primitive cell.
2. **`c`-Axis Vacuum Padding Drift in Fixed-Cell Refinement**: Enabling `update_c_vacuum=True` in `structure_refiner.py` resets cell height $c$ using a fixed nominal vacuum padding heuristic rather than Factor-1 v3's learned crystal-specific $c_{\text{vac}}$ regressor (`MAE = 0.28 Å`), increasing `c` MAE from `~0.46 Å` (raw) to `~0.58 Å` (refined).
3. **Finite 10-Fold GPU Flow-Training Budget**: Each of the 10 `CondCrystalFlowV2Net` folds was trained for `180` epochs at `batch_size = 64` (`6,300` AdamW steps, final OT-CFM loss `0.190–0.204`) to fit all 10 folds within a single 2.5-hour GPU run. For comparison, the single-fold Phase G1 run at `20,700` steps converged to loss `0.129` and matched `rms_dist = 0.1456`, indicating that longer flow training with EMA weights remains a clear avenue for lower coordinate RMSD.
4. **Simulated-Renderer Specificity**: The HAADF-STEM forward model, `0.05 Å/px` calibration, `Surface([0, 0, 1])` orientation convention, and $Z^{1.7}$ intensity scaling are specific to the AtomGPT/JARVIS C2DB simulated STEM benchmark and would require recalibration for experimental electron micrographs.

---

## 7. Attribution and Upstream References

- **Dataset**: `knc6/microscopygpt-c2db-stem` (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`), derived from the Computational 2D Materials Database (C2DB).
- **JARVIS-Leaderboard**: `https://github.com/atomgptlab/jarvis_leaderboard` (`develop` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`).
- **AtomGPT**: `https://github.com/atomgptlab/atomgpt` (`40fb1bdf0037997e5cd35cdb4bb1d2b43fd88b8d`).
- **JARVIS-Tools**: `https://github.com/usnistgov/jarvis` (`3b0c9d0f0c15759135de857dbc93e010db01eb29`).
- **BrezelSTEM**: `https://github.com/OHANAN1/mic-hackathon_brezelstem` (`da14c52b9129819ad6b830b7e4a4fffcf4068e77`).
- **Hackathon 2.8**: `https://github.com/zyzou8/hackathon_2.8` (`aeca676bd8cad61a7613e0e958acfabe8d5f3c45`).
