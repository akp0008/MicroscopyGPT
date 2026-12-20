# Phase G1 Conditional 3D Crystal Generation Architecture (`CondCrystalFlow`) and OOF Baseline

## 1. Scientific Formulation and Honest Split-History Protocol

### 1.1 Split-Exposure Disclosure
All Phase G1 model design, training, feature selection, and out-of-fold evaluation are performed strictly on `dev_train_ids` (`n = 2,766`, `rep_folds` and `group_folds` in `data/splits/splits_v1.json`) with zero access to official test targets (`knc6/microscopygpt-c2db-stem` test captions/assistant messages or `c2db_stem*.json.zip["test"]`).

In accordance with `notes/generative/verifier/split_history_and_protocol.md`:
- Scalar lattice parameter `a` on both `audit_ids` (`n = 389`) and official `test` (`n = 352`) was evaluated once post-freeze during the earlier `v1.0.2` scalar study (`master` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`). Neither partition is described as untouched in this generative research, and official test targets are strictly quarantined throughout generative development.
- No `v1.0.2` scalar-`a` model bundle (`phase3_model_bundle.pkl`) is loaded or bolted onto the generative pipeline. All seven `AtomGen` targets (the 3D POSCAR for `AI-AtomGen-stem-c2db-test-rmse` and all six lattice scalars `a, b, c, alpha, beta, gamma`) are extracted self-consistently from the generated 3D crystal structure.

### 1.2 Probabilistic Generative Factorization
Given a simulated HAADF-STEM micrograph $I \in \{0, \dots, 255\}^{256 \times 256}$ and reduced chemical formula $C$, a full 3D C2DB crystal structure is parameterized in its canonical representation as:
$$\mathcal{S} = \Big(Z_{\text{mult}},\; \mathbf{L} = (a, b, c, 90^\circ, 90^\circ, \gamma),\; \{(s_i, u_i, v_i, \Delta z_i)\}_{i=1}^{N}\Big)$$
where:
- $Z_{\text{mult}} \in \{1, 2, 4\}$ is the unit-cell formula multiplicity ($N = Z_{\text{mult}} \cdot N_{\text{red}} \le 12$ across all `2,766` `dev_train` structures; species multiset $\{s_i\}_{i=1}^N$ is deterministically determined by $(C, Z_{\text{mult}})$, ordered by descending atomic number $Z_i$).
- $(u_i, v_i) \in \mathbb{T}^2 = [0, 1)^2$ are periodic 2D fractional coordinates anchored in the unit cell.
- $\Delta z_i \in \mathbb{R}$ (zero-mean, $\sum_{i=1}^N \Delta z_i = 0$) are physical out-of-plane buckling displacements in Ångströms, decoupling 3D monolayer thickness $z_{\text{span}} = \max_i \Delta z_i - \min_i \Delta z_i$ from the C2DB vacuum padding $c_{\text{vac}} = c - z_{\text{span}}$ (median `15.000 Å` across `dev_train`). The generated cell height is reconstructed self-consistently as $c = z_{\text{span}} + c_{\text{vac}}$ with vertical fractional coordinates $w_i = 0.5 + (\Delta z_i - \bar{\Delta z}_{\text{mid}}) / c$.

We factorize the conditional generative model into two learned probability distributions coupled with forward-physics likelihood guidance:
$$p_\theta(\mathcal{S} \mid I, C) = \underbrace{p_\theta(H_m, Z_{\text{mult}}, c_{\text{vac}} \mid I, C)}_{\text{Factor 1: Cell, Multiplicity \& Vacuum}} \cdot \underbrace{p_\theta\!\Big(\{(u_i, v_i, \Delta z_i)\}_{i=1}^N \;\Big|\; \Phi_{\text{cell}}^{(m)}, \{Z_i\}_{i=1}^N, \mathbf{L}_m, Z_{\text{mult}}\Big)}_{\text{Factor 2: CondCrystalFlow on }\mathbb{T}^{2N} \times \mathbb{R}^N}$$

---

## 2. Factor 1 — Conditional 2D Cell, Multiplicity, and Vacuum Model (`src/generative/model/lattice_zmult_model.py`)

1. **Candidate 2D Cell Space**: Reuses `src/generative/conditioning/cell_field.py` (`propose_2d_lattice_hypotheses`, strictly leak-free `(I, C)`) producing `11.15` ranked 2D target-cell hypotheses $H_m = (a_m, b_m, \gamma_m, \mathbf{v}_{a,\text{px}}, \mathbf{v}_{b,\text{px}}, M_m)$ per image (`99.57%` simultaneous joint `(a, b, gamma)` recall within `0.10 Å` across all `2,766` `dev_train` records; `99.85%` on top-view 2D frames).
2. **Physics-Grounded Feature Coupling**:
   - Empirically on `dev_train`, the normalized 2D atomic packing fraction $(A / Z_{\text{mult}}) / A_{\text{cov,red}}$ is tightly concentrated around `~0.665` across all multiplicities (`Z_mult = 1`: `0.654`; `Z_mult = 2`: `0.680`; `Z_mult = 4`: `0.645`), separating multiplicities and rejecting spurious sublattice/supercell hypotheses.
   - Each hypothesis $H_m$ is represented by its cell geometry, `(row, col)` axis alignment, physical packing errors across $Z \in \{1, 2, 4\}$ subject to the hard physical bound $Z \cdot N_{\text{red}} \le 12$, mechanism indicators, `top1_peaks` column counts vs. visible species counts, composition physics, and read-only motif symmetry descriptors (excluding `v1.0.2` scalar-`a` rule outputs).
3. **Conditional Distribution & Multi-Hypothesis Sampling**:
   - Two regularized `HistGradientBoostingClassifier` models plus a continuous negative log-error regressor produce calibrated per-image logits $p_\theta(H_m \mid I, C)$.
   - A masked `HistGradientBoostingClassifier` predicts $p_\theta(Z_{\text{mult}} \in \{1, 2, 4\} \mid H_m, I, C)$, and an L1 `HistGradientBoostingRegressor` predicts $c_{\text{vac}}$.
   - Low-signal blank frames (`is_low_signal == True`) fall back to a fold-strict composition-conditioned `(a, b, gamma, Z_mult, c_vac)` generator.
   - At inference time, the top-$K_{\text{cell}}$ (default `K_cell = 3`) joint `(H_m, Z_mult, c_vac)` proposals with log-probabilities $\log p_\theta(H_m, Z_{\text{mult}} \mid I, C)$ are passed to Factor 2 and forward-STEM likelihood selection.

---

## 3. Factor 2 — `CondCrystalFlow`: Conditional Riemannian Flow-Matching Transformer on $\mathbb{T}^{2N} \times \mathbb{R}^N$

### 3.1 Training-Time Image-to-Crystal Gauge Alignment
For every training crystal in `dev_train`, `compute_cell_conditioning_field` folds the STEM micrograph onto the periodic fractional torus $[0, 1)^2$ with the brightest deconvolved $Z^{1.7}$ peak anchored at $(u, v) = (0, 0)$. To eliminate arbitrary periodic origin shifts and discrete Bravais sign flips between the C2DB caption coordinate frame and the folded STEM tensor $\Phi_{\text{cell}}$ during training, each training crystal's ground-truth $(u_i, v_i)$ is aligned strictly inside the training loader to $\Phi_{\text{cell}}[1]$ (deconvolved $Z^{1.7}$ density) via periodic 2D cross-correlation over symmetry-preserving lattice orientations and origin shifts $(t_u, t_v) \in [0, 1)^2$ (exact crystal-invariant gauge alignment).

### 3.2 Species-Grouped Periodic Optimal-Transport Flow Matching (OT-CFM)
Given target canonical coordinates $x^{(1)} = (\mathbf{u}^{(1)}, \mathbf{v}^{(1)}, \tilde{\mathbf{z}}^{(1)})$ with $\tilde{z}_i = \Delta z_i / \sigma_z$ ($\sigma_z = 2.0\text{ Å}$):
1. Draw base noise $u_i^{(0)}, v_i^{(0)} \sim \operatorname{Uniform}([0, 1)^2)$ and zero-mean $\tilde{z}_i^{(0)} \sim \mathcal{N}(0, 1)$.
2. Within each identical chemical species group $s$, solve exact linear sum assignment (`scipy.optimize.linear_sum_assignment`) minimizing exact 9-shift oblique periodic 2D squared distance plus $0.25(\tilde{z}^{(1)} - \tilde{z}^{(0)})^2$, preventing crossing trajectories among identical atoms.
3. Construct the geodesic interpolant on $\mathbb{T}^{2N} \times \mathbb{R}^N$ at $t \sim \operatorname{Uniform}(0, 1)$:
   $$\delta u_i = \operatorname{wrap}(u_i^{(1)} - u_i^{(0)}), \quad \delta v_i = \operatorname{wrap}(v_i^{(1)} - v_i^{(0)}), \quad \delta \tilde{z}_i = \tilde{z}_i^{(1)} - \tilde{z}_i^{(0)}$$
   $$x^{(t)} = \big((u_i^{(0)} + t\,\delta u_i) \bmod 1,\; (v_i^{(0)} + t\,\delta v_i) \bmod 1,\; \tilde{z}_i^{(0)} + t\,\delta \tilde{z}_i\big)$$
4. Regress the learned velocity field $v_\theta(x^{(t)}, t, \Phi_{\text{cell}}, \{Z_i\}, \mathbf{L})$ toward $(\delta u_i, \delta v_i, \delta \tilde{z}_i)$ with metric-scaled $(a, b)$ weighting so Ångström coordinate accuracy is balanced across small (`~3 Å`) and large (`~9 Å`) unit cells.

### 3.3 Dual-Backend Neural Architecture
Both backends share identical physics conditioning and Heun (RK2) geodesic ODE integration on $\mathbb{T}^{2N} \times \mathbb{R}^N$:

| Component | PyTorch GPU Backend (`crystal_flow_torch.py`) | Pure-NumPy CPU Backend (`crystal_flow_numpy.py`) |
|---|---|---|
| **STEM Field Conditioning** | Circular-padded 2D ResNet (`5 -> 24 -> 64 -> 128`) emitting high-res `32x32` `F_hi` for periodic bilinear sampling + `8x8 = 64` Fourier-tagged image tokens | Periodic bilinear 5-point cardinal stencil on `Phi_cell (5, 32, 32)` (25 local value/gradient/Laplacian channels) + `8x8 = 64` pooled periodic Fourier image tokens |
| **Atom Node Features** | 14 HAADF $Z^{1.7}$ & chemical features + $K=4$ periodic Fourier $(u, v)$ + $\tilde{z}$ + 8 Gaussian RBFs + local bilinear `Phi_cell` & `F_hi` | 14 HAADF $Z^{1.7}$ & chemical features + $K=4$ periodic Fourier $(u, v)$ + $\tilde{z}$ + 8 Gaussian RBFs + 25 local stencil channels + time/cell context |
| **Pairwise 3D/2D Periodic Edges** | Exact 9-shift oblique minimum-image geometry (`13` dims: $\Delta u, \Delta v, \Delta x, \Delta y, \Delta z, d_{2\text{D}}, d_{3\text{D}}$, covalent bond ratios $d_{2\text{D}}/(r_i+r_j)$ & $d_{3\text{D}}/(r_i+r_j)$, required 3D buckling $\sqrt{\max(0, (r_i+r_j)^2 - d_{2\text{D}}^2)}$, steric clash, same-species) | Identical exact 9-shift oblique minimum-image geometry (`13` dims) |
| **Transformer Stack** | `4` layers, `d_model = 128`, `4` heads, `d_ff = 384`: edge-biased atom self-attention + atom-to-64-token image cross-attention + AdaLN FFN | `3` layers, `d_model = 128`, `d_ff = 256`: BLAS-factored edge-biased atom self-attention + atom-to-64-token image cross-attention + residual SiLU FFN (analytical gradients verified to `max_abs_err = 6.7e-9` in float64) |
| **Output Head** | Zero-mean $\Delta z$ projected velocity `(v_u, v_v, v_z)` | Zero-mean $\Delta z$ projected velocity `(v_u, v_v, v_z)` |
| **Parameter Count** | **`1,951,155`** (`7.80 MB` native FP32) | **`646,701`** (`2.59 MB` float32) |
| **Compute & Memory Footprint** | `< 250 MiB` FP32 VRAM on `Quadro P2200` (`3.73 GiB` free, `>14x` headroom); `~30–60 s/fold` (native FP32, zero `bf16`/FlashAttn dependency) | `100%` in-sandbox `/usr/bin/python3.8` CPU (`~1.5–3.5 s/epoch` at `B = 64` with `OPENBLAS_NUM_THREADS=4`; `< 150 MB` RAM) |

---

## 4. Multi-Candidate Sampling, Forward-STEM Guidance, and Self-Consistent Output Extraction

At inference time for any validation crystal $(I, C)$:
1. Factor 1 proposes the top $K_{\text{cell}}$ (e.g. `2–3`) joint cell/multiplicity hypotheses $(H_m, Z_{\text{mult}}, c_{\text{vac}})$ with log-probabilities $\log p_\theta(H_m, Z_{\text{mult}} \mid I, C)$.
2. For each proposal, `compute_cell_conditioning_field` computes $\Phi_{\text{cell}}^{(m)}$ (`~2.5 ms`), and `CondCrystalFlow` integrates $K_{\text{struct}}$ (e.g. `4–6`) independent trajectories from $t = 0 \to 1$ via Heun (RK2) ODE integration (`24–30` steps) with gentle steric projection for any overlapping pair $d_{ij} < 0.65(r_{\text{cov}, i} + r_{\text{cov}, j})$.
3. All $K_{\text{cell}} \times K_{\text{struct}}$ complete 3D crystal candidates are passed to `src/generative/refinement/structure_refiner.py` to:
   - Render exact forward STEM images using the **generated atomic species' actual $Z_i^{1.7}$ weights** via `Surface([0, 0, 1]) + STEMConv`,
   - Score forward-STEM image reconstruction residual + 3D covalent bond-length and Pauling steric energy + Factor-1 cell prior log-probability,
   - Continuously refine the top candidate's `(a, b, gamma, u_i, v_i, Delta_z_i, c)`, and
   - Emit the final `rebuild.py`-compatible 3D POSCAR string and self-consistent lattice parameters `(a, b, c, alpha, beta, gamma)`.

---

## 5. Phase G1 Out-of-Fold Baseline Results (`rep_folds` Fold 0, `n = 556`, Strictly OOF)

Trained strictly on Fold-0 training split (`n_train = 2,210`; `2,197` visual aligned crystals for `CondCrystalFlowNet`) on `NVIDIA Quadro P2200` (native FP32, `1,951,155` parameters, `300` epochs, final OT-CFM loss `0.12935`, `932.4 s` GPU training + `24.2 s` Factor-1 fit; checkpoint `src/generative/model/outputs/g1_rep_folds_fold0_torch_ckpt.pkl`, `21.4 MB`).

Evaluated strictly out-of-fold on all `556` Fold-0 validation crystals (`n_flow_samples = 6` for top-1 cell, `top_k_cells = 3` when top-1 joint probability `< 0.85`, `top_m_refine = 3`, `refine_lattice = False`, `prior_weight = 6.0`; batched GPU generation `91.3 s` for `5,424` 3D crystal candidates + 32-core forward-STEM and 3D covalent refinement `80.4 s`). All metrics below are from `src/generative/evaluation/evaluate_structures.py` using official `pymatgen.analysis.structure_matcher.StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` (`src/generative/model/outputs/g1_rep_folds_fold0_torch_eval.json`).

### 5.1 End-to-End Generative Ablation (`RAW CondCrystalFlow` vs. `REFINED CondCrystalFlow + STEM`)

| Metric (`rep_folds` Fold 0, `n = 556`, official `pymatgen`) | `RAW CondCrystalFlow` (1 flow draw, unrefined) | `REFINED CondCrystalFlow + STEM` (`6` draws + 3D STEM/bond L-BFGS-B) | Delta (Refinement Effect) |
|---|---:|---:|---:|
| **POSCAR Parseable (`rebuild.py`-safe)** | `100.00%` (`556/556`) | **`100.00%`** (`556/556`) | `0` crashes |
| **Positive Cell Volume** | `100.00%` (`556/556`) | **`100.00%`** (`556/556`) | `0` failures |
| **Steric Valid (`d_min >= 0.5 Å`)** | `100.00%` (`556/556`) | **`100.00%`** (`556/556`) | `0` clashes |
| **Covalent Overlap Rate (`< 0.70*(r_i+r_j)`)** | `41.55%` (`231/556`) | **`2.70%`** (`15/556`) | **`-38.85%` (`15.4x` reduction)** |
| **Median `d_min` / Min Covalent Ratio** | `1.884 Å` / `0.726` | **`2.197 Å` / `0.861`** | Physical bond lengths restored |
| **Exact Reduced Formula** | `100.00%` (`556/556`) | **`100.00%`** (`556/556`) | Exact by construction |
| **Exact Atom Count (`Z_mult`)** | `97.66%` (`543/556`) | **`97.66%`** (`543/556`) | `543/556` exact |
| **`StructureMatcher` Match Rate** | `94.78%` (`527/556`) | **`95.14%`** (`529/556`) | **`+0.36%` (`+2` crystals)** |
| **Official Matched `rms_dist` (`4dp`)** | `0.1983` (`0.790 Å`) | **`0.1456`** (`0.575 Å`) | **`-26.6%` (`-0.0527`)** |
| **Penalized `rms_dist` (`miss = 1.0`)** | `0.2401` | **`0.1871`** | **`-22.1%` (`-0.0530`)** |
| **Generated-POSCAR `a` MAE (`4dp`)** | **`0.0488 Å`** (`med = 0.0031 Å`) | `0.0572 Å` (`med = 0.0031 Å`) | `1` edge-on switch (`SnCl2`, `+4.84 Å`) |
| **Generated-POSCAR `a` `<= 0.01 / <= 0.05 / <= 0.10 Å`** | `92.3% / 97.5% / 97.7%` | **`92.6% / 97.5% / 97.5%`** | `515/556` within `<= 0.01 Å` |
| **Generated-POSCAR `b` MAE (`4dp`)** | `0.0599 Å` (`med = 0.0031 Å`) | **`0.0598 Å`** (`med = 0.0031 Å`) | Improved |
| **Generated-POSCAR `c` MAE (`4dp`)** | **`0.4698 Å`** (`med = 0.267 Å`) | `0.5282 Å` (`med = 0.313 Å`) | Coupled vacuum update |
| **Generated-POSCAR `alpha`, `beta` MAE** | **`0.0000°`**, **`0.0000°`** | **`0.0000°`**, **`0.0000°`** | Exact |
| **Generated-POSCAR `gamma` MAE (`4dp`)** | **`0.6423°`** (`med = 0.000°`) | **`0.6423°`** (`med = 0.000°`) | Exact median |

*(Ablation note: Enabling free lattice refinement `refine_lattice=True` with `prior_weight=4.0` yielded `94.96%` match rate and `0.1473` matched `rms_dist`, but drifted `a` `<= 0.01 Å` hit rate from `92.6%` down to `82.7%` and `a` MAE to `0.0596 Å`; locking the sub-pixel B-spline `(a, b, gamma)` cell from `cell_field.py` via `refine_lattice=False` improved both `rms_dist` (`0.1473 -> 0.1456`) and match rate (`94.96% -> 95.14%`) while preserving `92.6%` `<= 0.01 Å` precision on `a`.)*

### 5.2 Unmatched Structure Breakdown (`REFINED`, `27 / 556 = 4.86%` Unmatched)
- `missing_or_unparseable`: **`0`** (`0.0%`)
- `wrong_reduced_composition`: **`0`** (`0.0%`)
- `lattice_mismatch_ltol_angletol`: **`0`** (`0.0%`)
- `wrong_primitive_atom_count_zmult`: **`17`** (`3.06%` of total, `63.0%` of all misses) — dominated by `2x2` Peierls/supercell vs. `1x` primitive ambiguity (`P2Si6`, `Br4Se4Zr4`, `Br4Se4Ti4`, blank `Hf4I4S4`).
- `coordinate_or_site_mismatch_stol`: **`10`** (`1.80%` of total, `37.0%` of misses).

### 5.3 Primary Error Bottlenecks and Phase G2 Roadmap
1. **Joint Cell & Supercell Selector Upgrade (`Factor 1`)**: `12` outlier cell/supercell misses (`SnCl2` edge-on switch `+4.89 Å`, `P2Si6`/`Br4Se4Zr4`/`Br4Se4Ti4` `2x2` supercells `+3.5–3.8 Å`, blank `Hf4I4S4` `+3.46 Å`, `4` orthorhombic `a` vs. `b` swaps `+0.98–1.54 Å`) account for `>82%` of total generated-POSCAR `a` error and `63%` of all `StructureMatcher` misses. Adding Dual-View scoring + dedicated blank/edge-on and `2x2` supercell features + forbidding `edge_on_stripe_b_vis` secondary jumps on top-view cells directly targets generated-POSCAR `a` MAE `-> ~0.010–0.018 Å` and match rate `-> >98%`.
2. **Coordinate & 3D Buckling Precision (`Factor 2` + Guidance)**: Adding direct cross-attention to subpixel `PeakToken2D` column tokens (`0.0045 Å` median visible-atom accuracy), local `3x3` periodic torus stencil sampling of `Phi_cell`, Pauling sublayer-shell atom embeddings, a differentiable 3D heteropolar pairwise bond-length and steric auxiliary loss for $t > 0.65$, and physics-guided ODE refinement (`compute_physics_guidance_gradient`) directly targets `StructureMatcher` matched `rms_dist` `< 0.10` and `c` MAE `< 0.35 Å`.
3. **Full 5-Fold `rep_folds` & `group_folds` Validation**: Scale the upgraded Phase G2 pipeline across all `5 rep_folds` and `5 group_folds` (`n = 2,766` full OOF) prior to any final test freeze.

### 5.4 Saved Phase G1 Artifacts (Owned Paths Only)
- Code: `src/generative/model/{__init__,physics_features,alignment,lattice_zmult_model,crystal_flow_torch,crystal_flow_numpy,pipeline}.py`, `scripts/generative/run_g1_baseline.py`
- Fold-0 Predictions for Independent Verification:
  - Refined (primary): `src/generative/model/outputs/g1_rep_folds_fold0_torch_refined.jsonl` (`556` records)
  - Raw unrefined flow (ablation): `src/generative/model/outputs/g1_rep_folds_fold0_torch_raw.jsonl` (`556` records)
  - Full paired predictions & metrics: `src/generative/model/outputs/g1_rep_folds_fold0_torch_predictions.json`, `src/generative/model/outputs/g1_rep_folds_fold0_torch_eval.json`
  - Fold-0 GPU checkpoint: `src/generative/model/outputs/g1_rep_folds_fold0_torch_ckpt.pkl` (`21.4 MB`)

