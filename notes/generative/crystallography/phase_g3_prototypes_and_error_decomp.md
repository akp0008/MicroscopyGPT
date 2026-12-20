# Full-Structure Evaluation Conventions, 8-Way Structural Error Decomposition, and Wyckoff Prototype Mode Bank (`dev_train`, $n = 2,766$)

## 1. Scope and Data Partition

All counterfactual analyses and prototype-bank evaluations reported here use the `dev_train_ids` partition ($n = 2,766$ from `data/splits/splits_v1.json`).

## 2. Analysis of External Full-Structure Implementations (`external/`)

Inspection of the training, evaluation, and packaging source code in `external/hackathon_2.8` (Qwen3-VL-8B wide LoRA and few-shot baselines) and `external/mic-hackathon_brezelstem` (Qwen2-VL-2B-Instruct with autocorrelation lattice hints) establishes five structural properties governing `jarvis_leaderboard/rebuild.py` `AtomGen` evaluation (`StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3, primitive_cell=True, scale=True, attempt_supercell=False)`):

1. **Discrete Wyckoff Fractional Coordinate Quantization**:
   Both implementations train and predict directly in the AtomGPT 2-decimal structure-text representation (`a b c` to 2 decimals, integer `alpha beta gamma`, and `El u v w` fractional coordinates rounded to 2 decimals, e.g., `0.00, 0.25, 0.33, 0.50, 0.67, 0.75`). Converting these discrete high-symmetry Wyckoff coordinates via `Lattice.from_parameters(a, b, c, alpha, beta, gamma)` into single-line `\n`-escaped VASP `Poscar` strings preserves sublattice centering and avoids cross-mode coordinate averaging (`matched_rms_dist = 0.0593` in `hackathon_2.8` and `0.096` in `brezelstem`, despite in-plane lattice `a` MAE of `0.15-0.18 A`).
2. **Sensitivity of `primitive_cell=True` to Sublattice Centering Jitter**:
   Because `attempt_supercell=False` and `primitive_cell=True` are active in `rebuild.py`, any ground-truth C2DB conventional cell carrying a non-primitive lattice-centering translation ($\mathbf{t} \in \{(1/2, 1/2, 0), (1/2, 0, 0), (0, 1/2, 0)\}$) is reduced to a smaller primitive atom count $N_{\text{prim}} < N_{\text{cell}}$. If a continuous generator breaks that centering translation beyond the primitive-reduction tolerance, the predicted cell retains $N_{\text{cell}}$ atoms and fails as unmatched (`wrong_primitive_atom_count`), even when `Z_mult` and `(a, b, c, gamma)` match.
3. **Coupling of Out-of-Plane `c` Error into `rms_dist` via `scale=True`**:
   `StructureMatcher(scale=True)` rescales both primitive cells isotropically by $(V_{\text{avg}} / V)^{1/3}$ before computing `rms_dist`, and maps vertical coordinates through $w_i = 0.5 + \Delta z_i / c$. Systematic inflation of slab thickness $h_{\text{slab}}$ or vacuum height $c$ therefore affects both normalized `rms_dist` and `stem_c` MAE (`0.303 A` in `hackathon_2.8` vs. `0.581 A` in `CondCrystalFlowV2`).
4. **C2DB Fixed-`c` DFT Relaxation Convention**:
   Across C2DB, initial prototype slabs were constructed with $15.00\text{ A}$ vacuum ($c = h_{\text{init}} + 15.00\text{ A}$) prior to DFT coordinate/in-plane relaxation. Ionic alkali/alkaline-earth halides (`CsF2`, `CsBr`, `BaCl`, `SrF`) that flatten vertically ($h_{\text{slab}} \to 0\text{--}1.2\text{ A}$) during fixed-$c$ relaxation retain $v_{\text{vac}} = c - h_{\text{slab}} \approx 18.3\text{--}19.3\text{ A}$, whereas vertically buckled covalent dimers (`SbF`, `TeOs`, $h_{\text{slab}} \to 6.1\text{--}7.4\text{ A}$) retain $v_{\text{vac}} \approx 11.5\text{--}12.5\text{ A}$. Consequently, $v_{\text{vac}} - 15.00\text{ A}$ scales directly with the relaxation thickness shift $\Delta h = h_{\text{expected}}(r_{\text{cov}}, \text{stoich}) - h_{\text{slab}}$.
5. **7-Archive Self-Consistency**:
   Both repositories extract `AI-AtomGen-stem-c2db-test-rmse.csv.zip` and the six scalar archives `stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip` from the same parsed prediction record (`alpha = beta = 90.0`).

## 3. 8-Way Counterfactual Structural Error Decomposition of `CondCrystalFlowV2` (`dev_train`, $n = 2,766$)

Using `g2_rep_folds_all_raw.jsonl` and `g2_rep_folds_all_fixed_refined.jsonl` evaluated against all $2,766$ `dev_train` ground-truth structures under the primitive-Niggli sandbox `StructureMatcher` (`symprec_cart = 0.012 A`, which provides a strict lower bound on `pymatgen` `StructureMatcher` match coverage and isolates centering breaks), we evaluated single-component and combined counterfactual interventions:

| Variant / Counterfactual Intervention | Matched / 2,766 | Match Rate | Mean Norm `rms_dist` | Median Norm `rms_dist` | Mean Cart RMSD ($\text{\AA}$) | Covalent Overlap Rate | `c` MAE ($\text{\AA}$) | Unmatched: `stol` / `prim_count` / `ltol` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v2` Raw (`1` ODE draw, unrefined) | $2,446$ | $88.43\%$ | $0.2165$ | $0.2145$ | $0.8594$ | $51.45\%$ | $0.4622$ | $225$ / $92$ / $3$ |
| `v2` Fixed-Cell Refined (baseline) | $2,447$ | $88.47\%$ | $0.1737$ | $0.1929$ | $0.6847$ | $1.01\%$ | $0.5808$ | $224$ / $92$ / $3$ |
| (1) `CF1`: Replace in-plane `(u, v)` with GT | $2,614$ | $94.51\%$ | $0.0734$ | $0.0616$ | $0.2906$ | $7.12\%$ | $0.5808$ | $57$ / $92$ / $3$ |
| (2) `CF2`: Replace normalized `Delta_z` profile | $2,543$ | $91.94\%$ | $0.1684$ | $0.1874$ | $0.6657$ | $43.75\%$ | $0.5808$ | $128$ / $92$ / $3$ |
| (3) `CF3`: Replace slab thickness scale $h_{\text{slab}}$ | $2,447$ | $88.47\%$ | $0.1655$ | $0.1865$ | $0.6495$ | $27.58\%$ | $0.2927$ | $226$ / $90$ / $3$ |
| (2+3) `CF23`: Replace full `Delta_z` (shape + $h_{\text{slab}}$) | $2,546$ | $92.05\%$ | $0.1596$ | $0.1834$ | $0.6265$ | $53.18\%$ | $0.2927$ | $127$ / $90$ / $3$ |
| (4) `CF4`: Replace vacuum padding $v_{\text{vac}}$ with GT | $2,437$ | $88.11\%$ | $0.1700$ | $0.1884$ | $0.6697$ | $10.70\%$ | $0.5443$ | $233$ / $92$ / $4$ |
| (5) `CF5`: Optimal species permutation on pred sites | $2,422$ | $87.56\%$ | $0.1778$ | $0.1971$ | $0.7086$ | $7.77\%$ | $0.5808$ | $249$ / $92$ / $3$ |
| (6) `CF6`: Discrete top-sublayer stacking shift (no GT) | $2,578$ | $93.20\%$ | $0.1545$ | $0.1744$ | $0.6085$ | $9.94\%$ | $0.5808$ | $93$ / $92$ / $3$ |
| (7) `CF7`: Post-hoc centering projection ($\le 0.55\text{ \AA}$) | $2,451$ | $88.61\%$ | $0.1734$ | $0.1927$ | $0.6834$ | $1.01\%$ | $0.5808$ | $224$ / $88$ / $3$ |
| (1+2+3) `CF123`: Replace `(u, v)` + full `Delta_z` in `v2` cell | $2,748$ | $99.35\%$ | $0.0063$ | $0.0023$ | $0.0249$ | $0.43\%$ | $0.2927$ | $1$ / $14$ / $3$ |

### Principal Findings from the 8-Way Decomposition

1. **In-Plane `(u, v)` Multimodal Wyckoff Placement Dominates `rms_dist` (`CF1`)**:
   Replacing only `(u, v)` while retaining `v2`'s predicted `(a, b, c, gamma)` and predicted `Delta_z` reduces mean normalized `rms_dist` by $57.7\%$ (`0.1737 -> 0.0734`, median `0.0616`, Cartesian RMSD `0.6847 -> 0.2906 A`) and removes $74.6\%$ (`224 -> 57`) of `stol` coordinate misses.
2. **Discrete Stacking Polytype Shifts Account for $58.5\%$ of `stol` Unmatched Failures (`CF6`)**:
   Testing discrete fractional shifts `{(1/3, 2/3), (2/3, 1/3), (1/2, 1/2), (1/2, 0), (0, 1/2)}` of the upper sublayer (`z > 0.45 A`) on `v2`'s predicted coordinates without ground-truth coordinates recovers `+131` unmatched crystals (`224 -> 93` `stol` misses) and lowers `rms_norm_mean` to `0.1545`. Single-trajectory continuous flow without discrete polytype mode branching (`1H` vs. `1T`, eclipsed vs. staggered) frequently converges to an alternative stacking basin.
3. **Slab Thickness Inflation in L-BFGS-B Refinement Drives the `+0.12 A` `c` Drift (`CF3` vs. `CF4`)**:
   Replacing `v_vac` with ground truth (`CF4`) changes `c` MAE slightly (`0.5808 -> 0.5443 A`), whereas replacing only `h_slab` with ground truth (`CF3`) reduces `c` MAE by half (`0.5808 -> 0.2927 A`). Thus `v2`'s `0.4622 -> 0.5808 A` `c` increase arose from isotropic steric repulsion inflating `h_slab` by `~0.29 A` and adding that inflated `h_slab` onto `c_vac`.
4. **Non-Primitive Centered Cells Require Mode-Level Generation Rather Than Post-Hoc Projection (`CF7`)**:
   Among `dev_train` ground-truth slabs, $85$ carry non-primitive lattice-centering translations ($N_{\text{prim}} < N_{\text{cell}}$), and $78 / 85$ ($91.8\%$) fail primitive-cell reduction in `v2` despite exact `Z_mult` ($78$ centered-cell misses + $14$ `Z_mult` misses = $92$ `wrong_primitive_atom_count`). Post-hoc projection within $0.55\text{ A}$ (`CF7`) recovers only $4 / 78$ because unconstrained flow places the two sublattices in distinct non-centered coordination pockets $> 0.55\text{ A}$ apart. Initializing from centered Wyckoff prototype modes preserves centering from the start of generation.
5. **Proper `SO(3)` Chirality and 2D Alignment Polarity Scrambling (`CF8`)**:
   Across `dev_train`, $303 / 2,766$ ($10.95\%$) of 3D slabs are chiral under proper `SO(3)` rotations (a 2D reflection $\det(\mathbf{T}_{2\text{D}}) = -1$ without negating $\Delta z \mapsto -\Delta z$ produces an inequivalent 3D enantiomorph). Inspecting `dev_train_aligned_phi_v2.pkl` shows that keeping `dz` unflipped across 2D reflections inverted canonical $z$-polarity on $924 / 2,766$ ($33.41\%$) of centrosymmetric buckled slabs, creating bimodal $\pm \Delta z$ flow-matching targets at identical `(u, v)` columns and contributing to the $51.45\%$ raw covalent overlap rate.

## 4. C2DB Rectangular `a > b` vs. `a < b` Space-Group and `Surface([0,0,1])` Trace

Tracing `Atoms -> Spacegroup3D(symprec=0.05) -> Surface([0,0,1])` across rectangular ($\gamma = 90^\circ, |a - b| > 0.03\text{ \AA}$) `dev_train` structures and inspecting the $15$ rectangular $a \leftrightarrow b$ swaps in `v2` shows two distinct structural conventions:

- **Majority Regimes**: `P`-orthorhombic (`332` `a > b` vs. `25` `a < b`) sorts conventional axes to $s_a = \min(a, b) < s_b = \max(a, b)$ (`313` swapped where $a_{\text{orig}} = s_b$), whereas in-plane `P2_1/m` and `C2/m` monoclinic (`147` `a < b` vs. `28` `a > b`) sorts to $s_a = \max > s_b = \min$ (`135` swapped where $a_{\text{orig}} = s_b$).
- **Unswapped Subfamilies ($a_{\text{orig}} = s_a$ in $14 / 15$ Remaining `v2` Swaps)**:
  1. **Large-Cell Pentagonal / Lone-Pair Monoclinic `AB2` (`ZnS2`, `ZnSe2`, `ZnTe2`, `SbTe2`, `GaTe2`, `5/15` swaps)**: all five have $\min(s_a, s_b) \in [5.50, 6.87]\text{ \AA}$ and aspect ratio $< 1.25$ with $a_{\text{orig}} > b_{\text{orig}}$, so `P2_1/m` preserves $s_a = a_{\text{orig}}$ unswapped (contrasting with `1T'` transition-metal dichalcogenides where $\min(s_a, s_b) < 4.2\text{ \AA}$, aspect $\approx 1.73$, and $a_{\text{orig}} = s_b$).
  2. **Chain-Buckled $d^{10}$ / Lone-Pair Chalcohalides (`AgSeI`, `HgSeBr`, `HgSeI`, `GeSeI`, `4/15` swaps)**: covalent zigzag chains run along the short axis $a_{\text{orig}} < b_{\text{orig}}$, so `P`-orthorhombic preserves $s_a = a_{\text{orig}}$ unswapped (contrasting with transition-metal `FeOCl` `Pmmn` oxyhalides where $a_{\text{orig}} = s_b$).
  3. These composition- and cell-geometry indicators are computed by `extract_rectangular_convention_priors(composition, s_a_row, s_b_col)` in `wyckoff_and_prototypes_v3.py`.

## 5. Component Design and Out-of-Fold Ablation (`wyckoff_and_prototypes_v3.py`)

### 5.1 Proper `SO(3)` Chirality and Canonical Wyckoff Slot Registration
- **Target Failure Mode**: $51.45\%$ raw covalent overlap in `CondCrystalFlowV2` and $303$ chiral slabs affected by improper 2D reflection alignment.
- **Mechanism**: Applying 2D unimodular reflections $\det(\mathbf{T}_{2\text{D}}) = -1$ without negating $\Delta z \mapsto -\Delta z$ reverses 3D handedness ($\det = -1$) and inverts canonical $\pm \Delta z$ polarity across $33.41\%$ ($924 / 2,766$) of aligned training targets. For row-vector fractional coordinates $\mathbf{u}' = \mathbf{u} \mathbf{T}$, metric invariance holds when $\mathbf{T} \mathbf{G} \mathbf{T}^\top = \mathbf{G}$.
- **Implementation**: `lattice_2d_proper_isometries` and `align_crystal_to_field_so3` apply `dz -> det(T) * dz`, canonical polarity tie-breaking on achiral mirrors, and deterministic intra-species `(u, v, -dz)` slot sorting.
- **Result**: Preserves `SO(3)` handedness ($\det(\text{diag}(\mathbf{T}, s_z)) = +1$) with $0\%$ polarity inversion across symmetry-equivalent 2D orientations.

### 5.2 Anonymous-Stoichiometry Wyckoff Prototype Bank (`WyckoffPrototypeBankV3`)
- **Target Failure Mode**: `0.1737` (`0.1885` `pymatgen`) matched `rms_dist`, `131` stacking-polytype `stol` misses, and `78 / 85` centered-cell primitive-reduction misses.
- **Mechanism**: Structural templates are indexed by anonymous stoichiometry signature, unit-cell multiplicity `z_mult`, and 2D crystal system class rather than chemical formula strings, mapping atoms to crystal-chemical role slots `(count_in_reduced, sublayer_shell_tier, pauling_chi, -rcov_A)` and preserving lattice-centering vectors. For each query cell, the bank proposes `~7` 3D candidate motifs (`1H`, `1T`, `1T'`, `P4/nmm`, `Pmmn`, `Pnma`, `BiI3`, `GaSe`, `MXene`, plus equal-count role-swap variants) registered to STEM `peak_tokens`.
- **Out-of-Fold Evaluation**: `WyckoffPrototypeBankV3` was fitted on Fold-0 training partitions of `rep_folds` ($n_{\text{val}} = 556$) and formula-disjoint `group_folds` ($n_{\text{val}} = 546$) and evaluated without coordinate refinement under the sandbox `StructureMatcher`:

| Split Scheme (Out-of-Fold) | Mean Modes / Crystal | Top-1 Mode Match Rate | Top-1 Mean / Med `rms_dist` | Top-1 Overlap Rate | Top-8 Mode-Oracle Match Rate | Top-8 Oracle Mean / Med `rms_dist` | Top-8 Oracle Cart RMSD ($\text{\AA}$) |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `rep_folds` Fold 0 ($n = 556$) | $7.04$ | $96.76\%$ | $0.1146$ / $0.0728$ | $0.18\%$ | $100.00\%$ | $0.0321$ / $0.0213$ | $0.1274$ |
| `group_folds` Fold 0 ($n = 546$, unseen formulas) | $6.87$ | $95.97\%$ | $0.1127$ / $0.0726$ | $0.37\%$ | $99.82\%$ | $0.0338$ / $0.0214$ | $0.1329$ |

- **Outcome**: Unrefined Top-1 mode registration reaches $96.76\%$ sandbox match rate on `rep_folds` and $95.97\%$ on formula-disjoint `group_folds` with mean `rms_dist` $0.1127$ (median $0.0726$) and $< 0.4\%$ covalent overlap, while Top-8 candidates cover $99.82\%\text{--}100.00\%$ of structures at `0.032-0.034` `rms_dist` for forward-STEM scoring and flow bridging.

### 5.3 Dual-Head NumPy-Tree Slab-`c` Reconstructor (`PureNumpyL1VacuumReconstructor`)
- **Target Failure Mode**: `stem_c` MAE increase from `0.4622 A` (raw) to `0.5808 A` (refined).
- **Mechanism**: C2DB fixed-$c$ DFT relaxation causes $v_{\text{vac}} - 15.00\text{ A}$ to vary with $\Delta h = h_{\text{expected}}(r_{\text{cov}}, \text{stoich}) - h_{\text{slab}}$, alkali/halide ionicity, and lateral stretch. Exporting fitted L1 gradient-boosted trees into padded 2D NumPy arrays avoids `scikit-learn` version coupling across Python environments and supports $O(\text{depth})$ vectorized evaluation.
- **5-Fold OOF Comparison (`dev_train`, $n = 2,766$)**: Compared (a) fixed $15.00\text{ A}$ vacuum padding (`0.4225 A` MAE), (b) linear L1 IRLS (`0.3545 A` MAE), and (c) `PureNumpyL1VacuumReconstructor`.
- **Result**: Achieves `0.2285 A` OOF MAE (median `0.1200 A`) on `rep_folds` and `0.2299 A` OOF MAE (median `0.1200 A`) on formula-disjoint `group_folds`.
