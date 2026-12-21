# Pure-Analytical Crystallography, Proper `SO(3)` Registration, and Periodic-Table Chemistry Priors

**Module:** [`src/neural_gen/crystallography/symmetry_and_chemistry.py`](../../src/neural_gen/crystallography/symmetry_and_chemistry.py)  
**Package Export:** [`src/neural_gen/crystallography/__init__.py`](../../src/neural_gen/crystallography/__init__.py)  
**Evaluation Partition:** `dev_train_ids` (`n = 2,766` from `data/splits/splits_v1.json`; `0` `audit_ids`, `0` `test` records accessed)

---

## 1. Audit of Existing Crystallographic Representations and `dev_train_aligned_phi_v2_so3.pkl`

### 1.1 Separation of Sound First-Principles Crystallography from Excluded Components
A direct code audit of `src/generative/crystal_repr/` identified which mathematical representations are strictly analytical versus which components violate the pure-neural eligibility rule (`"Template retrieval and GBDT-based pipelines are not eligible"`):

- **Retained and Re-implemented Cleanly (`0` `src.generative` imports)**:
  - Reversible 3D `[001]` slab parameterization $(a, b, c, 90^\circ, 90^\circ, \gamma, \{(s_i, u_i, v_i, \Delta z_i)\}_{i=1}^N)$ with vacuum-gap unwrapping (`unwrap_periodic_slab_w`), zero-mean vertical buckling $\Delta z_i = (w_{i,\text{unwrapped}} - \bar{w}) c$, canonical $(-Z, \text{symbol})$ species slot ordering, and 9-image oblique periodic Hungarian / optimal-transport alignment (`species_hungarian_align`, `species_periodic_ot_coupling`).
  - First-principles periodic-table constants ($Z = 1\dots 92$: IUPAC period, group, $s/p/d/f$ orbital block, Cordero single-bond covalent radii, Shannon 6-coordinate $s$-block ionic radii, Pauling electronegativities, and Zintl-Klemm oxidation donation vs. closed-shell octet demand).
- **Completely Excluded (`0` references or transitive imports in `src/neural_gen/crystallography/**`)**:
  - All fold-fitted training coordinate medoid banks, discrete lookup templates, and stoichiometry-bucket residual tables (`modes_by_bucket`, `modes_by_stoich_z`, `bucket_l1_resid`).
  - All gradient-boosted decision trees exported into NumPy traversal matrices and all empirical stoichiometry multiplicity lookup sets.

### 1.2 Purity and Chirality Audit of `src/generative/model/outputs/dev_train_aligned_phi_v2_so3.pkl`
Recursive object-graph inspection and `pymatgen` `StructureMatcher` comparison against raw `TrainRecord` ground truth across all `n = 2,766` entries of `dev_train_aligned_phi_v2_so3.pkl` confirmed:

1. **100% Pure Ground-Truth + Analytical `Phi_cell` Content**:
   - Contains exclusively Python builtins (`dict`, `list`, `str`, `int`, `float`, `bool`) and `numpy.ndarray` tensors (`['a', 'alpha', 'b', 'best_hyp_err', 'best_hyp_id', 'beta', 'c', 'c_vac', 'composition', 'dz', 'gamma', 'id', 'is_low_signal', 'peak_tokens', 'phi_align_score', 'phi_cell', 'so3_det_2d', 'species', 'uv', 'z_mult']`).
   - Exact key match to `dev_train_ids` (`2,766 / 2,766`, `0` `audit_ids`, `0` `test` records), **zero** prototype-bank objects, **zero** tree/GBDT models, and **zero** Factor-1 or OOF predictions.
   - Matches raw ground truth on **`2,766 / 2,766` (`100.00%`)** under official `pymatgen` `StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10.0)` (`max_rms = 5.92e-8`), confirming that offline pure-neural flow training on `dev_train_aligned_phi_v2_so3.pkl` uses 100% pure ground-truth targets and analytical `Phi_cell` conditioning.
2. **In-Memory Machine-Epsilon Proper-`SO(3)` Upgrade (`build_aligned_dev_dataset_so3`)**:
   - Auditing `dev_train_aligned_phi_v2_so3.pkl` under strict proper-`SO(3)` chirality (`det_3D == +1` without improper inversion) and strict `StructureMatcher(ltol=0.01, stol=0.01, angle_tol=0.1)` revealed a minor legacy two-step artifact: because `dev_train_aligned_phi_v2.pkl` originally applied `fix_z_polarity=True` prior to 2D alignment and used `uv @ T.T` instead of `uv @ T` on asymmetric unimodular shears, `26 / 57` chiral slabs had inverted $\Delta z$ polarity (`2,726 / 2,766` proper-`SO(3)` match at $\le 0.02\text{ \AA}$) and `15 / 2,766` oblique cells had slight metric-transpose coordinate shear.
   - Calling `build_aligned_dev_dataset_so3(train_records, so3_cache)` re-registers raw `TrainRecord` fractional coordinates directly to `phi_cell` via `from_raw_structure_so3` in **`13.01 s` (`4.70 ms/crystal`)** across all `2,766` structures, achieving **`2,766 / 2,766` (`100.00%`) exact proper-`SO(3)` equivalence (`max_proper_rmsd = 1.21e-15 Å`)** while raising mean $Z^{1.7}$-weighted `Phi_cell[1]` alignment from `0.8661` to `0.8672`.

---

## 2. Periodic-Table Elemental Feature Tensor (`encode_species_chemistry`)

`encode_species_chemistry(composition, z_mult)` deterministically maps any chemical formula and unit-cell multiplicity $Z_{\text{mult}} \ge 1$ into canonical $(-Z, \text{symbol})$ species slots (`N = Z_mult * N_reduced`), per-atom feature tensors `atom_features` of shape `(N, 24)`, per-unique-element Set-Transformer tokens `unique_element_features` of shape `(U, 24)`, and per-formula descriptors `formula_features` of shape `(24,)`:

- **First-Principles Per-Atom Channels (`ATOM_CHEM_FEATURE_NAMES`, `D = 24`)**:
  - Scattering & nuclear charge: `z_norm` ($Z/86$), `log_z_norm` ($\ln(1+Z)/\ln 87$), `z17_rel_max` ($Z_i^{1.7} / \max_j Z_j^{1.7}$), `z17_mass_frac` ($Z_i^{1.7} / \sum_j Z_j^{1.7}$).
  - Periodic coordinates: `period_norm` ($\text{period}/7 \in [1/7, 1]$), `group_norm` ($\text{group}/18 \in [1/18, 1]$), one-hot orbital blocks `is_s_block`, `is_p_block`, `is_d_block`, `is_f_block`.
  - Atomic & ionic steric radii: Cordero covalent radius `rcov_cordero_A`, Shannon 6-coordinate $s$-block ionic steric radius `rion_shannon_A`, compressibility ratio `rion_over_rcov`.
  - Electronegativity & Zintl-Klemm valence balance: Pauling `pauling_chi`, formula-centered `chi_minus_mean`, `valence_e_norm`, `max_ox_donation_norm`, `octet_anion_demand_norm`, `is_polyanion_dimer_species`, `zintl_valence_deficit_per_atom`, `stoich_frac`.
  - Analytical sublayer depth priors: `sublayer_shell_rank_norm` ($\in [0, 1]$ across 5 tiers from core interstitials to monovalent van der Waals caps), `expected_rel_depth`, and `expected_abs_dz_A`.
- **Empirical Verification on `dev_train_ids` (`n = 2,766`)**:
  - Finite and element-order-invariant (`"S4Mo2" == "MoS2"`) across all `92` elements ($Z = 1\dots 92$) and all `61` unique elements present in `dev_train`.
  - Pairwise vertical sublayer depth ordering (`|dz_i| > |dz_j|` vs. `expected_rel_depth`) achieves **`91.89%` concordance** across `n = 988` buckled $\ge 3$-element `dev_train` slabs (`h_slab > 0.5 Å`), using only periodic-table electronegativity, orbital block, monovalent octet demand, and covalent radii.

---

## 3. Analytical Pairwise Distance Bounds & Zintl-Klemm Dimer Tables (`compute_analytical_pair_tables`)

`compute_analytical_pair_tables(composition, species)` constructs `(N, N)` physical distance matrices and `(N, N, 8)` neural edge-conditioning tensors (`pair_features`) strictly from periodic-table constants:

1. **Heteropolar Polarity-Shortened Covalent Bond Sums**:
   - Cation-anion and polar-covalent pairs receive continuous Schomaker-Stevenson / Pauling bond targets:
     $$d_{\text{eq}}(i, j) = (r_{\text{cov}, i} + r_{\text{cov}, j}) \cdot \operatorname{clip}\!\left(0.98 - 0.025\,|\chi_i - \chi_j|,\; 0.88,\; 0.99\right)$$
   - Evaluated across all nearest-neighbor heteropolar bonds in `dev_train`, this zero-parameter analytical formula achieves **`0.1453 Å` MAE (`0.1153 Å` median AE)**.
2. **Zintl-Klemm Polyanion Covalent-Dimer Detection (`detect_zintl_klemm_dimers`)**:
   - Compares maximum cation electron donation $Q_{\text{cat,max}}$ (accounting for $6s^2$ inert-pair $\text{Pb}^{2+}$, $d^8$ square-planar $\text{Pd}^{2+}$, and $d^6$ $\text{Fe/Ru/Os/Ir}^{3+}$ limits) against closed-shell octet anion demand $Q_{\text{an,octet}} = \sum (8 - V_a)$.
   - Automatically exempts electron-deficient polychalcogenides/peroxides ($\text{S}_2^{2-}, \text{Se}_2^{2-}, \text{Te}_2^{2-}, \text{O}_2^{n-}$), pernitrides/dicarbides/diborides ($\text{N-N}, \text{C-C}, \text{B-B}$), and covalent hypodiphosphate centers ($[\text{P}_2\text{X}_6]^{4-}, [\text{As}_2\text{X}_6]^{4-}$) from like-charge Pauling repulsion and assigns homopolar single-bond targets $u_{\text{dimer}}(r_{\text{cov},i} + r_{\text{cov},j})$, achieving **`188 / 196` (`95.92%`) recall** on true covalent homopolar nonmetal bonds ($d_{3\text{D}} < 1.03\,(r_{\text{cov},i} + r_{\text{cov},j})$) across `dev_train` (`100%` on $\text{B-B}, \text{C-C}, \text{N-N}, \text{O-O}, \text{P-P}, \text{As-As}$) without a single memorized formula string.
3. **Shannon `s`-Block Ionic Steric Floors**:
   - Replaces neutral metallic bcc Cordero radii on closed-shell alkali and alkaline-earth cations ($\text{Li}^+\dots\text{Cs}^+$, $\text{Be}^{2+}\dots\text{Ba}^{2+}$) in heteropolar compounds with Shannon 6-coordinate ionic steric radii.
   - Across the `110` $s$-block heteropolar slabs in `dev_train`, false cation-cation Pauling like-charge clashes ($d_{3\text{D}} < 0.90\,(r_i + r_j)$) drop from **`14 / 110` (`12.73%`)** under naive Cordero radii to **`0 / 110` (`0.00%`)** under Shannon ionic steric floors.

---

## 4. Proper `SO(3)` Target Registration (`align_gt_crystal_so3`)

- `lattice_2d_proper_isometries(a, b, gamma_deg)` enumerates all unimodular integer matrices $\mathbf{T} \in \mathrm{GL}_2(\mathbb{Z})$ ($|\det \mathbf{T}| = 1$) preserving the 2D metric tensor $\mathbf{G} = \mathbf{L}_{2\text{D}} \mathbf{L}_{2\text{D}}^\top$ under row-vector fractional transformation $\mathbf{u}' = (\mathbf{u}\mathbf{T}) \bmod 1$ ($\mathbf{T}\mathbf{G}\mathbf{T}^\top = \mathbf{G}$).
- Whenever $\det(\mathbf{T}) = -1$, `align_gt_crystal_so3` negates $\Delta z \mapsto -\Delta z$ so the 3D operator $\operatorname{diag}(\mathbf{T}, \det \mathbf{T})$ satisfies $\det_{3\text{D}} = +1 \in \mathrm{SO}(3)$, preserving 3D chirality across all `57` chiral slabs in `dev_train` (`470 / 2,766` slabs use a proper $\det(\mathbf{T}) = -1$ rotation+flip to align with `Phi_cell[1]`).

---

## 5. Template-Free Analytical Base Sampler (`sample_analytical_column_and_symmetry_base`)

`build_analytical_column_and_symmetry_anchors` and `sample_analytical_column_and_symmetry_base` generate initial ODE $t = 0$ positions $(u_0, v_0, \Delta z_0)$ using **zero retrieved training structures**:

1. **Deconvolved `PeakToken2D` $Z^{1.7}$ Mass Conservation**: visible atoms ($Z_i^{1.7} / Z_{\max}^{1.7} \ge 0.14$) are assigned greedily to deconvolved HAADF-STEM column peaks by minimizing residual column-mass squared error, naturally handling both single-atom heavy peaks and eclipsed lighter-chalcogen double columns ($2 Z_{\text{Se}}^{1.7} > Z_{\text{Mo}}^{1.7}$).
2. **`32x32` Periodic Torus Voronoi Hollow Sites**: low-visibility light elements ($Z_i^{1.7} / Z_{\max}^{1.7} < 0.14$, such as $\text{H, Li, B, C, N, O, F}$ in heavy hosts) and low-signal frames are placed at maximum-clearance periodic Voronoi hollow sites on the `32x32` fractional torus under the exact oblique 2D metric $\mathbf{L}_{2\text{D}}(a, b, \gamma)$.
3. **Electronegativity-Polarized Buckling & Mathematical 2D Plane-Group Orbits**: assigns co-columnar opposing $\pm \Delta z$ signs and electronegativity-polarized sublattice buckling across three pure mathematical orbit operators:
   - `"identity"`: full-cell $Z^{1.7}$ column + `32x32` Voronoi placement,
   - `"centering_hh"`: exact 2D centering orbit $(\mathbf{u} + (\tfrac{1}{2}, \tfrac{1}{2}), +\Delta z)$ on $N/2$ asymmetric-unit generators (`max_centering_err = 4.54e-7 Å`),
   - `"glide_hh"`: exact 3D glide-reflection orbit $(\mathbf{u} + (\tfrac{1}{2}, \tfrac{1}{2}), -\Delta z)$ on $N/2$ asymmetric-unit generators (`max_glide_err = 4.54e-7 Å`), weighted analytically by the `(1/2, 1/2)` torus autocorrelation of `Phi_cell[1]`.
4. **Quantitative `dev_train` ($t = 0$) Benchmark (`n = 2,755` visual frames)**:
   - In-plane 2D periodic Hungarian MAE to `SO(3)`-aligned GT drops from **`1.3526 Å`** (uniform torus baseline) to **`0.7746 Å`** (`"identity"` $Z^{1.7}$ + `32x32` Voronoi anchor) and **`0.4871 Å`** (best of the 3 mathematical orbit anchors).
   - Full 3D species-OT RMSD to GT drops from **`2.0243 Å`** (uniform baseline) to **`1.2606 Å`** (best-of-6 stochastic draws from `sample_analytical_column_and_symmetry_base`).

---

## 6. Self-Consistent 7-Archive VASP5 / JARVIS Serializer

- `serialize_crystal_to_poscar` writes contiguous species-grouped VASP5 `direct` POSCAR strings at 10-decimal lattice and fractional coordinate precision with sanitized comma-free headers and positive cell determinant ($\det \mathbf{L} > 0$).
- `extract_poscar_6_scalars` and `serialize_crystal_to_7_outputs` extract `stem_{a,b,c,alpha,beta,gamma}` **directly via `jarvis.io.vasp.inputs.Poscar.from_string(poscar).atoms.lattice`**, eliminating the `~1e-6` rounding mismatch caused by 5-decimal lattice matrix truncation on $120^\circ$ hexagonal cells.
- Round-trip verification across all **`2,766` `dev_train` crystals (`16,596` scalar checks)** and all **`7` `.csv.zip` archives** generated by `write_atomgen_7_archives` (parsed back via `pandas.read_csv` and `Poscar.from_string`) confirmed:
  - **`0.0000000000` maximum POSCAR-to-scalar discrepancy** across both dictionary outputs and zipped CSV archives (`id,prediction` two-column format).

---

## 7. Rectangular `a != b` (`gamma = 90°`) Transformation Audit & `rect_ab_swap` Identifiability

Tracing `Spacegroup3D(atoms_orig).conventional_standard_structure -> Surface([0, 0, 1])` across all `544` visual top-view rectangular (`gamma = 90°`, `|a - b| > 0.03 Å`) crystals in `dev_train` (and the `24` `rep_folds` `rect_ab_swap` OOF errors totaling `23.70 Å` = `+0.00857 Å` global `a` MAE) establishes the exact origin of rectangular `(a, b) <-> (b, a)` permutations:

1. **Exact `Spacegroup3D.conventional_standard_structure` Axis-Sorting Laws (`Surface([0,0,1])` uses identity basis `L_row = a_conv, L_col = b_conv`)**:
   - **Orthorhombic (`#16..#74`, `n = 337`: `Pmmn` `n=284`, `Pmm2/P2mm/Pm2m` `n=38`, `Pm2_1n` `n=8`, `Pmna/Pman` `n=3`)**: enforces Setyawan-Curtarolo sorting $a_{\text{conv}} < b_{\text{conv}} < c_{\text{conv}}$, so **`s_a_row < s_b_col` (`L_row = min, L_col = max`) holds `100%` of the time**. Consequently, `310 / 337` (`92.0%`, where $a_{\text{orig}} > b_{\text{orig}}$, e.g. `278 / 284` `FeOCl`-type `Pmmn`) render as **SWAPPED (`a_orig = L_col`)**, whereas `19 / 337` ($a_{\text{orig}} < b_{\text{orig}}$) render as **UNSWAPPED (`a_orig = L_row`)**.
   - **Primitive Monoclinic with In-Plane Unique Axis (`#3..#11, #13..#14`, `n = 156`: `P2_1/m` `n=73`, `Pm` `n=33`, `P2/m` `n=21`, `P2_1/c` `n=25`, `P2_1` `n=4`)**: when $\alpha = \beta = \gamma = 90^\circ$, `conventional_standard_structure` sorts $(L_{\min}, L_{\max}, c)$ and then multiplies by `op = [[0,1,0],[1,0,0],[0,0,-1]]` (`international_monoclinic=True`), so **`s_a_row > s_b_col` (`L_row = max, L_col = min`) holds `100%` of the time** — **inverting the meaning of `align_va_row_cos`**! Thus `126 / 156` ($a_{\text{orig}} < b_{\text{orig}}$, e.g. `1T'` `P2_1/m` and `CuSe2`-type `P2_1/b` unique-$a$) render as **SWAPPED (`a_orig = L_col = min`)**, while `28 / 156` ($a_{\text{orig}} > b_{\text{orig}}$, e.g. `17 / 17` monoclinic `AB3` chains and `5 / 5` `P2_1/a` unique-$b$ pentagonal `AB2`) render as **UNSWAPPED (`a_orig = L_row = max`)**.
   - **`C2/m` (`#12`) and Triclinic `P-1`/`P1` (`#1..#2`, `n = 49`)**: Minkowski LLL reduction orders $L_{\text{row}} = \min(a_{\text{orig}}, b_{\text{orig}})$ without the monoclinic `op` flip, so $a_{\text{orig}} < b_{\text{orig}}$ (`21 / 22` in `C2/m` & `P-1`, e.g. `ReCl2`, `GeSe2`, `NiS2F`) renders **UNSWAPPED (`a_orig = L_row = min`)**.

2. **Identifiable vs. Irreducible Decomposition of `23.70 Å` (`24` `rep_folds` `rect_ab_swap` Errors)**:
   - **Strictly Identifiable via Pure Analytical Image + Periodic-Table Observables (`16–18 / 24` errors = `16.93–17.99 Å` / `23.70 Å`, `71.4%–75.9%` of swap budget = `-0.0061 to -0.0065 Å` global `a` MAE)**:
     * **`AB3 (Z=2)` quasi-1D `MX3` chains (`43 / 43 = 100.0%` have $a_{\text{orig}} = \max(L_{\text{row}}, L_{\text{col}})$)**: chain mirror/$2_1$ axis always lies along $b_{\text{orig}} = v$ (`pg_err_mirror_v ≈ 0 << pg_err_mirror_u`, `v3_ax_odd_ext_v ≈ 0 << v3_ax_odd_ext_u`). Accounts for `RuSe3 (3.61 Å) + NiSe3 (1.69 Å) + PbSe3 (1.22 Å) = 6.52 Å`.
     * **`ABC2 (Z=2)` octahedral chains (`24 / 24 = 100.0%` have $a_{\text{orig}} = \min(L_{\text{row}}, L_{\text{col}})$)** with mirror along $a_{\text{orig}} = u$ (`pg_err_mirror_u < pg_err_mirror_v`). Accounts for `NiS2F (1.54 Å) + MnHS2 (1.49 Å) = 3.03 Å`.
     * **`AB2 (Z=2)` with `s_a_row < s_b_col` (`17 / 17 = 100.0%` `C2/m` & `P-1` LLL have $a_{\text{orig}} = \min = s_{a,\text{row}}$)**. Accounts for `ReCl2 (1.55 Å) + GeSe2 (1.16 Å) = 2.71 Å`.
     * **Majority-setting `Pmmn` `ABC` (`261 / 268` $a > b$), `P2_1/b` `AB2` (`80 / 85` $a < b$), `AB` (`GeS`/`VTe` $a > b$), and `AB3C8` (`31 / 32` $a > b$ with `v3_ax_odd_ext_u ≈ 0.79 >> v3_ax_odd_ext_v ≈ 0.03`)**: `BiSBr (1.40 Å) + ZrTi3Te8 (1.03 Å) + VTe (0.27 Å) + CuSe2 (0.19 Å) = 2.89 Å`.
     * **Broken-`Pmmn` monoclinic/`P1` Group-1 alkali `ABC` (`3 / 3` `LiOF, LiSF, NaSF` have $a < b$ and $\max(\text{mir}_u, \text{mir}_v) > 0.23$ or $\text{odd\_ext} > 0.68$)** (`1.06 Å`) and Period-4 Group-12 `ZnX2` pentagonal `P2_1/a` (`3 / 3` `ZnS2, ZnSe2, ZnTe2` have $a > b$, `1.06 Å`).
   - **Irreducible Arbitrary C2DB Axis-Naming Conventions (`6–8 / 24` errors = `5.71–6.54 Å`, `~0.0021–0.0024 Å` global floor)**:
     * Isostructural `Pmmn`/`Pmna` homologs with 2D-symmetric `{(0,0), (0.5,0.5), (0.5,0), (0,0.5)}` projections (`mir_u = mir_v = gld_u = gld_v = 0.000`) stored in opposite settings across homologs: `GeSeI` ($a < b$, `1.55 Å`) vs. `GeSeBr/GeSI` ($a > b$); `P` ($a > b$, `1.32 Å`) vs. `As/Sb` ($a < b$, `0.56 Å`); `AgSeI` ($a < b$, `1.04 Å`) vs. `AgSeBr/AuSeI` ($a > b$); `Cr3Te8Mo` (`0.93 Å`, lone `1/32` `AB3C8` with $2a_{1\text{T}}$ on $b$); `HgSeI/HgSeBr` (`0.83 Å`) vs. `HgSI/HgSeCl` ($a > b$); `SbTe2` (`0.20 Å`) vs. `SbSe2` ($a < b$).
   - Exposed via `extract_analytical_rect_axis_observables(...)` in `symmetry_and_chemistry.py`; a simple 5-fold OOF linear logistic check on these pure analytical observables cuts total swap error across all `543` rectangular pairs from `23.70 -> 11.85 Å` on `rep_folds` (`-50.0%`) and `28.05 -> 11.65 Å` on formula-disjoint `group_folds` (`-58.5%`).

---

## 8. Automated Pure-Neural Eligibility Verification

Executed against the repository compliance scanner:

```bash
/home/ayush/envs/mlip_arena/bin/python src/neural_gen/compliance/verify_neural_eligibility.py \
  --code-paths src/neural_gen/crystallography --strict-prose
```

- `overall_neural_eligibility_passed`: **`true`**
- `code_scan_passed`: **`true`** (`0` import violations, `0` symbol violations, `0` distillation/bundle violations, `0` test-target violations, `0` inference purity violations, `0` prose hygiene hits across all transitive files).
