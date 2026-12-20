# 3D C2DB Slab Statistics and Canonical Generative Representation (`dev_train`, $n = 2,766$)

## 1. Scope and Split-History Protocol

All statistics, archetype classifications, and precomputed target tensors in `src/generative/crystal_repr/` are computed exclusively on `dev_train_ids` ($n = 2,766$ from `data/splits/splits_v1.json`). Zero records from `audit_ids` ($n = 389$) and zero records from the official `test` split ($n = 352$) were read or accessed. Per the repository split-history protocol, both `audit_ids` and `test` were previously evaluated once for scalar lattice-$a$ prediction in `v1.0.2`, so neither split is treated as untouched in subsequent reporting, and `test` targets remain strictly off-limits during generative model development. All frozen `v1.0.2` files remain unmodified.

---

## 2. Empirical 3D Structure Laws on `dev_train` ($n = 2,766$)

### 2.1 Cell Multiplicity $Z_{\text{mult}}$ and Atom-Count Support

Across all $2,766$ `dev_train` records, the supplied prompt formula is already in reduced form (`prompt_gcd = 1` on $2,766 / 2,766$ records), and the unit-cell multiplicity $Z_{\text{mult}} = N_{\text{atoms}} / N_{\text{reduced}}$ takes only three discrete values:

| $Z_{\text{mult}}$ | Count | Fraction | Atom Count Range $N_{\text{atoms}}$ | Median $A_{2\text{D}} / A_{\text{cov,red}}$ | Median $A_{2\text{D}} / N_{\text{atoms}}$ ($\text{\AA}^2$) |
| --- | ---: | ---: | :---: | ---: | ---: |
| $1$ | $1,383$ | $50.00\%$ | $2\text{--}9$ | $0.654$ | $3.337$ |
| $2$ | $1,348$ | $48.73\%$ | $2\text{--}12$ | $1.359$ | $3.481$ |
| $4$ | $35$ | $1.27\%$ | $12$ | $2.579$ | $3.546$ |

- **Bounded sequence length**: $N_{\text{atoms}} \in [2, 12]$ across all $2,766$ `dev_train` structures ($N=3$: $912$; $N=4$: $612$; $N=6$: $424$; $N=8$: $263$; $N=5$: $147$; $N=7$: $120$; $N=9$: $82$; $N=12$: $80$; $N=10$: $72$; $N=2$: $38$; $N=11$: $16$).
- **Stoichiometry-conditioned multiplicity**: several stoichiometry families exhibit deterministic multiplicity on `dev_train`, including `AB3` ($198 / 198$ at $Z_{\text{mult}}=2$), `ABC3` ($72 / 72$ at $Z_{\text{mult}}=2$), `AB2C2` ($118 / 118$ at $Z_{\text{mult}}=1$), `AB2C2D2` ($47 / 47$ at $Z_{\text{mult}}=1$), `A2B2C2D3` ($40 / 40$ at $Z_{\text{mult}}=1$), `A2B3C4` ($37 / 37$ at $Z_{\text{mult}}=1$), and `A2B3` ($28 / 28$ at $Z_{\text{mult}}=1$), whereas `AB2` ($745 / 129 / 12$), `ABC` ($167 / 295 / 20$), and `AB` ($31 / 607 / 0$) span multiple values of $Z_{\text{mult}} \in \{1, 2, 4\}$ separated by the 2D cell-area-to-covalent-area ratio $A_{2\text{D}} / (Z_{\text{mult}} A_{\text{cov,red}}) \approx 0.66$.

### 2.2 Lattice Angles ($\alpha, \beta, \gamma$)

- **Exact out-of-plane orthogonality**: $\alpha = 90.0^\circ$ and $\beta = 90.0^\circ$ hold on **$2,766 / 2,766$ ($100.00\%$)** of `dev_train` records. Consequently, the $\mathbf{c}$ lattice vector is strictly parallel to the Cartesian $z$-axis ($\mathbf{c} = [0, 0, c]$) and orthogonal to the in-plane basis $(\mathbf{a}, \mathbf{b})$.
- **Integer-valued $\gamma$ in released captions**: $\gamma$ is an exact integer on $2,766 / 2,766$ training captions due to integer truncation during AtomGPT dataset export (`90°`: $1,150$; `120°`: $1,007$; `119°`: $541$ from `int(119.9999...)`; `60°`: $18$; `118°`: $13$; `116°`: $13$; other oblique angles `59°–117°`: $24$).

### 2.3 Vacuum-Padding Law and Vertical Slab Centering

Unwrapping the vertical fractional coordinates $w_i \in [0, 1)$ across the largest periodic gap confirms that $0 / 2,766$ slabs wrap across the $w = 0/1$ periodic boundary:

| Quantity | Min | P05 | P25 | Median (P50) | P75 | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Out-of-plane length $c$ ($\text{\AA}$) | $15.000$ | $16.593$ | $18.100$ | $18.655$ | $19.660$ | $22.250$ | $28.160$ |
| Physical slab thickness $h_{\text{slab}} = \max z - \min z$ ($\text{\AA}$) | $0.000$ | $1.215$ | $3.031$ | $3.638$ | $5.158$ | $7.467$ | $13.292$ |
| Vacuum padding $v_{\text{vac}} = c - h_{\text{slab}}$ ($\text{\AA}$) | $11.505$ | $13.821$ | $14.818$ | **$15.000$** | $15.215$ | $16.166$ | $19.260$ |
| Unwrapped mean vertical center $\bar{w}$ | $0.4533$ | $0.5000$ | $0.5000$ | **$0.5000$** | $0.5000$ | $0.5002$ | $0.8111$ |
| Minimum 3D interatomic distance $d_{\min}$ ($\text{\AA}$) | $0.961$ | $1.389$ | $1.976$ | $2.407$ | $2.625$ | $2.845$ | $3.860$ |

- **Decoupled $c$-axis parameterization**: C2DB slabs are constructed with $7.5\text{ \AA}$ vacuum on each side ($v_{\text{vac}} \approx 15.00\text{ \AA}$, mean $15.004 \pm 0.691\text{ \AA}$). The zero-parameter physical relation $\hat{c} = h_{\text{slab}}(\{\Delta z_i\}) + 15.00\text{ \AA}$ achieves $0.4225\text{ \AA}$ MAE and $0.1987\text{ \AA}$ median AE on `dev_train`; predicting the zero-mean residual $\delta v_{\text{vac}} = c - h_{\text{slab}} - 15.00\text{ \AA}$ allows the generative model to capture post-relaxation cell thickness adjustments while keeping physical buckling $\Delta z_i = (w_i - \bar{w}) c$ independent of vacuum height.
- **Vertical chemical stratification**: across all $14,077$ atoms in `dev_train`, $\Delta z_i \in [-6.646, +6.646]\text{ \AA}$ ($\sigma = 1.738\text{ \AA}$), with coordinating anions (`H, B, C, N, O, F, P, S, Cl, As, Se, Br, Te, I`) occupying outer sublayers ($\mathbb{E}[|\Delta z|] = 1.744\text{ \AA}$) and metal cations concentrated near the central core plane ($\mathbb{E}[|\Delta z|] = 0.696\text{ \AA}$).

### 2.4 3D Stacking and Buckling Archetypes (`dev_train`)

| 3D Slab Archetype | Count | Fraction | Typical Sublayer Structure |
| --- | ---: | ---: | --- |
| Hexagonal thick multilayer ($\ge 4$ sublayers) | $659$ | $23.83\%$ | `InSe` / `Bi2Te3` / `Ti3C2T2` MXene / `AB2C2` slabs |
| Tetragonal `P4/nmm` or square multilayer ($\gamma = 90^\circ, a = b$) | $470$ | $16.99\%$ | `PbFCl` / `ZrSiS` / `FeSe` buckled 3--5 sublayer sheets |
| Oblique or general centered/distorted 3D slab | $450$ | $16.27\%$ | Monoclinic/triclinic buckled sheets (`AB3`, `ABC3`, `HgH2S2`) |
| Orthorhombic / monoclinic-$90^\circ$ buckled (`Pmmn` / `Pnma`, $a \neq b$) | $442$ | $15.98\%$ | `FeOCl` (`ABC`) and `GeS` (`AB`) n-glide / screw-axis sheets |
| `1H` trigonal-prismatic `AB2` ($Z_{\text{mult}}=1$, eclipsed anions) | $261$ | $9.44\%$ | 3-sublayer `2H-MoS2` monolayer motif |
| `1T` octahedral `AB2` ($Z_{\text{mult}}=1$, staggered anions) | $248$ | $8.97\%$ | 3-sublayer `1T-PtS2` / `CdI2` monolayer motif |
| `1T'` or Peierls-distorted `AB2` supercell ($Z_{\text{mult}} \in \{2, 4\}$) | $112$ | $4.05\%$ | Dimerized `WTe2` / `IrTe2` (`Ir4Te8`) buckled chains |
| Flat 1-layer planar sheet ($h_{\text{slab}} < 0.15\text{ \AA}$) | $98$ | $3.54\%$ | `h-BN` / planar honeycomb & flat square sheets |
| Hexagonal buckled bilayer ($2$ sublayers) | $26$ | $0.94\%$ | Silicene / germanene / Group-III--V buckled honeycombs |

---

## 3. Canonical Codec and Alignment API (`src/generative/crystal_repr/canonical_crystal.py`)

1. **Reversible `CanonicalCrystal` & JARVIS `Poscar` Serialization**:
   - `encode_train_record(record)` / `from_raw_structure(...)` maps any 3D slab into `CanonicalCrystal(composition, z_mult, a, b, c, gamma, species, u, v, delta_z_A, alpha=90.0, beta=90.0, w_center)`.
   - `from_generative_outputs(composition, z_mult, a, b, gamma, u, v, delta_z_A, c=None, vac_residual_A=0.0)` constructs a self-consistent 3D crystal directly from neural generator outputs and exposes `to_poscar_string()`, `to_csv_poscar_string()` (`\n`-escaped single-line string matching `jarvis_leaderboard/rebuild.py`), and `to_atomgen_7_outputs()` (`stem`, `stem_a`, `stem_b`, `stem_c`, `stem_alpha`, `stem_beta`, `stem_gamma`).
   - Verified across all $2,766$ `dev_train` structures through `jarvis.io.vasp.inputs.Poscar.from_string`: $2,766 / 2,766$ parse cleanly with maximum lattice length round-trip discrepancy $6.0 \times 10^{-6}\text{ \AA}$, maximum angle discrepancy $1.0 \times 10^{-4\,\circ}$, and maximum 3D coordinate round-trip RMSD $3.68 \times 10^{-6}\text{ \AA}$.
2. **2D Origin-Gauge and $z$-Polarity Canonicalization (`canonicalize_slab_coordinates`)**:
   - `origin_mode="haadf_peak"` anchors $(u, v) = (0, 0)$ at the atomic column maximizing Gaussian-broadened ($\sigma = 0.40\text{ \AA}$) projected $Z^{1.7}$ intensity, aligning the coordinate target frame with the peak-anchored $32 \times 32$ fractional STEM conditioning tensor $\Phi_{\text{cell}}(0, 0)$.
   - `fix_z_polarity=True` resolves the top-down STEM $z \mapsto -z$ mirror ambiguity deterministically (enforcing $\sum_i Z_i \Delta z_i > 0$ on polar/Janus slabs and $\Delta z > 0$ on the leading off-plane canonical atom slot for centrosymmetric slabs), preventing $+\Delta z / -\Delta z$ target cancellation during conditional flow-matching training.
   - Species token slots are ordered deterministically by `(-Z, symbol)` so heavy STEM-visible scatterers always occupy leading sequence positions.
3. **Species-Preserving Periodic Hungarian OT & Evaluation (`species_hungarian_align`, `periodic_hungarian_coordinate_loss`)**:
   - Solves exact per-species `linear_sum_assignment` under the 3D metric $\|\Delta \mathbf{r}_{2\text{D}}(\delta u, \delta v)\|^2 + (\delta \Delta z)^2$ on $\mathbb{T}^2 \times \mathbb{R}$, returning non-crossing minimum-image torus velocities `delta_uv_torus` $\in [-0.5, 0.5)^2$ and `delta_dz_A` for Riemannian Flow Matching, as well as translation- and reflection-invariant 3D RMSD for validation.
4. **Precomputed `dev_train` Tensor Dataset**:
   - Saved at `src/generative/crystal_repr/outputs/dev_train_canonical_crystals.pkl` (`by_id` dictionary + padded `N_max = 12` arrays `uv_canon`, `delta_z_canon_A`, `atomic_numbers`, `covalent_radii_A`, `is_anion`, `atom_mask`, `z_mult`, `z_mult_class`, `abc_angles`, `h_slab_A`, `vac_residual_A`, `poscar_csv_strings`), with summary statistics in `notes/generative/crystallography/dev_train_3d_stats.json`.
