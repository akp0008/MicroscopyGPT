# Phase G2 Geometric Conditioning — Upgraded 2D Target-Cell Hypotheses & Refreshed Torus Cache

**Module**: `src/generative/conditioning/cell_field.py`, `src/generative/conditioning/evaluate_dev_conditioning.py`  
**Branch**: `gen-atomgen` (all `v1.0.2` files under `src/geometry/` remain read-only and unmodified)

## 1. Split-History & Leak-Free Protocol

All development, calibration, and cache precomputation in this module use strictly `dev_train_ids` ($n = 2,766$) from `data/splits/splits_v1.json`. Zero `audit_ids` ($n = 389$) and zero official `test` targets ($n = 352$) are accessed. As documented in the project split-history accounting, `audit_ids` and official `test` scalar-$a$ predictions were evaluated once in `v1.0.2` and are not treated as untouched benchmarks.

At inference time, `propose_2d_lattice_hypotheses(img_uint8, composition)`, `compute_cell_conditioning_field(...)`, and `extract_generative_conditioning(img_uint8, composition)` operate exclusively on `(img_uint8, composition)` with finite numerical features (`0` `NaN` or `Inf` entries across all precomputed caches).

---

## 2. Targeted Geometric & Crystallographic Upgrades over Phase G1

Diagnosis of the `81 / 2,766` (`2.93%`) `dev_train` records that missed strict joint $(a, b, \gamma)$ $\le 0.01\text{ Å}$ recall in Phase G1 identified seven concrete geometric failure mechanisms, each resolved in `cell_field.py`:

1. **Sparse $2\times 2$-Spot 2D Square Lattices vs True 1D Edge-On Stripes (`SnCl2`, `TlCl2`, `PbCl2`, and Border-Wrapped `IrF`)**:
   - Sparse heavy-metal square crystals ($a = b \approx 4.72\text{--}4.73\text{ Å}$, e.g. `SnCl2`, `TlCl2`, `PbCl2`) project only four bright metal columns near $(81, 81), (81, 175), (175, 81), (175, 175)\text{ px}$, leaving the outer $40\text{ px}$ border strips dark along both rows and columns. Phase G1 inherited `is_edge_on_stripe = True` on these three records (producing a $9.61\text{ Å}$ 2x-harmonic candidate on `SnCl2`). `propose_2d_lattice_hypotheses` now verifies 2D periodicity along both active row and column ROIs (`z_row >= 0.80` and `z_col >= 0.80`), reclassifying them as top-view 2D square crystals ($n_{\text{top-view}} = 2,748$) and restoring full $5 \times 32 \times 32$ torus conditioning fields.
   - Conversely, border-wrapped 1D edge-on monolayer stripes situated at pixels `0` and `255` with $\ge 180\text{ px}$ contiguous central vacuum (`col_p95[38:218].max() < 44.0` or `row_p95[38:218].max() < 44.0`, e.g. `IrF`) are now detected as `is_edge_on_stripe = True` ($n_{\text{edge-on}} = 7$) and period-polished after circular centering.
2. **Joint 3-Axis $120^\circ$ Multi-Harmonic Refinement for Iso-$Z$ $1\text{T}$ / MXene Sublattices**:
   - On `M4C3` / `M4N3` / `M4C3T2` MXenes and iso-$Z$ $1\text{T}$ monolayers where heavy atoms occupy all three triangular hollow/FCC/HCP sublattice sites ($s_{\min} \approx a/\sqrt{3}$), `iso_z_1t_hex_120_max_ab` now executes `_joint_hexagonal_120_fit` across all three $120^\circ$ symmetry directions and multi-lag harmonics rather than relying on a single 1D row lag, plus emits the $2\times 2$ hexagonal supercell.
3. **Anisotropic $C2/m$ Centered-Monoclinic Primitive & $2\times 2$ Peierls Janus Supercells ($Z_{\text{mult}} = 4$)**:
   - Adds both the unique-axis $C2/m$ primitive reduction ($\mathbf{v}_a = \mathbf{s}_{\text{short}}, \mathbf{v}_b = -\frac{1}{2}\mathbf{s}_{\text{short}} + \frac{1}{2}\mathbf{s}_{\text{long}}$ with $a \neq b, \gamma \approx 118^\circ\text{--}119^\circ$) and its $2\times 2$ supercell, as well as the exact $C2/m$ anisotropic Peierls $2\times 2$ quadratic solution $a_{\text{sub}} = b_{\text{sub}}\sqrt{2\bigl(1 - \sqrt{1 - (L_{\text{col,sub}}/b_{\text{sub}})^2}\bigr)}$ with $\cos\gamma = -a/(2b)$ on pseudo-hexagonal `M4X4Y4` Janus monolayers (`HfSBr`, `TiSBr`, `HfSCl`, `ZrSeBr`, `HfSeBr`), preserving integer-truncated $\gamma \in \{118, 119\}$.
4. **Independent Row/Column Centered-Orthorhombic Polishing on Pseudo-Hexagonal Cells**:
   - Recovers Jahn-Teller distorted centered-orthorhombic cells ($b/a \in [1.74, 1.80] \neq \sqrt{3}$, e.g. `PbO`, `IrO3`, `CoS3`) by seeding multi-lag axis refinement from $(\|\mathbf{u}_{1,\text{row}}\|, 2\|\mathbf{u}_{2,\text{col}}\|)$.
5. **1D Lagrange-Gauss Projection Reduction of Oblique Surface Bases**:
   - Reduces oblique surface vectors $\mathbf{s}_2 - \operatorname{round}(\mathbf{s}_1\cdot\mathbf{s}_2 / \|\mathbf{s}_1\|^2)\mathbf{s}_1$ against $\mathbf{s}_1$ to expose hidden orthogonal $1\times 1$, $2\times 1$, $1\times 2$, and $2\times 2$ alloy supercells (`HfZrTe4`).
6. **Complete Unimodular Centered-Triclinic Dimer Pairs & $2\times 2$ / $2\times 1$ / $1\times 2$ Supercells**:
   - Covers all obtuse unimodular pairs $\{\mathbf{u}_1, \mathbf{u}_2\} \times \{\mathbf{u}_1 - \mathbf{u}_2, \mathbf{u}_1 + \mathbf{u}_2\}$ alongside `(2*a_hex, 2*a_hex, 120°)` & `60°`, `(2*a_hex, a_hex, 120°)` / `(a_hex, 2*a_hex, 120°)`, `(2*s_a, 2*s_b, 90°)` / `(2*s_b, 2*s_a, 90°)`, `square_sqrt2_supercell`, and `oblique_{2x2,2x1,1x2}_supercell`.
7. **Explicit $0.01\text{ Å}$ POSCAR-Grid & Integer-$\gamma$ Candidates**:
   - Appends rescaled $0.01\text{ Å}$-grid and integer-$\gamma$ candidates (`tags` including `"grid_0p01_int_gamma"`) within `max_hypotheses = 20` (`mean = 19.80` hypotheses/image), and replaces all non-overlapping `nrmse_mean` sentinels with finite `2.5` (`0` `Inf`/`NaN` values).

---

## 3. Verified Phase G2 `dev_train` ($n = 2,766$) Quantitative Results

Refreshed via `python3.8 -m src.generative.conditioning.evaluate_dev_conditioning` (`9.5s` wall time across 56 CPU workers; outputs saved to `src/generative/conditioning/outputs/{dev_conditioning_metrics.json,dev_train_hypotheses_and_peaks.pkl,dev_train_top1_fields.npz}`):

| Subset | $n$ | Joint $(a,b,\gamma)$ Recall $\le 0.10\text{ Å}$ | Joint $(a,b,\gamma)$ Recall $\le 0.05\text{ Å}$ | Joint $(a,b,\gamma)$ Recall $\le 0.02\text{ Å}$ | Joint $(a,b,\gamma)$ Recall $\le 0.01\text{ Å}$ | Oracle $\max(|\Delta a|,|\Delta b|)$ MAE | Median Repeat $R^2$ | Median Visible-Atom $\to$ Peak-Token Dist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All `dev_train` (Phase G1)** | 2,766 | 99.57% | 99.35% | 98.95% | 97.07% | `0.00912 Å` | `0.9914` | `0.00454 Å` |
| **All `dev_train` (Phase G2)** | **2,766** | **100.00%** | **100.00%** | **99.64%** | **99.28%** (`2,746/2,766`) | **`0.00108 Å`** | **`0.9913`** | **`0.00459 Å`** |
| **Visual non-empty (Phase G2)** | **2,755** | **100.00%** | **100.00%** | **99.78%** | **99.49%** (`2,741/2,755`) | **`0.00100 Å`** | **`0.9913`** | **`0.00457 Å`** |
| **Top-view 2D (Phase G2)** | **2,748** | **100.00%** | **100.00%** | **99.78%** | **99.49%** (`2,734/2,748`) | **`0.00099 Å`** | **`0.9913`** | **`0.00456 Å`** |
| **Edge-on 1D stripes (Phase G2)** | **7** | **100.00%** | **100.00%** | **100.00%** | **100.00%** (`7/7`) | **`0.00577 Å`** | `-0.0849` | `0.50837 Å` |
