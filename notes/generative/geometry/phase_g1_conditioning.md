# Phase G1 Geometric Conditioning — 2D Target-Cell Hypotheses & Periodic Torus STEM Fields

**Module**: `src/generative/conditioning/cell_field.py`  
**Branch**: `gen-atomgen` (all `v1.0.2` files under `src/geometry/` remain read-only and unmodified)

## 1. Split-History & Leak-Free Protocol

All development and validation in this module use only `dev_train_ids` ($n = 2,766$) from `data/splits/splits_v1.json`. Official `test` targets ($n = 352$) are never accessed. Consistent with project split-history accounting, both `audit_ids` ($n = 389$) and official `test` scalar-$a$ metrics were evaluated once during the earlier `v1.0.2` scalar submission and are therefore not described as untouched benchmarks in this generative phase.

At inference time, `propose_2d_lattice_hypotheses`, `compute_cell_conditioning_field`, and `extract_generative_conditioning` accept only `(img_uint8, composition)` (no record IDs, captions, or split state).

---

## 2. Mathematical Formulation

### 2.1 Surface-to-Target 2D Cell Hypotheses $(a, b, \gamma, \mathbf{v}_a, \mathbf{v}_b, M)$

In `vision_dataset.py`, the rendered $256 \times 256$ STEM image ($0.05\text{ Å/px} = 20.0\text{ px/Å}$) corresponds to `[001]` projection of `Surface(atoms.get_conventional_atoms)` with conventional surface vectors $\mathbf{s}_1 = (20 s_a, 0)$ (vertical image `rows`) and $\mathbf{s}_2 = (20 s_b \cos s_\gamma, 20 s_b \sin s_\gamma)$ (`row, col` pixels), while target POSCAR fractional coordinates $(u_i, v_i, w_i)$ are defined in the unstandardized input C2DB cell $(a, b, c, 90^\circ, 90^\circ, \gamma)$.

`propose_2d_lattice_hypotheses(img_uint8, composition)` reuses `src/geometry/phase2_candidates.py` read-only and constructs an ordered set of 2D target-cell hypotheses (`mean = 11.15` hypotheses/image), each carrying exact `(row, col)` pixel basis vectors $(\mathbf{v}_{a,\text{rc,px}}, \mathbf{v}_{b,\text{rc,px}})$ and $2 \times 2$ transformation matrix $M = \begin{pmatrix}\mathbf{v}_a \\ \mathbf{v}_b\end{pmatrix} \begin{pmatrix}\mathbf{s}_1 \\ \mathbf{s}_2\end{pmatrix}^{-1}$ so that a target fractional shift $(\Delta u, \Delta v)$ maps directly to image pixel displacement $\Delta u\,\mathbf{v}_a + \Delta v\,\mathbf{v}_b$:

- **Hexagonal $120^\circ$ / $60^\circ$ & $\sqrt{3} \times \sqrt{3}$ / $2 \times 2$ supercells**: $\mathbf{v}_a = (20 a, 0)$, $\mathbf{v}_b = (-10 a, 10\sqrt{3} a)$ ($\gamma = 120^\circ$), plus $60^\circ$ acute, $2 \times 2$, and $\sqrt{3} \times \sqrt{3}$ R$30^\circ$ settings.
- **Rectangular unswapped & axis-swapped (`P`-Ortho vs `P`-Mono)**: $\mathbf{v}_a = \mathbf{s}_1, \mathbf{v}_b = \mathbf{s}_2$ ($M = I_2$) and $\mathbf{v}_a = \mathbf{s}_2, \mathbf{v}_b = \mathbf{s}_1$ ($M = \begin{pmatrix}0&1\\1&0\end{pmatrix}$, un-swapping `u` and `v` when `spglib` permuted $a$ and $b$), plus $2\times 1$, $1\times 2$, and $2\times 2$ iso-$Z$ `Pmmn` supercells.
- **Broken-$C_3$ $120^\circ$ rhombic & $2\times 2$ Peierls**: $\mathbf{v}_{a,b} = \frac{1}{2}(\mathbf{s}_1 \pm \mathbf{s}_2)$ selected with $\mathbf{v}_a \cdot \mathbf{v}_b < 0$ ($a = b = \frac{1}{2}\sqrt{s_a^2 + s_b^2}$, $\gamma \approx 120^\circ$), plus **iso-$Z$ $1\text{T}$ octahedral/honeycomb** restoration ($a = b = \max(s_a, s_b), \gamma = 120^\circ$ when $Z_A \approx Z_B$ creates an apparent $a/\sqrt{3}$ sublattice).
- **Three $\sqrt{2}$ square laws**: `(s1, s2)` ($a = s_a$, `P4/mmm` & `P4/nmm`), `(s1+s2, -s1+s2)` ($a = \sqrt{2}\,s_a$, flat 2-column `AB` rocksalt), `0.5*(s1+s2), 0.5*(-s1+s2)` ($a = s_a/\sqrt{2}$, $45^\circ$ `Amm2`/`C2/m` chevrons), and `(2*s1, 2*s2)` (iso-$Z$ `P4/nmm` $2\times 2$).
- **Centered-triclinic dimer diagonals & general oblique**: $(\mathbf{u}_1 \mp \mathbf{u}_2)$ and $(\mathbf{u}_1, \mathbf{u}_2)$ in obtuse convention.
- **Edge-on 1D stripes & low-signal frames**: Preserves active-ROI-polished $b_{\text{vis}}$ and flags `is_edge_on_stripe` / `is_low_signal`.

### 2.2 Origin-Canonicalized Periodic Torus Tensor $\Phi_{\text{cell}}(u, v) \in \mathbb{R}^{5 \times 32 \times 32}$

Given any proposed 2D cell basis $(\mathbf{v}_a, \mathbf{v}_b)$ on `[margin, 255-margin]^2`:
1. **Cubic B-Spline Multi-Repeat Folding**: For the $32 \times 32$ fractional grid $(u_m, v_n) = (m/32, n/32) \in [0, 1)^2$, all valid integer lattice repeats $(k_1, k_2) \in \mathbb{Z}^2$ inside the interior FOV are sampled via cubic B-spline interpolation on the $\sigma = 2.0\text{ px}$ zero-phase Wiener-filtered image, yielding the folded HAADF mean $\mu_{\text{HAADF}}(u, v)$ and inter-repeat variance $\sigma^2_{\text{repeat}}(u, v)$.
2. **Physical Metric-Aware Reciprocal-Space PSF Deconvolution**: Using the exact 2D reciprocal basis $\mathbf{G} = ([\mathbf{v}_{a,\text{Å}}, \mathbf{v}_{b,\text{Å}}]^T)^{-1}$, each torus Fourier mode $(h, k)$ is mapped to its isotropic Cartesian spatial frequency $q_{h,k} = \|h\mathbf{g}_a + k\mathbf{g}_b\|_2$ ($\text{Å}^{-1}$) and deconvolved against the precomputed `STEMConv` radial MTF $H(q)$ (`Gaussian(0.5 Å) + 0.5*Lorentzian2(0.5 Å)` convolved with $\sigma_{\text{blur}} = \sqrt{1^2 + 2^2}\text{ px}$):
   $$\widehat{\rho}(h, k) = \frac{H(q_{h,k})}{H(q_{h,k})^2 + \lambda_{\text{reg}}\bigl(1 + (q_{h,k}/1.85)^2\bigr)} \, \widehat{\mu}_{\text{HAADF}}(h, k), \qquad \lambda_{\text{reg}} = 0.018.$$
3. **Origin-Gauge Canonicalization**: The sub-bin maximum $(u^*, v^*)$ of $\rho_{Z^{1.7}}$ (with deterministic positive-quadrant density tie-breaking among equal-$Z$ columns) is shifted to $(u, v) = (0, 0)$ via exact spectral phase shift on $\mathbb{T}^2$, recording the real-space pixel anchor $\mathbf{r}_{0,\text{rc,px}}$ near the image center.
4. **Output Channels (`(5, 32, 32)`, `float32`)**:
   - `phi_cell[0]`: `haadf_folded` $\in [0, 1]$
   - `phi_cell[1]`: `deconv_z17` $\in [0, 1]$ (peak $= 1.0$ at $(0, 0)$)
   - `phi_cell[2]`: `grad_u` $= \partial_u \rho_{Z^{1.7}} / \max\|\nabla \rho\| \in [-1, 1]$
   - `phi_cell[3]`: `grad_v` $= \partial_v \rho_{Z^{1.7}} / \max\|\nabla \rho\| \in [-1, 1]$
   - `phi_cell[4]`: `repeat_var` $= \text{clip}(\sigma^2_{\text{repeat}} / \text{Var}(I), 0, 1) \in [0, 1]$
5. **Discrete Subpixel Peak Tokens & Differentiable Torus Samplers**:
   - `peak_tokens`: local maxima of `deconv_z17` on $\mathbb{T}^2$ refined by $3\times 3$ periodic log-quadratic fits, returning `(u, v, rho_z17_rel, haadf_rel, integrated_z17_frac, repeat_std_rel)`.
   - `sample_cell_field_torus_np(phi_cell, uv)` and `sample_cell_field_torus_torch(phi_cell, uv)`: exact `mod 1` periodic bilinear interpolation for continuous flow/diffusion trajectories $(u_i^{(t)}, v_i^{(t)}) \in \mathbb{T}^2$.

---

## 3. Verified `dev_train` ($n = 2,766$) Quantitative Validation

Executed via `python3.8 -m src.generative.conditioning.evaluate_dev_conditioning` (`5.50 s` wall time across 56 CPU cores; saved in `src/generative/conditioning/outputs/dev_conditioning_metrics.json`):

| Subset | $n$ | Joint $(a,b,\gamma)$ Recall $\le 0.10\text{ Å}$ | Joint $(a,b,\gamma)$ Recall $\le 0.05\text{ Å}$ | Joint $(a,b,\gamma)$ Recall $\le 0.02\text{ Å}$ | Joint $(a,b,\gamma)$ Recall $\le 0.01\text{ Å}$ | Median $\max(|\Delta a|,|\Delta b|)$ | Median Repeat $R^2$ | Mean $Z^{1.7}$ Deconv @ True Atoms | Median Visible-Atom $\to$ Peak-Token Dist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All `dev_train`** | 2,766 | **99.57%** | **99.35%** | **98.95%** | **97.07%** | `0.00284 Å` | `0.9914` | `0.8635` | **`0.00454 Å`** |
| **Visual non-empty** | 2,755 | **99.75%** | **99.64%** | **99.27%** | **97.42%** | `0.00283 Å` | `0.9914` | `0.8649` | **`0.00453 Å`** |
| **Top-view 2D** | 2,746 | **99.85%** | **99.78%** | **99.45%** | **97.71%** | `0.00281 Å` | `0.9914` | `0.8655` | **`0.00451 Å`** |
