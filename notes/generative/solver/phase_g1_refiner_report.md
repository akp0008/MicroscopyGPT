# Phase G1 Full-3D Forward-STEM Likelihood Scorer & Joint Continuous Refiner

**Branch**: `gen-atomgen` (created from `v1.0.2` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`; `0` frozen `v1.0.2` files modified; `0` audit or test targets read).
**Owned Modules**:
- `src/generative/refinement/structure_refiner.py`
- `src/generative/refinement/__init__.py`
- `src/generative/refinement/benchmark_refiner.py`
- `src/generative/refinement/outputs/phase_g1_refiner_benchmark.json`

---

## 1. Physical Formulation

Given any generated full-3D crystal structure candidate
$$\mathcal{S} = \big(a, b, c, \alpha{=}90^\circ, \beta{=}90^\circ, \gamma,\; \{(s_i, u_i, v_i, \Delta z_i)\}_{i=1}^{N}\big)$$
(optionally paired with the image-space 2D basis `(va_rc_px, vb_rc_px, origin_rc_px)` from `CellFieldConditioning` / `Lattice2DHypothesis` or a `CanonicalCrystal`), `structure_refiner.py` implements:

1. **Exact `Surface([0,0,1])` + `STEMConv` Forward Model with Actual $Z_i^{1.7}$ Species Contrast**:
   - Uses the exact `STEMConv` Gaussian+Lorentzian probe (`gaussian_width=0.5`, `lorentzian_width=0.5`, `intensity_ratio=0.5`, `px_scale=0.05` Å/px, `power_factor=1.7`), exact per-species co-columnar buffered splat saturation (`replicate_buffered_splat_quirk=True`, verified on `dev_train` to improve median correlation from `0.919` to `0.953+` before orientation alignment), and exact analytic post-processing (`minmax -> E[clip(u + N(0, 0.02), 0, 1)] -> gaussian_filter(sigma=1.0)`).
   - Evaluates chemical-site assignment directly against fixed $Z_i^{1.7}$ HAADF column brightness (combining calibrated per-pixel Gaussian NLL at $\sigma_{\text{noise}} = 8.2/255$ with the non-affine contrast gap `stem_rmse - stem_affine_rmse`).

2. **Zero-Seam Subpixel 2D Global Translation Alignment & Surface Orientation Search**:
   - Computes overlap-normalized zero-padded `384x384` linear FFT cross-correlation (`256 + 128` -> zero circular wrap-around seams across all shifts in `[-128, +128]` px) + 2D quadratic subpixel peak refinement, wrapped modulo the lattice `(va_rc_px, vb_rc_px)` and re-rendered continuously at the aligned shift.
   - When `(va_rc_px, vb_rc_px)` is supplied from the conditioning module (`orientation_mode="fixed"` or `"auto"`), evaluates the exact image-frame cell directly. When an unaligned POSCAR is supplied (`orientation_mode="search"`), automatically searches the deduplicated crystallographic 2D surface orientation group (`id`, `flip_c`, `rot180`, `flip_r`, `swap_ab*`, `rot90/270`, `diag_p/m`, `hex_r30/60`) with early exit at `corr >= 0.945`.

3. **Exact Analytical Adjoint Gradients (1 Forward + 1 Adjoint FFT)**:
   - Differentiates the complete forward-STEM pipeline through vectorized `np.bincount` bilinear splatting, smooth $C^\infty$ co-columnar same-species weight deduplication $w_i = Z_i^{1.7} / \big(1 + \sum_{j \ne i, Z_j = Z_i} \exp(-d_{xy}^2 / 2\sigma_{\text{ov}}^2)\big)$, exact min-max subgradient, exact analytic derivative $\frac{d}{du} \mathbb{E}[\text{clip}(u + \epsilon, 0, 1)] = \Phi((1-u)/\sigma) - \Phi(-u/\sigma)$, and symmetric Gaussian blur adjoint.
   - Removes global 2D translation gauge degeneracy by anchoring the heaviest atom's fractional coordinate during L-BFGS-B while optimizing `(t_r, t_c)` freely, and applies diagonal physical preconditioning (`0.1 A` / `1.5 deg` / `2 px` / `0.25 A`) for rapid L-BFGS-B convergence.

4. **3D Covalent Bond-Length, Pauling Steric Repulsion, & C2DB Vacuum Coupling**:
   - Calibrated strictly on `dev_train` (`n = 2,766`, 14,077 atoms: heteronuclear NN median `0.960 * (r_i + r_j)`, homonuclear `0.904 * (r_i + r_j)`, `p0(d_min) = 0.953 A`, `p0(min d/(r_i+r_j)) = 0.641`, median vacuum `15.00 A`).
   - Combines: (a) smooth Pauling soft-core (`u < 0.82`) + hard quartic (`u < 0.74`) + absolute (`d < 0.90 A`) steric walls; (b) balanced short-bond buckling (`u < 0.88` hetero / `0.84` homo) + per-atom smooth soft-min stretch/connectivity pull (`u > 1.04` / `1.15`); (c) deterministic per-atom saddle-breaking kick (`initialize_buckling_if_clashing`) triggered only on severe flat/co-columnar clashes (`d_xy < 0.25 A` or `d_3d < 0.74 R_ij`); (d) species-visibility-aware UV trust region (`weak_z_rel_thresh = 0.08`) so STEM-invisible light atoms (`H, B, C, N, O, F`) stay guided by 3D bonds & generative priors rather than pixel noise; and (e) coupled C2DB vacuum update on `c` preserving physical initial vacuum in `[12.5, 17.5]` A with zero bias.

---

## 2. Verified `dev_train` Benchmarks (`0` audit, `0` test)

All numbers below are from `src/generative/refinement/benchmark_refiner.py` (`src/generative/refinement/outputs/phase_g1_refiner_benchmark.json`, `27.12 s` across 16 CPU cores) and end-to-end `src/generative/evaluation/evaluate_structures.py` (`backend="sandbox"`).

### 2.1 Exact Analytical Gradient Verification (Central Finite Differences)

Tested on `CuBr2Ca2S2-a47d85d61400_1x1x1_001` (`N = 7`, multi-species with active co-columnar same-Z overlap weights):

| Analytical Gradient | Relative Error vs Central FD |
|---|---|
| 3D Chem Energy $\nabla_{L_2} E_{\text{chem}}$ | `4.38e-09` |
| 3D Chem Energy $\nabla_{u,v} E_{\text{chem}}$ | `2.98e-10` |
| 3D Chem Energy $\nabla_{\Delta z} E_{\text{chem}}$ | `1.80e-10` |
| Forward-STEM Adjoint $\nabla_{L_2} \mathcal{L}_{\text{STEM}}$ | `2.86e-09` |
| Forward-STEM Adjoint $\nabla_{u,v} \mathcal{L}_{\text{STEM}}$ (incl. overlap weights) | `5.94e-07` |
| Forward-STEM Adjoint $\nabla_{(t_r,t_c)} \mathcal{L}_{\text{STEM}}$ | `1.74e-08` |

### 2.2 Ground-Truth Forward-STEM Likelihood, Codec Parity & Stability (`dev_train`)

- **Ground-truth forward-STEM match (`N = 100` diverse `dev_train` crystals)**:
  - Pearson `corr`: **median `0.9810`**, **mean `0.9784`**, **P10 `0.9700`**
  - Pixel `RMSE`: **median `8.77 / 255`**, **mean `9.06 / 255`** (at the exact theoretical `var=0.02` + `sigma=1.0` noise floor)
  - Steric validity: **`100.0%`**
  - Screening speed: **`28.1 ms`** fixed-basis / **`30.2 ms`** unaligned orientation search (median)
- **GT Joint Refinement Stability (`N = 40`)**:
  - `a` MAE `0.0034 A`, `b` MAE `0.0034 A`, `gamma` MAE `0.071 deg`, `c` MAE `0.0294 A`, periodic 2D `uv` RMSD `0.0079 A`, thickness MAE `0.0294 A` (`18.5` mean L-BFGS-B iterations).
- **Codec & `rebuild.py` POSCAR Parseability**: `30/30` (`100.0%`) round-trip cleanly between `CanonicalCrystal`, `CrystalCandidate`, `to_atomgen_7_outputs()`, and `jarvis.io.vasp.inputs.Poscar.from_string`.

### 2.3 Perturbed Full-3D Crystal Joint Recovery (`N = 80` `dev_train`, Fixed-Basis Mode)

Realistic generative perturbations: `da, db ~ N(0, 0.08 A)`, `dgamma ~ N(0, 0.8 deg)`, `du, dv ~ N(0, 0.03)` (`~0.195 A` 2D RMSD), `d(Delta_z) ~ N(0, 0.35 A)`, `dc ~ N(0, 0.5 A)`:

| Metric (`N = 80`) | Before Refinement | After Joint Refinement | Improvement |
|---|---|---|---|
| Lattice `a` MAE (median) | `0.0679 A` (`0.0594 A`) | **`0.0124 A` (`0.0051 A`)** | **5.5x mean / 11.7x median** |
| Lattice `b` MAE (median) | `0.0686 A` (`0.0580 A`) | **`0.0105 A` (`0.0056 A`)** | **6.5x mean / 10.4x median** |
| Angle `gamma` MAE | `0.717 deg` | **`0.096 deg`** | **7.5x** |
| Periodic 2D `uv` RMSD | `0.1949 A` | **`0.1060 A`** | **-45.6%** |
| Slab Thickness MAE | `0.4356 A` | **`0.3992 A`** | **-8.4%** |
| Forward-STEM Pearson `corr` | `0.8906` | **`0.9637`** | **+0.0731** |
| Forward-STEM `RMSE / 255` | `20.69` | **`11.49`** | **-44.5%** |
| Steric Valid (`d_min >= 0.5 A` & `ratio >= 0.60`) | `95.0%` | **`100.0%`** | **+5.0 pp** |

#### End-to-End Official `evaluate_structures.py` (`StructureMatcher`) Verification (`N = 60` perturbed `dev_train`)

| Evaluator Metric (`evaluate_predictions`, `backend="sandbox"`) | Before Refinement | After Joint Refinement |
|---|---|---|
| `rebuild.py` POSCAR Parseable / Positive Volume | `100.0% / 100.0%` | **`100.0% / 100.0%`** |
| Covalent Overlap Count (`< 0.60 R_ij`) | `3 / 60 (5.0%)` | **`0 / 60 (0.0%)`** |
| `StructureMatcher` Matched `rms_dist` (official 4dp) | `0.0829` (`0.3405 A`) | **`0.0656` (`0.2682 A`)** |
| Penalized `rms_dist` (`miss = 1.0`) | `0.1134` | **`0.0968`** |
| Generated-POSCAR `a` MAE (`<= 0.01 / 0.05 / 0.10 A`) | `0.0647 A` (`11.7% / 50.0% / 80.0%`) | **`0.0117 A` (`83.3% / 96.7% / 98.3%`)** |
| Generated-POSCAR `b` MAE | `0.0617 A` | **`0.0099 A`** |
| Generated-POSCAR `gamma` MAE | `0.7805 deg` | **`0.2205 deg`** |

### 2.4 Flat `Delta_z = 0` Buckling Emergence Stress Test (`N = 62` buckled crystals, GT thickness `> 2.0 A`)

- Minimum 3D distance median: **`0.000001 A -> 2.141 A`**
- Steric validity rate: **`30.6% -> 100.0%`**
- Emerged slab thickness median: **`0.00 A -> 2.87 A`** (vs GT median `3.86 A`) purely from 2D projected covalent bond shortening and Pauling steric repulsion.

### 2.5 Chemical-Site Assignment & Polymorph Re-Ranking (`N = 70` multi-element crystals)

- Fast screening beats species-swap (`Z_max <-> Z_min`): **`95.7%`**
- Fast screening beats site-shift (`+1/3, +1/3` polymorph error): **`94.3%`**
- Fast screening beats wrong lattice (`1.12x a`): **`100.0%`**
- `select_and_refine_candidates` Top-1 over all distractors: **`94.3%`**

---

## 3. Clean Integration Guide for `CondCrystalFlow`

```python
from src.generative.refinement import (
    CrystalCandidate,
    RefinerConfig,
    prepare_stem_context,
    score_crystal_candidate,
    refine_crystal_structure,
    select_and_refine_candidates,
    compute_physics_guidance_gradient,
)

# 1. Precompute per-image FFT context ONCE (~0.6 ms)
ctx = prepare_stem_context(img_uint8)

# 2. Construct K candidates from CondCrystalFlow + CellFieldConditioning
cands = [
    CrystalCandidate(
        a=h.a, b=h.b, c=c_pred, gamma=h.gamma_deg,
        species=species_list, uv=uv_sample, delta_z=dz_sample,
        va_rc_px=h.va_rc_px, vb_rc_px=h.vb_rc_px, origin_rc_px=cond.origin_rc_px,
        prior_logp=sample_logp, composition=composition, z_mult=z_mult,
    )
    for ...
]

# 3. Screen all K via exact STEMConv Z^1.7 likelihood + 3D bonds, then refine top-M
ranked = select_and_refine_candidates(
    ctx, cands, top_m_refine=3, orientation_mode="fixed", prior_weight=0.0
)
best_cand = ranked[0].refined

# 4. Self-consistent 7-file AtomGen outputs via the canonical crystal codec
out7 = best_cand.to_canonical_crystal(composition=composition).to_atomgen_7_outputs()
```

**Fast Throughput Tip for Full 5-Fold `dev_train` (`2,766` crystals)**:
- Set `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1` and parallelize across 32–48 CPU cores (`ProcessPoolExecutor`): refining `top_m_refine=2` candidates across `553` Fold-0 validation crystals takes **`~20–25 s` wall time** (or `~100 s` across all `2,766` OOF crystals; set `RefinerConfig(max_iter=15)` for ~1.5x faster screening/refinement during rapid ablations).
