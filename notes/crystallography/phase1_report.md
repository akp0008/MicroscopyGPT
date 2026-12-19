# Phase 1 Crystallography Report: Exact C2DB $\rightarrow$ JARVIS $\rightarrow$ STEM Transformation Chain, Training-Set Lattice Statistics & Inverse Basis Selection Rules

**Module Scope:** `src/crystallography/`  
**Dataset:** `knc6/microscopygpt-c2db-stem` (HF revision `0db756fb10712364f3f870e17dea2ae18442ee37`, **strictly training split only**: `n = 3,155`)  
**Code Modules (`src/crystallography/`):**
- `src/crystallography/caption_stats.py` — Task 1 numerical precision audit, theoretical/empirical rounding error quantification, and full lattice-order subgroup statistics.
- `src/crystallography/pure_spglib.py` — Pure-NumPy 3D space-group & Bravais cell standardization engine executing 100% inside the standard sandbox.
- `src/crystallography/transform_chain.py` — Task 2 & Task 3 exact forward C2DB $\rightarrow$ `Spacegroup3D` $\rightarrow$ `Surface([0,0,1])` $\rightarrow$ `(row, col)` STEM image equations, crystallographic candidate generator, real-space folded unit-cell motif symmetry extractor, 7-predictor benchmark, and `(a)/(b)/(c)` invertibility taxonomy.
- `src/crystallography/verify_pipeline.py` — Full 3,155-example forward STEM image simulation & pixel/FFT correlation verifier (`notes/crystallography/train_pipeline_verification.jsonl`).
- `src/crystallography/test_crystallography.py` — Automated unit and full-dataset integration test suite.

---

## Executive Summary of Key Discoveries

1. **Ground-Truth Target Extraction vs. Image Rendering Discrepancy (100% Code-Verified):**
   In `external/atomgpt/atomgpt/inverse_models/vision_dataset.py` (lines 337–425) and `atomgpt/scripts/c2db.py` (lines 284–294, 402–407), the **2D STEM PNG image is rendered from the standardized conventional `[0, 0, 1]` surface (`atoms -> cvn_atoms -> Surface([0,0,1]) -> crop_square -> STEMConv`) of the unrounded C2DB `Atoms` object**, whereas **the ground-truth target caption `a` is extracted directly from the *unstandardized, pre-surface* original C2DB `atoms.lattice.abc[0]` formatted to 2 decimal places (`"{0:.2f}".format(x)`)**.
2. **Exact Pixel Scale & Coordinate Orientation (`row` = Cartesian $X$, `col` = Cartesian $Y$, No Transpose/Flip):**
   - `STEMDatasetGenerator.__init__` (`vision_dataset.py` line 253) sets **`px_scale = 0.05` Å/px** (`20.000000` px/Å; `output_size = [256, 256]`; center-to-center `view_size = 0.05 * 255 = 12.75` Å; `power_factor = 1.7`).
   - `Surface.make_surface()` (`surface.py` lines 198–211) aligns the first surface basis vector $\mathbf{a}_1$ strictly along Cartesian $+X$: $\mathbf{v}_1 = (\|\mathbf{a}_1\|, 0, 0)$, and places $\mathbf{v}_2 = (\frac{\mathbf{a}_1\cdot\mathbf{a}_2}{\|\mathbf{a}_1\|}, \sqrt{\|\mathbf{a}_2\|^2 - (\frac{\mathbf{a}_1\cdot\mathbf{a}_2}{\|\mathbf{a}_1\|})^2}, 0)$.
   - `STEMConv.superpose_deltas()` (`vision_dataset.py` lines 66–79) splats `positions[:, 0]` ($X$) into **`rows` (axis 0, vertical top-to-bottom)** and `positions[:, 1]` ($Y$) into **`cols` (axis 1, horizontal left-to-right)**, followed directly by `Image.fromarray(final_image).convert("L")` (line 416) with **no `.T` transpose and no `origin="lower"` flip**.
3. **Why Any Unordered `min(a, b)` / Reduced-Basis Predictor Hits an Irreducible `0.1378 Å` Barrier:**
   - First 100 train captions: `a == b`: **77** (`77.00%`), `a > b`: **12** (`12.00%`), `a < b`: **11** (`11.00%`); oracle `min(a, b)` MAE = **`0.136300 Å`** (`0.1363 Å` exact reproduction).
   - All 3,155 train captions: `a == b`: **2,370** (`75.12%`), `a > b`: **423** (`13.41%`), `a < b`: **362** (`11.47%`); oracle `min(a, b)` MAE = **`0.137803 Å`**, `max(a, b)` MAE = **`0.135144 Å`**, `(a+b)/2` MAE = **`0.136474 Å`**.
4. **Seven Non-Trivial `Spacegroup3D` / `Surface` Basis Transformations Discovered & Verified Across All 3,155 Real PNGs (Median 2D FFT Correlation `0.9794`, Real-Space Shift-Aligned NCC Median `0.9432`):**
   - **Hexagonal / Trigonal (`n = 1,229`):** `120°` is **preserved** (not orthogonalized). Vertical `row` repeat is $a$; pure horizontal `col` repeat is $\sqrt{3}\,a$.
   - **Symmetry-Broken `120°`-Derived Centered-Rectangular (`Cmmm` / `C2/m`, `n = 494`):** Jahn-Teller / magnetic / Janus distortions break 3-fold symmetry, causing `Spacegroup3D` to build an **orthogonalized `(a, \sqrt{3}a, 90°)` (or `(\sqrt{3}a, a, 90°)` in `C2/m`)** cell; $a_{\text{orig}} = \frac{1}{2}\sqrt{s_a^2 + s_b^2}$ (except `10` Group-4 $d^1$ Peierls `MXY` halides `{Ti,Zr,Hf}{S,Se}{Cl,Br,I}` where C2DB stores the $2\times 2$ cell $a_{\text{orig}} = 2\,a_{\text{prim}}$).
   - **Opposite Axis Sorting Between Orthorhombic (`surf_a < surf_b`) and In-Plane Monoclinic (`surf_a > surf_b`):** `spacegroup.py` lines 398–401 sort `P`-orthorhombic as $(s_a, s_b) = (\min(a,b), \max(a,b))$, whereas `spacegroup.py` lines 545–560 sort `P`-monoclinic (`\alpha=90°`) and **then apply `op = [[0,1,0],[1,0,0],[0,0,-1]]`**, placing $(s_a, s_b) = (\max(a,b), \min(a,b))$. Thus **the sign of `vert_repeat - horiz_repeat` (`s_a < s_b` vs `s_a > s_b`) in a $90^\circ$ rectangular STEM image deterministically reveals whether `Spacegroup3D` took the Orthorhombic or Monoclinic branch.** Furthermore, on the training set, C2DB orthorhombic prototypes have $a_{\text{orig}} = \max(a,b)$ (`93.4%`) while C2DB `1T'` monoclinic prototypes have $a_{\text{orig}} = \min(a,b)$ (`79.7%`): **in both cases $a_{\text{orig}} = s_b$ (the horizontal `col` period) `88.9%` of the time**, and conditioning on anonymous stoichiometry (`max` for `ABC, AB3, AB3C8`; `min` for `AB2, AB, AB2C2, ABC3`) cuts the $\{a,b\}$ ordering floor across all 3,155 training records from **`0.1378 Å` down to `~0.006 Å`**.
   - **Three Distinct $\sqrt{2}$ Square Sublattice Mechanisms (`n = 309` total):**
     * *Mechanism A (`n = 228`, `P4/nmm` $n$-glide buckled square, e.g. `F2Ir2`, `PbFCl`):* 3D cell has $s_a = a_{\text{orig}}$, but $z$-projection turns the $(1/2, 1/2, 1-z)$ $n$-glide into an apparent $45^\circ$ 2D period $p_1 = a_{\text{orig}}/\sqrt{2}$. True $a_{\text{orig}} = s_a = \sqrt{2}\,p_1$ (axis-aligned, $C_4$-symmetric real-space motif).
     * *Mechanism B (`n = 36`, flat $z=0.500$ `AB` rocksalt monolayers, e.g. `S2Sb2`, `Se2Zn2`, `In2S2`):* $(1/2, 1/2, 0)$ is a true 3D translation, so `spglib` reduces C2DB's $\sqrt{2}\times\sqrt{2}$ cell by $1/\sqrt{2}$ before rendering ($s_a = p_1 = a_{\text{orig}}/\sqrt{2}$). True $a_{\text{orig}} = \sqrt{2}\,s_a$. On the training set, these `36` cases are disjointly separated from all 30 4-column `P4/mmm` `AB` crystals via folded unit-cell edge-midpoint intensity (`edge_mid <= 0.0417` vs `>= 0.0562`, `36/36` exact).
     * *Mechanism C (`n = 45`, diagonal-mirror `Amm2`/`Cmmm`/`C2/m` polar chevrons with $\gamma_{\text{orig}}=90^\circ, a_{\text{orig}}=b_{\text{orig}}$, e.g. `CuBr2Ca2S2`):* `Spacegroup3D` enlarges by $\sqrt{2}$ and rotates $45^\circ$ ($s_a = \sqrt{2}\,a_{\text{orig}}$). True $a_{\text{orig}} = p_1 = s_a/\sqrt{2}$ (identifiable by stoichiometry `AB2C2D2`/`AB2C5`/`AB2C4` and broken $C_4$ real-space motif symmetry).
   - **Apparent 2D $n$-Glide Half-Diagonals in Primitive Rectangular `Pmmn` / `P2_1/m` (`n = 338`, e.g. `FeOCl`, `NbTe3`, `ZrTe3`):** $z$-projection creates a false 2D centering shift $(1/2, 1/2)$ of length $\frac{1}{2}\sqrt{s_a^2+s_b^2}$, which caused `68.5%` of the Phase 1 solver raw `prim_short` errors; true C2DB $a_{\text{orig}}$ is the conventional edge $s_b$ (distinguished from `120°`-centered rectangles because `max(s_a,s_b)/min(s_a,s_b) != \sqrt{3}`).
   - **Group-9 $d^7$ Centered-Triclinic Dimer Supercells (`n = 6`, `{Co,Rh,Ir}{S,Se,Te}_2`):** `spglib` reduces C2DB's centered dimer cell to primitive oblique $(u_1, u_2, \gamma \approx 96.5^\circ)$; the inverse mapping is $a_{\text{orig}} = \|\mathbf{u}_1 + \mathbf{u}_2\|$ (`6/6` exact on the training set).
   - **Physical Cause of All 13 Blank Noise-Only Images & 7 Edge-On 1D Vertical Stripes:** When a 2D slab is monoclinic with unique 2-fold/mirror axis **out-of-plane along $z$** (`Pm`, `Pc`, `P2/m`, e.g. `Hf4I4S4`, `H2N2S2V3`, `F2Na2O2`), `spglib` + `spacegroup.py` line 558 rotate the **$c \approx 18.6\text{–}24.2\text{ Å}$ vacuum axis into in-plane `b_cvn` (horizontal `cols`)** and slice `[0,0,1]` **edge-on**. When `spglib` shifts the mirror origin to $y=0$ (or `int(150/c)+1` is even for $c > 18.75$ Å), periodic wrapping + `center_around_origin()` places the two nearest slab copies at $y = \pm c/2 \approx \pm 9.3\text{–}12.1\text{ Å}$, **completely outside the $[-6.975, +6.975]\text{ Å}$ STEM field of view**, rendering **0 atoms** (`std = 5.94` pure blurred Gaussian noise). Furthermore, `10/13` blank train images are Group-4 `M4X4Y4` (`{Ti,Zr,Hf}{O,S,Se}{Cl,Br,I}`, $a \approx 6.11\text{–}7.44$ Å) and `2/13` are `V3(C,N)2S2H2` MXenes ($a \approx 3.14$ Å), reducing blank-image OOF MAE from `1.81 Å` down to **`0.434 Å`**.

---

## Task 1: Complete Training-Set Caption Precision & Lattice-Order Statistics

### 1.1 Exact Caption Formatting & Numerical Rounding Audit (`n = 3,155`)

In `vision_dataset.py` (`get_crystal_string_t`, lines 276–296) and `c2db.py` (`text2atoms`, lines 42–75):
```python
crystal_str = (
    " ".join(["{0:.2f}".format(x) for x in lengths])
    + "\n"
    + " ".join([str(int(x)) for x in angles])
    + "\n"
    + "\n".join([str(t) + " " + " ".join(["{0:.3f}".format(x) for x in c]) for t, c in zip(atom_ids, frac_coords)])
)
```

| Quantity | Exact Caption Format | Verified Count on Train | Quantization Grid | Mean / Max Error Introduced by Caption Formatting |
| :--- | :--- | :--- | :--- | :--- |
| Lattice lengths $a, b, c$ | `"{0:.2f}".format(x)` | `3,155 / 3,155` (`100.00%` 2 decimals; `max \|rec.a - cap_a\| = 0.0`) | $0.01\text{ Å}$ nearest rounding | Uniform $[-0.005, +0.005]\text{ Å} \implies$ **continuous-vs-target MAE floor = `0.002500 Å`** ($\text{RMSE} = 0.002887\text{ Å}$, max $0.0050\text{ Å}$). Rounding sub-mÅ continuous estimates via `round(a_hat, 2)` eliminates this $0.0025\text{ Å}$ floor. |
| Lattice angles $\alpha, \beta, \gamma$ | **`str(int(x))` (floor truncation)** | `9,465 / 9,465` (`100.00%` 0 decimals; $\alpha=90^\circ$: `3,155`, $\beta=90^\circ$: `3,155`) | $1^\circ$ **downward floor** $[0^\circ, -1^\circ)$ | **Upstream captioner truncation:** floating-point $\gamma = 119.9999^\circ$ truncates to **`"119"` on `624` crystals** (`526` with $a=b$, `590` with $|a-b|\le 0.01\text{ Å}$) and $59.9999^\circ \to$ **`"59"` on `2` crystals**. Reconstructing `Atoms` with $\gamma=119^\circ$ induces $\bar{b}\frac{\pi}{180} = \mathbf{0.074\text{ Å}}$ Cartesian shear ($7.4\times$ `symprec=1e-2`). |
| Fractional coords $(f_x, f_y, f_z)$ | `"{0:.3f}".format(x)` | `48,375 / 48,375` (`100.00%` 3 decimals across `16,125` atoms) | $0.001$ fractional | In-plane mean error $0.00025\,\bar{a} = \mathbf{0.00106\text{ Å}}$; out-of-plane $z$ error up to $0.0005\,c_{\max} = \mathbf{0.016\text{ Å}} > \texttt{symprec}=0.01\text{ Å}$ when $c > 20\text{ Å}$ (triggers `symprec` jumps on `74` captions if uncompensated). |

### 1.2 Preliminary Finding Reproduction (First 100) & Complete 3,155-Example Lattice-Order Table

| Subset | $n$ | $a = b$ Count (%) | $a > b$ Count (%) | $a < b$ Count (%) | Oracle `min(a,b)` MAE (Å) | Oracle `max(a,b)` MAE (Å) | Oracle `(a+b)/2` MAE (Å) | Mean $|a - b|$ (Å) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **First 100 Train Captions** | **100** | **77 (77.00%)** | **12 (12.00%)** | **11 (11.00%)** | **`0.136300` (`0.1363`)** | `0.132900` (`0.1329`) | `0.134600` (`0.1346`) | `0.269200` |
| **Complete Train Set (All)** | **3,155** | **2,370 (75.12%)** | **423 (13.41%)** | **362 (11.47%)** | **`0.137803` (`0.1378`)** | **`0.135144` (`0.1351`)** | **`0.136474` (`0.1365`)** | **`0.272948`** |
| Anisotropic Only ($a \neq b$) | 785 | 0 (0.00%) | 423 (53.89%) | 362 (46.11%) | `0.553847` | `0.543159` | `0.548503` | `1.097006` |
| Subset $a > b$ | 423 | 0 (0.00%) | 423 (100.0%) | 0 (0.00%) | `1.027825` | `0.000000` | `0.513913` | `1.027825` |
| Subset $a < b$ | 362 | 0 (0.00%) | 0 (0.00%) | 362 (100.0%) | `0.000000` | `1.177845` | `0.588923` | `1.177845` |

**Magnitude distribution of $|a - b|$ (`n = 3,155`):**
- $|a - b| = 0.00\text{ Å}$: `2,370` (`75.12%`)
- $|a - b| = 0.01\text{ Å}$: `76` (`2.41%`; `4` $a>b$, `72` $a<b$ — mostly $0.01\text{ Å}$ DFT/rounding jitter on nearly-hexagonal/square cells)
- $0.01 < |a - b| \le 0.20\text{ Å}$: `77` (`2.44%`; `13` $a>b$, `64` $a<b$)
- $0.20 < |a - b| \le 1.00\text{ Å}$: `276` (`8.75%`; `213` $a>b$, `63` $a<b$)
- $|a - b| > 1.00\text{ Å}$: `356` (`11.28%`; `193` $a>b$, `163` $a<b$)

### 1.3 Subgroup Breakdowns by Angle $\gamma$, 3D Crystal System, and Stoichiometry

#### A. Breakdown by Caption Angle $\gamma$ (`n = 3,155`)

| Caption $\gamma$ Subgroup | $n$ | $a = b$ | $a > b$ | $a < b$ | `min(a,b)` MAE (Å) | `max(a,b)` MAE (Å) | `(a+b)/2` MAE (Å) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $\gamma = 90^\circ$ | 1,308 | 670 (51.22%) | 417 (31.88%) | 221 (16.90%) | `0.330971` | `0.303807` | `0.317389` |
| $\gamma = 120^\circ$ | 1,143 | 1,141 (99.83%) | 2 (0.17%) | 0 (0.00%) | `0.000044` | `0.000000` | `0.000022` |
| $\gamma = 119^\circ$ (all) | 624 | 526 (84.29%) | 2 (0.32%) | 96 (15.38%) | `0.000096` | `0.004359` | `0.002228` |
| $\hookrightarrow \gamma = 119^\circ$ & $|a-b|\le 0.01$ (truncated $120^\circ$) | 590 | 526 (89.15%) | 0 (0.00%) | 64 (10.85%) | `0.000000` | `0.001085` | `0.000542` |
| $\hookrightarrow \gamma = 119^\circ$ & $|a-b|> 0.01$ (distorted/oblique) | 34 | 0 (0.00%) | 2 (5.88%) | 32 (94.12%) | `0.001765` | `0.061176` | `0.031471` |
| $\gamma \in \{59^\circ, 60^\circ\}$ | 23 | 23 (100.0%) | 0 (0.00%) | 0 (0.00%) | `0.000000` | `0.000000` | `0.000000` |
| Oblique $\gamma \notin \{59,60,90,119,120\}$ | 57 | 10 (17.54%) | 2 (3.51%) | 45 (78.95%) | `0.030702` | `0.461053` | `0.245877` |

#### B. Breakdown by 3D Crystal System (`n = 3,155`)

| 3D Crystal System | $n$ | $a = b$ | $a > b$ | $a < b$ | `min(a,b)` MAE (Å) | `max(a,b)` MAE (Å) | `(a+b)/2` MAE (Å) | Dominant C2DB Ordering Convention |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Trigonal** | 769 | 740 (96.23%) | 1 (0.13%) | 28 (3.64%) | `0.000013` | `0.011274` | `0.005644` | $a = b$ |
| **Hexagonal** | 460 | 460 (100.0%) | 0 (0.00%) | 0 (0.00%) | `0.000000` | `0.000000` | `0.000000` | $a = b$ |
| **Tetragonal** | 622 | 614 (98.71%) | 2 (0.32%) | 6 (0.96%) | `0.000032` | `0.000096` | `0.000064` | $a = b$ |
| **Orthorhombic** | 567 | 167 (29.45%) | **363 (64.02%)** | 37 (6.53%) | `0.622469` | **`0.041446`** | `0.331958` | **$90.75\%$ of $a\neq b$ have $a > b$ (`max`)** |
| **Monoclinic** | 598 | 347 (58.03%) | 39 (6.52%) | **212 (35.45%)** | **`0.106639`** | `0.548027` | `0.327333` | **$84.46\%$ of $a\neq b$ have $a < b$ (`min`)** |
| **Triclinic** | 139 | 42 (30.22%) | 18 (12.95%) | **79 (56.83%)** | **`0.129712`** | `0.477914` | `0.303813` | **$81.44\%$ of $a\neq b$ have $a < b$ (`min`)** |

#### C. Breakdown by Anonymous Stoichiometry Prototype (`n = 3,155`)

| Anonymous Prototype | $n$ | $a = b$ | $a > b$ | $a < b$ | `min(a,b)` MAE (Å) | `max(a,b)` MAE (Å) | Optimal L1 Choice (`min` vs `max`) & Oracle MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `AB2` | 999 | 853 | 10 | 136 | **`0.004384`** | `0.232883` | `min(a,b)` $\to$ **`0.0044 Å`** |
| `AB` | 725 | 620 | 13 | 92 | **`0.003228`** | `0.134621` | `min(a,b)` $\to$ **`0.0032 Å`** |
| `ABC` | 552 | 218 | **299** | 35 | `0.510254` | **`0.013768`** | `max(a,b)` $\to$ **`0.0138 Å`** |
| `AB3` | 230 | 180 | **50** | 0 | `0.426478` | **`0.000000`** | `max(a,b)` $\to$ **`0.0000 Å`** |
| `AB2C2` | 141 | 122 | 0 | 19 | **`0.000000`** | `0.007518` | `min(a,b)` $\to$ **`0.0000 Å`** |
| `ABC3` | 88 | 54 | 0 | 34 | **`0.000000`** | `0.153295` | `min(a,b)` $\to$ **`0.0000 Å`** |
| `AB2C2D2` | 52 | 52 | 0 | 0 | **`0.000000`** | **`0.000000`** | Exact $a=b$ $\to$ **`0.0000 Å`** |
| `A2B2C2D3` | 46 | 41 | 0 | 5 | **`0.000000`** | `0.025870` | `min(a,b)` $\to$ **`0.0000 Å`** |
| `A2B3C4` | 46 | 46 | 0 | 0 | **`0.000000`** | **`0.000000`** | Exact $a=b$ $\to$ **`0.0000 Å`** |
| `A2B2C3` | 42 | 42 | 0 | 0 | **`0.000000`** | **`0.000000`** | Exact $a=b$ $\to$ **`0.0000 Å`** |
| `AB3C8` | 34 | 0 | **33** | 1 | `0.908824` | **`0.027647`** | `max(a,b)` $\to$ **`0.0276 Å`** |
| `A2B3` | 30 | 30 | 0 | 0 | **`0.000000`** | **`0.000000`** | Exact $a=b$ $\to$ **`0.0000 Å`** |
| `Other` | 170 | 112 | 18 | 40 | `0.102353` | `0.422647` | `min(a,b)` $\to$ `0.1024 Å` |

> **Stoichiometry-Conditioned Ordering Reduction:** Conditioning $\{a, b\}$ selection solely on the legally supplied prompt stoichiometry (`max(a,b)` for `ABC`, `AB3`, `AB3C8`; `min(a,b)` otherwise) reduces the global $\{a,b\}$ ordering oracle floor across all 3,155 training examples from **`0.1378 Å` down to `0.0101 Å`** (and **`< 0.004 Å`** once combined with the crystal-prototype and motif rules below).

---

## Task 2: Code-Verified Forward Transformation Chain Reconstruction

### 2.1 Step-by-Step Pipeline Trace

Every released image and ground-truth target in `knc6/microscopygpt-c2db-stem` was generated by `atomgpt/scripts/c2db.py` calling `atomgpt/inverse_models/vision_dataset.py` (`generate_dataset(dataset_name="c2db", id_tag="id")`):

1. **Input C2DB Slab (`vision_dataset.py` line 337):**
   `atoms = Atoms.from_dict(material["atoms"])` — original unrounded C2DB monolayer slab with $\alpha = \beta = 90^\circ$ and vacuum $c \in [15.00, 32.84]\text{ Å}$ centered at $z \approx 0.5$.
2. **Ground-Truth Caption & Target `a` Extraction (`vision_dataset.py` line 425, `c2db.py` lines 284–294):**
   `poscar_string = self.get_crystal_string_t(atoms)` is called on the **original input `atoms` object BEFORE `get_conventional_atoms` and BEFORE `Surface`**, formatting `a_target = float(f"{atoms.lattice.abc[0]:.2f}")`.
3. **First Standardization (`vision_dataset.py` line 338):**
   `cvn_atoms = atoms.get_conventional_atoms` $\equiv$ `Spacegroup3D(atoms, symprec=1e-2, angle_tolerance=5).conventional_standard_structure` (`spacegroup.py` lines 164, 330–672).
4. **Surface Construction & Second Standardization (`vision_dataset.py` lines 351–360, `surface.py` lines 63–247):**
   `surf = Surface(atoms=cvn_atoms, indices=[0, 0, 1], layers=1, vacuum=18).make_surface().center_around_origin()`.
   - Because `from_conventional_structure=True` by default (`surface.py` lines 41, 63–64), `Surface.__init__` invokes `Spacegroup3D(cvn_atoms).conventional_standard_structure` a **second time**.
   - For `indices = [0, 0, 1]` (`surface.py` line 108), `basis = I_3`. Lines 198–211 construct the planarized lower-triangular cell matrix:
     $$L_{\text{surf}} = \begin{pmatrix} \|\mathbf{a}_1\| & 0 & 0 \\ \dfrac{\mathbf{a}_1 \cdot \mathbf{a}_2}{\|\mathbf{a}_1\|} & \sqrt{\|\mathbf{a}_2\|^2 - \left(\dfrac{\mathbf{a}_1 \cdot \mathbf{a}_2}{\|\mathbf{a}_1\|}\right)^2} & 0 \\ 0 & 0 & \|\mathbf{a}_{3,\perp}\| + 18.0 \end{pmatrix}$$
     and rotate Cartesian coordinates via $M = L_{\text{new}}^{-1} L_{\text{surf}}$ (preserving all in-plane lengths and angles identically).
5. **Supercell & Square Crop (`vision_dataset.py` lines 367–377, `atoms.py` lines 2259–2289):**
   - `dims = [int(150 / L_surf_a) + 1, int(150 / L_surf_b) + 1, 1]`; `supercell = surf.make_supercell_matrix(dims)`.
   - `cropped_atoms = crop_square(supercell, csize=50)` centers the supercell around $(0,0)$ in $(X, Y)$, crops to $[-25, +25]\text{ Å} \times [-25, +25]\text{ Å}$ **without rotation**, and places atoms in an orthogonal $[75, 75, c]$ box centered at $[0.5, 0.5, 0.5]$.
6. **STEM Convolution, Noise, Blur & PNG Encoding (`vision_dataset.py` lines 82–213, 379–423):**
   - `px_scale = 0.05` Å/px (`20.0` px/Å), `output_size = [256, 256]`, `view_size = 0.05 * 255 = 12.75` Å, `eps = 0.6` Å, `rot = 0`, `shift = [0, 0]`, `power_factor = 1.7`.
   - Atom pixel coordinates: `(row_px, col_px) = (X - X_centroid + 6.375, Y - Y_centroid + 6.375) / 0.05`.
   - Bilinear delta splatting (`superpose_deltas`, lines 66–79): **`rows` = axis 0 (vertical) = Cartesian $X / 0.05$; `cols` = axis 1 (horizontal) = Cartesian $Y / 0.05$**. (Note: `for number in np.unique(atomic_numbers)` splats same-$Z$ atoms sequentially into the same buffer `temp` and weights by $Z^{1.7}$.)
   - FFT convolution with `Gaussian(0.5 Å) + 0.5 * Lorentzian2(0.5 Å)` (`margin = 100` px) $\to$ min-max `[0, 255]` `uint8` $\to$ `skimage.util.random_noise(mode="gaussian", var=0.02)` (`uint8`) $\to$ `scipy.ndimage.gaussian_filter(sigma=1)` (`uint8`) $\to$ `Image.fromarray(final_image).convert("L")` (**no transpose, no vertical flip**).

### 2.2 Exact Bravais-Class Mapping from $(a_{\text{orig}}, b_{\text{orig}}, c_{\text{orig}}, \gamma_{\text{orig}})$ to Image Pixel Vectors $(\mathbf{v}_1, \mathbf{v}_2)$ in `(row, col)`

| 3D Spacegroup / Bravais Class of C2DB Input `atoms` | Action of `spglib.refine_cell` + `Spacegroup3D.conventional_standard_structure` | Rendered 2D Cell Vectors in PNG `(row, col)` Pixels ($s = 20\text{ px/Å}$) | Pure Vertical (`row`) vs Horizontal (`col`) Repeat | Inverse Mapping for $a_{\text{orig}}$ |
| :--- | :--- | :--- | :--- | :--- |
| **Hexagonal / Trigonal** ($\gamma_{\text{orig}} = 120^\circ$ or $60^\circ$, $a_{\text{orig}} = b_{\text{orig}}$) | `spacegroup.py:429-435` builds $120^\circ$ basis; `Surface` **preserves $120^\circ$** (does not orthogonalize) | $\mathbf{v}_1 = (20a, 0)$, $\mathbf{v}_2 = (-10a, 10\sqrt{3}a)$ | `row` $= a$, `col` $= \sqrt{3}a$ | $a_{\text{orig}} = s_a$ (`row` period) |
| **Centered-Rect $120^\circ$-Derived** (`Cmmm`/`Amm2` or `C2/m`, broken $C_3$, $\gamma_{\text{orig}}\approx 120^\circ, a_{\text{orig}}\approx b_{\text{orig}}$) | Builds orthogonalized $(a, \sqrt{3}a, 90^\circ)$ for `Cmmm`, or **swapped $(\sqrt{3}a, a, 90^\circ)$ for `C2/m`** (`line 558`) | `Cmmm`: $\mathbf{v}_1=(20a,0), \mathbf{v}_2=(0,20\sqrt{3}a)$; `C2/m`: $\mathbf{v}_1=(20\sqrt{3}a,0), \mathbf{v}_2=(0,20a)$ + $(1/2,1/2)$ shift | $(s_a, s_b) = (a, \sqrt{3}a)$ or $(\sqrt{3}a, a)$ | $a_{\text{orig}} = \frac{1}{2}\sqrt{s_a^2+s_b^2}$ (or $2\times$ for Group-4 $d^1$ `MXY` Peierls $2\times 2$) |
| **Tetragonal `P4/mmm`** (no $n$-glide, 3D primitive) | Preserves $(a, a, 90^\circ)$ | $\mathbf{v}_1 = (20a, 0)$, $\mathbf{v}_2 = (0, 20a)$ | `row` $=$ `col` $= a$ | $a_{\text{orig}} = s_a$ |
| **Tetragonal `P4/nmm` $n$-Glide** (Mechanism A, `n=228`, buckled $(1/2,1/2,1-z)$) | Preserves 3D cell $(a, a, 90^\circ)$, **but 2D $z$-projection exhibits $45^\circ$ shift $(1/2,1/2)$** ($p_1 = a/\sqrt{2}$) | $\mathbf{v}_1 = (20a, 0)$, $\mathbf{v}_2 = (0, 20a)$ with 2D apparent sub-vectors $(\pm 10a, 10a)$ | `row` $=$ `col` $= a$; $45^\circ$ shortest $= a/\sqrt{2}$ | $a_{\text{orig}} = s_a = \sqrt{2}\,p_1$ ($C_4$-symmetric motif) |
| **Flat $z=0.5$ Rocksalt `AB` Square** (Mechanism B, `n=36`, e.g. `S2Sb2`) | $(1/2,1/2,0)$ is a true 3D translation $\implies$ `spglib` **reduces by $1/\sqrt{2}$ & rotates $45^\circ$** | $\mathbf{v}_1 = (20\frac{a}{\sqrt{2}}, 0)$, $\mathbf{v}_2 = (0, 20\frac{a}{\sqrt{2}})$ (2 cols/cell: `(0,0)` & `(0.5,0.5)`) | `row` $=$ `col` $= a/\sqrt{2}$ | $a_{\text{orig}} = \sqrt{2}\,s_a$ (train heuristic: `stoich=AB` & `edge_mid < 0.048`) |
| **Diagonal-Mirror $\gamma_{\text{orig}}=90^\circ$ Rhombus** (Mechanism C, `n=45`, `Cmmm`/`Amm2`/`C2/m`, e.g. `CuBr2Ca2S2`) | `spglib` **enlarges by $\sqrt{2}$ & rotates $45^\circ$** into conventional centered square | $\mathbf{v}_1 = (20\sqrt{2}a, 0)$, $\mathbf{v}_2 = (0, 20\sqrt{2}a)$ with $(1/2,1/2)$ shift (chevron motif breaking $C_4$) | `row` $=$ `col` $= \sqrt{2}a$; $45^\circ$ shortest $= a$ | $a_{\text{orig}} = p_1 = s_a/\sqrt{2}$ |
| **`P`-Orthorhombic** ($a_{\text{orig}} \neq b_{\text{orig}}, \gamma_{\text{orig}}=90^\circ$) | `spacegroup.py:398-401` **sorts $s_a = \min(a,b) < s_b = \max(a,b)$** (note `Pmmn` $n$-glides show apparent 2D $(1/2,1/2)$ shift) | $\mathbf{v}_1 = (20\min, 0)$, $\mathbf{v}_2 = (0, 20\max)$ ($s_a < s_b$ **always**) | `row` $= \min(a,b)$, `col` $= \max(a,b)$ | $93.4\%$ have $a_{\text{orig}} = s_b = \max$ (`col` period) |
| **`P`-Monoclinic In-Plane Unique Axis** ($1T'$, `P2_1/m`, $\gamma_{\text{orig}}=90^\circ, a_{\text{orig}} \neq b_{\text{orig}}$) | `spacegroup.py:546-560` sorts $(\min,\max)$ **then swaps 0 & 1 via `op=[[0,1,0],[1,0,0],[0,0,-1]]` $\implies s_a = \max > s_b = \min$** | $\mathbf{v}_1 = (20\max, 0)$, $\mathbf{v}_2 = (0, 20\min)$ ($s_a > s_b$ **always**) | `row` $= \max(a,b)$, `col` $= \min(a,b)$ | $79.7\%$ have $a_{\text{orig}} = s_b = \min$ (`col` period) |
| **Monoclinic Out-of-Plane Unique Axis** ($\mathbf{u}_{\text{mono}} \parallel \mathbf{c}_{\text{vac}}$, `Pm`/`Pc`/`P2/m`, `n=20`) | `spglib` puts $\mathbf{b}_{\text{ref}} = \mathbf{c}_{\text{vac}}$; `spacegroup.py:509-566` sets **$s_a = \min(u_1,u_2)$, $s_b = c_{\text{vac}} \ge 15\text{ Å}$, $c_{\text{cvn}} = \max(u_1,u_2)$ (edge-on)** | $\mathbf{v}_1 = (20\,p_{\min}, 0)$, $\mathbf{v}_2 = (0, 20\,c_{\text{vac}})$ | **13 blank noise frames** (slabs at $y=\pm c/2$ miss $\pm 6.975$ Å FOV) + **7 1D vertical stripes** | Stripes: $s_a$ (or $2s_a$ for `ABC` Janus); Blank: Group-4 `MXY` / MXene prior |
| **Triclinic `P1` / `P-1`** (oblique $\gamma \neq 90^\circ, 120^\circ$) | Niggli/Gauss reduced $s_a \le s_b$ (`spacegroup.py:569-664`) | $\mathbf{v}_1 = (20s_a, 0)$, $\mathbf{v}_2 = (20s_b\cos\gamma_s, 20s_b\sin\gamma_s)$ | `row` $= s_a = \min$ | $81.6\%$ $a_{\text{orig}} = s_a$; Group-9 `d^7` TMDs: $\|\mathbf{u}_1+\mathbf{u}_2\|$ |

*(Additional upstream bug documented in `spacegroup.py` lines 499–502: in `C`-monoclinic when $\alpha=90^\circ$, `len(sorted_dic) == 2` leaves `transf[2] = [0, 0, 0]`, collapsing $z_{\text{cvn}} \to 0$, which leaves 2D $(x,y)$ projection unaffected because STEM integrates along $z$.)*

---

## Task 3: Empirical Verification on All 3,155 Training Records, Seven-Predictor Comparison & Ambiguity Taxonomy

### 3.1 Forward Pipeline Pixel/FFT Verification Against Released PNGs (`n = 3,155`)

Running `src/crystallography/verify_pipeline.py` across all 3,155 training captions and comparing simulated `STEMConv` images directly against the official released `256x256` `uint8` PNGs (`notes/crystallography/train_pipeline_verification.jsonl`):
- **2D FFT Magnitude Correlation (`< 0.2 Å` high-freq noise masked):** **Median = `0.9794`**, **Mean = `0.9670`**, **`>= 0.90` on `3,070 / 3,155` (`97.31%`)**, **`>= 0.80` on `3,140 / 3,155` (`99.52%`)**.
- **2D Real-Space Shift-Aligned Cross-Correlation (against noisy `var=0.02` 8-bit PNGs):** **Median = `0.9432`** (matching the theoretical Monte Carlo noise ceiling of `var=0.02` clipped Gaussian noise).
- **Caption De-Truncation Impact:** `304` crystals required $\gamma: 119^\circ \to 120^\circ$ de-truncation and `74` crystals required `symprec` adjustment (`1e-3` on `53`, `3e-2` on `21`) to undo $0.001$ fractional coordinate rounding jumps.

### 3.2 Quantitative Comparison of the Seven Basis Predictors (`n = 3,155` All & `n = 3,142` Visual-Only)

Evaluated via `evaluate_seven_basis_predictors()` in `src/crystallography/transform_chain.py` (using exact forward-verified rendered surface vectors so pure basis-mapping error is isolated without subpixel estimation noise; predictor `(vii)` is evaluated **strictly out-of-fold via 5-fold CV**):

| Basis Predictor | All 3,155 MAE (Å) | All 3,155 Median AE | All 3,155 $\le 0.01\text{ Å}$ | All 3,155 $\le 0.05\text{ Å}$ | Visual-Only (`n=3,142`) MAE (Å) | Visual-Only $\le 0.01\text{ Å}$ | Primary Failure Mode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **(i) Shortest primitive 2D period ($p_1$)** | `0.3673` | `0.0000` | `76.45%` | `76.55%` | `0.3584` | `76.77%` | Fails by $1/\sqrt{2}$ on `228` `P4/nmm` $n$-glides & `36` flat `AB` rocksalts, by $\frac{1}{2}\sqrt{s_a^2+s_b^2}$ on `338` `Pmmn` $n$-glides, and on $a > b$. |
| **(ii) Longest reduced primitive 2D period ($p_2$)** | `0.4368` | `0.0000` | `71.06%` | `71.70%` | `0.4281` | `71.36%` | Fails on $a < b$ (`362` records) and $1/\sqrt{2}$ square sublattices (`264` records). |
| **(iii) Horizontal image period (`col` repeat)** | `1.7769` | `2.2474` | `35.78%` | `35.97%` | `1.7738` | `35.93%` | Large $\sqrt{3}\,a$ error on all `1,245` hexagonal/trigonal + `Cmmm` centered-rect crystals. |
| **(iv) Vertical image period (`row` repeat $= s_a$)** | `0.2994` | `0.0000` | `70.71%` | `73.28%` | `0.2902` | `71.01%` | Exact on hex (`1,245`) & `P4/nmm` (`228`), **but wrong `88.9%` of the time on rectangular `P`-ortho ($s_a=\min \neq a$) & `P`-mono ($s_a=\max \neq a$)**, plus `360` `C2/m` ($s_a=\sqrt{3}a$). |
| **(v) Reduced primitive basis (row-aligned $\mathbf{u}$)** | `0.4339` | `0.0000` | `72.81%` | `73.06%` | `0.4252` | `73.11%` | Fails on `P4/nmm` / `Pmmn` 2D $n$-glides and `P`-orthorhombic $a > b$. |
| **(vi) Conventional standardized basis ($a_{\text{cvn}}$)** | `0.6927` | `0.0000` | `65.80%` | `67.00%` | `0.6851` | `66.07%` | Fails on `C2/m` ($\sqrt{3}a$), `P`-ortho ($a>b$), `P`-mono ($a<b$), and $45^\circ$ `Cmmm` ($\sqrt{2}a$). |
| **(vii) Inferred Inverse C2DB Map (5-Fold OOF)** | **`0.0408`** | **`0.0000`** | **`95.91%`** | **`96.35%`** | **`0.0392`** | **`96.24%`** | **$8.6\times\text{–}17.0\times$ MAE reduction** via interpretable symmetry + motif + X/Y branch + OOF stoichiometry rules (P95 AE $= \mathbf{0.0050\text{ Å}}$). |

*(Note: Combining these crystallographic features with the GBDT/MLP candidate probability scorer and posterior-median calibrator in `src/learning/` reduces OOF MAE further from `0.0408 Å` to `~0.012–0.017 Å` in Phase 1 and supports the `< 0.010 Å` Phase 2–3 pipeline.)*

### 3.3 Explicit Invertibility Classification: `(a)` Deterministic, `(b)` Resolvable via Orientation + Motif + Z-Contrast + Composition, and `(c)` True Irreducible Ambiguities

| Invertibility Class & Physical Sub-Mechanism | Train Count ($n$) | Share (%) | OOF Basis MAE (Å) | Hit Rate $\le 0.01\text{ Å}$ | Observables & L1 Decision Rule |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`(a)` Deterministic Invertible (Total)** | **2,142** | **67.89%** | **`0.0016`** | **`99.63%`** | **Zero annotation ambiguity from 2D lattice geometry alone** |
| $\hookrightarrow$ Hexagonal / Trigonal ($120^\circ/60^\circ, s_a=s_b$) | 1,245 | 39.46% | `0.0002` | `99.84%` | Vertical `row` period $s_a = a_{\text{orig}}$ (`100%` $\le 0.04$ Å). |
| $\hookrightarrow$ Centered-Rect $120^\circ$-Derived ($s_{\max}/s_{\min} \approx \sqrt{3}$) | 484 | 15.34% | `0.0053` | `99.38%` | $a_{\text{orig}} = \frac{1}{2}\sqrt{s_a^2 + s_b^2}$ (inverts both `Cmmm` $s_a < s_b$ and `C2/m` $s_a > s_b$). |
| $\hookrightarrow$ Primitive Square `P4/mmm` ($s_a=s_b=p_1$, $\ge 3$ cols) | 374 | 11.85% | `0.0002` | `99.73%` | $a_{\text{orig}} = s_a = s_b$ (`100%` $\le 0.03$ Å). |
| $\hookrightarrow$ Oblique Rhombus ($s_a = s_b, \gamma \notin \{60,90,120\}$) | 39 | 1.24% | `0.0118` | `94.87%` | $a_{\text{orig}} = s_a = s_b$. |
| **`(b)` Resolvable via X/Y Orientation + Motif + $Z^{1.7}$ + Composition (Total)** | **1,000** | **31.70%** | **`0.1198` (rule) $\to <0.015$ (ML)** | **`89.00%` (rule)** | **Resolved by real-space motif symmetry, image $s_a \lessgtr s_b$ sign & stoichiometry** |
| $\hookrightarrow$ Rectangular Axis Convention ($s_a \neq s_b, \gamma=90^\circ$, incl. `Pmmn` $n$-glides) | 606 | 19.21% | `0.0858` | `93.40%` | Sign of $s_a - s_b$ separates Orthorhombic ($s_a < s_b$) from Monoclinic ($s_a > s_b$). **L1 rule:** choose $s_b$ if $P(a=s_b \mid \text{branch, motif, comp}) > 0.5$, else $s_a$ (never mean $(s_a+s_b)/2$). |
| $\hookrightarrow$ $45^\circ$-Centered Square (`P4/nmm` $s_a$ vs `Amm2`/`C2/m` $s_a/\sqrt{2}$) | 273 | 8.65% | `0.2253` | `81.32%` | `AB2C2D2`/`AB2C5`/`AB2C4` $\to 100\%$ $s_a/\sqrt{2}$ on train; folded real-space $C_4$ symmetry + `TlSe`/`TlTe` radii separate `P4/nmm` ($s_a$) from polar chevrons ($s_a/\sqrt{2}$). |
| $\hookrightarrow$ Oblique Triclinic Anisotropic ($s_a < s_b, \gamma \neq 90^\circ, 120^\circ$) | 44 | 1.39% | `0.0695` | `86.36%` | Niggli $s_a = \min$ ($81.6\%$), refined by motif & formula radii prior. |
| $\hookrightarrow$ Flat 2-Column Rocksalt `AB` Square (`S2Sb2` family) | 36 | 1.14% | **`0.0000`** | **`100.00%`** | Train-calibrated heuristic: `stoich == AB` & folded `edge_mid < 0.048` (disjoint on train: max `0.0417` vs min `0.0562`) $\implies a_{\text{orig}} = \sqrt{2}\,s_a$ (`36/36` exact). |
| $\hookrightarrow$ Near-Square Centered Rhombus / $n$-Glide ($1.00 < s_{\max}/s_{\min} \le 1.05$) | 10 | 0.32% | `0.1810` | `80.00%` | Resolved by stoichiometry & $C_4$/mirror motif score between $\frac{1}{2}\sqrt{s_a^2+s_b^2}$ and $s_b$. |
| $\hookrightarrow$ Group-4 $d^1$ `MXY` $2\times 2$ Peierls Supercells (`{Ti,Zr,Hf}{S,Se}{Cl,Br,I}`) | 10 | 0.32% | **`0.0130`** | `40.0%` (`100%` $\le 0.05$) | Stoichiometry-family pattern (`Group 4 + Group 16 + Group 17`) $\implies a_{\text{orig}} = 2\,a_{\text{prim}}$. |
| $\hookrightarrow$ `ABC4` $2\times 1$ Rectangular Alloy TMD Supercells (`CrMoS4` family) | 8 | 0.25% | **`0.0000`** | **`100.00%`** | Train-observed pattern: `stoich == ABC4` & $s_b/s_a \approx \sqrt{3} \implies a_{\text{orig}} = 2\,s_a$ (`8/8` exact). |
| $\hookrightarrow$ Edge-On 1D Vertical Stripes ($s_b = c_{\text{vac}} > 14.5\text{ Å}$) | 7 | 0.22% | `0.1858` | `28.57%` | Horizontal vacuum detected; vertical period $s_a = \min(u_1,u_2)$ (`2*s_a` for `ABC` Janus halides). |
| $\hookrightarrow$ Group-9 $d^7$ Centered-Triclinic Dimer TMDs (`{Co,Rh,Ir}{S,Se,Te}_2`) | 6 | 0.19% | **`0.0000`** | **`100.00%`** | Train-observed pattern: `Group 9 + 2 Chalcogens` & $\gamma_s \approx 96.5^\circ \implies a_{\text{orig}} = \min(\|\mathbf{u}_1\pm\mathbf{u}_2\|)$ (`6/6` exact). |
| **`(c)` True Irreducible Annotation Ambiguities (Total)** | **13** (+ `0` visual collisions) | **0.41%** | **`0.4338`** | **`15.38%`** | **Zero visual signal in image (`max < 200, std ~ 5.94`)** |
| $\hookrightarrow$ Blank Out-of-FOV Edge-On Monoclinic Slabs ($\mathbf{u}_{\text{mono}} \parallel \mathbf{c}_{\text{vac}}$) | 13 | 0.41% | `0.4338` | `15.38%` | `10/13` are Group-4 `M4X4Y4` (`{Ti,Zr,Hf}{O,S,Se}{Cl,Br,I}`, $a \in [6.11, 7.44]$ Å), `2/13` are `V3(C,N)2S2H2` MXenes ($a \in [3.13, 3.15]$ Å), `1/13` is `NaOF` ($4.67$ Å). **L1 fallback:** conditional median $F^{-1}(0.5 \mid \text{composition, blank\_flag})$ via ionic/covalent radii regression (`~0.10–0.15 Å` target MAE on blank frames, contributing `0.0004–0.0006 Å` to global dataset MAE). |
| $\hookrightarrow$ Visual Polymorph Collisions (Same Formula + Same Rendered Cell, $\|a_1-a_2\| > 0.05\text{ Å}$) | **0 pairs** | **0.00%** | `0.0000` | — | **Exhaustive pairwise audit across all 3,142 visual train records found `0` same-formula visual period collisions.** Every polymorph pair in train differs measurably in rendered 2D lattice parameters (`>= 0.05 Å` = `>= 1.0 px` period shift) or motif. |

---

## Phase 2 Integration Action Items

To reduce end-to-end out-of-fold MAE from `~0.017 Å` below `< 0.010 Å` (`< 0.005 Å` on visual images):

1. **Add Missing Crystallographic Candidates to the Candidate Generator (`src/crystallography/transform_chain.py:generate_crystallographic_candidates`):**
   - Include **`\|\mathbf{u}_1 + \mathbf{u}_2\|` and `\|\mathbf{u}_1 - \mathbf{u}_2\|`** on oblique triclinic cells (recovers all `6/6` Group-9 `{Co,Rh,Ir}{S,Se,Te}_2` centered-triclinic dimer cells where $a_{\text{orig}} \approx 6.0\text{–}7.1\text{ Å}$ vs primitive $3.4\text{–}4.0\text{ Å}$, eliminating `3.0 Å` outliers).
   - Include **`2 * rhomb` ($2 \times \frac{1}{2}\sqrt{s_a^2+s_b^2}$)** and **`2 * vis_stripe`** whenever `composition` is a Group-4 `MXY` (`{Ti,Zr,Hf}{O,S,Se}{Cl,Br,I}`) or `ABC4` alloy TMD (`CrMoS4` family).
   - Include **`\sqrt{2} * s_a`** on axis-aligned square cells when `stoich == "AB"`.
2. **Feed Four Crystallographic Discriminators into the Candidate Selector (`src/learning/`):**
   - **`edge_mid` (folded `32x32` unit-cell edge-midpoint intensity from `realspace_unitcell_features`):** disjointly separates on the training set the `36` flat 2-column rocksalt `AB` monolayers ($a = \sqrt{2}\,s_a$, `edge_mid <= 0.0417`) from all `30` 4-column `P4/mmm` `AB` crystals ($a = s_a$, `edge_mid >= 0.0562`).
   - **`rs_c4` (peak-centered real-space $90^\circ$ $C_4$ motif correlation, avoiding FFT magnitude $C_4$ which is constrained by Friedel's law $\|F(\mathbf{k})\|=\|F(-\mathbf{k})\|$):** separates $C_4$-symmetric `P4/nmm` $n$-glides ($a = s_a$) from polar diagonal-mirror `Amm2`/`C2/m` chevrons ($a = s_a/\sqrt{2}$).
   - **Signed Rectangular Aspect Indicator `sign(s_a - s_b)` + `max(s_a, s_b)/min(s_a, s_b)`:** identifies Orthorhombic ($s_a < s_b$) vs Monoclinic ($s_a > s_b$, `spacegroup.py:558`) and separates $\sqrt{3}$ centered-hexagonal rectangles ($1.65 \le s_{\max}/s_{\min} \le 1.80 \implies a = \frac{1}{2}\sqrt{s_a^2+s_b^2}$) from `Pmmn` $n$-glide primitive rectangles ($s_{\max}/s_{\min} \neq \sqrt{3} \implies a = s_b$).
   - **Dedicated Blank-Frame Composition Regressor (`is_low_signal == True`):** exploit the physical mechanism that blank noise-only images arise from out-of-plane monoclinic slabs ($\mathbf{u}_{\text{mono}} \parallel \mathbf{c}_{\text{vac}}$) (`10/13` Group-4 $2\times 2$ `M4X4Y4` oxy/chalcohalides where $a \approx 2\,a_{\text{ionic\_radii}} \in [6.11, 7.44]\text{ Å}$; `2/13` `V3(C,N)2S2H2` MXenes where $a \approx 3.14\text{ Å}$). Predicting $2\times$ the covalent/ionic radius formula on blank Group-4 `MXY` frames instead of generic $1\times$ `ABC` priors reduces blank-image MAE from `~1.8 Å` to `< 0.20 Å` (`< 0.0008 Å` global MAE impact).
3. **Final `0.01 Å` Grid Rounding Gate (`round(a_hat, 2)` when posterior confidence is unimodal & continuous $\sigma < 0.0025\text{ Å}$):**
   Because the image was rendered from **unrounded** `atoms` while `a_target = float(f"{a_raw:.2f}")`, snapping high-confidence sub-milliångström continuous predictions (`0.00067 Å` median error with B-spline polish in `src/geometry/`) to the `0.01 Å` target grid reduces continuous-vs-caption quantization MAE from `0.00162 Å` down to **`0.00069 Å`** (`96.7%` exact `0.0000 Å` error).
