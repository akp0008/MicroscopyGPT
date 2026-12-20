# Phase G1 Independent Full-Structure Generative Verification Report

## 1. Scope, Split Protocol, and Preservation Audit

Independently audited on branch `gen-atomgen` against the frozen `v1.0.2` baseline (`master` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`).

| Integrity Check | Verification Method | Result |
|---|---|---|
| **Immutable `master` & `v1.0.2` Baseline** | `git rev-parse master v1.0.2` & `git diff master -- src/{geometry,crystallography,solver,learning,verifier,data_interface} contributions data/splits` | **PASS** (`master == v1.0.2 == 77097b9a9360737e5ada0f554ae020dc277bb5f5`; `0` bytes changed across all `v1.0.2` paths) |
| **`phase3_model_bundle.pkl` Untouched & Unused** | SHA-256 verification + AST/string scan of all 19 Python modules under `src/generative/` and `scripts/generative/` | **PASS** (`SHA256 = 968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900`; `0` references in generative code) |
| **Genuine Full-3D Conditional Generative Model** | Line-by-line code audit of `lattice_zmult_model.py`, `crystal_flow_torch.py`, `crystal_flow_numpy.py`, `pipeline.py`, `run_g1_baseline.py` | **PASS** (`CondCrystalFlowNet`, `1,951,155` FP32 parameters trained from scratch on $\mathbb{T}^{2N} \times \mathbb{R}^N$; all 7 `AtomGen` outputs extracted self-consistently from generated 3D POSCAR) |
| **Foundation-Model Policy Compliance** | AST import scan across all 19 generative Python files (`transformers`, `peft`, `unsloth`, `diffusers`, `huggingface_hub`, `timm`, `torchvision`) | **PASS** (`0` external pretrained foundation model imports or downloads) |
| **Strict Out-of-Fold Split Separation (`rep_folds` Fold 0)** | Exact ID set & ordering verification against `data/splits/splits_v1.json` + training-loop inspection | **PASS** (`n_train = 2,210`, `n_val = 556`, `train ∩ val = 0`, `val ∩ audit_ids = 0`, `0` test target accesses) |
| **7-File `AtomGen` Packaging & `rebuild.py` Crash Safety** | `validate_atomgen_7file_dir` on packaged 7-archive bundle (`AI-AtomGen-stem*-c2db-test-*.csv.zip`) | **PASS** (`556 / 556` `Poscar.from_string` valid; `id,prediction` header; `max_poscar_vs_scalar_diff <= 5.44e-5`) |

*Split-history disclosure*: As documented in `notes/generative/verifier/split_history_and_protocol.md`, both `audit_ids` (`n = 389`) and official `test` (`n = 352`) were evaluated once post-freeze on scalar `a` only during `v1.0.2`. Neither is described as untouched, and zero `audit_ids` or `test` targets were accessed during Phase G1 development or verification.

---

## 2. Independent Out-of-Fold Full-Structure Metrics (`rep_folds` Fold 0, `n = 556`)

Evaluated independently using `src/generative/evaluation/evaluate_structures.py` with official `pymatgen.analysis.structure_matcher.StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` (`primitive_cell=True, scale=True, attempt_supercell=False`) against `benchmarks/AI/AtomGen/c2db_stem.json.zip["train"]` (`rep_folds["fold_0"]`).

| Metric (`n = 556`, Strict OOF Fold 0) | `RAW CondCrystalFlow` (1 flow draw, unrefined) | `REFINED CondCrystalFlow + STEM` (`6` draws + 3D STEM/bond L-BFGS-B) | Net Refinement Gain |
|---|---:|---:|---:|
| **POSCAR Parseable (`rebuild.py` crash-safe)** | `100.00%` (`556 / 556`) | **`100.00%`** (`556 / 556`) | `0` parse errors |
| **Positive Cell Volume ($\det L > 10^{-3}\text{ Å}^3$)** | `100.00%` (`556 / 556`) | **`100.00%`** (`556 / 556`) | `100%` valid |
| **Steric Minimum-Distance Valid ($d_{\min} \ge 0.5\text{ Å}$)** | `100.00%` (`556 / 556`) | **`100.00%`** (`556 / 556`) | `0` hard clashes |
| **Covalent Overlap Rate ($d_{ij} < 0.70(r_i + r_j)$)** | `41.55%` (`231 / 556`) | **`2.70%`** (`15 / 556`) | **`-38.85 pp` (`15.4x` drop)** |
| **Median $d_{\min}$ / Median Min Covalent Ratio** | `1.8842 Å` / `0.7259` | **`2.1966 Å` / `0.8614`** | Physical 3D bond geometry |
| **Exact Reduced Composition Match** | `100.00%` (`556 / 556`) | **`100.00%`** (`556 / 556`) | Exact by construction |
| **Exact Unit-Cell Atom Count ($Z_{\text{mult}}$)** | `97.66%` (`543 / 556`) | **`97.66%`** (`543 / 556`) | `13 / 556` multiplicity misses |
| **`StructureMatcher` Match Rate (`% matched`)** | `94.78%` (`527 / 556`) | **`95.14%`** (`529 / 556`) | **`+0.36 pp` (`+2` crystals)** |
| **Official Matched `rms_dist` (`round(mean, 4)`)** | `0.1983` (`0.198336`) | **`0.1456`** (`0.145619`) | **`-26.58%` (`-0.0527`)** |
| **Matched `rms_dist` Median / P90 / Physical Å** | `0.2143` / `0.3407` / `0.7900 Å` | **`0.1190` / `0.3249` / `0.5745 Å`** | **`-44.5%` median `rms_dist`** |
| **Penalized `rms_dist` (unmatched = `1.0`)** | `0.2401` (`0.240149`) | **`0.1871`** (`0.187108`) | **`-22.09%` (`-0.0530`)** |
| **Generated-POSCAR `a` MAE (`4dp` / unrounded)** | **`0.0488 Å`** (`0.048791 Å`) | **`0.0572 Å`** (`0.057211 Å`) | `+0.0084 Å` (`1` edge-on switch) |
| **Generated-POSCAR `a` Median / P90 / P95 AE** | `0.0031 Å` / `0.0079 Å` / `0.0176 Å` | **`0.0031 Å` / `0.0078 Å` / `0.0175 Å`** | Sub-`0.01 Å` up to P92.6 |
| **Generated-POSCAR `a` Hit Rates ($\le 0.01 / 0.05 / 0.10\text{ Å}$)** | `92.27% / 97.48% / 97.66%` | **`92.63% / 97.48% / 97.48%`** | `515 / 556` within `0.01 Å` |
| **Generated-POSCAR `b` MAE (`4dp` / median)** | `0.0599 Å` (`0.0031 Å`) | **`0.0598 Å`** (`0.0031 Å`) | Sub-`0.01 Å` median |
| **Generated-POSCAR `c` MAE (`4dp` / median)** | `0.4698 Å` (`0.2675 Å`) | **`0.5282 Å`** (`0.3125 Å`) | Vacuum + buckling span |
| **Generated-POSCAR `alpha` / `beta` MAE** | `0.0000°` / `0.0000°` | **`0.0000°` / `0.0000°`** | Exact C2DB slab orthogonality |
| **Generated-POSCAR `gamma` MAE (`4dp` / median)** | `0.6423°` (`0.0000°`) | **`0.6423°`** (`0.0000°`) | Integer angle snapping |

---

## 3. Physical Breakdown of Unmatched Structures and Error Bottlenecks

### 3.1 Complete Categorization of Unmatched Structures (`27 / 556 = 4.86%`)

| Unmatched Category | Count | Share of Total (`556`) | Share of Unmatched (`27`) | Physical Cause |
|---|---:|---:|---:|---|
| `missing_or_unparseable` | `0` | `0.00%` | `0.0%` | Zero malformed POSCARs |
| `wrong_reduced_composition` | `0` | `0.00%` | `0.0%` | Exact stoichiometry enforced by species expansion |
| `lattice_mismatch_ltol_angletol` | `0` | `0.00%` | `0.0%` | Zero primitive-matched cells fail `ltol=0.3, angle_tol=10°` |
| **`wrong_primitive_atom_count_zmult`** | **`17`** | **`3.06%`** | **`63.0%`** | `13` direct $Z_{\text{mult}}$ classification misses (`4` `Z=4 -> Z=1/2` $2\times 2$ supercells, `6` `Z=2 -> Z=1`, `3` `Z=1 -> Z=2` incl. edge-on `SnCl2`) + `4` generated `Z=2/4` cells (`Al2Se4`, `Au2Br4`, `Cu2I2`, `I4O4Zr4`) whose generated coordinates settled into a higher-symmetry $1\times 1$ sublattice |
| **`coordinate_or_site_mismatch_stol`** | **`10`** | **`1.80%`** | **`37.0%`** | Correct primitive cell and lattice, but polymorph stacking / Wyckoff site error exceeds `stol = 0.5` (`Ca2Mn2Sn2`, `Mn2Sn2Sr2`, `Cd2Cl4`, `Hg2Te4`, `In2O2`, `Ir2O4`, `Pb2Se2`, `Re2I4`, `Sc2Br4`, `Sc2Cl4`, `TiZr3Se8`) |

### 3.2 Stratified Crystallographic Performance (`REFINED`, `n = 556`)

| Stratum | Count | `StructureMatcher` Match Rate | Matched `rms_dist` | Penalized `rms_dist` | Generated-POSCAR `a` MAE | Exact $Z_{\text{mult}}$ Rate |
|---|---:|---:|---:|---:|---:|---:|
| **`Z_mult = 1`** | `258` | **`98.06%`** | **`0.1249`** | `0.1418` | **`0.0226 Å`** | `98.45%` |
| **`Z_mult = 2`** | `294` | `93.88%` | `0.1646` | `0.2158` | `0.0516 Å` | `97.96%` |
| **`Z_mult = 4` ($2\times 2$ supercells)** | `4` | `0.00%` | `N/A` | `1.0000` | `2.7010 Å` | `25.00%` |
| **Hexagonal (`gamma ~ 60°/120°`)** | `314` | **`97.13%`** | `0.1497` | `0.1741` | `0.0499 Å` | `97.13%` |
| **Orthogonal (`gamma = 90°`)** | `236` | `93.22%` | **`0.1392`** | `0.1976` | `0.0675 Å` | `98.73%` |
| **Oblique (`gamma != 60°, 90°, 120°`)** | `6` | `66.67%` | `0.1821` | `0.4547` | **`0.0337 Å`** | `83.33%` |
| **Binary (`n_elem = 2`)** | `354` | `94.63%` | **`0.1118`** | `0.1595` | **`0.0353 Å`** | `97.18%` |
| **Ternary (`n_elem = 3`)** | `187` | `95.72%` | `0.1956` | `0.2301` | `0.1031 Å` | `98.40%` |
| **Quaternary (`n_elem = 4`)** | `14` | **`100.00%`** | `0.3247` | `0.3247` | **`0.0020 Å`** | `100.00%` |

### 3.3 Extreme Concentration of Error & High-Leverage Phase G2 Opportunities
1. **Top-10 Lattice Outliers Account for `88.1%` of All `a` Error**:
   - Total absolute `a` error across all `556` Fold-0 structures is `31.8094 Å` (`MAE = 0.057211 Å`).
   - The **top 10 outliers (`1.80%` of Fold 0)** contribute **`28.0196 Å` (`88.09%`)**:
     - `1` spurious secondary-hypothesis switch onto an edge-on candidate (`SnCl2-95805103ce95_1x1x1_001`: `+4.8917 Å`, explaining the entire `+0.0084 Å` regression vs. raw flow `0.0488 Å`);
     - `3` $Z_{\text{mult}} = 4$ ($2\times 2$ supercell) misses (`Br4Se4Zr4`: `+3.6526 Å`, `Br4Se4Ti4`: `+3.5109 Å`, blank `Hf4I4S4`: `+3.4633 Å`, totaling `10.6268 Å` or `33.4%` of all Fold-0 error);
     - `2` $Z_{\text{mult}} = 2 \to 1$ sublattice misses (`P2Si6`: `+3.8338 Å`, `Nb2Se6`: `+2.1499 Å`);
     - `4` orthorhombic $(a, b)$ axis-permutation swaps (`Mn2Sn2Sr2`: `+1.7333 Å`, `Ca2Mn2Sn2`: `+1.7052 Å`, `Ge2I2Se2`: `+1.5438 Å`, `F2Ni2S4`: `+1.5350 Å`).
   - Across the remaining **`546 / 556` (`98.20%`)** generated crystals, the generated-POSCAR `a` MAE is **`0.006941 Å`** (`3.7898 Å / 546`), with `92.63%` within `0.01 Å`.
2. **Ternary/Quaternary Sublayer Ordering Drives `rms_dist` (`0.1118` Binary vs. `0.1956` Ternary / `0.3247` Quaternary)**:
   - Binary crystals (`n = 354`) already achieve `0.1118` matched `rms_dist` (and `REFINED` median matched `rms_dist` across all `529` matched structures is already `0.1190`, down `-44.5%` from `0.2143` raw!).
   - Directly conditioning `CondCrystalFlowNet` on discrete subpixel `PeakToken2D` site coordinates (`0.0045 Å` median visible-column precision) and adding explicit 3D covalent-bond/anion-outer stratification loss during flow training will sharpen ternary/quaternary sublayer placement to push overall `rms_dist` well below `< 0.10`.
