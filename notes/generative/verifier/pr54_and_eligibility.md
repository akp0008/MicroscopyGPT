# PR #54 Eligibility Clarification and Code-Verified `AtomGen` 7-File Specification

## 1. Organizer Clarification on `atomgptlab/jarvis_leaderboard` PR #54

Inspection of pull request `#54` on `atomgptlab/jarvis_leaderboard` (*"Add fft_template_gbm: stem_a (lattice a) entry for MicroscopyGPT C2DB challenge"*, opened `2026-12-19T01:26:14Z`, which submitted a scalar `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` prediction from FFT features and tree ensembles) records the organizer's explicit eligibility ruling:

- **Organizer comment (`knc6`, `2026-12-19T15:21:06Z`, `issuecomment-7869560816`)**:
  > *"Thanks for the submission! However, the MicroscopyGPT challenge prize is limited to generative AI models (VLMs, LLMs, or diffusion models,  'AtomGen' subcategory) that reconstruct the crystal structure. FFT-feature-based and tree-ensemble methods that predict only lattice parameter a aren't eligible ."*

- **Author follow-up (`rscbose21`, `2026-12-19T15:37:41Z`, `issuecomment-7869803886`)**:
  > *"Thank you for clarifying the eligibility rule. I understand that the prize entry must be a generative AI model that reconstructs the crystal structure. I will prepare a new generative entry using a conditional diffusion model that generates the full crystal structure, including lattice parameters, angles, atom types and fractional coordinates, from the STEM image and chemical formula..."*

### Implications for Model Architecture and Submission Scope
1. **Full 3D Crystal Structure Generation Required**: A qualifying prize entry under `AI/AtomGen` must be a genuine conditional generative model $p_\theta(\mathcal{S} \mid I, C)$ that reconstructs the complete 3D crystal structure $\mathcal{S} = (a, b, c, \alpha, \beta, \gamma, \{(s_i, u_i, v_i, w_i)\}_{i=1}^{N})$ from the input STEM image $I$ and supplied chemical composition $C$.
2. **Complete 7-File `AtomGen` Submission Suite**: All seven `c2db_stem*` benchmark archives (`stem-c2db-test-rmse` plus `stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae`) must be produced self-consistently from the generated 3D crystal structures.
3. **Preservation of Scalar `v1.0.2` Baseline**: Existing scalar-only `c2db_stem_a` work (`v1.0.2`, PR `#55`) remains preserved without modification as a standalone benchmark record on `master`, while full 3D generative development proceeds independently on branch `gen-atomgen`.

---

## 2. Code-Verified `jarvis_leaderboard` `AtomGen` Specification

Audited directly against `external/jarvis_leaderboard` (`develop` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`, `jarvis_leaderboard/rebuild.py` lines 243–560) and `external/jarvis` (`usnistgov/jarvis` @ `3b0c9d0f0c15759135de857dbc93e010db01eb29`, `jarvis/io/vasp/inputs.py` lines 16–190), using training-split benchmark records only (`test` targets strictly uninspected).

### 2.1 The 7 Required Submission Archives
A complete `AI/AtomGen` C2DB STEM contribution directory `jarvis_leaderboard/contributions/<contribution_name>/` contains `metadata.json`, `run.sh`, and seven single-member `.csv.zip` archives:

| Outer `.csv.zip` Filename | Inner CSV Filename | Reference Benchmark Zip | `rebuild.py` Metric | Output Quantity |
|---|---|---|---|---|
| `AI-AtomGen-stem-c2db-test-rmse.csv.zip` | `AI-AtomGen-stem-c2db-test-rmse.csv` | `benchmarks/AI/AtomGen/c2db_stem.json.zip` | `StructureMatcher` normalized RMSD (`round(mean, 4)`) | Single-line `\n`-escaped JARVIS POSCAR |
| `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` | `AI-AtomGen-stem_a-c2db-test-mae.csv` | `benchmarks/AI/AtomGen/c2db_stem_a.json.zip` | `round(MAE, 4)` | Generated POSCAR lattice $a$ (Å) |
| `AI-AtomGen-stem_b-c2db-test-mae.csv.zip` | `AI-AtomGen-stem_b-c2db-test-mae.csv` | `benchmarks/AI/AtomGen/c2db_stem_b.json.zip` | `round(MAE, 4)` | Generated POSCAR lattice $b$ (Å) |
| `AI-AtomGen-stem_c-c2db-test-mae.csv.zip` | `AI-AtomGen-stem_c-c2db-test-mae.csv` | `benchmarks/AI/AtomGen/c2db_stem_c.json.zip` | `round(MAE, 4)` | Generated POSCAR lattice $c$ (Å) |
| `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip` | `AI-AtomGen-stem_alpha-c2db-test-mae.csv` | `benchmarks/AI/AtomGen/c2db_stem_alpha.json.zip` | `round(MAE, 4)` | Generated POSCAR angle $\alpha$ ($^\circ$) |
| `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip` | `AI-AtomGen-stem_beta-c2db-test-mae.csv` | `benchmarks/AI/AtomGen/c2db_stem_beta.json.zip` | `round(MAE, 4)` | Generated POSCAR angle $\beta$ ($^\circ$) |
| `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip` | `AI-AtomGen-stem_gamma-c2db-test-mae.csv` | `benchmarks/AI/AtomGen/c2db_stem_gamma.json.zip` | `round(MAE, 4)` | Generated POSCAR angle $\gamma$ ($^\circ$) |

### 2.2 CSV Columns and Quarantine-Clean Packaging (`id,prediction`)
- `rebuild.py` (lines 268, 309–326) reads each `.csv.zip` with `csv_data = pd.read_csv(csv_path, sep=",")` and executes `df = pd.merge(csv_data, actual_df, on="id")`, reading **only** `csv_data["id"]` and `csv_data["prediction"]`.
- While legacy scripts (`make_submission.py`, `make_official.py`) in existing contributions emitted `id,target,prediction` by copying ground-truth targets from `benchmarks/AI/AtomGen/*.json.zip`, `rebuild.py` never uses a `target` column from the submission CSV.
- All 7 archives produced in our pipeline must use the strict two-column header **`id,prediction`** (`353` lines = `1` header + `352` canonical test IDs), ensuring zero contact with `benchmarks/AI/AtomGen/*["test"]` even at packaging time.

### 2.3 Exact POSCAR Serialization and Uncaught Parse-Crash Hazard in `rebuild.py`
In `c2db_stem.json.zip["train"]` (`n = 3,155`) and `rebuild.py` lines 475–480, structures are serialized as single-line newline-escaped VASP5/JARVIS POSCAR strings:
```text
System\n1.0\n3.25 0.0 0.0\n-1.625 2.81458 0.0\n0.0 0.0 18.23\nMo S Se \n1 1 1 \ndirect\n0.0 0.0 0.505 Mo\n0.667 0.333 0.589 S\n0.667 0.333 0.411 Se\n
```
Exact canonical construction and round-trip behavior verified across all `2,766` `dev_train` crystals:
1. Build lattice matrix via `jarvis.core.lattice.Lattice.from_parameters(a, b, c, alpha, beta, gamma).matrix` (or equivalent crystallographic convention).
2. Instantiate `atoms = jarvis.core.atoms.Atoms(lattice_mat=mat, elements=elements, coords=frac_coords, cartesian=False)`.
3. Serialize via `Poscar(atoms).to_string().replace("\r", "").replace("\n", "\\n")`.
   - Note: `Poscar.to_string()` (`jarvis/io/vasp/inputs.py` lines 82–94) automatically groups sites by chemical element symbol (`defaultdict(list)`) so line 6 lists unique species and line 7 lists species counts, matching VASP5 POSCAR syntax. Across all `2,766` `dev_train` records, round-tripping `TrainRecord` through `Poscar(atoms).to_string()` matches `c2db_stem.json.zip["train"]` with `max_coord_diff = 0.0` and `max_lattice_diff = 2.0e-6`.
4. **Critical `rebuild.py` Parse-Crash Hazard (`rebuild.py` lines 478–492)**:
   ```python
   atoms_pred = Poscar.from_string(
       (mm["prediction"].replace("\\n", "\n"))
   ).atoms
   try:
       rms_dist = matcher.get_rms_dist(
           atoms_pred.pymatgen_converter(),
           atoms_target.pymatgen_converter(),
       )
   except Exception:
       rms_dist = None
   ```
   Because `Poscar.from_string(...)` executes **outside** the `try ... except Exception:` block, **any syntactically malformed POSCAR string, missing line, non-numeric coordinate, or `NaN`/`Inf` lattice entry crashes `rebuild.py` outright** rather than counting as an unmatched structure. Every emitted prediction row must be verified parseable by `Poscar.from_string(...)` with positive cell determinant ($\det L > 0$) and valid IUPAC element symbols, and contain no comma `,` characters unless CSV-quoted.

### 2.4 `StructureMatcher` Parameters and Unmatched (`None`) Aggregation
- **Exact `StructureMatcher` instantiation (`rebuild.py` line 472)**:
  ```python
  matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
  ```
  All remaining arguments take `pymatgen.analysis.structure_matcher.StructureMatcher` defaults:
  - `ltol = 0.3` (fractional lattice length tolerance per reduced basis vector)
  - `stol = 0.5` (site tolerance as a fraction of average free length per site $(V / N_{\text{sites}})^{1/3}$)
  - `angle_tol = 10` (angle tolerance in degrees)
  - `primitive_cell = True` (reduces both target and predicted structures to primitive cells before matching; hence wrong cell multiplicity $Z_{\text{mult}}$ can match *only* if the predicted supercell happens to reduce to the identical primitive cell, whereas missing/extra inequivalent sites fail immediately)
  - `scale = True` (rescales volume to match before computing site displacements)
  - `attempt_supercell = False`, `allow_subset = False`, `comparator = SpeciesComparator()`, `supercell_size = 'num_sites'`, `ignored_species = ()`
- **Normalized RMSD definition**:
  `matcher.get_rms_dist(struct_pred, struct_target)` returns `(rms_dist, max_dist)` where
  $$\text{rms\_dist} = \frac{\sqrt{\frac{1}{N_{\text{prim}}} \sum_{i=1}^{N_{\text{prim}}} \|\mathbf{x}_i^{\text{pred}} - \mathbf{x}_{\pi(i)}^{\text{target}}\|_2^2}}{(V_{\text{avg}} / N_{\text{prim}})^{1/3}}$$
  is **dimensionless** (normalized by $(V_{\text{avg}}/N_{\text{prim}})^{1/3}$, not raw Ångströms), or `None` when the two structures fail chemical-composition, primitive-site-count, lattice-tolerance, or `stol` matching.
- **Unmatched structure handling (`rebuild.py` lines 498–501)**:
  ```python
  if rms_dist is not None:
      rms.append(rms_dist[0])
  rms = round(np.array(rms).mean(), 4)
  ```
  `rebuild.py` computes the mean of `rms_dist[0]` **exclusively over matched structures**, silently omitting unmatched (`None`) structures from the denominator. Relying solely on matched-only `rms_dist` creates a severe selection-bias blind spot (a model matching only easy crystals could display a low matched-only `rms_dist` while failing on complex polymorphs). Our local evaluator (`src/generative/evaluation/evaluate_structures.py`) therefore reports both:
  1. Official matched-only `rms_dist` alongside exact `StructureMatcher` match coverage (`% matched`) and an explicit physical breakdown of every unmatched case; and
  2. **Penalized `rms_dist`** assigning `1.0` to every unmatched or invalid prediction across all $N$ evaluated structures.

### 2.5 Self-Consistency Between `stem-c2db-test-rmse` POSCAR and `stem_{a,b,c,alpha,beta,gamma}`
- In `rebuild.py`, each `.csv.zip` is scored independently (`metric == "rmse"` on POSCAR strings; `metric == "mae"` on scalar floats).
- Across all `3,155` training records in `benchmarks/AI/AtomGen/c2db_stem*.json.zip`, the scalar benchmark targets equal `Poscar.from_string(poscar_str).atoms.lattice.abc` and `.angles` (`max_diff = 0.000000` on `a, c, alpha, beta, gamma`; `max_diff = 0.000006 Å` on `b` from 5-decimal Cartesian vector serialization).
- Both existing merged methodologies (`brezelstem/make_submission.py` lines 40–61 and `atomgpt` `make_atomgen.py`) extract `(a, b, c, alpha, beta, gamma)` directly from the generated structure. Under the PR `#54` eligibility rule, all six scalar CSVs must be derived self-consistently from the generated POSCAR (`Poscar.from_string(pred_poscar).atoms.lattice`), never from a separate scalar-only model.

---

## 3. Precedent Analysis and Draft Hybrid-Eligibility Question for User Review

### 3.1 Existing Precedent in Merged `jarvis_leaderboard` Entries and Challenge Statement
1. **Challenge 2.8 Specification** (documented in merged repositories `mic-hackathon_brezelstem` and `hackathon_2.8`):
   - Explicitly permits *"Any AI or physics-based model (GPT, VAE, diffusion, …)"* reconstructing the full 2D crystal structure (lattice parameters, atom types, and fractional coordinates) from the simulated STEM image and chemical formula.
   - Explicitly lists *"Encouraged: Physics-based checks, e.g. forward STEM simulation to verify predictions."*
2. **Merged Hybrid Precedent (`contributions/brezelstem`, merged on `develop`)**:
   - `brezelstem` computes image-derived lattice measurements $(a, b, \gamma)$ via classical autocorrelation (`features.py`) and passes them as conditioning input to a generative model (`Qwen2-VL-2B-Instruct` LoRA) that generates the full 3D crystal structure (`85.0%` matched, `MAE a = 0.15 Å`, `RMSD = 0.096`).
3. **Remaining Nuance Worth Confirming**:
   - In PR `#54`, the organizer listed *"generative AI models (VLMs, LLMs, or diffusion models, 'AtomGen' subcategory) that reconstruct the crystal structure"*. A from-scratch **conditional crystal flow-matching / diffusion neural network** trained strictly on the 3,155 training structures—conditioned on image-derived unit-cell STEM fields/lattice hypotheses and coupled with forward-STEM simulation likelihood refinement—is squarely a conditional diffusion/flow generative model in the `AtomGen` paradigm, while avoiding large pretrained VLM hallucinations. Confirming explicitly with the organizer that physics-conditioned neural diffusion/flow generation + forward-STEM refinement qualifies removes all ambiguity.

### 3.2 Concise Hybrid-Eligibility Clarification Question (For User Review Only)

> **Draft Question for Organizer Review:**
> Thank you for clarifying on PR #54 that qualifying entries for the MicroscopyGPT challenge prize must be generative AI models (`AI/AtomGen`) that reconstruct the full 3D crystal structure and submit the complete `c2db_stem` AtomGen suite. To confirm eligibility before submitting a new generative entry: does a **conditional crystal diffusion / flow-matching neural network** trained strictly on the training split to generate the full crystal structure (lattice lengths `a, b, c`, angles `alpha, beta, gamma`, atomic species, and 3D fractional coordinates) from the STEM image and chemical formula—conditioned on image-derived crystallographic features and verified/refined via forward STEM simulation consistency—fully meet the generative-AI requirement for the prize?
