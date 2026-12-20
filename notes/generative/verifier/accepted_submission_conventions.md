# Accepted Full-Structure `AtomGen` Submission Conventions (`jarvis_leaderboard`)

## 1. Scope and Inspected Upstream Sources

This specification documents the empirically verified conventions of merged full-structure C2DB STEM contributions in `atomgptlab/jarvis_leaderboard` (`develop` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`), together with the automated validation rules in `jarvis_leaderboard/rebuild.py`, `jarvis_leaderboard/tests/test_build.py`, and the public packaging scripts of merged submissions (`external/mic-hackathon_brezelstem/make_submission.py` and `external/hackathon_2.8/{fewshot/make_submission.py,leaderboard/make_official.py}`). Inspection was strictly restricted to repository commit history, file schemas, metadata, run scripts, evaluator code, and training-split format checks; zero test-split targets or competitor test predictions were read.

All five merged C2DB STEM contributions on `develop` follow an identical 9-file contribution layout under `jarvis_leaderboard/contributions/<contribution_name>/`:
- `microscopygpt_qwen3vl_8b` (AtomGPT baseline)
- `microscopygpt_gemma3_12b` (AtomGPT baseline)
- `microscopygpt_llama32_11b` (AtomGPT baseline)
- `qwen3vl8b_wide_lora` (merged via PR `#49`)
- `brezelstem` (merged via PR `#53`)

---

## 2. Exact 9-File Contribution Layout and Archive Naming

A complete full-structure C2DB STEM `AI/AtomGen` contribution directory contains `metadata.json`, `run.sh`, and seven single-member `.csv.zip` archives:

```text
jarvis_leaderboard/contributions/<contribution_name>/
├── AI-AtomGen-stem-c2db-test-rmse.csv.zip
├── AI-AtomGen-stem_a-c2db-test-mae.csv.zip
├── AI-AtomGen-stem_b-c2db-test-mae.csv.zip
├── AI-AtomGen-stem_c-c2db-test-mae.csv.zip
├── AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip
├── AI-AtomGen-stem_beta-c2db-test-mae.csv.zip
├── AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip
├── metadata.json
└── run.sh
```

### 2.1 Archive Member Naming and Compression
- Each `<name>.csv.zip` archive (`zipfile.ZIP_DEFLATED`) **must** contain exactly one inner member named `<name>.csv` (matching the outer filename minus `.zip`).
- Reason (`rebuild.py` line 268): `pd.read_csv(csv_path, sep=",")` is called directly on the `.csv.zip` archive; `pandas` auto-decompresses single-file zip archives and raises `ValueError: Multiple files found in ZIP file` if extra files (such as `__MACOSX` or `.DS_Store`) are included.

### 2.2 Canonical Test ID Coverage and CSV Column Header
- Every CSV contains exactly **`352` prediction rows** (`353` lines including the header), matching the exact 352 string IDs of the `knc6/microscopygpt-c2db-stem` `test` split (e.g., `<Formula>-<12hex>_1x1x1_001`, without any `test-` prefix; note `brezelstem/make_submission.py` line 36 strips internal `test-` prefixes via `removeprefix("test-")`).
- **CSV Header (`id,prediction` vs. `id,target,prediction`)**:
  - `rebuild.py` (lines 294–326) loads reference targets exclusively from `jarvis_leaderboard/benchmarks/AI/AtomGen/c2db_stem*.json.zip["test"]` into `actual_df = DataFrame({"id": ids, "actual": targets})` and merges on `"id"`:
    ```python
    df = pd.merge(csv_data, actual_df, on="id")
    ```
  - `rebuild.py` reads **only** `csv_data["id"]` and `csv_data["prediction"]`; any `target` column in a submitted CSV is ignored.
  - Legacy packaging scripts (`brezelstem/make_submission.py` and `hackathon_2.8/leaderboard/make_official.py`) wrote `id,target,prediction` by reading `benchmarks/AI/AtomGen/c2db_stem*.json.zip["test"]` at packaging time, whereas `2,069` contributions across `jarvis_leaderboard` (and `docs/guide/guide.md`) use `id,prediction`.
  - **Mandatory Quarantine Convention**: Emit the two-column header **`id,prediction`** (`lineterminator="\n"`). It is 100% native to `rebuild.py` and guarantees that our inference and packaging scripts never open `benchmarks/AI/AtomGen/*["test"]` or HuggingFace `test["answer"]`.

---

## 3. Accepted POSCAR Serialization and Scalar Extraction Mechanics

### 3.1 Single-Line `\n`-Escaped VASP5 / JARVIS POSCAR Format
For `AI-AtomGen-stem-c2db-test-rmse.csv.zip`, `rebuild.py` (lines 475–480) parses each row via:
```python
atoms_pred = Poscar.from_string(
    (mm["prediction"].replace("\\n", "\n"))
).atoms
```
Both merged external repositories serialize predicted structures identically into single-line `\n`-escaped VASP5/JARVIS POSCAR strings:
- `brezelstem/make_submission.py` (lines 39–41):
  ```python
  mat = Lattice.from_parameters(*d["lengths"], *d["angles"]).matrix
  atoms = Atoms(lattice_mat=mat, elements=d["elements"], coords=d["frac"], cartesian=False)
  poscar_one_line = Poscar(atoms).to_string().replace("\r", "").replace("\n", "\\n")
  ```
- `hackathon_2.8/fewshot/make_submission.py` (lines 46–55): constructs the exact same `System\n1.0\n<3 lattice rows>\n<unique elements>\n<counts>\ndirect\n<u v w El>\n` layout with literal `\\n` separators.

Critical syntactic invariants verified against `jarvis.io.vasp.inputs.Poscar.from_string`:
1. **No Unparseable Rows Permitted**: `Poscar.from_string(...)` executes **outside** the `try ... except Exception:` block in `rebuild.py` (which begins at line 486 around `matcher.get_rms_dist`). Both `brezelstem` and `hackathon_2.8` explicitly abort packaging if any of the 352 rows fails structure parsing. Every emitted POSCAR string must be verified parseable by `Poscar.from_string` with finite coordinates, valid element symbols, and positive cell determinant ($\det L > 0$).
2. **Contiguous Species Grouping**: Line 6 lists unique element symbols in order of appearance and line 7 lists their integer counts; coordinate lines (`direct`, fractional coordinates in $[0, 1)$) follow in that exact species-grouped order. `jarvis.io.vasp.inputs.Poscar(atoms).to_string()` enforces this grouping automatically.
3. **No Unquoted Commas**: Because `pd.read_csv(csv_path, sep=",")` parses comma-delimited columns, the POSCAR comment line (`System`) and body must contain only whitespace-separated tokens and zero `,` characters.

### 3.2 Self-Consistent Scalar Extraction (`stem_{a,b,c,alpha,beta,gamma}`)
Across all merged full-structure contributions (`brezelstem/make_submission.py` lines 41 & 60–61; `hackathon_2.8/fewshot/make_submission.py` lines 80–84), the six scalar archives are populated directly from the lattice lengths `(a, b, c)` and angles `(alpha, beta, gamma)` of the generated 3D structure (`round(val, 4)` or exact float matching the serialized POSCAR lattice matrix). Verifying `abs(Poscar.from_string(poscar).atoms.lattice.<param> - scalar_csv_val) <= 1e-3` across all 352 IDs guarantees physical self-consistency across all seven files.

---

## 4. `metadata.json`, `run.sh`, and CI Verification (`tests/test_build.py`)

GitHub Actions CI runs `pytest` on `jarvis_leaderboard/tests/test_build.py`:
1. `test_check_errors()`: calls `errors = rebuild_pages(); assert len(errors) == 0` (runs `get_metric_value()` on every `.csv.zip` archive).
2. `test_sanity_check()`: enforces `check_metadata_json_exists()`, `check_run_sh_exists()`, `check_metadata_info_exists()`, and `check_at_least_one_csv_zip_exists()`.

### 4.1 Required `metadata.json` Fields
Combining `check_metadata_info_exists()` (`rebuild.py` lines 532–542) and `get_metric_value()` (`rebuild.py` lines 273–276), `metadata.json` must define all nine required keys, with `time_taken_seconds` listing all seven `.csv.zip` filenames:
```json
{
    "model_name": "<descriptive generative model name>",
    "project_url": "https://github.com/akp0008/MicroscopyGPT",
    "date_submitted": "MM-DD-YYYY",
    "author_email": "<contact_email_containing_@>",
    "database_version": "10-26-2026",
    "team_name": "<team_name>",
    "language": "python",
    "os": "linux",
    "software_used": "numpy,scipy,scikit-learn,torch,ase,jarvis-tools,pymatgen",
    "hardware_used": "<CPU and/or GPU specification>",
    "git_url": [
        "https://github.com/akp0008/MicroscopyGPT"
    ],
    "time_taken_seconds": {
        "AI-AtomGen-stem-c2db-test-rmse.csv.zip": "<seconds>",
        "AI-AtomGen-stem_a-c2db-test-mae.csv.zip": "<seconds>",
        "AI-AtomGen-stem_b-c2db-test-mae.csv.zip": "<seconds>",
        "AI-AtomGen-stem_c-c2db-test-mae.csv.zip": "<seconds>",
        "AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip": "<seconds>",
        "AI-AtomGen-stem_beta-c2db-test-mae.csv.zip": "<seconds>",
        "AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip": "<seconds>"
    }
}
```

### 4.2 Reproducible `run.sh` Pattern
In merged contributions (`brezelstem/run.sh`, `qwen3vl8b_wide_lora/run.sh`), `run.sh` is an executable `#!/usr/bin/env bash` (`set -euo pipefail`) script that clones the public code repository at a pinned commit/tag, sets up dependencies, loads only training-split supervision (or shipped training-only model weights with optional full retraining from the training split) plus test-split inputs `(id, image, question)`, and regenerates all seven `AI-AtomGen-stem*-c2db-test-*.csv.zip` files cleanly in a fresh checkout.

---

## 5. Accurate Rule Framing (Programmatic Checks vs. Challenge Eligibility)

To keep internal documentation and external descriptions strictly factual without overstating unwritten rules:
1. **What `rebuild.py` Enforces Programmatically**:
   - Scores each `.csv.zip` archive independently (`StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` `round(mean_matched_rms_dist, 4)` for `AI-AtomGen-stem-c2db-test-rmse.csv.zip`; `round(MAE, 4)` for each `AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip`).
   - Does not programmatically cross-check consistency across the 7 archives, nor apply a numeric penalty to `None` (`StructureMatcher` unmatched) rows when computing `results["res"]`.
2. **What the Organizer Stated on PR `#54`**:
   - Clarified that prize eligibility is limited to generative AI models (`AtomGen` subcategory, such as VLMs, LLMs, or diffusion/flow models) that reconstruct the crystal structure, excluding FFT/tree-ensemble methods that predict scalar lattice parameter `a` alone.
3. **Sound Engineering Posture**:
   - Submitting all seven `AI-AtomGen-stem*-c2db-test-*.csv.zip` archives extracted self-consistently from 3D crystal structures generated by a conditional neural flow-matching model (`CondCrystalFlow`) trained strictly on the training split satisfies every programmatic `rebuild.py` CI check, matches the 7-archive convention of all five merged C2DB STEM contributions, and directly fulfills the PR `#54` full-structure generative requirement.
