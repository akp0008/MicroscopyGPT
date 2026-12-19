# Rules, Official Evaluator & Award Eligibility Audit (`c2db_stem_a`)

## 1. Code-Verified Official Evaluator Mechanics (`jarvis_leaderboard`)

Audited directly against `external/jarvis_leaderboard` (`develop` branch @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`):
- `jarvis_leaderboard/rebuild.py` (lines 243–652, 909–1725)
- `jarvis_leaderboard/specialized_benchmarks.py` (lines 1–519)
- `jarvis_leaderboard/tests/test_build.py` & `.github/workflows/test_build.yml` / `deploy.yml`
- `jarvis_leaderboard/benchmarks/AI/AtomGen/c2db_stem_a.json.zip` (schema, IDs, and **train-split** values only; test targets strictly uninspected/quarantined)
- Existing `c2db_stem_a` contributions (`microscopygpt_gemma3_12b`, `microscopygpt_llama32_11b`, `microscopygpt_qwen3vl_8b`, `qwen3vl8b_wide_lora`, `brezelstem` — zip structure, headers, `metadata.json`, `run.sh` only)

### 1.1 Submission File Layout & Naming
A PR to `atomgptlab/jarvis_leaderboard` (`develop` branch) adds a folder:
```text
jarvis_leaderboard/contributions/<contribution_name>/
├── AI-AtomGen-stem_a-c2db-test-mae.csv.zip
├── metadata.json
└── run.sh
```
*(Optional additional files if full-structure 7-file AtomGen bundle is submitted: `AI-AtomGen-stem-c2db-test-rmse.csv.zip` and `AI-AtomGen-stem_{b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip`.)*

- **Outer zip filename**: `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`
  - `rebuild.py` parses `fname.split("-")` into `category="AI"`, `subcat="AtomGen"`, `prop="stem_a"`, `dataset="c2db"`, `data_split="test"`, `metric="mae"`.
  - Maps to reference benchmark `jarvis_leaderboard/benchmarks/AI/AtomGen/c2db_stem_a.json.zip` (inner file `c2db_stem_a.json`) and markdown page `docs/AI/AtomGen/c2db_stem_a.md`.
- **Inner CSV filename**: `AI-AtomGen-stem_a-c2db-test-mae.csv`
  - Must be the sole file inside the `.csv.zip` archive because `rebuild.py` calls `pd.read_csv(csv_path, sep=",")` directly on the `.csv.zip` path (pandas `read_csv` auto-decompresses a single-member zip archive; multi-file zips raise `ValueError: Multiple files found in ZIP file`).

### 1.2 Official Test IDs & Ordering
- `c2db_stem_a.json` contains exactly two split dictionaries: `"train"` (**3,155** entries) and `"test"` (**352** entries).
- **100% Exact ID & Order Match**:
  - `set(bench["test"].keys()) == set(hf_test["id"])` (`True`, 352 unique string IDs, e.g. `<Formula>-<12hex>_1x1x1_001`, without a `test-` prefix).
  - `list(bench["test"].keys()) == list(hf_test["id"])` (`True`, identical row order).
  - Same 100% exact set and order match holds on `"train"` (3,155 unique string IDs).
- **Subtle `rebuild.py` Merge Caveat**:
  - `rebuild.py` checks `if len(csv_data) != len(actual_df): errors.append(...)` and then runs `df = pd.merge(csv_data, actual_df, on="id")`.
  - If a malformed CSV had 352 rows with duplicate IDs or missing IDs, `pd.merge` could silently shrink or duplicate rows, or NaN predictions could crash `sklearn.metrics.mean_absolute_error`. Our local validator (`src/verifier/evaluate.py`) strictly enforces: exact length 352, zero duplicate IDs, exact 352 ID set & canonical ordering match, and finite float predictions.

### 1.3 Exact CSV Headers (`id,prediction` vs `id,target,prediction`)
- **What `rebuild.py` actually executes** (`rebuild.py` lines 268, 314–326, 338):
  ```python
  csv_data = pd.read_csv(csv_path, sep=",")
  ...
  actual_df = pd.DataFrame({"id": ids, "actual": targets})
  csv_data["id"] = csv_data["id"].astype(str)
  actual_df["id"] = actual_df["id"].astype(str)
  df = pd.merge(csv_data, actual_df, on="id")
  ...
  if metric == "mae":
      res = round(mean_absolute_error(df["actual"], df["prediction"]), 4)
  ```
- **`rebuild.py` does not read a `target` column from the submitted CSV.** Across the `jarvis_leaderboard` repository:
  - **2,069** contribution CSVs use **`id,prediction`** (matching `docs/guide/guide.md` line 101).
  - **713** contribution CSVs (including all 34 existing `AI-AtomGen` contributions) use `id,target,prediction` only because legacy `make_submission.py` / `make_atomgen.py` scripts copied `target` out of `benchmarks/`.
- **Quarantine Recommendation**: Format our submission CSV with header **`id,prediction`** (2 columns). It is 100% compatible with `rebuild.py` and guarantees that our submission generator never reads `c2db_stem_a.json.zip["test"]` even at packaging time.

### 1.4 Required `metadata.json` and `run.sh` Schema
GitHub Actions CI (`.github/workflows/test_build.yml`) runs `pytest` on `jarvis_leaderboard/tests/test_build.py`, which executes `rebuild_pages()`, `check_metadata_json_exists()`, `check_run_sh_exists()`, `check_metadata_info_exists()`, and `check_at_least_one_csv_zip_exists()`.
- `run.sh` must exist in the contribution directory and reproducibly regenerate the submission from training/source without training on test data (note `docs/guide/guide.md` line 109: *"An admin will run your `run.sh` to check if he/she can reproduce your benchmark"*).
- `metadata.json` **must** include ALL 9 of the following keys (combining `check_metadata_info_exists()` lines 532–542 AND `get_metric_value()` lines 273–276):
  1. `"model_name"`: string
  2. `"team_name"`: string
  3. `"date_submitted"`: string (e.g. `"12-20-2026"` — note: not checked by `check_metadata_info_exists()`, so omitting it causes `KeyError` inside `get_metric_value()` during `rebuild_pages()`).
  4. `"author_email"`: string containing `"@"`
  5. `"project_url"`: string URL
  6. `"git_url"`: list of string URLs (or string URL)
  7. `"time_taken_seconds"`: dict mapping zip filename(s) to runtime seconds
  8. `"software_used"`: string
  9. `"hardware_used"`: string

### 1.5 Metric Computation, 4-Decimal Rounding & Error Budgets
1. **Direct Scalar Evaluation**: For `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`, `metric == "mae"`, so `rebuild.py` directly scores scalar floating-point `prediction` values against `actual` (`c2db_stem_a.json["test"]`). It does **not** parse a POSCAR or crystal structure (`Poscar.from_string` + `StructureMatcher` runs ONLY when `metric == "rmse" and subcat == "AtomGen"` on `AI-AtomGen-stem-c2db-test-rmse.csv.zip`).
2. **4-Decimal Rounding Thresholds**: `rebuild.py` line 338 applies Python `round(mae, 4)`. To achieve a displayed leaderboard score strictly below each milestone (`< 0.1`, `< 0.05`, `< 0.01`), the unrounded MAE across the $N = 352$ test examples must satisfy:

| Milestone | Displayed `round(MAE, 4)` Required | Strict Unrounded MAE Threshold | Max Unrounded Total Error ($\sum |e_i|$ over 352 test) | Nominal Unrounded Budget ($N \times \text{target}$) |
|---|---:|---:|---:|---:|
| **$100 Tier** (`< 0.1 Å`) | `<= 0.0999` | `< 0.09995 Å` | **`< 35.1824 Å`** | `35.2000 Å` |
| **$500 Tier** (`< 0.05 Å`) | `<= 0.0499` | `< 0.04995 Å` | **`< 17.5824 Å`** | `17.6000 Å` |
| **$1,000 Tier** (`< 0.01 Å`) | `<= 0.0099` | `< 0.00995 Å` | **`< 3.5024 Å`** | `3.5200 Å` |

3. **Train-Split Target Quantization Fact (`0.01 Å` Grid)**:
   - Verified across all 3,155 `"train"` entries in `c2db_stem_a.json`: **100% of ground-truth `a` targets match the 2-decimal rounded training caption `a` to `0.000000 Å`** (`327` have 1 decimal digit, `2,828` have 2 decimal digits, zero entries have $>2$ decimal digits).
   - Mathematical implication for L1 loss: for a discrete target $Y \in 0.01\mathbb{Z}$, a point estimator minimizing expected absolute error $\mathbb{E}[|Y - \hat{y}| \mid x]$ (the posterior median) always has a minimizer on $0.01\mathbb{Z}$ (up to ties when cumulative probability hits $0.5$ exactly). Under a fitted candidate-mixture distribution, `posterior_grid_l1_optimal` selects the point on $0.01\mathbb{Z}$ minimizing expected absolute error, validated out-of-fold on `dev_train`.

---

## 2. Technical Acceptance vs. Announced Award Eligibility

### 2.1 Technical Acceptance by `jarvis_leaderboard` CI (`rebuild.py`)
- Verified against `rebuild.py`, `specialized_benchmarks.py` (which only groups `Tc_*` benchmarks in `AtomGenBench.md`, not `c2db_stem*`), and `tests/test_build.py`, which iterate independently over each `*.csv.zip` present in `contributions/<name>/`.
- A contribution directory containing **only** `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`, `metadata.json`, and `run.sh` passes every automated `rebuild.py` and GitHub Actions CI check and populates the `AI/AtomGen/c2db_stem_a` leaderboard table cleanly.

### 2.2 Award Eligibility Ambiguity (Scalar-Only vs. Full Structure Generation)
Public materials in `jarvis_leaderboard` and competitor hackathon repositories leave one critical rule distinction unresolved regarding the announced extended awards (deadline Dec 24, 2026 5 PM EST; $100 `< 0.1 Å`, $500 `< 0.05 Å`, $1,000 `< 0.01 Å` to first qualifying person via reproducible PR to `develop`, no training on test data):
1. **Evidence favoring scalar `c2db_stem_a` sufficiency**:
   - The milestones (`< 0.1 Å`, `< 0.05 Å`, `< 0.01 Å`) are defined in Ångströms specifically on the `c2db_stem_a` MAE benchmark (`https://atomgptlab.github.io/jarvis_leaderboard/AI/AtomGen/c2db_stem_a/`), which `rebuild.py` scores purely as a scalar regression CSV (`AI-AtomGen-stem_a-c2db-test-mae.csv.zip`), and hackathon Task 2.8 allowed *"Any AI or physics-based model... Physics-based checks, e.g. forward STEM simulation"*.
2. **Evidence suggesting full-structure `AtomGen` submission might be expected**:
   - `benchmarks/descriptions.csv` describes `c2db_stem_a` under `AI/AtomGen` as: *"a benchmark to evaluate how accurately a generative model can reconstruct the atomic structure of a material from its simulated STEM image... generates the lattice parameters, angles, atom types and fractional coordinates. Here we use lattice parameter (a) to compare models."*
   - All 5 currently merged `c2db_stem*` contributions on `develop` (`microscopygpt_gemma3_12b`, `microscopygpt_llama32_11b`, `microscopygpt_qwen3vl_8b`, `qwen3vl8b_wide_lora`, `brezelstem`) submit the full 7-file `c2db_stem*` suite (`stem-c2db-test-rmse` + `stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae`) derived from generated structures.

### 2.3 Recommended Concise Clarification Question for the Organizer
If the user wishes to confirm eligibility with the organizer (Prof. Kamal Choudhary) prior to PR submission, send this single concise question:

> **Clarification Question for Organizer:**
> For the extended `AI/AtomGen/c2db_stem_a` challenge awards ($100 / $500 / $1,000 for test MAE < 0.1 / 0.05 / 0.01 Å via reproducible PR to `jarvis_leaderboard` `develop`), does a physics + ML contribution submitting `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` (predicting lattice `a` from the STEM image and supplied chemical formula) qualify on its own, or must the PR include all 7 `c2db_stem*` `AtomGen` files (`AI-AtomGen-stem-c2db-test-rmse.csv.zip` plus `a, b, c, alpha, beta, gamma`) generated from full predicted crystal structures?
