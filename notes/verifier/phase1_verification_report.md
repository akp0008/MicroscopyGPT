# Phase 1 Independent Verification & Audit Report (`@verifier`)

## 1. Hardware, Environment & Source Provenance (Step A)

- **Hardware (`notes/verifier/env_and_versions.json`)**:
  - CPU: Intel(R) Xeon(R) Gold 6154 CPU @ 3.00GHz (**72 logical cores**)
  - RAM: **377.47 GB** total (~333.3 GB available)
  - GPU: **1x NVIDIA Quadro P2200** (5,120 MiB VRAM, Driver `535.183.01`, CUDA `12.2` / PyTorch CUDA `12.1`)
  - Disk: ~18.6 GB free on workspace filesystem
- **Verified Python Environments**:
  - Standard Sandbox (`/usr/bin/python3.8`, Python `3.8.10`): `numpy 1.24.1`, `scipy 1.10.1`, `scikit-learn 1.3.2`, `Pillow 7.0.0`, `pandas 1.5.2`, `matplotlib 3.7.1`, `ase 3.22.1`
  - Full Crystallography/PyTorch (`/home/ayush/envs/mlip_arena/bin/python`, Python `3.12.11`): `jarvis-tools 2025.5.30`, `spglib 2.6.0`, `torch 2.4.0+cu121`, `scipy 1.16.2`, `scikit-learn 1.7.2`, `datasets 4.2.0`, `pyarrow 21.0.0`, `pymatgen`
  - GBDT/CV2/PyTorch (`/home/ayush/envs/env4/bin/python`, Python `3.8.10`): `lightgbm 4.5.0`, `xgboost 2.1.1`, `cv2 4.8.1`, `torch 2.1.0+cu121`, `spglib 2.4.0`, `scikit-learn 1.3.2`, `pymatgen`
- **Upstream Git Commit Revisions (`notes/verifier/source_revisions.json`)**:
  - `external/jarvis_leaderboard` (`develop`): `abe047f2d23b55c526a0a4f8b9a97e642acca857`
  - `external/atomgpt` (`main`): `40fb1bdf0037997e5cd35cdb4bb1d2b43fd88b8d`
  - `external/jarvis` (`master`): `3b0c9d0f0c15759135de857dbc93e010db01eb29`
  - `external/mic-hackathon_brezelstem` (`main`): `da14c52b9129819ad6b830b7e4a4fffcf4068e77`
  - `external/hackathon_2.8` (`main`): `aeca676bd8cad61a7613e0e958acfabe8d5f3c45`
- **Dataset (`knc6/microscopygpt-c2db-stem`) & Quarantined Loader (`src/data_interface/loader.py`)**:
  - HF Dataset Commit SHA: `0db756fb10712364f3f870e17dea2ae18442ee37`
  - Exact split counts: **`train = 3,155`** (`train-00000-of-00001.parquet`, SHA256 `f42c8853b99fac8c1d114baa1621f220171a6e4ee7967cf0b0ce5538df2cdddd`), **`test = 352`** (`test-00000-of-00001.parquet`, SHA256 `201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d`, strictly quarantined under `data/raw/_quarantine_do_not_read/`).
  - Image format (100% of train & test): Lossless PNG (`IHDR: 256x256, bit_depth=8, color_type=0` single-channel grayscale `'L'`, `dtype=uint8`; zero JPEG artifacts). Intensity min/max: train `0..252` (median image max `246`), test `0..253`.
  - Question prompt template (100% match across all 3,155 train and 352 test rows):
    `"The chemical formula is <COMPOSITION>. Generate atomic structure description with lattice lengths, angles, coordinates, and atom types. Also predict the Miller index."`

---

## 2. Official Evaluator & Award Eligibility Summary (Step B)

Full details in `notes/verifier/rules_and_scoring.md`:
- **Official evaluator (`rebuild.py`)**:
  - Submission zip: `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` containing single inner CSV `AI-AtomGen-stem_a-c2db-test-mae.csv`.
  - Exact test IDs: **352** IDs matching `knc6/microscopygpt-c2db-stem` `test` in both set membership and exact canonical ordering.
  - CSV Header: `rebuild.py` reads **only** `id` and `prediction` (`pd.merge(csv_data, actual_df, on="id")`); `id,prediction` (used by 2,069 leaderboard CSVs) works natively without reading reference test targets.
  - Direct scalar scoring & rounding: `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` has `metric == "mae"`, so `rebuild.py` line 338 computes `round(mean_absolute_error(df["actual"], df["prediction"]), 4)` directly on scalar floats without parsing POSCAR structures.
  - Strict 4-decimal rounding error budgets across 352 test samples:
    * `< 0.1 Å` ($100): unrounded MAE `< 0.09995 Å` (`< 35.1824 Å` total error; nominal `35.20 Å`)
    * `< 0.05 Å` ($500): unrounded MAE `< 0.04995 Å` (`< 17.5824 Å` total error; nominal `17.60 Å`)
    * `< 0.01 Å` ($1,000): unrounded MAE `< 0.00995 Å` (`< 3.5024 Å` total error; nominal `3.52 Å`)
  - Train-split target quantization: 100% of the 3,155 `"train"` targets in `c2db_stem_a.json.zip` lie strictly on the `0.01 Å` grid (exact match to 2-decimal rounded training caption `a`, `max_abs_diff = 0.0`).
- **Technical Acceptance vs. Award Eligibility**:
  - A scalar-only `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` + `metadata.json` (9 required keys including `date_submitted`) + `run.sh` passes 100% of `rebuild.py`, `specialized_benchmarks.py`, and `pytest` CI checks.
  - Because `descriptions.csv` describes `c2db_stem_a` under `AtomGen` structure reconstruction and all 5 existing `c2db_stem*` contributions submit all 7 `AtomGen` files, one concise organizer clarification question is prepared in `notes/verifier/rules_and_scoring.md`.

---

## 3. Independent Split Audit & Training Lattice-Order Verification (Step C: Parts a & b)

### 3.1 Independent Audit of `data/splits/splits_v1.json` (`PASSED`)
- **Partition Integrity**:
  - `audit_ids = 389` (`12.33%`), `dev_train_ids = 2,766` (`87.67%`), disjoint (`overlap = 0`), union = `3,155` train IDs, overlap with 352 official test IDs = `0`.
  - `rep_folds` (`556, 551, 549, 551, 559`): pairwise disjoint, union = `2,766`, zero `audit_ids` in any fold.
  - `group_folds` (`546, 572, 554, 541, 553` across `362, 361, 361, 361, 363` reduced formulas): pairwise disjoint, union = `2,766`, zero `audit_ids`, and **zero reduced-chemical-formula overlap across folds**.
- **Duplicate & Near-Duplicate Audit**:
  - Exact SHA256 image duplicates in train: `0`; exact normalized caption duplicates in train: `0`; exact SHA256 image collisions between train (3,155) and test (352): `0`.
  - Within-reduced-formula shift-invariant 2D FFT normalized cross-correlation (`1,900` pairs checked): `77` edges with `NCC >= 0.85`, **zero** leaks across `audit_ids` vs `dev_train_ids`, and **zero** leaks across `rep_folds`.

### 3.2 Independently Verified Training-Set Lattice-Order Statistics
Raw caption formatting precision across all 3,155 train captions:
- Lattice lengths (`a, b, c`): `9,465 / 9,465` tokens formatted to **2 decimal places** (`0.01 Å`).
- Lattice angles (`alpha, beta, gamma`): `9,465 / 9,465` tokens formatted as **integers** (`0` decimal places).
- Fractional atomic coordinates (`x, y, z`): `48,375 / 48,375` tokens formatted to **3 decimal places** (`0.001`).

| Subset | $N$ | `a == b` | `a > b` | `a < b` | Oracle `min(a,b)` MAE | Oracle `max(a,b)` MAE | Oracle `(a+b)/2` MAE | Oracle `b` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **First 100 Train** | `100` | `77` (`77.00%`) | `12` (`12.00%`) | `11` (`11.00%`) | **`0.136300 Å`** | `0.132900 Å` | `0.134600 Å` | `0.269200 Å` |
| **Full Train Set** | `3,155` | `2,370` (`75.12%`) | `423` (`13.41%`) | `362` (`11.47%`) | **`0.137803 Å`** | `0.135144 Å` | `0.136474 Å` | `0.272948 Å` |

Key structural laws across the 3,155 training records:
1. **`gamma in {60°, 120°}` (`1,164` records)**: `1,162 / 1,164` (`99.83%`) satisfy `a == b` (`min(a,b)` MAE = `0.00004 Å`).
2. **`gamma` oblique (`!= 60°, 90°, 120°`, `683` records)**: `538` have `a == b`, `141` have `a < b`, and only `4` have `a > b` (`min(a,b)` MAE = `0.00265 Å`).
3. **`gamma == 90°` (`1,308` records)**: `670` square (`a == b`), `417` rectangular `a > b` (`mean(a - b) = 1.038 Å`), `221` rectangular `a < b` (`mean(b - a) = 1.798 Å`). Almost the entire `min(a,b)` oracle error (`432.91 / 434.77 Å = 99.57%`) comes from rectangular `gamma == 90°` `a > b` crystals!
4. **Strong stoichiometry convention signal**:
   - `AB2` (`999` records): `853` `a==b`, `136` `a<b`, only `10` `a>b` (`min(a,b)` MAE = `0.00438 Å`).
   - `AB` (`725` records): `620` `a==b`, `92` `a<b`, only `13` `a>b` (`min(a,b)` MAE = `0.00323 Å`).
   - `ABC` (`552` records): `218` `a==b`, **`299` `a>b`**, only `35` `a<b` (`max(a,b)` MAE = `0.01377 Å` vs `min(a,b)` MAE = `0.51025 Å`).
   - `AB3` (`230` records): `180` `a==b`, **`50` `a>b`**, **`0` `a<b`** (`max(a,b)` MAE = `0.00000 Å`!).

---

## 4. Independent OOF Verification of `@solver` and `@learning` (Step C: Part c)

All OOF prediction files and source directories (`37` Python/JSON files across `src/geometry/`, `src/crystallography/`, `src/solver/`, `src/learning/`, `data/splits/`) were audited independently via `src/verifier/evaluate.py` (`notes/verifier/solver_phase1_oof_audit.json` and `notes/verifier/learning_phase1_oof_audit.json`):
- **Schema & Split Isolation (`PASSED`)**: Exact coverage of all `2,766` `dev_train_ids`, `0` NaNs/Infs, `0` duplicate IDs, **`0 / 389` `audit_ids` touched**, **`0 / 352` `test` IDs touched**.
- **Static & Code-Review Leak Audit (`PASSED`, `37` files scanned, `0` findings)**: Zero accesses to `data/raw/_quarantine_do_not_read/`, `c2db_stem*.json.zip`, competitor test CSVs/JSONLs, or external C2DB lookups. Line-by-line review of `src/learning/extract_dev_features.py`, `learning_baseline.py`, and `hybrid_selector.py` confirms all scalers, empirical formula priors, Stage-1 auxiliary predictors, Stage-1/Stage-2 listwise candidate scorers, logit blend weights, and continuous L1 residual calibrators are fit **strictly out-of-fold inside outer training folds** via nested inner 5-fold CV (grouped by reduced chemical formula on `group_folds`).

### 4.1 Independently Recomputed Error-Budget Comparison (`n = 2,766` Locked `dev_train_ids`)

*(Budgets for $N_{\text{test}} = 352$: `$100 < 0.1 Å = 35.20 Å` [strict 4dp `< 35.1824 Å`]; `$500 < 0.05 Å = 17.60 Å` [strict 4dp `< 17.5824 Å`]; `$1,000 < 0.01 Å = 3.52 Å` [strict 4dp `< 3.5024 Å`].)*

| Predictor / Pipeline | Unrounded MAE (Å) | Official 4dp MAE | `0.01 Å` Grid-Snap MAE | 352-Equiv Total AE (Å) | Median AE (Å) | P90 / P95 / P99 AE (Å) | Max AE (Å) | `<= 0.005` / `<= 0.01 Å` (%) | Counts `> 0.01 / 0.05 / 0.1 / 0.5 / 1.0 Å` | Worst `1% / 5% / 10%` Error Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `@solver` BrezelSTEM raw (`0.05` Å/px) | `0.425977` | `0.4260` | `0.425971` | `149.944` | `0.00460` | `1.575 / 2.000 / 3.315` | `6.090` | `53.1% / 70.1%` | `828 / 739 / 738 / 720 / 670` | `9.1% / 31.9% / 52.9%` |
| `@solver` `pred_baseline_a` (geom alone) | `0.351749` | `0.3517` | `0.351746` | `123.816` | `0.00375` | `1.597 / 1.990 / 3.468` | `6.910` | `62.0% / 76.1%` | `662 / 580 / 573 / 523 / 485` | `11.9% / 39.7% / 65.4%` |
| `@solver` `pred_vert_aligned` (geom alone) | `0.338355` | `0.3384` | `0.338326` | `119.101` | `0.00385` | `1.482 / 1.997 / 3.342` | `6.361` | `60.8% / 74.2%` | `713 / 635 / 632 / 539 / 421` | `11.6% / 42.4% / 67.2%` |
| `@learning` `rep_comp_only_hgb_l1` | `0.303407` | `0.3034` | `0.303427` | `106.799` | `0.15126` | `0.819 / 1.263 / 2.385` | `4.197` | `2.0% / 4.0%` | `2654 / 2149 / 1692 / 546 / 213` | `9.3% / 29.7% / 45.7%` |
| `@learning` `rep_img_only_mlp_l1` | `0.157695` | `0.1577` | `0.157686` | `55.509` | `0.02905` | `0.506 / 0.879 / 1.663` | `3.218` | `10.9% / 21.5%` | `2171 / 1018 / 583 / 280 / 116` | `13.6% / 43.2% / 65.6%` |
| `@learning` `rep_learn_hgb_l1` (learn alone) | `0.121424` | `0.1214` | `0.121294` | `42.741` | `0.02293` | `0.340 / 0.595 / 1.387` | `3.153` | `15.4% / 29.9%` | `1940 / 882 / 497 / 181 / 62` | `16.3% / 45.7% / 65.3%` |
| `@learning` `rep_learn_mlp_l1` (learn alone) | **`0.081488`** | **`0.0815`** | `0.081464` | **`28.684`** | `0.03392` | `0.166 / 0.310 / 0.835` | `2.304` | `8.4% / 16.4%` | `2312 / 1002 / 495 / 74 / 21` | `16.7% / 41.2% / 55.2%` |
| `@learning` `grp_learn_mlp_l1` (learn alone) | **`0.080303`** | **`0.0803`** | `0.080174` | **`28.267`** | `0.03396` | `0.164 / 0.318 / 0.832` | `2.189` | `8.2% / 16.5%` | `2310 / 988 / 482 / 73 / 18` | `16.8% / 41.3% / 55.5%` |
| `@learning` `rep_hybrid_direct_l1_reg` | `0.031463` | `0.0315` | `0.031157` | `11.075` | `0.00720` | `0.025 / 0.044 / 0.556` | `2.961` | `37.6% / 63.6%` | `1006 / 118 / 72 / 31 / 19` | `53.2% / 69.8% / 75.8%` |
| `@learning` `rep_hybrid_post_mean` | `0.025467` | `0.0255` | `0.024602` | `8.964` | `0.00367` | `0.015 / 0.034 / 0.568` | `2.927` | `64.6% / 85.9%` | `389 / 103 / 71 / 32 / 15` | `55.6% / 77.7% / 82.9%` |
| `@learning` `rep_hybrid_top1_map` | `0.018584` | `0.0186` | `0.017364` | `6.541` | `0.00298` | `0.0074 / 0.0099 / 0.409` | `3.090` | `75.5% / 95.1%` | `135 / 44 / 38 / 25 / 19` | `76.7% / 84.1% / 86.3%` |
| `@learning` `rep_hybrid_post_median` | `0.017798` | `0.0178` | `0.016649` | `6.265` | `0.00299` | `0.0074 / 0.0100 / 0.293` | `3.090` | `75.3% / 94.9%` | `140 / 42 / 37 / 23 / 18` | `75.9% / 83.1% / 85.5%` |
| **`@learning` `rep_hybrid_post_median_cal`** | **`0.017700`** | **`0.0177`** | **`0.016580`** | **`6.230`** | **`0.00295`** | **`0.0072 / 0.0097 / 0.293`** | `3.090` | **`76.4% / 95.2%`** | **`132 / 42 / 37 / 23 / 18`** | `76.1% / 83.3% / 85.7%` |
| **`@learning` `grp_hybrid_post_median_cal`** | **`0.022324`** | **`0.0223`** | **`0.021139`** | **`7.858`** | **`0.00300`** | **`0.0074 / 0.0102 / 0.562`** | `3.040` | **`76.1% / 94.8%`** | **`144 / 47 / 43 / 29 / 24`** | `73.7% / 86.4% / 88.2%` |
| `@solver` #11 Candidate Oracle (all `2,766`) | `0.012750` | `0.0127` | `0.011703` | `4.488` | `0.00279` | `0.0063 / 0.0079 / 0.013` | `3.400` | `82.0% / 98.0%` | `56 / 16 / 15 / 11 / 8` | `76.2% / 79.1% / 81.9%` |
| `@solver` #11 Candidate Oracle (`2,755` visual) | `0.003447` | `0.0034` | `0.002454` | `1.213` | `0.00278` | `0.0062 / 0.0077 / 0.012` | `0.409` | `82.3% / 98.4%` | `45 / 5 / 4 / 0 / 0` | `13.4% / 26.8% / 40.3%` |
| `@geometry` #12 B-Spline Oracle (`2,755` visual) | `0.001620` | `0.0016` | **`0.000690`** | `0.570` | `0.00067` | — | — | `96.7% / 99.5%` | — | — |

### 4.2 Key Diagnostic Findings for Phase 2 (`< 0.01 Å` Target)
1. **Milestones `< 0.1 Å` and `< 0.05 Å` Already Surpassed Strictly Out-of-Fold**:
   - `rep_hybrid_post_median_cal` achieves **`0.0177 Å` OOF MAE** (`6.23 Å` 352-equivalent total error vs `17.60 Å` `$500` budget; `rep_folds`: `0.0144, 0.0074, 0.0294, 0.0209, 0.0165 Å`), and `grp_hybrid_post_median_cal` (strictly out-of-composition!) achieves **`0.0223 Å` OOF MAE** (`7.86 Å` 352-equivalent total error).
   - On the `2,755` non-blank visual images, `rep_hybrid_post_median_cal` achieves **`0.01230 Å` OOF MAE** (`P95 = 0.00945 Å`).
2. **Exact Concentration of the Remaining `2.73 Å` Gap to `< 0.01 Å` (`6.23 Å -> < 3.50 Å`)**:
   - **76.15%** of all absolute error in `rep_hybrid_post_median_cal` comes from just **28 outliers (`1%` of `dev_train`)**:
     * **30.80% of total error (`15.08 / 48.96 Å`, `+0.00545 Å` MAE)** comes solely from the **11 blank pure-noise images** (`image_max < 200`, mostly monoclinic `M4X4Y4` `gamma = 117..119°` compounds like `TiBrO`, `TiSI`, `TiSeI`, `ZrSBr` whose `Surface([001])` rotation placed the slab outside the `12.75 Å` FOV). Training a dedicated composition model conditioned on `is_low_signal == 1` (since `is_low_signal` itself reveals the monoclinic `gamma ~ 118°` structural family!) directly attacks this `0.0055 Å` block.
     * **~20% of total error (`+0.0035 Å` MAE)** is continuous subpixel estimation jitter on the `98.5%` correctly selected visual candidates (`median_ae = 0.00295 Å`), which `@geometry`'s #12 zero-phase $\sigma=2.0$ px matched pre-filter + 4-tap analytical B-spline polish + `0.01 Å` grid snapping (`0.0177 -> 0.0166 Å`, `76.4%` exact `0.00 Å` hits!) cuts by `> 2x`.
     * **~45% of total error (`~22 / 2,755` visual outliers, `+0.0080 Å` MAE)** comes from discrete basis/multiplicity errors (`a_lt_b` MAE `0.0875 Å` vs `a_gt_b` `0.0239 Å` vs `a_eq_b` `0.0064 Å`: specifically orthorhombic `a` vs `b` swaps like `GeSeI`, `GaTe2`, `P`, $P4/nmm$ $\sqrt{2}$ centered-square like `CaMnSn`, and 5 monoclinic edge-on 1D stripe images where `b` is visible along vertical rows and `a` is rotated along beam `z`). Combining `@crystallography`'s exact C2DB convention rules + `@solver`'s withheld-half VarPro motif cross-prediction (`refinement.py`) directly targets these ~22 discrete outliers.

