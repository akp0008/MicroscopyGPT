# Phase G3 Packaging, Git-Hygiene, and Isolated Clean-Checkout Verification Report

## 1. Scope and Quarantine Compliance

This report documents the independent verification of the frozen Phase G3 generative package (`CondCrystalFlowV2-FixedCellRefined`, `v2.0.0-atomgen` candidate on branch `gen-atomgen`), covering:
1. Preservation of all frozen `v1.0.2` files (`master` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`);
2. Static AST and live poisoned-record (`StrictInputOnlyRecord`) inference purity and prose hygiene across all repository code and documentation;
3. Schema, metadata, and target-free physical consistency of the seven official `AI/AtomGen` submission archives in `contributions/iitr_physics_condcrystalflow/` and `submissions/generative/`; and
4. End-to-end reproduction inside an isolated clean-checkout workspace (`/tmp/clean_gen_checkout_verify`) containing zero pre-existing binary caches (`*.pkl*`, `*.npz`), zero `external/` repositories, and zero pre-extracted `data/raw/` files.

No official test-split ground-truth targets (`benchmarks/AI/AtomGen/c2db_stem*.json.zip["test"]` or HuggingFace `test["answer"]`) were read or scored at any point during packaging or verification. No external pushes, releases, or pull requests were executed.

---

## 2. Preservation, Purity, and Git-Tree Hygiene Audit

| Verification Check | Method | Result |
|---|---|---|
| **Frozen `v1.0.2` & `master` Immutability** | `git rev-parse master v1.0.2`, `git diff master` across `v1.0.2` paths, and SHA-256 verification of all `17` entries in `notes/verifier/frozen_code_and_bundle_sha256.json` | **PASS** (`master == v1.0.2 == 77097b9a9360737e5ada0f554ae020dc277bb5f5`; `0 / 17` mismatches; `contributions/iitr_physics_crystvarpro/` and `requirements.txt` unmodified) |
| **Static AST & Live Runtime Inference Purity** | `src/generative/evaluation/audit_inference_purity.py --strict-prose` (`35` `.py` + `16` `.md` files scanned) | **PASS** (`overall_inference_purity_passed = True`; `0` `v1.0.2` bundle refs; `0` foundation-model imports; `0` test-target accesses; `0` internal handle/board prose hits) |
| **Documentation Prose Audit** | Line-by-line review of `README.md`, `notes/generative/method_and_validation_report.md`, and `submissions/PR_DESCRIPTION_GENERATIVE.md` | **PASS** (`0` non-code exclamation marks; calm technical prose; syntactic vs. physical validity distinguished; penalized `rms_dist` labeled as non-leaderboard diagnostic; split-exposure history and limitations stated accurately) |
| **Unified Frozen Bundle Integrity** | Byte-size and SHA-256 audit of `src/generative/model/outputs/condcrystalflow_v2_bundle.pkl.gz` vs. `download_generative_bundle.py` and `submission_manifest_generative.json` | **PASS** (`585,334,131` bytes / `558.22 MiB`; `SHA256 = f9c0ca613e69cdd076424142d20f98778ca5f49385bc34978fdd8f2437943792`) |
| **`.gitignore` Binary Exclusion** | `git ls-files --cached --others --exclude-standard` scan (`206` git-visible files) | **PASS** (`0` `.pkl`, `0` `.pkl.gz`, `0` `.npz`, `0` `.jsonl`, `0` `external/`, `0` `data/raw/` files tracked) |
| **`metadata.json` & `run.sh` CI Compliance** | Schema check against `jarvis_leaderboard/rebuild.py` (`check_metadata_info_exists` + `get_metric_value`) and executable bit check | **PASS** (all `9` required keys present, `time_taken_seconds` covers all `7` `.csv.zip` files, `run.sh` mode `0755`) |

---

## 3. Target-Free Verification of the 7 Official Test Archives (`N = 352`)

Verified identically across both `contributions/iitr_physics_condcrystalflow/` and `submissions/generative/`:
- **Schema & Row Coverage**: `7 / 7` single-member `.csv.zip` archives (`id,prediction` two-column header, `352` unique canonical `load_test_inputs()` IDs in identical order, zero commas inside POSCAR strings).
- **Syntactic & Physical Input Consistency (`N = 352`)**:
  - `352 / 352` (`100.00%`) parse cleanly via `jarvis.io.vasp.inputs.Poscar.from_string` with positive cell volume (`min_cell_volume = 75.3743 Å³`, atom counts `2..12`).
  - `352 / 352` (`100.00%`) match the exact reduced chemical stoichiometry of the input test question prompt (`Z_mult` distribution: `179` at $Z_{\text{mult}}=1$, `170` at $Z_{\text{mult}}=2$, `3` at $Z_{\text{mult}}=4$).
  - `352 / 352` (`100.00%`) satisfy steric hard-clash validity ($d_{\min} \ge 0.5\text{ Å}$); `347 / 352` (`98.58%`) are completely free of covalent overlaps ($d_{ij} \ge 0.70(r_{\text{cov},i} + r_{\text{cov},j})$).
- **POSCAR-to-Scalar Self-Consistency**: `max_poscar_to_scalar_diff = 0.0` across all six scalar archives (`stem_a`, `stem_b`, `stem_c`, `stem_alpha`, `stem_beta`, `stem_gamma`) under `jarvis.io.vasp.inputs.Poscar.from_string(...).atoms.lattice`.

---

## 4. Isolated Clean-Checkout End-to-End Reproduction (`/tmp/clean_gen_checkout_verify`)

Copied only the `206` git-visible repository files into `/tmp/clean_gen_checkout_verify` (confirming `0` `.pkl*` files, `0` `.npz` files, `0` `external/` files, and `0` `data/raw/` files prior to execution) and ran `scripts/generative/make_generative_submission.sh` followed by `scripts/generative/verify_generative_archives.py`:

1. **Bundle Fetch & Verification**: Fetched `condcrystalflow_v2_bundle.pkl.gz` via `download_generative_bundle.py` and verified `585,334,131` bytes and `SHA256 = f9c0ca613e69cdd076424142d20f98778ca5f49385bc34978fdd8f2437943792`.
2. **Pinned Dataset Download & Target-Stripped Extraction**: Downloaded `test-00000-of-00001.parquet` from `knc6/microscopygpt-c2db-stem` @ `0db756fb10712364f3f870e17dea2ae18442ee37`, verified `SHA256 = 201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d`, and projected only `["id", "image", "question"]` (`352` inputs).
3. **10-Fold Inference Runtime**: `194.56 s` end-to-end inside `predict_generative_submission.py` (`205.32 s` total wall time including bundle copy and HuggingFace download/extraction).
4. **Bit-Exact 7-Archive Parity (`notes/generative/verifier/g3_clean_checkout_repro_audit.json`)**:
   - `passed = True`
   - `exact_id_order_match = True` (`352 / 352`)
   - `exact_poscar_match_count = 352` (`352 / 352` identical POSCAR strings)
   - `max_scalar_diffs = 0.0` across `stem_a`, `stem_b`, `stem_c`, `stem_alpha`, `stem_beta`, `stem_gamma`
   - `exact_sha_matches = True` on all `7 / 7` inner `.csv` files and all `7 / 7` outer `.csv.zip` archives:
     - `AI-AtomGen-stem-c2db-test-rmse.csv.zip`: `364f3c0be858229deb47db4a78ba620865af4a037c80ee4d5665ead957d09670`
     - `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`: `b2d23b6882d2b1ac956c66016cb1434c29c9caa7b4507431ee25e18cfeee8735`
     - `AI-AtomGen-stem_b-c2db-test-mae.csv.zip`: `2d0a8a0311f0c87c2875da2d07b1ad26ace4e73e2b2a952d210770bb8a12cfa9`
     - `AI-AtomGen-stem_c-c2db-test-mae.csv.zip`: `4aca1561d92e9762513d478382605a4ff5f6f01ec103b343d861e85ca493b27b`
     - `AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip`: `28f6a94d80adcb25803fe34f869517684b308f8d514f840e59ed5409ade9826e`
     - `AI-AtomGen-stem_beta-c2db-test-mae.csv.zip`: `954bb0dac0193b35ba24aafd916bccc2746dba95e4a116bd12875d86b5f711c4`
     - `AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip`: `cf9e3da0a9b2a15d2b96ac3af68cf1e14710e320ae8e8d842bf641745bae94b0`

All temporary `/tmp` verification directories were removed after recording the audit JSON (`16 GiB` free disk preserved).
