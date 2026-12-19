# Validation Methodology, Freeze Protocol, and Error-Budget Analysis (`CrystVarPro-DualViewL1`)

## 1. Data Separation, Verification Checks, and Freeze Protocol

Model development on `knc6/microscopygpt-c2db-stem` (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`, `3,155` train / `352` test) followed a staged split-isolation and post-freeze audit protocol:

1. **Test Input Separation (`src/data_interface/loader.py`, `scripts/prepare_dataset.py`)**:
   - Raw test Parquet extraction projects only columns `["id", "image", "question"]` via `pyarrow.parquet.read_table`, leaving `answer` and `messages` unread.
   - `load_test_inputs()` exposes only `(image, question, composition)` tuples (`TestInputEnvelope.inputs`) to predictive models; record identifiers are passed only to the outer CSV writer.
   - Benchmark target files (`c2db_stem_*.json.zip["test"]`) and external competitor archives were excluded from all development scripts.
2. **Three-Tier Internal Split (`data/splits/splits_v1.json`)**:
   - `dev_train_ids` (`n = 2,766`): Used for all Phase 1–3 modeling and evaluated strictly out-of-fold under two complementary 5-fold schemes:
     - `rep_folds`: Stratified 5-fold CV keeping 75 shift-invariant FFT near-duplicate clusters (`corr >= 0.85`, same reduced formula) together within single folds.
     - `group_folds`: Formula-grouped 5-fold CV keeping all polymorphs of each canonical reduced chemical formula together (`1,808` unique dev formulas; every validation fold contains unseen formulas).
   - `audit_ids` (`n = 389`, containing `188` reduced formulas absent from `dev_train_ids`): Held out throughout Phases 1–3, gated by a CLI flag (`--authorize-one-time-audit-gate`) in `src/verifier/run_freeze_audit.py`, and evaluated once after model freeze.
3. **Static, AST, and Serialized-State Checks (`src/verifier/run_freeze_audit.py`, `notes/verifier/phase3_live_bundle_audit.json`)**:
   - Automated pattern scans across 56 Python modules under `src/` reported zero references to quarantined test targets, benchmark archives, competitor predictions, or Phase 1's 3,155-row diagnostic JSONL inside Phase 2/3 modules.
   - AST inspection of the 9 core predictive, crystallographic, solver, and learning modules reported zero hardcoded record identifiers and zero material-specific outlier formula conditionals in predictive code.
   - Direct inspection of serialized `OutOfFoldCompositionPriors` and `PolymorphPriorLookup` objects across all 10 fold models in `src/learning/outputs/phase3_model_bundle.pkl` confirmed exact outer-fold sample counts (`2,207–2,225`), zero held-out `group_fold` formula entries, `0 / 389` `audit_ids`, `0 / 188` `audit_ids`-exclusive formulas, and `0 / 352` test identifiers.
4. **Frozen Checksums and Clean-Checkout Reproduction (`notes/verifier/frozen_code_and_bundle_sha256.json`, `notes/verifier/clean_checkout_repro_audit.json`)**:
   - Frozen model bundle (`src/learning/outputs/phase3_model_bundle.pkl`, GitHub Release `v1.0.0`): SHA256 `968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900` (`Phase3Predictor`, `decision_mode="grid_l1_opt"`, `use_calibrated=True`, `route_edge_on_mxy=True`).
   - Frozen submission archive (`contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip`): SHA256 `a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446`.
   - Both isolated workspace re-execution (`bash scripts/make_submission.sh /tmp/verifier_isolated_repro_test.csv.zip`) and clean-checkout reproduction (`git clone -b v1.0.1 https://github.com/akp0008/MicroscopyGPT.git`, fetching the live GitHub Release bundle and live HuggingFace test Parquet) reproduced the exact submission archive (`max_abs_diff = 0.0 Å` across all 352 canonical test IDs, identical ZIP and inner CSV SHA256).
   - Full 6-stage clean-checkout training reproduction (`bash scripts/reproduce_training.sh --isolated-workdir`, `notes/solver/clean_training_repro_audit.json`) completed in `1,799.14 s` on CPU with zero derived caches and zero test files, reproducing `splits_v1.json`, `phase3_dev_merged.pkl`, all `2,766` Phase 3 OOF predictions (`rep = 0.008167 Å`, `group = 0.008525 Å`), and live bundle inference across `18` `dev_train` samples with `max_abs_diff = 0.0 Å`. All 16 frozen `src/` module SHA256s and the model bundle SHA256 were re-verified unchanged before and after evaluation and packaging.

---

## 2. Cross-Split Error-Budget Summary

`jarvis_leaderboard/rebuild.py` scores `AI-AtomGen-stem_a-c2db-test-mae` using `round(mean_absolute_error(df["actual"], df["prediction"]), 4)`. Achieving a displayed score `< 0.01 Å` (`<= 0.0099 Å` rounded) therefore requires unrounded MAE `< 0.009950 Å` (`< 3.5024 Å` total absolute error over 352 test items; `< 17.5824 Å` for `< 0.05 Å`; `< 35.1824 Å` for `< 0.10 Å`).

| Evaluation Split & Protocol | `n` | Unrounded MAE (Å) | 4dp MAE | 352-Equiv Total AE (Å) | Margin vs `3.5024 Å` | Median AE | P90 / P95 / P99 AE (Å) | Max AE (Å) | Exact `0.00 Å` | `<= 0.01 Å` | `<= 0.05 Å` | `<= 0.10 Å` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_train` OOF (`rep_folds`, Cal+EO) | `2,766` | `0.008167` | `0.0082` | `2.8748` | `-0.6276` (`-17.9%`) | `0.0000` | `0.010 / 0.010 / 0.097` | `2.110` | `80.15%` | `98.01%` | `98.84%` | `98.99%` |
| `dev_train` OOF (`group_folds`, unseen formulas) | `2,766` | `0.008525` | `0.0085` | `3.0008` | `-0.5016` (`-14.3%`) | `0.0000` | `0.010 / 0.010 / 0.080` | `2.110` | `80.15%` | `98.01%` | `98.88%` | `99.06%` |
| `dev_train` 2-fold cross-scheme OOF (`rep+grp`) | `2,766` | `0.008026` | `0.0080` | `2.8252` | `-0.6772` (`-19.3%`) | `0.0000` | `0.010 / 0.010 / 0.083` | `2.110` | `80.44%` | `98.12%` | `98.88%` | `99.06%` |
| One-time locked `audit_ids` gate | `389` | `0.006581` | `0.0066` | `2.3165` | `-1.1859` (`-33.9%`) | `0.0000` | `0.010 / 0.010 / 0.022` | `1.410` | `83.03%` | `98.46%` | `99.23%` | `99.23%` |
| Post-freeze local `rebuild.py` test evaluation\* | `352` | `0.008295` | `0.0083` | `2.9200` | `-0.5824` (`-16.6%`) | `0.0000` | `0.010 / 0.010 / 0.070` | `1.300` | `79.83%` | `98.01%` | `98.58%` | `99.15%` |

*\*Locally reproduced post-freeze using `jarvis_leaderboard/rebuild.py`, pending maintainer validation.*

### Cross-Split Consistency

Measured errors remain consistent across development CV (`0.008167 Å` representative 5-fold CV; `0.008525 Å` unseen-formula 5-fold grouped CV; `98.01% <= 0.01 Å`), the held-out internal audit split (`0.006581 Å`, `98.46% <= 0.01 Å`, `n = 389`), and the post-freeze local `rebuild.py` test evaluation (`0.008295 Å`, rounded `0.0083 Å`, `2.9200 Å` total absolute error, `98.01% <= 0.01 Å`, `n = 352`).

---

## 3. Subgroup Performance Across Splits

| Physical Subgroup | `dev_train` `rep` OOF (`n=2,766`) | `dev_train` `grp` OOF (`n=2,766`) | Locked `audit_ids` (`n=389`) | Local `rebuild.py` Test Aggregate (`n=352`) |
|---|---:|---:|---:|---:|
| Isotropic (`a == b`) | `0.00260 Å` (`n=2,087`) | `0.00275 Å` (`n=2,087`) | `0.00127 Å` (`n=283`) | `0.00329 Å` (`n=258`, `med=0.000`) |
| Anisotropic `a > b` | `0.02634 Å` (`n=374`) | `0.02864 Å` (`n=374`) | `0.03082 Å` (`n=49`) | `0.03000 Å` (`n=58`, `med=0.000`, `p90=0.010`) |
| Anisotropic `a < b` | `0.02397 Å` (`n=305`) | `0.02341 Å` (`n=305`) | `0.01211 Å` (`n=57`) | `0.00917 Å` (`n=36`, `med=0.010`, `0 > 0.10 Å`) |
| Normal signal (`max >= 200`) | `0.00770 Å` (`n=2,755`) | `0.00813 Å` (`n=2,755`) | `0.00618 Å` (`n=387`) | `0.00830 Å` (`n=352`) |
| Low signal / blank (`max < 200`) | `0.12636 Å` (`n=11`) | `0.10727 Å` (`n=11`) | `0.08500 Å` (`n=2`) | — (`n=0`) |

---

## 4. Physical Failure-Mode Decomposition

Because `98.01%–98.46%` of predictions across all evaluated splits fall within `<= 0.01 Å` (`79.83%–83.03%` exact `0.0000 Å`), the remaining MAE budget is concentrated in `< 1.5%` of crystals (`5 / 352` on test, `3 / 389` on locked `audit_ids`):

| Physical Mechanism Category | `dev_train` `rep` (`n=2,766`) | Locked `audit_ids` (`n=389`) | Local `rebuild.py` Test Aggregate (`n=352`) | Share of Test Total AE |
|---|---:|---:|---:|---:|
| `exact_hit_le_0p01` (`<= 0.01 Å`) | `2,711` (`98.01%`, `+0.00188 Å`) | `383` (`98.46%`, `+0.00154 Å`) | `345` (`98.01%`, `+0.00182 Å`) | `21.92%` (`0.64 Å` across `64` `0.01 Å` steps) |
| `anisotropy_a_vs_b_swap` (`pred ≈ b`) | `13` (`0.47%`, `+0.00368 Å`) | `1` (`0.26%`, `+0.00082 Å`) | `3` (`0.85%`, `+0.00480 Å`) | `57.88%` (`1.69 Å` across `3` crystals) |
| `other_wrong_candidate` | `7` (`0.25%`, `+0.00101 Å`) | `0` (`0.00%`, `+0.00000 Å`) | `1` (`0.28%`, `+0.00139 Å`) | `16.78%` (`0.49 Å` on `1` crystal) |
| `edge_on_1d_stripe` | `4` (`0.14%`, `+0.00021 Å`) | `1` (`0.26%`, `+0.00363 Å`) | `1` (`0.28%`, `+0.00017 Å`) | `2.05%` (`0.06 Å` on `1` crystal) |
| `small_residual_0p01_0p05` (`0.02–0.05 Å`) | `24` (`0.87%`, `+0.00025 Å`) | `3` (`0.77%`, `+0.00021 Å`) | `2` (`0.57%`, `+0.00011 Å`) | `1.37%` (`0.04 Å` across `2` crystals) |
| `supercell_or_subgrid_multiplicity` | `1` (`0.04%`, `+0.00076 Å`) | `0` (`0.00%`, `+0.00000 Å`) | `0` (`0.00%`, `+0.00000 Å`) | `0.00%` |
| `noise_only_blank_frame` | `5` (`0.18%`, `+0.00045 Å`) | `1` (`0.26%`, `+0.00039 Å`) | `0` (`0.00%`, `+0.00000 Å`) | `0.00%` |
| **Total** | `2,766` (`0.00828 / 0.00817 Å`) | `389` (`0.00658 Å`) | `352` (`0.00830 Å` -> `0.0083`) | `100.00%` (`2.9200 Å`) |

### Locked `audit_ids` (`n = 389`) Individual `> 0.05 Å` Cases

Across the `389` held-out internal audit records, three entries exceeded `0.05 Å` absolute error:

1. `Ir2S6-9de2260d3d9d_1x1x1_001` (`IrS3`, true `a = 5.77`, `b = 3.60`, predicted `7.18`, `AE = 1.41 Å`): edge-on 1D stripe projection where `a` lies out of plane and only `b = 3.60 Å` (`2b = 7.20 Å`) is imaged along the stripe axis.
2. `Br2Hg2S2-9d2626f5297a_1x1x1_001` (`HgSBr`, true `a = 3.93`, `b = 4.25`, predicted `4.25`, `AE = 0.32 Å`): low-asymmetry orthorhombic `a` vs. `b` swap where both in-plane axes have closely matched projected HAADF profiles.
3. `I4S4Zr4-f23dc91afcd3_1x1x1_001` (`ZrSI`, true `a = 7.32`, `b = 7.43`, predicted `7.17`, `AE = 0.15 Å`): low-signal noise-only blank frame (`max < 200`) predicted within `2.0%` from covalent-radius scaling alone.

*(No individual official test record IDs or per-ID test labels are written to any file in this repository.)*
