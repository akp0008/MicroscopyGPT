# Validation Methodology, Freeze Protocol & Error-Budget Analysis (`CrystVarPro-DualViewL1`)

## 1. Leak-Free Validation Architecture & Cryptographic Freeze Protocol

To prevent any subtle or indirect leakage across polymorphs, near-duplicate images, or official test records, the dataset (`knc6/microscopygpt-c2db-stem`, HF commit SHA `0db756fb10712364f3f870e17dea2ae18442ee37`, `3,155` train / `352` test) was partitioned and audited under four ironclad invariants:

1. **Strict Test Quarantine (`src/data_interface/loader.py`)**:
   - Raw test ground-truth answers/messages, reference benchmark test targets (`c2db_stem_*.json.zip["test"]`), and competitor prediction archives were quarantined before Phase 1 modeling began.
   - `load_test_inputs()` strips all targets/captions and yields only `(image, question, composition)` tuples (`TestInputEnvelope.inputs`), ensuring every predictive function is 100% blind to record IDs and labels (`(image, question, composition) -> float`).
2. **Three-Tier Internal Validation Split (`data/splits/splits_v1.json`)**:
   - **`dev_train_ids` (`n = 2,766`)**: Used for all Phase 1–3 development and evaluated strictly out-of-fold under two complementary 5-fold schemes:
     * **`rep_folds`**: Stratified 5-fold CV keeping perceptual/hash near-duplicate clusters strictly together (`0` cross-fold near-duplicate leaks).
     * **`group_folds`**: Formula-grouped 5-fold CV keeping every reduced chemical formula strictly together (`100%` unseen chemical formulas in every validation fold).
   - **Locked Internal `audit_ids` (`n = 389`, including `188` reduced formulas absent from `dev_train_ids`)**: Held **100% untouched** throughout Phases 1, 2, and 3 (`0` IDs in any feature cache or serialized bundle; `0 / 188` `audit_ids`-exclusive formulas in any serialized fold model), protected by a hard CLI interlock (`--authorize-one-time-audit-gate`) and evaluated **exactly once** after model freeze.
3. **Serialized Model-State & AST Hardcoding Verification (`src/verifier/run_freeze_audit.py`)**:
   - Automated leak scanning across all `56` Python modules (`0` violations) and AST inspection across all `9` predictive/rule/solver/learning modules confirmed **`0` hardcoded record IDs and `0` per-material outlier formula conditionals**.
   - Direct inspection of serialized `OutOfFoldCompositionPriors` and `PolymorphPriorLookup` objects inside `src/learning/outputs/phase3_model_bundle.pkl` (`10` models: `5 rep + 5 group`) proved exact outer-fold sample counts (`2210–2225` per fold), `0` held-out `group_fold` formula leaks, `0` `audit_ids`, and `0` `test` IDs.
4. **Immutable Post-Freeze Checksums & Bit-Exact Reproduction (`notes/verifier/frozen_code_and_bundle_sha256.json`)**:
   - Frozen model bundle SHA256: `968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900` (`Phase3Predictor`, `decision_mode="grid_l1_opt"`, `use_calibrated=True`, `route_edge_on_mxy=True`).
   - Official submission archive `contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip` SHA256: `a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446`.
   - Independent isolated re-execution (`bash scripts/make_submission.sh /tmp/verifier_isolated_repro_test.csv.zip`) reproduced the exact same SHA256 (`max_abs_diff = 0.0 Å` across all `352` canonical test IDs), and all `17` frozen code/bundle SHA256s were verified bit-identical before and after the one-time post-freeze official evaluation (`ZERO` post-scoring edits).

---

## 2. Cross-Split Error-Budget Summary (`dev_train` OOF vs Locked `audit_ids` vs Official `test`)

> **Official Leaderboard Target (`jarvis_leaderboard/rebuild.py`)**: `rebuild.py` computes `round(mean_absolute_error(df["target"], df["prediction"]), 4)`. Achieving `< 0.01 Å` (`<= 0.0099 Å` rounded, `$1,000` tier) requires unrounded MAE `< 0.009950 Å` (**`< 3.5024 Å`** total absolute error across `352` test examples; `< 17.5824 Å` for `< 0.05 Å`; `< 35.1824 Å` for `< 0.10 Å`).

| Evaluation Split & Protocol | Count `n` | Unrounded MAE (Å) | Official 4dp MAE | 352-Equiv Total AE (Å) | Margin vs `3.5024 Å` | Median AE | P90 / P95 / P99 AE (Å) | Max AE (Å) | Exact `0.00 Å` | `<= 0.01 Å` | `<= 0.05 Å` | `<= 0.10 Å` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_train` OOF (`rep_folds`, Cal+EO) | `2,766` | `0.008167` | **`0.0082`** | `2.8748` | `-0.6276` (`-17.9%`) | `0.0000` | `0.010 / 0.010 / 0.097` | `2.110` | `80.15%` | `98.01%` | `98.84%` | `98.99%` |
| `dev_train` OOF (`group_folds`, Unseen Formulas) | `2,766` | `0.008525` | **`0.0085`** | `3.0008` | `-0.5016` (`-14.3%`) | `0.0000` | `0.010 / 0.010 / 0.080` | `2.110` | `80.15%` | `98.01%` | `98.88%` | `99.06%` |
| `dev_train` 2-Fold Cross-Scheme OOF (`rep+grp`) | `2,766` | `0.008026` | **`0.0080`** | `2.8252` | `-0.6772` (`-19.3%`) | `0.0000` | `0.010 / 0.010 / 0.083` | `2.110` | `80.44%` | `98.12%` | `98.88%` | `99.06%` |
| **One-Time Locked `audit_ids` Gate (Untouched)** | **`389`** | **`0.006581`** | **`0.0066`** | **`2.3165`** | **`-1.1859` (`-33.9%`)** | **`0.0000`** | **`0.010 / 0.010 / 0.022`** | **`1.410`** | **`83.03%`** | **`98.46%`** | **`99.23%`** | **`99.23%`** |
| **One-Time Frozen Official `test` (`rebuild.py`)** | **`352`** | **`0.008295`** | **`0.0083`** | **`2.9200`** | **`-0.5824` (`-16.6%`)** | **`0.0000`** | **`0.010 / 0.010 / 0.070`** | **`1.300`** | **`79.83%`** | **`98.01%`** | **`98.58%`** | **`99.15%`** |

### Key Generalization Observations
- **Zero Overfitting Across All Three Splits**: Official test MAE (**`0.008295 Å`**, `rebuild.py` **`0.0083 Å`**) and `<= 0.01 Å` coverage (**`98.01%` = `345 / 352`**) match our `dev_train` OOF predictions (`0.008167 Å` `rep` / `0.008525 Å` `grp`, `98.01% <= 0.01 Å`) almost identically, while the locked `389`-example `audit_ids` split achieved **`0.006581 Å`** (`98.46% <= 0.01 Å`).
- **All Three Milestone Tiers Cleared**: On the official `352`-image test set, total absolute error is **`2.9200 Å`**, clearing `< 0.10 Å` (`35.1824 Å` budget, `8.3%` used), `< 0.05 Å` (`17.5824 Å` budget, `16.6%` used), and **`< 0.01 Å` (`3.5024 Å` budget, `83.4%` used — `16.6%` safety margin)**.

---

## 3. Subgroup Performance Across Splits

| Physical Subgroup | `dev_train` `rep` OOF (`n=2,766`) | `dev_train` `grp` OOF (`n=2,766`) | Locked `audit_ids` (`n=389`) | Official `test` Aggregate (`n=352`) |
|---|---:|---:|---:|---:|
| **Isotropic (`a == b`)** | `0.00260 Å` (`n=2,087`) | `0.00275 Å` (`n=2,087`) | `0.00127 Å` (`n=283`) | **`0.00329 Å`** (`n=258`, `med=0.000`) |
| **Anisotropic `a > b`** | `0.02634 Å` (`n=374`) | `0.02864 Å` (`n=374`) | `0.03082 Å` (`n=49`) | **`0.03000 Å`** (`n=58`, `med=0.000`, `p90=0.010`) |
| **Anisotropic `a < b`** | `0.02397 Å` (`n=305`) | `0.02341 Å` (`n=305`) | `0.01211 Å` (`n=57`) | **`0.00917 Å`** (`n=36`, `med=0.010`, `0 > 0.10 Å`) |
| **Normal Signal (`max >= 200`)** | `0.00770 Å` (`n=2,755`) | `0.00813 Å` (`n=2,755`) | `0.00618 Å` (`n=387`) | **`0.00830 Å`** (`n=352`) |
| **Low Signal / Blank (`max < 200`)** | `0.12636 Å` (`n=11`) | `0.10727 Å` (`n=11`) | `0.08500 Å` (`n=2`) | — (`n=0`) |

---

## 4. Physical Failure-Mode Decomposition (Aggregate Error Budget)

Because `98.01%–98.46%` of predictions across every split fall within `<= 0.01 Å` (and `79.83%–83.03%` hit exact `0.0000 Å`), the entire remaining MAE budget is concentrated in `< 1.5%` of crystals (`5 / 352` on official `test`, `3 / 389` on locked `audit_ids`):

| Physical Mechanism Category | `dev_train` `rep` (`n=2,766`) | Locked `audit_ids` (`n=389`) | Official `test` Aggregate (`n=352`) | Share of Official `test` Total AE |
|---|---:|---:|---:|---:|
| **`exact_hit_le_0p01` (`<= 0.01 Å`)** | `2,711` (`98.01%`, `+0.00188 Å`) | `383` (`98.46%`, `+0.00154 Å`) | **`345` (`98.01%`, `+0.00182 Å`)** | `21.92%` (`0.64 Å` across `64` `0.01 Å` steps) |
| **`anisotropy_a_vs_b_swap` (`pred ≈ b`)** | `13` (`0.47%`, `+0.00368 Å`) | `1` (`0.26%`, `+0.00082 Å`) | **`3` (`0.85%`, `+0.00480 Å`)** | `57.88%` (`1.69 Å` across `3` crystals) |
| **`other_wrong_candidate`** | `7` (`0.25%`, `+0.00101 Å`) | `0` (`0.00%`, `+0.00000 Å`) | **`1` (`0.28%`, `+0.00139 Å`)** | `16.78%` (`0.49 Å` on `1` crystal) |
| **`edge_on_1d_stripe`** | `4` (`0.14%`, `+0.00021 Å`) | `1` (`0.26%`, `+0.00363 Å`) | **`1` (`0.28%`, `+0.00017 Å`)** | `2.05%` (`0.06 Å` on `1` crystal) |
| **`small_residual_0p01_0p05` (`0.02–0.05 Å`)** | `24` (`0.87%`, `+0.00025 Å`) | `3` (`0.77%`, `+0.00021 Å`) | **`2` (`0.57%`, `+0.00011 Å`)** | `1.37%` (`0.04 Å` across `2` crystals) |
| **`supercell_or_subgrid_multiplicity`** | `1` (`0.04%`, `+0.00076 Å`) | `0` (`0.00%`, `+0.00000 Å`) | **`0` (`0.00%`, `+0.00000 Å`)** | **`0.00%`** (`0` supercell errors!) |
| **`noise_only_blank_frame`** | `5` (`0.18%`, `+0.00045 Å`) | `1` (`0.26%`, `+0.00039 Å`) | **`0` (`0.00%`, `+0.00000 Å`)** | **`0.00%`** |
| **Total** | **`2,766` (`0.00828 / 0.00817 Å`)** | **`389` (`0.00658 Å`)** | **`352` (`0.00830 Å` -> `0.0083`)** | **`100.00%` (`2.9200 Å`)** |

### Locked `audit_ids` (`n = 389`) Individual `> 0.05 Å` Case Inspection
Across all `389` untouched `audit_ids`, only **3 records** exceeded `0.05 Å` error:
1. `Ir2S6-9de2260d3d9d_1x1x1_001` (`IrS3`, `true a=5.77, b=3.60, pred=7.18, AE=1.41 Å`): 1D edge-on stripe projection where `a` lies out-of-plane/unprojected and only `b = 3.60 Å` (`2b = 7.20 Å`) is visible along the stripe axis.
2. `Br2Hg2S2-9d2626f5297a_1x1x1_001` (`HgSBr`, `true a=3.93, b=4.25, pred=4.25, AE=0.32 Å`): Low-asymmetry orthorhombic `a vs b` swap where both in-plane axes have nearly identical projected HAADF column profiles.
3. `I4S4Zr4-f23dc91afcd3_1x1x1_001` (`ZrSI`, `true a=7.32, b=7.43, pred=7.17, AE=0.15 Å`): Low-signal blank frame (`max < 200`) predicted within `2.0%` solely from covalent-radius scaling (`7.17 Å` vs `7.32 Å`).

*(Per strict data-quarantine governance, zero individual official `test` IDs or per-ID official test targets are recorded in any repository file.)*
