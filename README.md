# MicroscopyGPT — `CrystVarPro-DualViewL1` (C2DB STEM Lattice-`a` Prediction)

A pure-CPU, zero-pretrained-weights, physics-informed crystallographic + Variable-Projection forward-modeling + Dual-View Bayes-optimal L1 pipeline for predicting the 2D crystal lattice parameter $a$ (Å) from simulated HAADF-STEM images and chemical formulas on the JARVIS-Leaderboard benchmark **`AI-AtomGen-stem_a-c2db-test-mae`** (`knc6/microscopygpt-c2db-stem`).

---

## Method Overview

Every predictive function strictly implements `(image, question, composition) -> float` with zero record-ID inputs, zero external pretrained foundation models, and zero test/audit leakage:

1. **Multi-Estimator Sub-Pixel B-Spline Geometry (`src/geometry/phase2_candidates.py`)**: Extracts lattice periods from 2D autocorrelation, Fourier comb, and real-space atomic column peaks with cubic B-spline sub-pixel lag refinement, joint $120^\circ$ hexagonal estimation, and physical Bravais/unimodular/supercell candidate enumeration (~25 candidates/image; `0.00091 Å` candidate oracle MAE on the `0.01 Å` grid).
2. **General Crystallographic Physical Laws (`src/crystallography/motif_and_rules.py`)**: Computes 94 continuous symmetry, motif, and chemical-physics descriptors capturing (a) folded $32\times 32$ 2D wallpaper Fourier extinctions and 1D marginal profile asymmetry (resolving orthorhombic $a$ vs $b$ glide axes), (b) universal steric covalent-radius lattice floors, (c) element-order-invariant prototype & checkerboard symmetries, and (d) reduced-formula stoichiometry site-capacity & covalent area packing conservation (`0.0571 Å` standalone zero-ML MAE).
3. **Calibrated STEM Forward Model & VarPro/BIC/Dir-D Solver (`src/solver/{cell_evaluator,phase2_pipeline}.py`)**: Fits a calibrated $Z^{1.7}$ HAADF-STEM PSF forward model via linear-separable Variable Projection (VarPro) to score every candidate cell with forward RMSE, cross-half generalization $R^2$ (`xpred_r2`), BIC, weak-$Z$ sublattice SNR, and selective Levenberg-Marquardt (`Dir-D`) sub-pixel refinement.
4. **Dual-View L1 Posterior-Median Selector (`src/learning/{phase3_features,phase3_selector,special_regimes,posterior_median,infer_pipeline}.py`)**:
   - **Rule-Free, Formula-Grouped Stage-0**: Continuous L1 HGB/MLP & quantile regressors trained strictly with formula-grouped inner CV (`GroupKFold` by reduced formula) and excluding 1-shot heuristic rules (`cryst_rule_pred_a`, `stoich_ab_pref`), preventing rule collapse and unseen-formula over-trust.
   - **Dual-View Stage-1 + Stage-2 Disagreement Reranker**: Fuses a Full Physics+Rules View (4 scorers) with an independent Rule-Free Physics View (3 scorers), calibrated via fold-strict inner-OOF listwise NLL and mode-deduplicated Laplace-mixture posterior median on the `0.01 Å` target grid.
   - **Special-Regime Physics Regressors**: Fold-strict Ridge covalent-radius scaling for noise-only blank frames (`max < 200`) and edge-on 1D stripe `M4X4Y4` transition-metal chalcohalides.
   - **10-Model (`5 rep + 5 group`) Ensemble**: Combines 5 representative-CV models (with strictly nested polymorph priors) and 5 pure out-of-formula physics models (`poly_lookup=None`) serialized in a single self-contained artifact (`phase3_model_bundle.pkl`).

---

## Validation & Post-Freeze Evaluation Summary

All model development, feature engineering, and hyperparameter selection were completed strictly on `dev_train_ids` (`n = 2,766`) prior to method freeze:

| Paradigm / Split | `rep_folds` MAE (Å) | `group_folds` MAE (Å) | `<= 0.01 Å` (`rep` / `grp`) | `<= 0.05 Å` (`rep` / `grp`) |
|---|---:|---:|---:|---:|
| **Geometry only** (`BrezelSTEM` baseline, `n=2,766`) | `0.4260` | `0.4260` | `70.1%` / `70.1%` | `73.3%` / `73.3%` |
| **Geometry only** (Phase 1 multi-estimator solver, `n=2,766`) | `0.3517` | `0.3517` | `76.1%` / `76.1%` | `79.0%` / `79.0%` |
| **Crystallography only** (Phase 2 zero-ML rules, `n=2,766`) | `0.1024` | `0.1024` | `89.1%` / `89.1%` | `93.2%` / `93.2%` |
| **Crystallography only** (Phase 3 zero-ML rules, `n=2,766`) | `0.0571` | `0.0571` | `92.3%` / `92.3%` | `96.3%` / `96.3%` |
| **Learning only** (scratch L1 MLP, `comp + img`, `n=2,766`) | `0.0815` | `0.0803` | `16.4%` / `16.5%` | `63.8%` / `64.7%` |
| **Hybrid Phase 1** (`PostMed + Cal`, `0.01-Grid`, `n=2,766`) | `0.0166` | `0.0211` | `90.4%` / `90.2%` | `98.5%` / `98.3%` |
| **Hybrid Phase 2** (Dual-View Primary `0.01-Grid`, `n=2,766`) | `0.0124` | `0.0109` | `97.7%` / `97.8%` | `98.5%` / `98.7%` |
| **Hybrid Phase 3 (Continuous PostMed + Cal, `n=2,766`)** | **`0.0095`** | **`0.0097`** | `96.7%` / `96.6%` | `98.8%` / `98.8%` |
| **Hybrid Phase 3 (`0.01-Grid + Cal + EO`, Frozen, `n=2,766`)** | **`0.0082`** | **`0.0085`** | **`98.0%` / `98.0%`** | **`98.8%` / `98.9%`** |
| **Cross-Scheme 2-Fold Held-Out OOF (`rep + grp`, `n=2,766`)** | **`0.0080`** | — | **`98.1%`** (`80.4%` exact `0.00`) | **`98.9%`** |
| **One-Time Untouched Internal Audit (`audit_ids`, `n=389`)** | **`0.0066`** (`0.006581` unrounded) | — | **`98.5%`** (`83.0%` exact `0.00`) | **`99.2%`** |
| **Post-Freeze Local Official Evaluator (`rebuild.py`, `n=352`)*** | **`0.0083`** (`0.008295` unrounded) | — | **`98.0%`** (`79.8%` exact `0.00`) | **`98.6%`** |

*\*Post-freeze `0.0083 Å` (`2.9200 Å / 352` total AE; CPU runtime `578.05 s`) is locally reproduced using `jarvis_leaderboard/rebuild.py`, pending maintainer validation.*

---

## Requirements & Environment Compatibility

- **Supported Python Versions**: **Python `3.8 – 3.11`** (verified bit-exact on Python `3.8.10`, pure CPU, Linux x86_64).
- **Inference Requirements (`requirements-inference.txt`)**:
  - `numpy==1.24.1`, `scipy==1.10.1`, `scikit-learn==1.3.2`, `pandas==1.5.2`, `Pillow>=7.0.0,<11.0.0`, `ase==3.22.1`, `pyarrow>=10.0.0`.
  - **`scikit-learn==1.3.2` Bundle Compatibility**: `phase3_model_bundle.pkl` is the **sole** fitted artifact required for inference (containing all fold-fitted priors, polymorph lookup tables, special-regime models, Stage-0/1/2 tree & float32 MLP weights, and L1 residual calibrators across all 10 folds). Pinning `scikit-learn==1.3.2` guarantees deterministic unpickling and bit-exact tree traversal of `HistGradientBoosting*` estimators across Python `3.8–3.11`.
- **Training-from-Scratch Requirements (`requirements-train.txt` / `requirements.txt`)**:
  - Uses the exact same pure-CPU scientific Python stack (`requirements-train.txt`) with zero GPU or pretrained model dependencies.

---

## Zero-Precondition Clean-Checkout Reproduction

From a completely empty directory (with zero pre-existing `.pkl` caches or local dataset files):

```bash
# 1. Clone repository & install inference dependencies (Python 3.8 - 3.11)
git clone -b v1.0.1 https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-inference.txt

# 2. Single-command clean-checkout reproduction (352 official test images):
#    - Automatically downloads & SHA256-verifies phase3_model_bundle.pkl from GitHub Release v1.0.0
#    - Automatically downloads & SHA256-verifies pinned HF test parquet (projecting ONLY id, image, question)
#    - Generates deterministic AI-AtomGen-stem_a-c2db-test-mae.csv.zip (~578s on CPU)
bash scripts/make_submission.sh /tmp/repro_test.csv.zip

# 3. Target-free verification against the frozen prediction archive (max_abs_diff == 0.0, exact SHA256):
python3 scripts/verify_frozen_predictions.py \
  --candidate /tmp/repro_test.csv.zip \
  --reference contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip

# 4. (Optional) Full training reproduction from scratch on locked dev_train_ids (n = 2,766):
pip install -r requirements-train.txt
bash scripts/reproduce_training.sh
```

`contributions/iitr_physics_crystvarpro/run.sh` also runs standalone when copied inside `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/` (cloning `https://github.com/akp0008/MicroscopyGPT.git` at pinned release `v1.0.0`, executing `make_submission.sh`, and running `verify_frozen_predictions.py`).

---

## Frozen Provenance & Cryptographic Checksums

- **Frozen Scientific Commit (`v1.0.0-frozen-science`)**: `988c9e465b0d51157e9288a56e36e93ddd26b5f7`
  - Original pre-scoring commit freezing all predictive source modules, hyperparameters, validation reports, and `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`.
- **Release Packaging Commits (`master` / `v1.0.0`)**: Layered directly on top of `988c9e465b0d51157e9288a56e36e93ddd26b5f7` with **`0` byte modifications** to `phase3_model_bundle.pkl`, any of the 16 frozen predictive/feature/solver/rule modules (`notes/verifier/frozen_code_and_bundle_sha256.json`), or the frozen prediction archive `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` (adds only clean-checkout asset/dataset downloaders, target-free prediction verifier, split requirements files, optional `jarvis-tools` import guard in `src/crystallography/__init__.py` for standalone inference without `external/jarvis`, and release documentation).
- **Versioned Model Bundle Release Asset (`v1.0.0`)**:
  - URL: `https://github.com/akp0008/MicroscopyGPT/releases/download/v1.0.0/phase3_model_bundle.pkl`
  - SHA256: `968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900` (`332,128,023` bytes)
- **Frozen Prediction Archive (`AI-AtomGen-stem_a-c2db-test-mae.csv.zip`)**:
  - SHA256: `a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446` (`5,380` bytes, `352` rows, `id,prediction`)
- **Pinned Dataset (`knc6/microscopygpt-c2db-stem`)**:
  - HuggingFace Commit SHA: `0db756fb10712364f3f870e17dea2ae18442ee37`
  - `data/test-00000-of-00001.parquet` SHA256: `201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d`
  - `data/train-00000-of-00001.parquet` SHA256: `f42c8853b99fac8c1d114baa1621f220171a6e4ee7967cf0b0ce5538df2cdddd`

---

## Attribution & Upstream References

- **Dataset**: `knc6/microscopygpt-c2db-stem` @ `0db756fb10712364f3f870e17dea2ae18442ee37`.
- **JARVIS-Leaderboard**: `https://github.com/atomgptlab/jarvis_leaderboard` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`.
- **AtomGPT**: `https://github.com/atomgptlab/atomgpt` @ `40fb1bdf0037997e5cd35cdb4bb1d2b43fd88b8d`.
- **JARVIS-Tools**: `https://github.com/usnistgov/jarvis` @ `3b0c9d0f0c15759135de857dbc93e010db01eb29`.
- **BrezelSTEM** (prior hackathon baseline): `https://github.com/OHANAN1/mic-hackathon_brezelstem` @ `da14c52b9129819ad6b830b7e4a4fffcf4068e77`.
- **Hackathon 2.8** (prior public reference inspected strictly for method comparison, zero test labels used): `https://github.com/zyzou8/hackathon_2.8` @ `aeca676bd8cad61a7613e0e958acfabe8d5f3c45`.
