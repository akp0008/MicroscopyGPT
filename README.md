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
   - **10-Model (`5 rep + 5 group`) Ensemble**: Combines 5 representative-CV models (with strictly nested polymorph priors) and 5 pure out-of-formula physics models (`poly_lookup=None`).

---

## Paradigm Comparison (Locked `dev_train`, `n = 2,766`, Strictly Out-of-Fold)

All numbers below are strictly out-of-fold on `dev_train_ids` (`n = 2,766`, `0` `audit_ids` / `0` test IDs touched; independently verified in `notes/verifier/phase3_verification_report.md`):

| Paradigm / Model | `rep_folds` MAE (Å) | `group_folds` MAE (Å) | `<= 0.01 Å` (`rep` / `grp`) | `<= 0.05 Å` (`rep` / `grp`) |
|---|---:|---:|---:|---:|
| **Geometry only** (`BrezelSTEM` baseline) | `0.4260` | `0.4260` | `70.1%` / `70.1%` | `73.3%` / `73.3%` |
| **Geometry only** (Phase 1 multi-estimator solver) | `0.3517` | `0.3517` | `76.1%` / `76.1%` | `79.0%` / `79.0%` |
| **Crystallography only** (Phase 2 zero-ML rules) | `0.1024` | `0.1024` | `89.1%` / `89.1%` | `93.2%` / `93.2%` |
| **Crystallography only** (Phase 3 zero-ML rules) | `0.0571` | `0.0571` | `92.3%` / `92.3%` | `96.3%` / `96.3%` |
| **Learning only** (scratch L1 MLP, `comp + img`) | `0.0815` | `0.0803` | `16.4%` / `16.5%` | `63.8%` / `64.7%` |
| **Hybrid Phase 1** (`PostMed + Cal`, `0.01-Grid`) | `0.0166` | `0.0211` | `90.4%` / `90.2%` | `98.5%` / `98.3%` |
| **Hybrid Phase 2** (Dual-View Primary `0.01-Grid`) | `0.0124` | `0.0109` | `97.7%` / `97.8%` | `98.5%` / `98.7%` |
| **Hybrid Phase 3 (Continuous PostMed + Cal)** | **`0.0095`** | **`0.0097`** | `96.7%` / `96.6%` | `98.8%` / `98.8%` |
| **Hybrid Phase 3 (`0.01-Grid + EO-Route`)** | **`0.0083`** | **`0.0086`** | `98.0%` / `98.0%` | `98.9%` / `98.9%` |
| **Hybrid Phase 3 (`0.01-Grid + Cal + EO`, Frozen)** | **`0.0082`** | **`0.0085`** | **`98.0%` / `98.0%`** | **`98.8%` / `98.9%`** |
| **Cross-Scheme 10-Model Ensemble (`rep + grp`)** | **`0.0080`** | — | **`98.1%`** (`80.4%` exact `0.00`) | **`98.9%`** |
| Phase 3 Candidate Oracle (`0.01-Grid`) | `0.0009` | `0.0009` | `99.4%` / `99.4%` | `99.8%` / `99.8%` |

---

## Single-Command Reproduction

```bash
# Install exact Python 3.8+ dependencies (CPU only)
pip install -r requirements.txt

# (Optional) Reproduce full Phase 3 training strictly on locked dev_train_ids (n=2,766)
bash scripts/reproduce_training.sh

# Single-command deterministic submission generation (352 official test images)
bash scripts/make_submission.sh
```

Output package is written to `contributions/iitr_physics_crystvarpro/` (with mirror zip at `submissions/AI-AtomGen-stem_a-c2db-test-mae.csv.zip`). See `notes/experiment_log.md`, `notes/learning/phase3_report.md`, and `notes/validation_and_error_analysis.md` for full audit and error-budget details.

---

## Attribution & Upstream References

- **Dataset**: `knc6/microscopygpt-c2db-stem` (Hugging Face commit SHA `0db756fb10712364f3f870e17dea2ae18442ee37`).
- **JARVIS-Leaderboard**: `https://github.com/atomgptlab/jarvis_leaderboard` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857` (official benchmark schema & `rebuild.py` metric definition).
- **AtomGPT**: `https://github.com/atomgptlab/atomgpt` @ `40fb1bdf0037997e5cd35cdb4bb1d2b43fd88b8d` (STEM image generation context).
- **JARVIS-Tools**: `https://github.com/usnistgov/jarvis` @ `3b0c9d0f0c15759135de857dbc93e010db01eb29`.
- **BrezelSTEM** (prior hackathon baseline): `https://github.com/OHANAN1/mic-hackathon_brezelstem` @ `da14c52b9129819ad6b830b7e4a4fffcf4068e77`.
- **Hackathon 2.8** (prior public reference inspected strictly for method comparison, zero test labels used): `https://github.com/zyzou8/hackathon_2.8` @ `aeca676bd8cad61a7613e0e958acfabe8d5f3c45`.
