# MicroscopyGPT — `CrystVarPro-DualViewL1`

Physics-informed crystallographic, forward-modeling, and Dual-View L1 regression pipeline for predicting the 2D crystal lattice parameter $a$ (Å) from simulated HAADF-STEM images and chemical formulas on the JARVIS-Leaderboard benchmark `AI-AtomGen-stem_a-c2db-test-mae` (`knc6/microscopygpt-c2db-stem`).

All models are trained from scratch on CPU without external pretrained weights. Every predictive entry point implements `(image, question, composition) -> float`, with record identifiers excluded from model inputs.

> **Full-3D Generative Crystal-Structure Entry (`CondCrystalFlowV3-DualPoolRefV3`, `v3.0.0-atomgen`)**: The standalone conditional flow-matching pipeline for generating complete 3D crystal structures (`POSCAR` plus all six derived lattice parameters `a, b, c, alpha, beta, gamma` across the seven `AI/AtomGen` C2DB STEM benchmarks) is available on branch [`gen-atomgen`](https://github.com/akp0008/MicroscopyGPT/tree/gen-atomgen) at frozen tag [`v3.0.0-atomgen`](https://github.com/akp0008/MicroscopyGPT/tree/v3.0.0-atomgen) ([Release `v3.0.0-atomgen`](https://github.com/akp0008/MicroscopyGPT/releases/tag/v3.0.0-atomgen); earlier generative checkpoint preserved at [`v2.0.0-atomgen`](https://github.com/akp0008/MicroscopyGPT/tree/v2.0.0-atomgen)). Clean-checkout reproduction:
> ```bash
> git clone -b v3.0.0-atomgen https://github.com/akp0008/MicroscopyGPT.git && cd MicroscopyGPT
> pip install -r requirements-generative.txt && bash scripts/generative/make_generative_submission.sh /tmp/repro_gen_v3
> python3 scripts/generative/verify_generative_archives.py --candidate-dir /tmp/repro_gen_v3 --reference-dir contributions/iitr_physics_condcrystalflow
> ```
> The frozen scalar-$a$ `CrystVarPro-DualViewL1` entry documented below remains unchanged at tag [`v1.0.2`](https://github.com/akp0008/MicroscopyGPT/tree/v1.0.2).

---

## 1. Task and Inverse Problem

The `knc6/microscopygpt-c2db-stem` dataset (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`, `3,155` train / `352` test) pairs `256 x 256` simulated HAADF-STEM images (`0.05 Å/px`, `12.80 x 12.80 Å` field of view) and chemical formulas with 2D C2DB crystal parameters.

Inspection of the upstream AtomGPT/JARVIS rendering code (`STEMConv`, `Surface([0, 0, 1])`, `Spacegroup3D`) establishes four structural properties of the forward map:

1. Pixel intensities scale approximately as $Z^{1.7}$ convolved with a Gaussian point-spread function and clipped Gaussian noise, rendering light sublattices (H, Li, B, C, N, O) weak or invisible in heavy-element hosts.
2. `Surface([0, 0, 1])` aligns the conventional vector $a_{\text{conv}}$ along vertical image rows and the orthogonal in-plane projection along image columns, while `spglib` sorts primitive orthorhombic axes as $s_a < s_b$ and in-plane monoclinic cells as $s_a > s_b$.
3. Axial glides projected along `[001]` suppress odd low-order Fourier orders along one axis and create apparent half-diagonal translations in primitive rectangular `Pmmn`/`P2_1/m` motifs.
4. Monoclinic cells whose unique axis is parallel to the vacuum normal project edge-on as 1D stripes or fall outside the `12.80 Å` frame (`max < 200`, noise-only blank frames).

The inverse problem therefore separates into two coupled subproblems: sub-pixel estimation of candidate 2D Bravais lattice vectors, and discrete-continuous disambiguation of the target lattice basis (multiplicity, centering, and $a$ vs. $b$ axis assignment).

---

## 2. Method (`CrystVarPro-DualViewL1`)

1. **Multi-Estimator Sub-Pixel Geometry (`src/geometry/phase2_candidates.py`)**: Combines zero-phase matched filtering, separable cubic B-spline sub-pixel lag refinement, 2D autocorrelation, Fourier comb, and real-space atomic-column detectors with joint $120^\circ$ hexagonal estimation and Bravais/unimodular/supercell candidate enumeration (`24.95` candidates/image on `dev_train`; candidate oracle MAE `0.00194 Å` continuous, `0.00091 Å` on the `0.01 Å` grid).
2. **Crystallographic Descriptors and Physics-Informed Heuristic Rules (`src/crystallography/motif_and_rules.py`)**: Extracts 94 image- and cell-level descriptors from the folded `32 x 32` unit cell and formula, including 2D wallpaper Fourier extinction ratios, 1D marginal profile asymmetries, real-space rotational/mirror correlations, steric covalent-radius bounds (`max(2.38 Å, 1.35 * r_cov,max)`), covalent-area packing ratios, and element-order-invariant prototype indicators calibrated on `dev_train` (`0.0571 Å` standalone rule MAE without learned weighting).
3. **Calibrated STEM Variable-Projection Forward Solver (`src/solver/cell_evaluator.py`, `src/solver/phase2_pipeline.py`)**: Evaluates each unique 2D candidate lattice (`8.84` unique cells/image) with a calibrated $Z^{1.7}$ PSF forward model via single-pass 4-quadrant Cholesky-NNLS Variable Projection, computing forward RMSE, cross-half generalization $R^2$ (`xpred_r2`), BIC, residual weak-$Z$ SNR, and selective Levenberg-Marquardt refinement on large cells (`>= 5.75 Å`).
4. **Dual-View L1 Selector and Grid Posterior-Median Decoding (`src/learning/phase3_features.py`, `src/learning/phase3_selector.py`, `src/learning/special_regimes.py`, `src/learning/posterior_median.py`)**:
   - **Stage-0 (Rule-Free, Formula-Grouped)**: Continuous L1 HGB, scratch float32 MLP, and quantile regressors trained strictly with formula-grouped inner CV (`GroupKFold` by reduced formula) and excluding 1-shot heuristic rules (`cryst_rule_pred_a`, `stoich_ab_pref`) to prevent rule collapse and unseen-formula over-trust.
   - **Stage-1 & Stage-2 Dual-View Scoring**: Combines a Full View (4 scorers using all geometric, crystallographic, solver, and composition features) with an independent Rule-Free View (3 scorers masking 1-shot heuristic rule outputs) and a Stage-2 disagreement reranker, weighted via fold-strict inner-OOF listwise NLL.
   - **Special-Regime Regressors**: Fold-strict Ridge covalent-radius scaling for noise-only blank frames (`max < 200`) and edge-on `M4X4Y4` transition-metal chalcohalide stripes.
   - **Grid L1 Decoding**: Clusters candidates into physical modes (`radius = 0.018 Å`) and selects the point on the `0.01 Å` target grid minimizing expected absolute error under the fitted Laplace-mixture candidate distribution (with regularized L1 residual calibration).
   - **10-Model Ensemble (`phase3_model_bundle.pkl`)**: Averages temperature-scaled logits across 5 representative-CV models (with doubly-nested polymorph priors) and 5 formula-grouped pure-physics models (`poly_lookup=None`).

---

## 3. Principal Results

Model development, feature selection, and hyperparameter tuning were performed on `dev_train_ids` (`n = 2,766`, `data/splits/splits_v1.json`) under both near-duplicate-grouped representative 5-fold CV (`rep_folds`) and formula-grouped 5-fold CV (`group_folds`, unseen reduced formulas in every validation fold). The `389`-record internal audit split (`audit_ids`) was held out until model freeze and evaluated once; the `352`-record official test set was evaluated once post-freeze using `jarvis_leaderboard/rebuild.py`.

| Paradigm / Evaluation Split | `n` | Unrounded MAE (Å) | Official 4dp MAE | `<= 0.01 Å` | `<= 0.05 Å` |
|---|---:|---:|---:|---:|---:|
| Geometry only (`BrezelSTEM` baseline, `dev_train`) | `2,766` | `0.4260` | `0.4260` | `70.1%` | `73.3%` |
| Geometry only (Phase 1 multi-estimator solver, `dev_train`) | `2,766` | `0.3517` | `0.3517` | `76.1%` | `79.0%` |
| Crystallography heuristic rules only (Phase 3, `dev_train`) | `2,766` | `0.0571` | `0.0571` | `92.3%` | `96.3%` |
| Learning only (scratch L1 MLP, `rep` / `grp` OOF) | `2,766` | `0.0815` / `0.0803` | `0.0815` / `0.0803` | `16.4%` / `16.5%` | `63.8%` / `64.7%` |
| Hybrid Phase 1 (`PostMed + Cal`, `0.01-Grid`, `rep` / `grp`) | `2,766` | `0.0166` / `0.0211` | `0.0166` / `0.0211` | `90.4%` / `90.2%` | `98.5%` / `98.3%` |
| Hybrid Phase 2 (Dual-View `0.01-Grid`, `rep` / `grp`) | `2,766` | `0.0124` / `0.0109` | `0.0124` / `0.0109` | `97.7%` / `97.8%` | `98.5%` / `98.7%` |
| Hybrid Phase 3 (Continuous `PostMed + Cal`, `rep` / `grp`) | `2,766` | `0.0095` / `0.0097` | `0.0095` / `0.0097` | `96.7%` / `96.6%` | `98.8%` / `98.8%` |
| **Hybrid Phase 3 (Frozen `0.01-Grid + Cal + EO`, `rep` / `grp`)** | `2,766` | **`0.00817` / `0.00853`** | **`0.0082` / `0.0085`** | **`98.0%` / `98.0%`** | **`98.8%` / `98.9%`** |
| **One-Time Locked Internal Audit (`audit_ids`, frozen)** | `389` | **`0.00658`** | **`0.0066`** | **`98.5%`** (`83.0%` exact) | **`99.2%`** |
| **Post-Freeze Local `rebuild.py` Test Evaluation\*** | `352` | **`0.00830`** | **`0.0083`** | **`98.0%`** (`79.8%` exact) | **`98.6%`** |

*\*Post-freeze `0.0083 Å` (`2.9200 Å` total absolute error over `352` test records) is locally reproduced using `jarvis_leaderboard/rebuild.py`, pending maintainer validation on [PR #55](https://github.com/atomgptlab/jarvis_leaderboard/pull/55).*

Detailed error budgets, subgroup decompositions, and verification audits are provided in:
- `notes/validation_and_error_analysis.md` (cross-split error budget and physical failure decomposition)
- `notes/experiment_log.md` (chronological Phases 1–3 ablations and decisions)
- `notes/code_and_reproduction_notes.md` (release provenance, renderer properties vs. calibrated thresholds, verified environments, and frozen-module audit)
- `notes/learning/phase3_report.md` and `notes/verifier/phase3_verification_report.md`

---

## 4. Inference and Training Reproduction

### 4.1 Clean-Checkout Inference Reproduction (352 Official Test Images)

From a fresh checkout with no local caches or dataset files:

```bash
git clone -b v1.0.2 https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-inference.txt

# Downloads & SHA256-verifies phase3_model_bundle.pkl (GitHub Release v1.0.0) and
# pinned HF test parquet (projecting ONLY id, image, question), then runs 10-fold inference:
bash scripts/make_submission.sh /tmp/repro_test.csv.zip

# Target-free check against the frozen submission archive (max_abs_diff == 0.0, exact SHA256):
python3 scripts/verify_frozen_predictions.py \
  --candidate /tmp/repro_test.csv.zip \
  --reference contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip
```

Measured CPU runtime (`Intel Xeon Gold 6154`): `~25 s` for 32-worker geometry/crystallography/solver extraction, `~578–592 s` end-to-end for full 10-fold inference across all `352` test images. `contributions/iitr_physics_crystvarpro/run.sh` also runs standalone inside `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/`.

### 4.2 Full Training Reproduction from Scratch

```bash
pip install -r requirements-train.txt
bash scripts/reproduce_training.sh --isolated-workdir /tmp/repro_train_workdir
```

This prepares only the pinned HuggingFace training split (`--split train`, without downloading test data), constructs `data/splits/splits_v1.json`, computes static composition/image features, Phase 2 B-spline candidates, Phase 3 crystallographic features, and solver forward-model features via `scripts/run_solver_dev_merge.py`, and retrains all 10 folds of `phase3_selector.py` strictly on `dev_train_ids` (`n = 2,766`) inside the isolated working directory without overwriting the frozen bundle. On the verified CPU host (`Intel Xeon Gold 6154`, 32 workers for extraction), the full 6-stage isolated reproduction completed in `1,799.14 s` (`~30.0 min`; `294.73 s` for Stages `[0/6]`–`[5/6]` plus `1,504.41 s` for 10-fold selector training) with `max_abs_diff = 0.0 Å` across all `2,766` OOF predictions (`rep = 0.008167 Å`, `group = 0.008525 Å`), `0.0` non-runtime discrepancy on `phase3_dev_merged.pkl`, and `0.0 Å` discrepancy against the frozen bundle on an 18-sample `dev_train` live-inference check (`notes/solver/clean_training_repro_audit.json`).

---

## 5. Verified Environment and Provenance

- **Verified Host Environment**: Ubuntu Linux `x86_64`, `Python 3.8.10` with `numpy==1.24.1`, `scipy==1.10.1`, `scikit-learn==1.3.2`, `pandas==1.5.2`, `Pillow==7.0.0`, `ase==3.22.1`, plus host `Python 3.12.11` / `pyarrow==21.0.0` fallback invoked by `scripts/prepare_dataset.py` when `pyarrow` is absent from `/usr/bin/python3.8`.
- **Broader Supported Environments**: `Python 3.8–3.11` virtual environments with `requirements-inference.txt` (`scikit-learn==1.3.2` pinned for deterministic loading of serialized `HistGradientBoosting` estimators in `phase3_model_bundle.pkl`, and `pyarrow>=10.0.0` for in-process Parquet projection).
- **Release Provenance**:
  - Frozen scientific commit (`v1.0.0-frozen-science`): `988c9e465b0d51157e9288a56e36e93ddd26b5f7`
  - Model bundle release asset (`v1.0.0`): `https://github.com/akp0008/MicroscopyGPT/releases/download/v1.0.0/phase3_model_bundle.pkl` (`SHA256: 968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900`)
  - Initial packaging tag (`v1.0.1`): `de7282617df9d0d712dd4ef0a5f0839bd7ff9f50`
  - Packaging and documentation correction tag (`v1.0.2`): `77097b9a9360737e5ada0f554ae020dc277bb5f5` (all 16 frozen `src/` modules, `phase3_model_bundle.pkl`, and `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` with `SHA256: a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446` remain unchanged byte-for-byte).

---

## 6. Known Limitations

- **Scalar `a` Only**: The current submission predicts scalar lattice parameter `a` (`AI-AtomGen-stem_a-c2db-test-mae`) rather than full 3D atomic coordinates (`b, c, alpha, beta, gamma`, fractional positions).
- **Remaining Tail Errors**: Across `dev_train`, `audit_ids`, and official `test`, `98.0%–98.5%` of predictions fall within `<= 0.01 Å`; the remaining error budget is dominated by a small number (`< 1%`) of low-asymmetry orthorhombic `a` vs. `b` swaps and edge-on 1D stripe / noise-only blank projections where the target axis is weakly or not imaged.
- **Simulated-Renderer Specificity**: Axis-ordering heuristics and PSF calibration are specific to the AtomGPT/JARVIS C2DB simulated HAADF-STEM pipeline; application to experimental STEM micrographs would require recalibrating pixel scale, drift, scan distortion, and orientation conventions.

---

## 7. Attribution and Upstream References

- **Dataset**: `knc6/microscopygpt-c2db-stem` (HuggingFace commit `0db756fb10712364f3f870e17dea2ae18442ee37`).
- **JARVIS-Leaderboard**: `https://github.com/atomgptlab/jarvis_leaderboard` @ `abe047f2d23b55c526a0a4f8b9a97e642acca857`.
- **AtomGPT**: `https://github.com/atomgptlab/atomgpt` @ `40fb1bdf0037997e5cd35cdb4bb1d2b43fd88b8d`.
- **JARVIS-Tools**: `https://github.com/usnistgov/jarvis` @ `3b0c9d0f0c15759135de857dbc93e010db01eb29`.
- **BrezelSTEM** (prior hackathon baseline): `https://github.com/OHANAN1/mic-hackathon_brezelstem` @ `da14c52b9129819ad6b830b7e4a4fffcf4068e77`.
- **Hackathon 2.8** (prior public method reference): `https://github.com/zyzou8/hackathon_2.8` @ `aeca676bd8cad61a7613e0e958acfabe8d5f3c45`.
