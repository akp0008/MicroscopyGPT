# JARVIS-Leaderboard Pull Request Description

- **Target Repository / Base Branch**: `atomgptlab/jarvis_leaderboard` -> `develop`
- **Live Pull Request**: `https://github.com/atomgptlab/jarvis_leaderboard/pull/55`
- **Contribution Directory**: `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/`
- **Benchmark**: `AI-AtomGen-stem_a-c2db-test-mae` (`knc6/microscopygpt-c2db-stem`, `352` official test predictions)

---

## PR Title

```
Add CrystVarPro-DualViewL1 contribution for AI-AtomGen-stem_a-c2db-test-mae
```

## PR Body (`v1.0.2`)

```markdown
## Summary
Submits **CrystVarPro-DualViewL1** for the MicroscopyGPT / C2DB STEM lattice-`a` benchmark (`AI-AtomGen-stem_a-c2db-test-mae`), containing `352` official test predictions (`id,prediction`).

Please confirm whether this reproducible scalar lattice-a entry qualifies for the extended MicroscopyGPT award announced for MAE below 0.01 Å.

### Method (`CrystVarPro-DualViewL1`)
- **CPU-only, trained from scratch, no external pretrained weights**: Every predictive entry point takes `(image, question, composition) -> float`, with record identifiers excluded from model inputs.
- **Multi-Estimator Sub-Pixel B-Spline Geometry**: Zero-phase matched filtering, separable cubic B-spline sub-pixel lag refinement, 2D autocorrelation, Fourier comb, and real-space column peak estimation with Bravais/unimodular/supercell candidate enumeration (`24.95` candidates/image on `dev_train`).
- **Crystallographic Descriptors and Physics-Informed Heuristic Rules**: Folded `32x32` 2D wallpaper Fourier extinction ratios and 1D marginal profile asymmetries, steric covalent-radius floor (`max(2.38 Å, 1.35 * r_cov,max)`), element-order-invariant prototype/checkerboard indicators, and reduced-formula site-capacity and covalent-area packing descriptors calibrated on `dev_train` (`0.0571 Å` standalone rule MAE without learned weighting).
- **Calibrated STEM Variable-Projection Forward Solver**: Calibrated `Z^1.7` HAADF-STEM PSF forward model with single-pass 4-quadrant Cholesky-NNLS Variable Projection, cross-half generalization `R^2`, BIC, weak-`Z` residual SNR, and selective Levenberg-Marquardt refinement on large cells (`>= 5.75 Å`).
- **10-Fold Dual-View L1 Selector and Grid Posterior-Median Decoding**: Combines a Full View (4 scorers) and a Rule-Free View (3 scorers) backed by rule-free formula-grouped Stage-0 regressors, fold-strict Ridge covalent-radius scaling for blank/edge-on monoclinic frames, and `0.01 Å` grid decoding minimizing expected absolute error under the fitted Laplace-mixture candidate distribution across 5 representative-CV and 5 unseen-formula grouped folds.

### Validation and Locally Reproduced Evaluation
- **Training-only development (`n = 2,766` `dev_train`, strictly out-of-fold prior to freeze)**:
  - 5-fold representative CV (`rep_folds`): `0.0082 Å` MAE (`0.008167 Å` unrounded; `80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
  - 5-fold unseen-formula grouped CV (`group_folds`): `0.0085 Å` MAE (`0.008525 Å` unrounded; `80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
- **One-time untouched internal audit (`n = 389` `audit_ids`, evaluated once at freeze)**: `0.0066 Å` MAE (`0.006581 Å` unrounded; `83.03%` exact `0.00 Å`, `98.46% <= 0.01 Å`).
- **Post-freeze local official evaluator (`jarvis_leaderboard/rebuild.py`, `n = 352` official test)**: `0.0083 Å` MAE (`0.008295 Å` unrounded; `2.9200 Å` total absolute error over 352 test items), **locally reproduced using the official evaluator, pending maintainer validation**.
- **CPU Inference Runtime**: `578.05 s` in workspace (`591.95 s` in isolated clean checkout) across all `352` official test images on CPU (`Intel Xeon Gold 6154`, Ubuntu Linux `x86_64`, `Python 3.8.10`, `scikit-learn==1.3.2`; `~25 s` 32-worker extraction + sequential 10-fold scoring).

### Clean-Checkout Reproduction Command
```bash
git clone -b v1.0.2 https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
pip install -r requirements-inference.txt
bash scripts/make_submission.sh /tmp/repro_test.csv.zip
python3 scripts/verify_frozen_predictions.py \
  --candidate /tmp/repro_test.csv.zip \
  --reference contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip
```
(`jarvis_leaderboard/contributions/iitr_physics_crystvarpro/run.sh` executes this clean-checkout reproduction standalone at pinned tag `v1.0.2`, downloading the frozen `v1.0.0` release bundle and pinned HuggingFace test Parquet while projecting only `id, image, question`. Full 6-stage training from scratch strictly on `dev_train` is reproducible via `bash scripts/reproduce_training.sh --isolated-workdir /tmp/repro_train_workdir`, verified in `1,799.14 s` CPU wall time with `max_abs_diff = 0.0 Å` across all `2,766` OOF predictions.)

### Source, Release Asset, and Frozen Checksums
- **Public Source Repository**: https://github.com/akp0008/MicroscopyGPT
- **Versioned Model-Bundle Release Asset (`v1.0.0`)**: https://github.com/akp0008/MicroscopyGPT/releases/download/v1.0.0/phase3_model_bundle.pkl
- **Frozen Scientific Commit (`v1.0.0-frozen-science`)**: `988c9e465b0d51157e9288a56e36e93ddd26b5f7`
- **Published Packaging & Documentation Tag (`v1.0.2`, layered atop `988c9e465b0d51157e9288a56e36e93ddd26b5f7` / `v1.0.1` `de7282617df9d0d712dd4ef0a5f0839bd7ff9f50` with zero byte changes to the 16 frozen `src/` predictive modules, model bundle, or prediction archive)**: tag `v1.0.2` on `master`
- **Frozen Model Bundle (`phase3_model_bundle.pkl`) SHA256**: `968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900`
- **Frozen Prediction Archive (`AI-AtomGen-stem_a-c2db-test-mae.csv.zip`) SHA256**: `a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446`
- **Pinned Dataset (`knc6/microscopygpt-c2db-stem`) Commit SHA**: `0db756fb10712364f3f870e17dea2ae18442ee37`
```
