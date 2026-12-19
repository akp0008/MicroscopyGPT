# JARVIS-Leaderboard Pull Request Description

- **Target Repository / Base Branch**: `atomgptlab/jarvis_leaderboard` -> `develop`
- **Contribution Directory**: `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/`
- **Benchmark**: `AI-AtomGen-stem_a-c2db-test-mae` (`knc6/microscopygpt-c2db-stem`, `352` official test predictions)

---

## PR Title

```
Add CrystVarPro-DualViewL1 contribution for AI-AtomGen-stem_a-c2db-test-mae
```

## PR Body Template (with Published Packaging Commit SHA Filled at PR Creation)

```markdown
## Summary
Submits **CrystVarPro-DualViewL1** for the MicroscopyGPT / C2DB STEM lattice-`a` benchmark (`AI-AtomGen-stem_a-c2db-test-mae`), containing `352` official test predictions (`id,prediction`).

Please confirm whether this reproducible scalar lattice-a entry qualifies for the extended MicroscopyGPT award announced for MAE below 0.01 Å.

### Method (`CrystVarPro-DualViewL1`)
- **Pure-CPU, trained strictly from scratch, zero external pretrained weights**: Every predictive function takes strictly `(image, question, composition) -> float` with zero record-ID inputs and zero test leakage.
- **Multi-Estimator Sub-Pixel B-Spline Geometry**: 2D autocorrelation, Fourier comb, and real-space column peak estimation with cubic B-spline sub-pixel lag refinement and Bravais/unimodular/supercell candidate enumeration (~25 candidates/image).
- **General Crystallographic Physical Laws**: Folded `32x32` 2D wallpaper Fourier extinctions & 1D marginal profile asymmetry, universal steric covalent-radius floor, element-order-invariant prototype/checkerboard symmetry descriptors, and reduced-formula stoichiometry site-capacity & covalent area packing conservation (`0.0571 Å` standalone zero-ML MAE on `dev_train`).
- **Calibrated STEM VarPro Forward Solver**: Calibrated `Z^1.7` HAADF-STEM PSF forward model with linear-separable Variable Projection, cross-half generalization `R^2`, BIC, weak-Z SNR, and selective Levenberg-Marquardt (`Dir-D`) sub-pixel refinement.
- **10-Fold Dual-View L1 Posterior-Median Selector**: Fuses a Full Physics+Rules View with an independent Rule-Free Physics View backed by formula-grouped rule-free Stage-0 regressors, fold-strict special-regime covalent-radius scaling for blank/edge-on frames, and Bayes-optimal `0.01 Å` grid-L1 posterior median decoding across 5 representative + 5 unseen-formula grouped folds.

### Validation & Locally Reproduced Evaluation
- **Training-only development (`n = 2,766` `dev_train`, strictly out-of-fold prior to freeze)**:
  - 5-fold representative CV (`rep_folds`): **`0.0082 Å`** MAE (`80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
  - 5-fold unseen-formula grouped CV (`group_folds`): **`0.0085 Å`** MAE (`80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
- **One-time untouched internal audit (`n = 389` `audit_ids`, evaluated once at freeze)**: **`0.0066 Å`** MAE (`0.006581 Å` unrounded, `83.03%` exact `0.00 Å`, `98.46% <= 0.01 Å`).
- **Post-freeze local official evaluator (`jarvis_leaderboard/rebuild.py`, `n = 352` official test)**: **`0.0083 Å`** MAE (`0.008295 Å` unrounded, `2.9200 Å` total absolute error across 352 test items), **locally reproduced using the official evaluator, pending maintainer validation**.
- **CPU Inference Runtime**: **`578.05 s`** across all `352` official test images on CPU (`Intel Xeon Gold 6154`, Python `3.8.10`, `scikit-learn==1.3.2`).

### Clean-Checkout Reproduction Command
```bash
git clone https://github.com/akp0008/MicroscopyGPT.git
cd MicroscopyGPT
git checkout v1.0.0
pip install -r requirements-inference.txt
bash scripts/make_submission.sh /tmp/repro_test.csv.zip
python3 scripts/verify_frozen_predictions.py \
  --candidate /tmp/repro_test.csv.zip \
  --reference contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip
```
(`jarvis_leaderboard/contributions/iitr_physics_crystvarpro/run.sh` also executes this clean-checkout reproduction standalone.)

### Source, Release Asset & Frozen Checksums
- **Public Source Repository**: https://github.com/akp0008/MicroscopyGPT
- **Versioned Model-Bundle Release Asset (`v1.0.0`)**: https://github.com/akp0008/MicroscopyGPT/releases/download/v1.0.0/phase3_model_bundle.pkl
- **Frozen Scientific Commit (`v1.0.0-frozen-science`)**: `988c9e465b0d51157e9288a56e36e93ddd26b5f7`
- **Published Release Packaging Commit (`v1.0.0`, parented on `988c9e465b0d51157e9288a56e36e93ddd26b5f7` with zero changes to predictive code, model weights, or predictions)**: `<PACKAGING_COMMIT_SHA>`
- **Frozen Model Bundle (`phase3_model_bundle.pkl`) SHA256**: `968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900`
- **Frozen Prediction Archive (`AI-AtomGen-stem_a-c2db-test-mae.csv.zip`) SHA256**: `a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446`
- **Pinned Dataset (`knc6/microscopygpt-c2db-stem`) Commit SHA**: `0db756fb10712364f3f870e17dea2ae18442ee37`
```
