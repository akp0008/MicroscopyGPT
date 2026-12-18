# JARVIS-Leaderboard Pull Request Description (Ready for Manual Submission)

- **Target Repository / Branch**: `atomgptlab/jarvis_leaderboard` -> base branch `develop`
- **Contribution Directory**: `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/`
- **Benchmark**: `AI-AtomGen-stem_a-c2db-test-mae` (`knc6/microscopygpt-c2db-stem`, 352 test images)

---

## Proposed PR Title

```
Add CrystVarPro-DualViewL1 contribution for AI-AtomGen-stem_a-c2db-test-mae
```

## Proposed PR Body

```markdown
## Summary
Adds our physics-informed crystallographic + Variable-Projection forward-modeling + Dual-View L1 posterior-median submission (**CrystVarPro-DualViewL1**) for the MicroscopyGPT / C2DB STEM lattice-`a` benchmark (`AI-AtomGen-stem_a-c2db-test-mae`).

### Method Overview
- **Zero external pretrained weights / pure CPU**: Every statistical model (compact L1/listwise MLPs and histogram gradient boosted trees) is trained strictly from scratch on training folds with zero test leakage and strict ID-blind inference `(image, question, composition) -> float`.
- **Multi-Estimator Sub-Pixel B-Spline Geometry**: Combines 2D autocorrelation, Fourier comb, and real-space atomic column detectors with cubic B-spline sub-pixel lag refinement and systematic Bravais/unimodular/supercell candidate enumeration (~25 candidates/image; candidate oracle MAE `0.00091 Å` on the `0.01 Å` grid).
- **General Crystallographic Physical Laws**: Folded `32×32` 2D wallpaper Fourier extinctions & 1D marginal profile asymmetry, universal steric covalent-radius floor, element-order-invariant prototype/checkerboard symmetry descriptors, and reduced-formula stoichiometry site-capacity / covalent packing conservation (standalone zero-ML rule MAE `0.0571 Å` on `2,766` dev-train records).
- **Calibrated Forward STEM VarPro Solver**: Calibrated `Z^1.7` STEM PSF forward model with linear-separable Variable Projection, cross-half generalization RMSE (`xpred_r2`), BIC, weak-Z SNR, and selective Levenberg-Marquardt (`Dir-D`) sub-pixel refinement.
- **Dual-View L1 Posterior-Median Selector (10-Model Ensemble)**: Combines a Full Physics+Rules View with an independent Rule-Free Physics View backed by 100% Rule-Free, formula-grouped Stage-0 regressors, fold-strict special-regime covalent-radius scaling for noise-only blank and edge-on `M4X4Y4` frames, and Bayes-optimal `0.01 Å` grid-L1 posterior median decoding.

### Validation Summary (Locked `dev_train`, `n = 2,766`, Strictly Out-of-Fold)
- Representative 5-fold CV (`rep_folds`): **`0.0082 Å`** MAE (`80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
- Formula-grouped 5-fold CV (`group_folds`, 100% unseen reduced formulas): **`0.0085 Å`** MAE (`80.15%` exact `0.00 Å`, `98.01% <= 0.01 Å`).
- Cross-scheme 10-model logit ensemble (mirroring test inference): **`0.0080 Å`** MAE (`80.44%` exact `0.00 Å`, `98.12% <= 0.01 Å`).

### Files Included
- `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/AI-AtomGen-stem_a-c2db-test-mae.csv.zip` (352 canonical test IDs, 2-column `id,prediction`, verified deterministic)
- `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/metadata.json` (all 9 required JARVIS-Leaderboard fields)
- `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/run.sh` (clean reproducible entry point)

### Source Code & Attribution
- Repository: https://github.com/akp0008/MicroscopyGPT
- Built independently using only training data from `knc6/microscopygpt-c2db-stem` (`0db756fb10712364f3f870e17dea2ae18442ee37`), with benchmark interface & prior-work attribution to `atomgptlab/jarvis_leaderboard`, `atomgptlab/atomgpt`, `OHANAN1/mic-hackathon_brezelstem`, and `zyzou8/hackathon_2.8`.
```

---

## Exact Manual Publishing Commands (Not Executed Automatically)

```bash
# 1. Push your clean MicroscopyGPT submission branch to GitHub:
git status
git push -u origin HEAD

# 2. Fork & clone atomgptlab/jarvis_leaderboard (develop branch), then copy contribution folder:
git clone -b develop https://github.com/<your-github-username>/jarvis_leaderboard.git
cd jarvis_leaderboard
git checkout -b add-iitr-physics-crystvarpro-c2db-stem-a
cp -r /home/ayush/MicHack2026/MicroscopyGPT/contributions/iitr_physics_crystvarpro \
      jarvis_leaderboard/contributions/iitr_physics_crystvarpro

# 3. Run JARVIS-Leaderboard local CI verification before pushing:
pytest jarvis_leaderboard/tests/test_build.py -k "stem_a or metadata or zip"

# 4. Commit, push to your fork, and open a PR targeting atomgptlab/jarvis_leaderboard:develop:
git add jarvis_leaderboard/contributions/iitr_physics_crystvarpro
git commit -m "Add CrystVarPro-DualViewL1 contribution for AI-AtomGen-stem_a-c2db-test-mae"
git push -u origin add-iitr-physics-crystvarpro-c2db-stem-a
# Then open the PR via GitHub UI or:
# gh pr create --repo atomgptlab/jarvis_leaderboard --base develop --title "Add CrystVarPro-DualViewL1 contribution for AI-AtomGen-stem_a-c2db-test-mae"
```
