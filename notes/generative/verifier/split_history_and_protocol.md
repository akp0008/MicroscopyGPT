# Split-Exposure History and Honest Validation Protocol for Full-Structure Generation

## 1. Dataset Partition Inventory

All generative development on branch `gen-atomgen` inherits the frozen partition file `data/splits/splits_v1.json` constructed from the 3,155 training records of `knc6/microscopygpt-c2db-stem` (`benchmarks/AI/AtomGen/c2db_stem.json.zip["train"]`):

| Partition | Record Count | Role in Generative Phase G1+ | Cross-Validation Schemes |
|---|---:|---|---|
| **`dev_train_ids`** | **2,766** | **Active development, training, and out-of-fold model selection** | `rep_folds` (5 stratified folds: `554, 553, 553, 553, 553`) and `group_folds` (5 reduced-formula-disjoint folds) |
| **`audit_ids`** | **389** | **Held-out internal reserve** (excluded from all G1 training and hyperparameter tuning) | Disjoint from `dev_train_ids` (`2,766 + 389 = 3,155`) |
| **Official `test`** | **352** | **Strictly quarantined official benchmark test split** | Input-only `(id, image, question, composition)` via `load_test_inputs()`; ground-truth targets strictly quarantined |

---

## 2. Explicit Disclosure of Prior `v1.0.2` Scalar-`a` Split History

Scientific integrity requires recording the exact historical exposure of each partition prior to the start of full-structure generative research on `gen-atomgen`:

1. **`audit_ids` (`n = 389`)**:
   - During the `v1.0.2` scalar lattice-`a` study (`master` @ `77097b9a9360737e5ada0f554ae020dc277bb5f5`), `audit_ids` was evaluated **once** post-freeze on scalar lattice parameter `a` only (`MAE = 0.006581 Å` / `0.0066 Å`).
   - Full 3D crystal targets on `audit_ids` ($b, c, \alpha, \beta, \gamma$, cell multiplicity $Z_{\text{mult}}$, species ordering, and 3D fractional coordinates $(u_i, v_i, w_i)$) were never evaluated or used to fit any `v1.0.2` component.
   - Nevertheless, because scalar `a` performance on `audit_ids` was observed once in `v1.0.2`, **`audit_ids` must never be described as "untouched" or "previously unseen"** in any generative phase report or manuscript.

2. **Official `test` (`n = 352`)**:
   - During the `v1.0.2` release audit for PR `#55`, official `rebuild.py` scalar-`a` scoring was executed **once** post-freeze (`MAE = 0.008295 Å` / `0.0083 Å`).
   - Official `test` 3D crystal structures (`c2db_stem.json.zip["test"]`), test captions/assistant messages, scalar `b, c, alpha, beta, gamma` test targets, and competitor test predictions were **never** inspected or used in any model.
   - Because scalar `a` aggregate test MAE was evaluated once for `v1.0.2`, **official `test` must never be described as "untouched"**, and **zero evaluation or reading of `test` targets is permitted during generative development, ablation, or model selection**.

3. **No Assumed Transfer of Scalar-`a` Accuracy**:
   - The `v1.0.2` scalar-`a` accuracy (`0.0082 Å` OOF, `0.0083 Å` test) came from a specialized scalar `CrystVarPro-DualViewL1` estimator and **must not** be assumed to transfer automatically to full 3D crystal generation.
   - In Phase G1+, all six scalar lattice predictions (`a, b, c, alpha, beta, gamma`) are extracted self-consistently from the generated 3D POSCAR (`Poscar.from_string(pred_poscar).atoms.lattice`), and their accuracy must be measured independently out-of-fold on `dev_train_ids`.

---

## 3. Mandatory Validation Rules for Phase G1+

1. **Strict Out-of-Fold Development on `dev_train_ids` (`n = 2,766`)**:
   - Every learned module—cell-multiplicity classifier $p_\theta(Z_{\text{mult}} \mid I, C)$, lattice/vacuum prior $p_\theta(a, b, c, \gamma \mid I, C, Z_{\text{mult}})$, conditional crystal flow/denoising network $p_\theta(\{u_i, v_i, \Delta z_i\} \mid \Phi_{\text{cell}}, \{Z_i\}, a, b, c, \gamma)$, and any learned likelihood-guidance weights—must be trained strictly on each fold's training indices and evaluated strictly on its held-out validation indices within `dev_train_ids`.
   - Rapid Stage-G1 baseline iteration may evaluate out-of-fold on `rep_folds` Fold 0 (`n_train = 2,212`, `n_val = 554`) or all 5 `rep_folds` (`n = 2,766`), followed by full 5-fold `rep_folds` and 5-fold `group_folds` (formula-disjoint) verification before any model freeze.
2. **Zero Leakage of Validation Structures or Priors**:
   - Any empirical Lookup/Prior over reduced formulas, stoichiometries, atomic species radii, or C2DB vacuum-padding statistics used inside a fold must be computed strictly from that fold's training subset (`train_idx`), never from full `dev_train_ids` or `3,155` `train`.
3. **Complete Multi-Metric Reporting (No Selection-Bias Blind Spots)**:
   - Because official `rebuild.py` averages `StructureMatcher.get_rms_dist` only over matched structures (`rms_dist is not None`), every Phase G1+ experiment must report the complete metric vector produced by `src/generative/evaluation/evaluate_structures.py`:
     - Syntactic POSCAR parseability (`%`), positive cell volume (`%`), steric validity ($d_{\min} \ge 0.5\text{ Å}$ and covalent-overlap rate);
     - Exact reduced-formula match (`%`) and exact unit-cell atom-count / $Z_{\text{mult}}$ match (`%`);
     - `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` match coverage (`% matched`) plus explicit count and physical categorization of **all unmatched cases**;
     - Official matched-only normalized `rms_dist` (`round(mean, 4)` and unrounded) **and** penalized `rms_dist` (unmatched / invalid = `1.0`);
     - All 6 generated-POSCAR lattice MAEs (`a, b, c, alpha, beta, gamma`) plus exceedance/hit rates (`|e_a| <= 0.01, 0.05, 0.10 Å`) and POSCAR-to-scalar self-consistency checks.
