# Joint $(a, b, \gamma, Z_{\text{mult}})$ Compatibility and 3D Sublayer Electronic Priors (`dev_train`, $n = 2,766$)

## 1. Purpose and Scope

`src/generative/crystal_repr/zmult_and_layer_priors.py` introduces two analytical crystal-chemical modules targeting the two dominant error sources identified in Fold-0 full-structure evaluation:
1. **Unit-cell multiplicity ($Z_{\text{mult}} \in \{1, 2, 4\}$) classification errors** ($63.0\%$ of unmatched structures in Fold 0, including $2 \times 2$ $Z_{\text{mult}} = 4$ Peierls/dimer supercells and $Z_{\text{mult}} = 1 \leftrightarrow 2$ swaps).
2. **Vertical 3D sublayer ordering ($\Delta z_i$) in ternary and quaternary slabs** (`rms_dist` $0.1956$ on ternary and $0.3247$ on quaternary structures versus $0.1118$ on binary structures).

All empirical checks and precomputed tensors are restricted exclusively to `dev_train_ids` ($n = 2,766$), with zero accesses to `audit_ids` or `test` records and zero modifications to any frozen `v1.0.2` files.

---

## 2. Joint $(a, b, \gamma, Z_{\text{mult}})$ Selection Rules and Descriptors

`extract_hypothesis_zmult_features(composition, a, b, gamma, n_peaks_2d=None, n_active_cols=None)` evaluates 26 physical compatibility descriptors for each candidate $Z_{\text{mult}} \in \{1, 2, 4\}$, combining:

- **2D Packing Conservation**: area per candidate atom $A_{2\text{D}} / (Z_{\text{mult}} N_{\text{red}})$ (centered near $3.42\text{ \AA}^2/\text{atom}$ across C2DB) and covalent area packing ratio $A_{2\text{D}} / (Z_{\text{mult}} A_{\text{cov,red}}) \approx 0.665$.
- **Atom-Count Ceiling and Deterministic Stoichiometries**: any reduced formula with $N_{\text{red}} \ge 7$ (including `AB3C8`, `ABC6`, `AB2C2D2`, `A2B2C2D3`, `A2B3C4`) is strictly restricted to $Z_{\text{mult}} = 1$ within the $N_{\max} = 12$ slab ceiling; `AB2C2`, `A2B3`, `A2B2C3`, `AB2C4`, `AB2C5` carry $Z_{\text{mult}} = 1$, while `AB3`, `ABC3`, `ABC4` carry $Z_{\text{mult}} = 2$.
- **Cell-Angle and Electronic Pairing Selection Rules**:
  * **Elemental (`A`)**: orthogonal $\gamma = 90^\circ$ puckered pnictogen sheets (`P4`, `As4`, `Sb4`) carry $Z_{\text{mult}} = 4$ ($3/3$), whereas hexagonal/oblique honeycombs carry $Z_{\text{mult}} = 2$ ($7/7$).
  * **Ternary (`ABC`)**: orthogonal $\gamma = 90^\circ$ (`Pmmn` / `P4/nmm`) slabs exclusively carry $Z_{\text{mult}} = 2$ ($295/295$), whereas non-$90^\circ$ slabs separate cleanly with zero overlap at $A_{2\text{D}} / 3 = 9.0\text{ \AA}^2$ between $1 \times 1$ Janus monolayers ($Z_{\text{mult}} = 1$, $167/167$) and $2 \times 2$ Group-4 Peierls oxyhalides/chalcohalides ($Z_{\text{mult}} = 4$, $20/20$).
  * **Binary (`AB2`)**: non-$90^\circ$ slabs forbid $Z_{\text{mult}} = 2$ ($0/524$) and separate $1\text{H}/1\text{T}$ monolayers ($Z_{\text{mult}} = 1$, $\max A_{2\text{D}}/3 = 7.78\text{ \AA}^2$) from $1\text{T}'$ centered-triclinic dimers and $2 \times 2$ supercells ($Z_{\text{mult}} = 4$, $\min A_{2\text{D}}/3 = 11.03\text{ \AA}^2$). Orthogonal $\gamma = 90^\circ$ slabs forbid $Z_{\text{mult}} = 4$ ($0/362$) and separate square $a = b$ $Z_{\text{mult}} = 1$ ($\max A_{2\text{D}} / A_{\text{cov,red}} = 2.066$) from $Z_{\text{mult}} = 2$ ($\min A_{2\text{D}} / A_{\text{cov,red}} = 2.370$).
  * **Binary (`AB`)**: orthogonal $\gamma = 90^\circ$ slabs carry $Z_{\text{mult}} = 2$ ($303/303$); non-$90^\circ$ slabs containing $d$-/$s$-/$f$-block cations carry $Z_{\text{mult}} = 2$ ($261/261$), while main-group/$d^{10}$ hexagonal `AB` slabs follow Lewis valence-electron pairing (odd total valence electron count per `AB` unit forces covalent `M2X2` dimerization at $Z_{\text{mult}} = 2$).
- **Active-Column Site Capacity**: compares NNLS deconvolved `n_active_cols` and `n_peaks_2d` against $Z_{\text{mult}} N_{\text{red}}$.

### Zero-ML Analytical $Z_{\text{mult}}$ Benchmark on `dev_train` (Given Candidate 2D Cell)

| Class | Correct / Total | Accuracy |
| --- | ---: | ---: |
| $Z_{\text{mult}} = 1$ | $1,368 / 1,383$ | $98.92\%$ |
| $Z_{\text{mult}} = 2$ | $1,340 / 1,348$ | $99.41\%$ |
| $Z_{\text{mult}} = 4$ | $35 / 35$ | **$100.00\%$** |
| **Overall (`dev_train`)** | **$2,743 / 2,766$** | **$99.17\%$** |

---

## 3. Electronic Descriptors, Context-Aware 3D Sublayer Priors, and Heteropolar Bonds

`compute_species_sublayer_priors(composition, z_mult)` produces 12 per-atom features (`z_norm`, `rcov_A`, `pauling_chi`, `chi_minus_formula_mean`, `group_norm`, `period_norm`, `block_norm`, `valence_e_norm`, `formal_ox_norm`, `sublayer_shell_norm`, `expected_rel_depth`, `expected_abs_dz_A`) aligned with the canonical `(-Z, symbol)` species slots:

1. **5-Tier Context-Aware Sublayer Hierarchy**:
   - **Tier 0 (Interstitial Core)**: light `B, C, N` interstitials in transition-metal carbides/nitrides/borides (empirical mean $|\Delta z| / \max|\Delta z| = 0.199$ on `C`) and square-net `Si, Ge` central planes in `ZrSiS`-type slabs.
   - **Tier 1 (Metal Cation Core)**: transition-metal and post-transition central cations (empirical relative depth $0.18\text{--}0.37$).
   - **Tier 2 (Electropositive Spacers & Internal Oxide Bridges)**: alkaline-earth / rare-earth spacers (`Ca, Sr, Ba, Y, Ln`) and internal oxide bridges (`O` when paired with halides/hydrogen [$n=186$, mean relative depth $0.408$] or heavier chalcogens in `[M2O2]Ch` oxychalcogenides [$n=15$, mean relative depth $0.478$]).
   - **Tier 3 (Coordinating Pnictogens & Chalcogens)**: `P, As, Sb, Bi, S, Se, Te` sheets (empirical relative depth $0.62\text{--}0.93$).
   - **Tier 4 (Outermost Van der Waals Terminations)**: monovalent `H, F, Cl, Br, I` surface caps (empirical relative depth $0.988\text{--}1.000$ across $679$ ternary/quaternary slabs) and terminal `=O` caps on halide-free `B/C/N` MXenes ($n=54$, empirical relative depth $1.000$).
2. **Quantitative Sublayer Depth Correlation (`dev_train` Ternary & Quaternary Buckled Slabs)**:
   - Median within-crystal Pearson correlation between analytical `expected_rel_depth` and ground-truth $|\Delta z_i|$: **$r = 0.9431$** (mean $r = 0.8817$).
   - Pairwise vertical sublayer ordering accuracy across distinct-depth atom pairs ($|\Delta z_i| - |\Delta z_j| > 0.20\text{ \AA}$): **$92.40\%$**.
3. **Heteropolar Pairwise 3D Bond Priors (`compute_pairwise_bond_priors`)**:
   - Assigns equilibrium covalent bond distance $0.96(r_i + r_j)$ and Pauling polarity weights $1 + 0.35 \min(|\Delta \chi_{ij}|, 2.5)$ to heteropolar pairs while enforcing a non-bonding steric floor $1.15(r_i + r_j)$ on homopolar same-sign pairs.
