# CrystalFlowNet Technical Reference

This document specifies the coordinate parameterization, model dimensions, training objectives, coordinate refinement equations, and training-split cross-validation results of CrystalFlowNet.

## 1. Inputs, slab representation, and proper $\mathrm{SO}(3)$ registration

Each benchmark input consists of a grayscale simulated HAADF-STEM image $I \in \{0, \dots, 255\}^{256 \times 256}$ rendered at `0.05` Å/px (`12.8 x 12.8` Å field of view) and a reduced chemical formula $C$ containing $n_{\text{red}}$ atoms. Record identifiers are excluded from all feature extraction, neural inference, and refinement functions.

A `[001]` 2D crystal slab with formula-unit multiplicity $Z \in \{1, 2, 4\}$ ($N = Z \cdot n_{\text{red}}$ atoms) is parameterized by:
- In-plane cell lengths and angle $(a, b, \gamma)$ with $\alpha = \beta = 90^\circ$ and 2D basis matrix
  $$\mathbf{L}_{2\text{D}}(a, b, \gamma) = \begin{pmatrix} a & 0 \\ b\cos\gamma & b\sin\gamma \end{pmatrix},$$
- Out-of-plane slab-plus-vacuum cell length $c$ (Å),
- Canonical species ordering sorted by $(-Z_{\text{atomic}}, \text{symbol})$, periodic fractional in-plane coordinates $(u_i, v_i) \in \mathbb{T}^2 = [0, 1)^2$, and zero-mean Cartesian vertical offsets $\Delta z_i \in \mathbb{R}$ ($\sum_{i=1}^N \Delta z_i = 0$), converted to fractional $w_i = 0.5 + \Delta z_i / c$ during VASP5 `POSCAR` serialization.

When registering training ground-truth structures to the folded image field (`src/crystalflownet/crystallography/symmetry_chemistry.py`), integer unimodular basis automorphisms $\mathbf{T} \in \mathrm{GL}_2(\mathbb{Z})$ preserving $\mathbf{G} = \mathbf{L}_{2\text{D}}\mathbf{L}_{2\text{D}}^\top$ act on fractional coordinates by $\mathbf{u}' = (\mathbf{u}\mathbf{T}) \bmod 1$. Whenever $\det(\mathbf{T}) = -1$, vertical offsets are negated ($\Delta z \mapsto -\Delta z$) so that $\operatorname{diag}(\mathbf{T}, \det \mathbf{T}) \in \mathrm{SO}(3)$ preserves 3D chirality.

## 2. Periodicity measurement and candidate cell descriptors

From $I$, `extract_v5_orbit_measurements` (`src/crystalflownet/conditioning/orbit_proposals.py`) estimates primitive 2D lattice vectors using overlap-normalized 2D FFT autocorrelation with $C^2$ cubic B-spline subpixel ZNCC refinement and multi-harmonic continuous-DTFT phase regression. From the primitive basis, unimodular and superlattice transforms generate up to $M = 28$ deduplicated candidate bases covering:
- Identity and in-plane axis swap ($a \leftrightarrow b$),
- Centered-rectangular versus primitive-rhombic ($\sqrt{2}$ and half-diagonal) transforms,
- Oblique `C`-centered half-shears and 2D Gauss-Lagrange / Niggli reduction neighbors,
- $2\times$ supercells, $1/2$ subcells, $\det = 2$ orthohexagonal cells, and $\sqrt{3}$ hexagonal transforms.

On 1D edge-on stripe micrographs (active signal spanning $< 45\%$ of rows or columns), the measurable 1D along-stripe repeat $L_{\parallel} \in [1.2, 12.8]$ Å is retained. `extract_all_v5_convention_features` (`src/crystalflownet/crystallography/convention_features.py`) augments each candidate with Bragg extinction ratios, 2D plane-group mirror/glide residuals, four-quadrant $Z^{1.7}$ variable-projection residuals, 2D Niggli reduction excess, `[001]` `Surface` orientation indicators, and covalent area-packing ratios across $Z \in \{1, 2, 4\}$.

The input tensor dimensions consumed by the unit-cell ranking networks are:

| Tensor | Shape | Contents |
|---|---|---|
| `img_128` | `(4, 128, 128)` | Area-pooled normalized image, difference-of-Gaussians ($\sigma = 1.8, 9.0$ px), log FFT power, and normalized 2D autocorrelation |
| `elem_z`, `elem_feat` | `(6,)`, `(6, 20)` | Atomic numbers and 20 periodic-table descriptors ($Z$, $Z^{1.7}$, period, group, $s/p/d/f$ block, Cordero $r_{\text{cov}}$, Shannon $r_{\text{ion}}$, Pauling $\chi$, valence/Zintl-Klemm balance) |
| `glob_raw` | `(38,)` | 30 global spatial/spectral image statistics + 8 edge-on stripe descriptors |
| `form_raw` | `(120,)` | Deterministic stoichiometry, valence, orbital-filling, and covalent-area descriptors |
| `reg_raw` | `(37,)` | Low-signal (`max < 200`), 1D stripe, heavy-sublattice packing, and symmetry-regime flags |
| `comp_prior` | `(13,)` | `V5BlankEdgeNet` prediction $(a, b, \text{area}, p_{\text{aniso}}, p_{a>b}, p_{\gamma}, p_Z, \sigma_a, \sigma_b)$ |
| `hyp_raw`, `dyn` | `(M, 157)`, `(M, 34)` | Static candidate geometry/physics descriptors (`7` semantic slices) and pool-relative dynamic features |
| `e_sym`, `e_asym` | `(M, M, 16)`, `(M, M, 54)` | Symmetric orbit-relation indicators and strictly antisymmetric ($f_{ji} = -f_{ij}$) pairwise comparison tensors (`22` core + `32` convention features) |

## 3. Neural architectures and checkpoint bundle inventory

The frozen checkpoint bundle `crystalflownet_v5_neural_bundle.pt.gz` (`423,648,912` bytes, `SHA256: 54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53`, hosted on release `v5.0.0-neural`) contains `81` neural models (`114,250,819` floating-point tensor elements across model weights and fold normalization buffers):

| Component | Module (`src/crystalflownet/models/`) | Key Hyperparameters | Models in Bundle | FP32 Elements (per model / total) |
|---|---|---|---:|---:|
| `V5BlankEdgeNet` | `composition_prior.py` | `form_dim=120`, `reg_dim=12`, `d_model=128`, 2-layer `CompositionSetTransformer`, 6-bin PLE, 2 SwiGLU blocks, $L_{\parallel}$ multiplicative branch | 20 (`10` folds $\times$ `2` seeds) | `705,720` / `14,119,680` |
| `V5PairwiseResMLPNet` | `orbit_ranker.py` | `d_model=128`, `d_ff=256`, `d_mp=48`, `d_pair=28`, `ple_bins=4`, 2 pairwise-difference message-passing rounds + `AntisymmetricOrbitTournament` (`w = 0.75`) | 20 (`10` folds $\times$ `2` seeds) | `1,663,276` / `33,278,120` |
| `V5PLEFTOrbitNet` | `orbit_ranker.py` | `d_model=128`, `n_layers=2`, `n_heads=4`, `d_ff=256`, `d_pair=28`, `ple_bins=4`, 8-group `FeatureGroupFTTokenizer` + `PairwiseSwiGLUOrbitBlock` + `AntisymmetricOrbitTournament` (`w = 0.25`) | 10 (`10` folds $\times$ `1` seed) | `2,071,479` / `20,721,090` |
| `NeuralPolymorphModeInitializer` + `NeuralCrystalFlowTransformer` | `crystal_flow.py` | Mode init: `K=6` modes, `d=96`, `L=3` (`924,582` params); Flow transformer: `d=128`, `L=5`, `H=4`, `d_ff=384`, `d_latent=64`, `d_hi=32`, 16-dim periodic edge bias (`2,480,756` params) | 10 (`10` folds $\times$ `1` model) | `3,405,338` / `34,053,380` |
| `NeuralSlabCNet` | `slab_height_net.py` | `d_model=128`, `glob_dim=30`, `geom_dim=14`, $|\Delta z_i|$-weighted outer/inner sublayer pooling, $c \ge h_{\text{slab}} + 11.5$ Å | 21 (`10` folds, multi-seed) | `575,109` / `12,078,549` |
| **Total** | | | **81** | **`114,250,819`** |

Both `V5PairwiseResMLPNet` and `V5PLEFTOrbitNet` share `_V5SharedContextEncoder`, which combines `OrientationPreservingSTEMEncoder` (CoordConv 2D ResNet + full-width 1D row and column strip encoders preserving `a` vs. `b` orientation), `CompositionSetTransformer` (`25%` element-ID dropout), and quantile-calibrated piecewise-linear periodic embeddings (`PiecewiseLinearPeriodicEmbedding`). Their `AntisymmetricOrbitTournament` head enforces $T_{ij} = -T_{ji}$ identically across all candidate pairs and preserves total probability $P(m) + P(s)$ within mutual anisotropic $a \leftrightarrow b$ swap pairs.

## 4. Training objectives and decoding

### 4.1 Composition and edge-on prior (`V5BlankEdgeNet`)
Within each outer training fold, `V5BlankEdgeNet` is first fit in an inner 4-fold formula-disjoint cross-validation loop to produce out-of-fold formula-disjoint `comp_prior` features (`30%` modality dropout on regular 2D views during orbit-ranker training), followed by 2 full-fold seeds saved for inference. Its per-example objective combines heteroscedastic Laplace log-length NLL (`0.40`), smooth-$L_1$ log-length losses (`1.50` blended + `0.65` composition-only), linear $(a, b)$ and cell-area $L_1$ terms (`0.65` and `0.08`), binary cross-entropy for anisotropy (`0.35`) and $a > b$ ordering (`0.55`), 3-way $\gamma$-family cross-entropy (`0.30`), and legal-masked $Z \in \{1, 2, 4\}$ cross-entropy (`1.25`, class weights $(1, 1, 3)$).

### 4.2 Unit-cell convention and multiplicity rankers (`TorchV5OrbitTrainer`)
Each orbit model minimizes the weighted sum (`orbit_ranker.py`):
$$\mathcal{L}_{\text{orbit}} = 1.00\,\mathcal{L}_{\text{cand}} + 0.25\,\mathcal{L}_{\text{base}} + 0.45\,\mathcal{L}_{\text{cf}} + 0.45\,\mathcal{L}_{\text{swap}} + 1.60\,\mathcal{L}_{\text{exp-}L_1} + 0.30\,\mathcal{L}_{\text{direct}} + 0.75\,\mathcal{L}_{Z\text{-cond}} + 0.50\,\mathcal{L}_{Z\text{-marg}} + 0.35\,\mathcal{L}_{\text{subpx}},$$
where $\mathcal{L}_{\text{cand}}$ and $\mathcal{L}_{\text{base}}$ are soft-target cross-entropy losses ($\tau = 0.012$) toward the closest candidate cell, $\mathcal{L}_{\text{cf}}$ is a focal-weighted counterfactual pairwise margin on $T_{i^*, j}$ over symmetry competitors (`swap_ab`, `sqrt2_diag`, `orthohex_det2`, `det1_shear`, `2x`, `oblique_rect`), $\mathcal{L}_{\text{swap}}$ is an $|a^* - b^*|$-weighted binary cross-entropy on mutual anisotropic swap pairs, $\mathcal{L}_{\text{exp-}L_1} = \sum_m p_m (|a_m - a^*| + 0.55|b_m - b^*| + 0.015|\gamma_m - \gamma^*|)$ directly penalizes expected lattice error, and $\mathcal{L}_{Z\text{-cond}}, \mathcal{L}_{Z\text{-marg}}$ supervise multiplicity subject to the legality mask $2 \le Z \cdot n_{\text{red}} \le 12$ (with fallback $Z = 1$ if $n_{\text{red}} > 12$).

At inference, candidate posteriors from the two model families are combined via Product-of-Experts pooling ($w_{\text{pair\_resmlp}} = 0.75$, $w_{\text{ple\_ft}} = 0.25$, $\epsilon = 3 \times 10^{-3}$) and decoded by minimizing expected $L_1$ risk over the candidate pool (`use_delta_ab = False`, `snap_lengths_0p01 = True`). Near-blank images (`is_low_signal`, `max < 200`) decode directly from `V5BlankEdgeNet`.

### 4.3 Multi-mode initializer, conditional crystal flow, and `c`-axis network
For the selected cell $(a, b, \gamma)$ and multiplicity $Z$, `extract_unit_cell_field` folds $I$ onto a peak-anchored `5 x 32 x 32` periodic unit-cell field $\Phi_{\text{cell}}$ and extracts up to `12` deconvolved `PeakToken2D` tokens.
- `NeuralPolymorphModeInitializer` predicts $K = 6$ initial 3D motif anchors $(\mathbf{u}_0^{(k)}, \Delta\mathbf{z}_0^{(k)})$, mode logits $\pi_k$, and latent vectors $\mathbf{z}_{\text{mode}}^{(k)} \in \mathbb{R}^{64}$, trained with annealed Winner-Takes-All species-grouped periodic optimal-transport loss, mode-diversity repulsion, steric clash penalty, and mode-utilization entropy regularization.
- `NeuralCrystalFlowTransformer` trains with conditional flow matching over $t \in [0, 1]$ on $\mathbb{T}^{2N} \times \mathbb{R}^N$, bridging ground-truth $\mathrm{SO}(3)$-aligned structures from a base distribution composed of `70%` learned mode-initializer anchors, `20%` analytical $Z^{1.7}$ column and periodic Voronoi hollow-site anchors, and `10%` uniform torus + Gaussian vertical exploration. For $t \ge 0.50$, auxiliary physical penalties enforce heteropolar/Zintl-Klemm bond lengths (`0.10`), Shannon/Cordero steric floors (`0.35`), and slab thickness (`0.06`). At inference, 28-step Heun (RK2) ODE integration across the 10 fold models draws 14 candidate structures per image (the top neural mode from each of the 10 folds plus 2 analytical-column draws on folds 0 and 5), ranked by median cross-fold 3D distance minus $0.08 \log \pi_k$.
- `NeuralSlabCNet` is trained with $L_1$ loss on ground-truth `c` (with thickness jitter during training) and enforces $c \ge h_{\text{slab}} + 11.5$ Å.

## 5. Forward-STEM coordinate refinement

`refine_and_rank_3d_samples_v5` (`src/crystalflownet/simulation/coordinate_refiner.py`) refines the top `4` consensus flow candidates for `24` gradient steps on CPU workers while keeping $(a, b, \gamma)$ fixed (`allow_micro_lattice = False`, zero lattice drift):
1. **Forward-STEM model (`TorchBatchedSTEMForward`)**: Splats periodic atom copies with scattering weight $Z_i^{1.7}$ and smooth co-columnar same-species deduplication ($\sigma = 0.14$ Å), convolves with the radial HAADF probe $\exp(-r^2 / (2 \cdot 0.5^2)) + 0.5 \cdot 0.25^2 / (r^2 + 0.25^2)$ at `0.05` Å/px, evaluates exact doubly-truncated clipped-Gaussian mean and variance moments for $Y = \operatorname{clip}(u + \mathcal{N}(0, 0.02), 0, 1)$, and applies a separable reflect-padded Gaussian blur ($\sigma = 1.0$ px).
2. **Visibility-weighted coordinate mobility**: Per-atom visibility $v_i = (Z_i / Z_{\max})^{1.7}$ scales STEM gradients (zeroed below $v_i < 0.06$) and sets trust-region drift bounds (`0.06` Å with prior weight `3.50` for faint light anions versus `0.45` Å with prior weight `0.06` for heavy cations), combined with 3D Pauling bond-valence and steric energy (`w_chem = 0.25`) and co-columnar same-species pre-snapping ($\Delta r_{xy} \le 0.16$ Å, $|\Delta z| \ge 1.05$ Å).
3. **Candidate selection and serialization**: Refined candidates are scored using heteroscedastic STEM negative log-likelihood, column-flux $L_1$ agreement, `D4` dihedral orientation checks, 3D steric clearance, and 3D translational redundancy checks (distinguishing artificial supercell collapse $(\mathbf{t}, +\Delta z)$ from genuine buckled glide symmetry $(\mathbf{t}, -\Delta z)$). `NeuralSlabCNet` updates `c` for the selected structure, and `serialize_crystal_to_7_outputs` writes the VASP5 `POSCAR` (cell lengths rounded to `0.01` Å) and extracts all six scalar CSV entries directly from the serialized `POSCAR` string (`0.000000` internal discrepancy).

## 6. Training-split cross-validation and release history

The `knc6/microscopygpt-c2db-stem` dataset (`0db756fb10712364f3f870e17dea2ae18442ee37`) contains `3,155` training structures and `352` test structures. To separate model development from official test-split evaluation (`n = 352`, reported in `README.md`), out-of-fold validation was performed strictly within the `3,155`-structure training split across two 5-fold cross-validation partitions defined in `data/splits/c2db_splits.json`:
- **Stratified 5-fold OOF (`rep_folds_3155`, `n = 3,155`)**: groups near-duplicate crystal structures into the same fold while balancing structural families across folds.
- **Formula-disjoint 5-fold OOF (`group_folds_3155`, `n = 3,155`)**: enforces `0%` reduced-formula overlap between training and validation folds.

The table below reports complete training-split out-of-fold validation metrics (`n = 3,155`) following the `jarvis_leaderboard/rebuild.py` metric definitions (`Poscar.from_string` and `pymatgen` `StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)` normalized by $(V / N)^{1/3}$ over matched structures):

| Metric | Stratified 5-fold OOF (`n = 3,155`) | Formula-disjoint 5-fold OOF (`n = 3,155`) |
|---|---:|---:|
| Parseable `POSCAR` and exact reduced formula | 100.0% (3,155/3,155) | 100.0% (3,155/3,155) |
| `POSCAR`-to-scalar discrepancy (6 archives) | 0.000000 Å / 0.000000° | 0.000000 Å / 0.000000° |
| Lattice `a` MAE (`stem_a`) | 0.0087 Å | 0.0101 Å |
| Lattice `a` median absolute error | 0.0000 Å | 0.0000 Å |
| Lattice `a` within `<= 0.01` Å / `<= 0.05` Å | 97.81% / 98.80% | 97.62% / 98.80% |
| Lattice `b` MAE (`stem_b`) | 0.0193 Å | 0.0181 Å |
| Lattice `c` MAE (`stem_c`) | 0.1874 Å | 0.1832 Å |
| Lattice `alpha` / `beta` / `gamma` MAE | 0.0000° / 0.0000° / 0.3189° | 0.0000° / 0.0000° / 0.3170° |
| `StructureMatcher` match coverage | 96.29% (3,038/3,155) | 96.42% (3,042/3,155) |
| Matched normalized structural RMSD (`stem`, mean / median) | 0.0719 / 0.0268 | 0.0716 / 0.0276 |
| Covalent-overlap rate (`d < 0.70` covalent-radii sum) | 3.83% | 3.39% |
| Formula-unit multiplicity (`Z`) accuracy | 99.37% | 99.52% |

Training-subset partitions and evaluation protocol:
- In `data/splits/dev_splits.json`, the `3,155` training records are also partitioned into a `2,766`-structure training subset (`dev_train_ids`) and a `389`-structure held-aside training subset (`audit_ids`).
- Before fitting the 10-fold unit-cell ranking and composition-prior networks across all `3,155` training structures, the architecture and ensemble weights (`0.75` `V5PairwiseResMLPNet` + `0.25` `V5PLEFTOrbitNet`) were selected using 5-fold cross-validation on `dev_train_ids` (`n = 2,766`), out-of-sample validation on `audit_ids` (`n = 389`), and nested inner-fold validation across the 10 full-`3,155` folds. The 10-fold coordinate flow (`10` models) and `NeuralSlabCNet` (`21` models) trained on `dev_train_ids` (`n = 2,766`) were retained unchanged, leaving all `389` `audit_ids` training structures out-of-sample for coordinate generation and `c`-axis prediction across every fold.

Summary of repository tags and test-split evaluations:
- `v1.0.2` (`77097b9a93`): Scalar-only lattice prediction baseline (closed JARVIS-Leaderboard PR #55).
- `v2.0.0-atomgen` (`99de1c1557`) and `v3.0.1-atomgen` (`5097c1bf46`): Earlier hybrid pipelines combining conditional flow with stored prototype/tree components; superseded after organizer clarification requiring end-to-end generative neural models without template retrieval or gradient-boosted trees.
- `v4.0.0-neural` (`d7de615184`) and `v4.1.0-neural` (`98779d36ad`): Neural pipelines trained on `dev_train_ids` (`n = 2,766`), each evaluated locally once on the 352-image test split after freezing its checkpoint bundle.
- `v5.0.0-neural` (`fab2527c224d82d4bcadbfbe963080002c430b1e`): Retrained unit-cell ranking and composition-prior networks across all `3,155` training structures (`rep_folds_3155` + `group_folds_3155`), froze `crystalflownet_v5_neural_bundle.pt.gz` (`SHA256: 54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53`), and ran a single post-freeze local evaluation on the 352-image test split with `jarvis_leaderboard/rebuild.py`.
- `v5.0.1` (`420753748a8d2e260492201652f6087b3d46afb1`): Standardized package layout (`src/crystalflownet/`, `scripts/`, `docs/method.md`) preserving identical model weights (`v5.0.0-neural` bundle asset) and byte-identical `.csv.zip` submission archives.
- `v5.0.2`: Source docstring/comment cleanup and simplified results presentation preserving identical model weights (`v5.0.0-neural` bundle asset) and byte-identical `.csv.zip` submission archives.
