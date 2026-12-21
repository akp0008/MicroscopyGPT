"""Stoichiometry-gated pure-PyTorch composition prior for low-signal STEM frames (`BlankCompPriorV3.2`).

Eliminates un-gated low-signal scale inflation on stacked transition-metal MXenes and s-block
oxyhalides by gating the low-signal regime indicator strictly through first-principles periodic-table
Group-4 `d^1` Peierls chalcohalide/oxyhalide stoichiometry, while providing per-metal-layer heavy
covalent and crystal-ionic projected area descriptors to `TorchNeuralCompRegimePriorTrainer`.

100% pure PyTorch `nn.Module` backed by `TorchNeuralCompRegimePriorTrainer` and periodic-table
atomic constants (`PERIODIC_TABLE_CONSTANTS`). Zero GBDTs, zero decision trees, zero k-NN, zero
formula lookup dictionaries, zero stored structural templates.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..crystallography.symmetry_and_chemistry import (
    PERIODIC_TABLE_CONSTANTS,
    parse_reduced_formula as parse_reduced_formula_chem,
)
from .neural_cell_net_v3 import (
    COMP_PRIOR_V3_DIM,
    TorchNeuralCompRegimePriorTrainer,
)

FORM_BLANK_V32_DIM = 56
REG_BLANK_V32_DIM = 4  # [is_low_grp4_d1, is_edge, edge_bvis_div10, edge_bvis_over_scale]

# Universal textbook Shannon s-block cation crystal radii (Angstrom), indexed by atomic number Z
_S_BLOCK_CATION_RADIUS_BY_Z: Dict[int, float] = {
    3: 0.76,   # Li+
    4: 0.45,   # Be2+
    11: 1.02,  # Na+
    12: 0.72,  # Mg2+
    19: 1.38,  # K+
    20: 1.00,  # Ca2+
    37: 1.52,  # Rb+
    38: 1.18,  # Sr2+
    55: 1.67,  # Cs+
    56: 1.35,  # Ba2+
}

# Universal textbook Pauling/Shannon closed-shell anion crystal radii (Angstrom), indexed by atomic number Z
_ANION_CRYSTAL_RADIUS_BY_Z: Dict[int, float] = {
    1: 1.30,   # H-
    7: 1.46,   # N3-
    8: 1.40,   # O2-
    9: 1.33,   # F-
    15: 1.90,  # P3-
    16: 1.84,  # S2-
    17: 1.81,  # Cl-
    33: 2.00,  # As3-
    34: 1.98,  # Se2-
    35: 1.96,  # Br-
    52: 2.21,  # Te2-
    53: 2.20,  # I-
}


def is_stacked_mxene_formula(composition: str) -> bool:
    """Return True if reduced formula has >=2 transition-metal atoms and >=1 B/C/N interstitial atom."""
    red, _ = parse_reduced_formula_chem(composition)
    n_tm = sum(int(red[el]) for el in red if 3 <= PERIODIC_TABLE_CONSTANTS[el][2] <= 12)
    n_bcn = sum(int(red[el]) for el in red if PERIODIC_TABLE_CONSTANTS[el][0] in (5, 6, 7))
    return bool(n_tm >= 2 and n_bcn >= 1)


def has_group4_transition_metal(composition: str) -> bool:
    """Return True if reduced formula contains a Group-4 transition metal (Ti, Zr, Hf)."""
    red, _ = parse_reduced_formula_chem(composition)
    return any(PERIODIC_TABLE_CONSTANTS[el][2] == 4 for el in red)


def extract_blank_v32_periodic_and_regime_features(
    composition: str,
    glob_vec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract deterministic 56-dim periodic-table vector + 4-dim stoichiometry-gated blank/edge vector.

    Returns `(form_v32, reg_blank_v32, scale_A)` where `reg_blank_v32[0]` is `is_low * is_grp4_mxy`
    so `TorchNeuralCompRegimePriorTrainer` applies low-signal `2x2` Peierls supercell upweighting
    exclusively to Group-4 `[1, 1, 1]` chalcohalides/oxyhalides and never shifts stacked MXenes
    or s-block oxyhalides away from their composition-learned lattice scale.
    """
    red, _ = parse_reduced_formula_chem(composition)
    els = list(red.keys())
    cnts = [int(red[el]) for el in els]
    n_sp = len(els)
    n_red = max(sum(cnts), 1)
    vals_sorted = sorted(cnts)

    zs = [PERIODIC_TABLE_CONSTANTS[el][0] for el in els]
    grps = [PERIODIC_TABLE_CONSTANTS[el][2] for el in els]
    blks = [PERIODIC_TABLE_CONSTANTS[el][3] for el in els]
    rcovs = [PERIODIC_TABLE_CONSTANTS[el][4] for el in els]
    chis = [PERIODIC_TABLE_CONSTANTS[el][5] for el in els]
    val_es = [PERIODIC_TABLE_CONSTANTS[el][6] for el in els]
    oct_dems = [PERIODIC_TABLE_CONSTANTS[el][8] for el in els]

    cov_area_red = sum(c * math.pi * (r * r) for c, r in zip(cnts, rcovs))
    n_heavy = sum(c for c, z in zip(cnts, zs) if z > 1) or n_red
    cov_area_heavy = sum(c * math.pi * (r * r) for c, r, z in zip(cnts, rcovs, zs) if z > 1)
    if cov_area_heavy <= 1e-6:
        cov_area_heavy = cov_area_red

    ion_area_heavy = 0.0
    for _el, c, z, r in zip(els, cnts, zs, rcovs):
        if z == 1 and n_sp > 1:
            continue
        iz = int(z)
        if iz in _S_BLOCK_CATION_RADIUS_BY_Z:
            ri = float(_S_BLOCK_CATION_RADIUS_BY_Z[iz])
        else:
            ri = float(_ANION_CRYSTAL_RADIUS_BY_Z.get(iz, r))
        r_eff = 0.5 * (r + ri) if n_sp > 1 else r
        ion_area_heavy += c * math.pi * (r_eff * r_eff)

    rc_mean = sum(c * r for c, r in zip(cnts, rcovs)) / float(n_red)
    tm_rc = [r for r, g in zip(rcovs, grps) if 3 <= g <= 12]
    s_rc = [
        float(_S_BLOCK_CATION_RADIUS_BY_Z.get(int(z), r))
        for r, g, z in zip(rcovs, grps, zs)
        if g in (1, 2) and z > 1
    ]
    an_rc = [r for r, g in zip(rcovs, grps) if 14 <= g <= 17]
    rc_metal = (
        float(np.mean(tm_rc))
        if tm_rc
        else (float(np.mean(s_rc)) + 0.35 if s_rc else float(max(rcovs)))
    )
    rc_anion = float(np.mean(an_rc)) if an_rc else float(min(rcovs))
    scale_A = float(np.clip(rc_metal + rc_anion, 1.8, 6.0))

    n_tm = sum(c for c, g in zip(cnts, grps) if 3 <= g <= 12)
    n_s_metal = sum(c for c, g, z in zip(cnts, grps, zs) if g in (1, 2) and z > 1)
    n_carb_nitr = sum(c for c, z in zip(cnts, zs) if z in (5, 6, 7))
    is_mxene_stacked = 1.0 if (n_tm >= 2 and n_carb_nitr >= 1) else 0.0
    n_vert_metal_layers = max(n_tm, 1) if n_tm >= 2 else 1
    area_heavy_per_layer = cov_area_heavy / float(n_vert_metal_layers)
    ion_area_per_layer = ion_area_heavy / float(n_vert_metal_layers)

    has_grp4_tm = 1.0 if any(g == 4 for g in grps) else 0.0
    has_grp5_tm = 1.0 if any(g == 5 for g in grps) else 0.0
    has_grp6_tm = 1.0 if any(g == 6 for g in grps) else 0.0
    has_grp7_tm = 1.0 if any(g == 7 for g in grps) else 0.0
    has_grp9_tm = 1.0 if any(g == 9 for g in grps) else 0.0
    has_alkali = 1.0 if any(g == 1 and z > 1 for g, z in zip(grps, zs)) else 0.0
    has_alkaline_earth = 1.0 if any(g == 2 for g in grps) else 0.0
    has_oxygen = 1.0 if any(z == 8 for z in zs) else 0.0
    has_heavy_chalc = 1.0 if any(z in (16, 34, 52) for z in zs) else 0.0
    has_halogen = 1.0 if any(g == 17 for g in grps) else 0.0
    has_fluorine = 1.0 if any(z == 9 for z in zs) else 0.0
    has_iodine = 1.0 if any(z == 53 for z in zs) else 0.0
    has_hydrogen = 1.0 if any(z == 1 for z in zs) else 0.0
    all_p_block = 1.0 if all(b == 1 for b in blks) else 0.0

    q_anion_tot = sum(c * od for c, od, g, z in zip(cnts, oct_dems, grps, zs) if g >= 15 or z == 1)
    cat_indices = [
        i
        for i, g in enumerate(grps)
        if g <= 14 and not (n_sp > 1 and zs[i] in (5, 6, 14) and any(g2 <= 12 for g2 in grps))
    ]
    if not cat_indices:
        cat_indices = [int(np.argmin(chis))]
    n_cat_atoms = sum(cnts[i] for i in cat_indices)
    cat_val_tot = sum(cnts[i] * val_es[i] for i in cat_indices)
    rem_cat_e_per_ion = max(0.0, (cat_val_tot - q_anion_tot) / float(max(n_cat_atoms, 1)))
    odd_cat_e = float(math.sin(math.pi * min(rem_cat_e_per_ion, 10.0)) ** 2)
    is_d1_peierls = (
        1.0
        if (any(3 <= grps[i] <= 7 for i in cat_indices) and 0.6 <= rem_cat_e_per_ion <= 1.4)
        else 0.0
    )
    is_grp4_mxy = (
        1.0
        if (
            has_grp4_tm > 0.5
            and vals_sorted == [1, 1, 1]
            and (has_oxygen > 0.5 or has_heavy_chalc > 0.5)
            and has_halogen > 0.5
        )
        else 0.0
    )
    is_alkali_oxyhal = (
        1.0
        if (has_alkali > 0.5 and vals_sorted == [1, 1, 1] and has_oxygen > 0.5 and has_halogen > 0.5)
        else 0.0
    )
    has_grp2_1to1_rad = (
        1.0
        if (
            vals_sorted == [1, 1]
            and has_alkaline_earth > 0.5
            and (has_heavy_chalc > 0.5 or has_halogen > 0.5)
        )
        else 0.0
    )
    has_grp9_dichalc = (
        1.0 if (has_grp9_tm > 0.5 and vals_sorted == [1, 2] and has_heavy_chalc > 0.5) else 0.0
    )

    chalc_chis = [chi for z, chi in zip(zs, chis) if z in (8, 16, 34, 52)]
    hal_chis = [chi for z, chi in zip(zs, chis) if z in (9, 17, 35, 53)]
    chalc_hal_dchi = float(max(hal_chis) - min(chalc_chis)) if (chalc_chis and hal_chis) else 0.0

    c_pad = [0.0, 0.0, 0.0, 0.0]
    for k, v in enumerate(vals_sorted[:4]):
        c_pad[k] = float(v) / float(n_red)

    form_v32 = np.array(
        [
            float(n_sp) / 6.0,
            float(n_red) / 12.0,
            float(n_heavy) / 12.0,
            math.log1p(float(n_heavy)) / 2.5,
            rc_mean,
            float(max(rcovs)),
            float(min(rcovs)),
            rc_metal,
            rc_anion,
            scale_A,
            math.sqrt(max(cov_area_heavy, 0.5)) / 5.0,
            cov_area_heavy / 30.0,
            math.sqrt(max(area_heavy_per_layer, 0.5)) / 4.0,
            area_heavy_per_layer / 20.0,
            math.sqrt(max(ion_area_per_layer, 0.5)) / 4.0,
            float(n_tm) / 4.0,
            float(n_s_metal) / 4.0,
            float(n_carb_nitr) / 4.0,
            is_mxene_stacked,
            float(max(zs)) / 100.0,
            float(min(zs)) / 100.0,
            float(max(chis) - min(chis)) / 3.0,
            c_pad[0],
            c_pad[1],
            c_pad[2],
            c_pad[3],
            1.0 if vals_sorted == [1, 3] else 0.0,
            1.0 if vals_sorted == [1, 1, 2] else 0.0,
            1.0 if vals_sorted == [1, 1, 4] else 0.0,
            1.0 if vals_sorted == [1, 2] else 0.0,
            1.0 if vals_sorted == [1, 1, 1] else 0.0,
            1.0 if vals_sorted == [1, 3, 8] else 0.0,
            1.0 if vals_sorted == [1, 1] else 0.0,
            1.0 if n_sp == 1 else 0.0,
            has_grp4_tm,
            has_grp5_tm,
            has_grp6_tm,
            has_grp7_tm,
            has_grp9_tm,
            has_alkali,
            has_alkaline_earth,
            has_oxygen,
            has_heavy_chalc,
            has_halogen,
            has_fluorine,
            has_iodine,
            has_hydrogen,
            all_p_block,
            rem_cat_e_per_ion / 6.0,
            odd_cat_e,
            is_d1_peierls,
            is_grp4_mxy,
            is_alkali_oxyhal,
            has_grp2_1to1_rad,
            has_grp9_dichalc,
            chalc_hal_dchi / 2.0,
        ],
        dtype=np.float32,
    )

    gv = np.asarray(glob_vec, dtype=np.float32)
    is_low = float(gv[9]) if len(gv) > 9 else 0.0
    is_edge = float(gv[10]) if len(gv) > 10 else 0.0
    b_vis = float(gv[20]) if len(gv) > 20 else 0.0
    is_low_grp4_d1 = is_low * is_grp4_mxy
    edge_bvis_div10 = (b_vis / 10.0) if is_edge > 0.5 else 0.0
    edge_bvis_over_scale = min((b_vis / scale_A) if is_edge > 0.5 else 0.0, 4.0) / 2.0

    reg_blank_v32 = np.array(
        [
            is_low_grp4_d1,
            is_edge,
            edge_bvis_div10,
            edge_bvis_over_scale,
        ],
        dtype=np.float32,
    )
    return form_v32, reg_blank_v32, scale_A


def extract_blank_v32_batch(
    compositions: Sequence[str],
    glob_vecs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-extract `(form_v32, reg_blank_v32, scale_A)` arrays of shapes `(N, 56)`, `(N, 4)`, `(N,)`."""
    n = len(compositions)
    form_arr = np.zeros((n, FORM_BLANK_V32_DIM), dtype=np.float32)
    reg_arr = np.zeros((n, REG_BLANK_V32_DIM), dtype=np.float32)
    scale_arr = np.zeros((n,), dtype=np.float32)
    for i, comp in enumerate(compositions):
        f_i, r_i, s_i = extract_blank_v32_periodic_and_regime_features(str(comp), glob_vecs[i])
        form_arr[i] = f_i
        reg_arr[i] = r_i
        scale_arr[i] = s_i
    return form_arr, reg_arr, scale_arr


def combine_blank_v31_and_v32_priors(
    cp_blank_v31: Optional[np.ndarray],
    cp_blank_v32: np.ndarray,
    compositions: Sequence[str],
    v31_non_mxene_weight: float = 0.75,
) -> np.ndarray:
    """Combine `BlankCompPriorV3.1` and stoichiometry-gated `BlankCompPriorV3.2` predictions `(N, 11)`.

    - On stacked multi-TM MXenes (`n_tm >= 2` with `B/C/N`), uses pure un-shifted `cp_blank_v32`
      so held-out low-signal MXenes never inherit Group-4 `2x2` supercell scale inflation.
    - On non-MXene compositions, blends `w * cp_blank_v31 + (1 - w) * cp_blank_v32` (default `w = 0.75`)
      and adopts `cp_blank_v32` multiplicity probabilities whenever un-gated `cp_blank_v31` predicted
      `Z_mult = 4` on a non-Group-4 composition.
    """
    v32 = np.asarray(cp_blank_v32, dtype=np.float32).copy()
    if cp_blank_v31 is None:
        return v32
    v31 = np.asarray(cp_blank_v31, dtype=np.float32)
    n = len(compositions)
    out = v31[:, :COMP_PRIOR_V3_DIM].copy()
    w31 = float(np.clip(v31_non_mxene_weight, 0.0, 1.0))
    w32 = 1.0 - w31

    for i, comp in enumerate(compositions):
        c_str = str(comp)
        if is_stacked_mxene_formula(c_str):
            out[i] = v32[i, :COMP_PRIOR_V3_DIM]
        else:
            out[i, 0:3] = w31 * v31[i, 0:3] + w32 * v32[i, 0:3]
            out[i, 3:8] = w31 * v31[i, 3:8] + w32 * v32[i, 3:8]
            z31_top = int(np.argmax(v31[i, 8:11]))
            z32_top = int(np.argmax(v32[i, 8:11]))
            if z31_top == 2 and z32_top != 2 and not has_group4_transition_metal(c_str):
                out[i, 8:11] = v32[i, 8:11]
            else:
                zp = w31 * v31[i, 8:11] + w32 * v32[i, 8:11]
                out[i, 8:11] = zp / max(float(np.sum(zp)), 1e-6)
    return out


class TorchBlankCompPriorV32Trainer:
    """Pure-PyTorch `BlankCompPriorV3.2` trainer wrapper backed by `TorchNeuralCompRegimePriorTrainer`."""

    def __init__(
        self,
        d_model: int = 128,
        device: str = "auto",
        seed: int = 42,
    ):
        self.d_model = int(d_model)
        self.seed = int(seed)
        self.inner = TorchNeuralCompRegimePriorTrainer(
            d_model=self.d_model,
            form_dim=FORM_BLANK_V32_DIM,
            reg_dim=REG_BLANK_V32_DIM,
            with_sigma=False,
            device=device,
            seed=self.seed,
        )

    @property
    def device(self) -> torch.device:
        return self.inner.device

    @property
    def net(self) -> torch.nn.Module:
        return self.inner.net

    def fit_tensors(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_v32: np.ndarray,
        reg_blank_v32: np.ndarray,
        scale_A: np.ndarray,
        gt_abg: np.ndarray,
        gt_zidx: np.ndarray,
        n_epochs: int = 95,
        batch_size: int = 128,
        lr: float = 2.5e-3,
        blank_sample_weight: float = 2.5,
        seed: Optional[int] = None,
    ) -> float:
        """Fit pure-PyTorch `NeuralCompRegimePriorNet` on pre-extracted `(form_v32, reg_blank_v32, scale_A)`."""
        return self.inner.fit(
            elem_z=elem_z,
            elem_feat=elem_feat,
            elem_mask=elem_mask,
            form_v3=form_v32,
            reg_v3=reg_blank_v32,
            scale_A=scale_A,
            gt_abg=gt_abg,
            gt_zidx=gt_zidx,
            n_epochs=int(n_epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            blank_sample_weight=float(blank_sample_weight),
            seed=seed,
        )

    def fit(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        compositions: Sequence[str],
        glob_vecs: np.ndarray,
        gt_abg: np.ndarray,
        gt_zidx: np.ndarray,
        n_epochs: int = 95,
        batch_size: int = 128,
        lr: float = 2.5e-3,
        blank_sample_weight: float = 2.5,
        seed: Optional[int] = None,
    ) -> float:
        """Extract stoichiometry-gated V3.2 periodic/regime features and fit pure-PyTorch network."""
        form_v32, reg_blank_v32, scale_A = extract_blank_v32_batch(compositions, glob_vecs)
        return self.fit_tensors(
            elem_z=elem_z,
            elem_feat=elem_feat,
            elem_mask=elem_mask,
            form_v32=form_v32,
            reg_blank_v32=reg_blank_v32,
            scale_A=scale_A,
            gt_abg=gt_abg,
            gt_zidx=gt_zidx,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            blank_sample_weight=blank_sample_weight,
            seed=seed,
        )

    def predict_tensors(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        form_v32: np.ndarray,
        reg_blank_v32: np.ndarray,
        scale_A: np.ndarray,
    ) -> np.ndarray:
        """Predict `(N, 11)` prior `[a, b, area, p_aniso, p_a_gt_b, g90, g120, gobl, pz1, pz2, pz4]`."""
        return self.inner.predict(
            elem_z=elem_z,
            elem_feat=elem_feat,
            elem_mask=elem_mask,
            form_v3=form_v32,
            reg_v3=reg_blank_v32,
            scale_A=scale_A,
        )

    def predict(
        self,
        elem_z: np.ndarray,
        elem_feat: np.ndarray,
        elem_mask: np.ndarray,
        compositions: Sequence[str],
        glob_vecs: np.ndarray,
    ) -> np.ndarray:
        """Extract V3.2 features and predict `(N, 11)` blank composition prior."""
        form_v32, reg_blank_v32, scale_A = extract_blank_v32_batch(compositions, glob_vecs)
        return self.predict_tensors(
            elem_z=elem_z,
            elem_feat=elem_feat,
            elem_mask=elem_mask,
            form_v32=form_v32,
            reg_blank_v32=reg_blank_v32,
            scale_A=scale_A,
        )

    def state_dict_bundle(self) -> Dict[str, Any]:
        """Serialize pure-PyTorch EMA weights + feature normalizer into a checkpoint-safe dict."""
        b = self.inner.state_dict_bundle()
        b["version"] = "blank_comp_prior_v32"
        return b

    @classmethod
    def from_state_dict_bundle(
        cls,
        bundle: Dict[str, Any],
        device: str = "auto",
    ) -> "TorchBlankCompPriorV32Trainer":
        """Restore `TorchBlankCompPriorV32Trainer` from a serialized `state_dict_bundle()` dict."""
        obj = cls(d_model=int(bundle.get("d_model", 128)), device=device)
        obj.inner = TorchNeuralCompRegimePriorTrainer.from_state_dict_bundle(bundle, device=device)
        return obj


__all__ = [
    "FORM_BLANK_V32_DIM",
    "REG_BLANK_V32_DIM",
    "TorchBlankCompPriorV32Trainer",
    "combine_blank_v31_and_v32_priors",
    "extract_blank_v32_batch",
    "extract_blank_v32_periodic_and_regime_features",
    "has_group4_transition_metal",
    "is_stacked_mxene_formula",
]
