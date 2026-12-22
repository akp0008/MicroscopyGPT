"""Joint 2D lattice and K-column periodic motif variable-projection refinement.

Implements pixel-space forward-model refinement using ``FastSTEMRenderer``
(``0.05 A/px``, ``Z^1.7`` ``STEMConv`` probe and clipped-Gaussian artifact model):

1. Cholesky-reduced NNLS variable projection for linear column intensities
   ``w_k >= 0`` and background ``b`` on a ``(K + 1) x (K + 1)`` normal system.
2. Continuous Fourier-space effective Gaussian kernel width ``sigma_px`` (around ``1.0 px``
   on top of the ``STEMConv`` Gaussian+Lorentzian probe).
3. Analytical Fourier-Kaufman Variable Projection Jacobian inside Trust-Region
   Reflective Levenberg-Marquardt (``scipy.optimize.least_squares``) jointly over
   ``(v1, v2, origin, motif_positions, kernel_width)`` in ``(row, col)`` pixel units.
4. Folded-residual weak-Z column discovery averaging unit-cell residuals across periodic
   repeats to locate low-atomic-number columns (e.g., O, S, C, N, B).
5. Complexity-regularized BIC scoring and withheld-half-image cross-prediction
   (fitting motif positions and weights on the left/top half and evaluating on the
   disjoint right/bottom half) to guard against sub-period or wrong-multiplicity overfitting.
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import irfft2, rfft2
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares, nnls

from src.crystalflownet.simulation.baseline_estimator import PX_SCALE_EXACT, extract_unit_cell_motif_peaks
from src.crystalflownet.simulation.forward_model import FastSTEMRenderer, RenderConfig, _superpose_deltas_fast, expected_clipped_gaussian
from src.crystalflownet.simulation.periodicity_fit import lagrange_gauss_reduce, normalize_image_float


def _splat_f32(
    positions: np.ndarray,
    shape: Tuple[int, int],
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fast float32 bilinear splatting for motif rendering and Jacobian evaluation."""
    arr = np.zeros(shape, dtype=np.float32)
    if len(positions) == 0:
        return arr
    rounded = np.floor(positions).astype(np.int32)
    rows = rounded[:, 0]
    cols = rounded[:, 1]
    dr = (positions[:, 0] - rows).astype(np.float32)
    dc = (positions[:, 1] - cols).astype(np.float32)
    r1 = (rows + 1) % shape[0]
    c1 = (cols + 1) % shape[1]

    w00 = (1.0 - dr) * (1.0 - dc)
    w10 = dr * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w11 = dr * dc
    if weights is not None:
        wf = np.asarray(weights, dtype=np.float32)
        w00 *= wf
        w10 *= wf
        w01 *= wf
        w11 *= wf

    np.add.at(arr, (rows, cols), w00)
    np.add.at(arr, (r1, cols), w10)
    np.add.at(arr, (rows, c1), w01)
    np.add.at(arr, (r1, c1), w11)
    return arr


class VariableWidthSTEMRenderer(FastSTEMRenderer):
    """FastSTEMRenderer with continuous Fourier-space kernel width & analytical derivatives."""

    def __init__(self, cfg: Optional[RenderConfig] = None) -> None:
        base_cfg = cfg or RenderConfig(
            output_size=(256, 256),
            px_scale=PX_SCALE_EXACT,
            use_minimal_exact_pad=True,
            replicate_buffered_splat_quirk=True,
            bake_blur_into_probe=False,
        )
        super().__init__(base_cfg)
        hp, wp = self.pad_shape
        fy = np.fft.fftfreq(hp).astype(np.float32)
        fx = np.fft.rfftfreq(wp).astype(np.float32)
        self._fy = fy[:, None]
        self._fx = fx[None, :]
        self._q2 = (self._fy ** 2 + self._fx ** 2).astype(np.float32)
        self._neg_2pi_i_fy = (-2.0j * np.pi * self._fy).astype(np.complex64)
        self._neg_2pi_i_fx = (-2.0j * np.pi * self._fx).astype(np.complex64)
        self._base_probe_rfft_c64 = rfft2(self.probe_kernel.astype(np.float32)).astype(np.complex64)

    def probe_rfft_for_sigma(self, blur_sigma_px: float) -> np.ndarray:
        """Apply continuous Gaussian broadening in Fourier space (float32/complex64)."""
        s = float(np.clip(blur_sigma_px, 0.2, 3.0))
        return self._base_probe_rfft_c64 * np.exp(
            np.float32(-2.0 * (np.pi ** 2) * (s * s)) * self._q2
        )

    def _enumerate_lattice_grid(
        self,
        v1_px: np.ndarray,
        v2_px: np.ndarray,
        origin_px: np.ndarray,
        eps_px: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lattice_pts, n1_arr, n2_arr) covering FOV + eps_px."""
        h, w = self.cfg.output_size
        V = np.vstack([np.asarray(v1_px, float), np.asarray(v2_px, float)])
        det = abs(V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0])
        if det < 1.0:
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
        V_inv = np.linalg.inv(V)
        corners = np.array(
            [
                [-eps_px, -eps_px],
                [-eps_px, w - 1.0 + eps_px],
                [h - 1.0 + eps_px, -eps_px],
                [h - 1.0 + eps_px, w - 1.0 + eps_px],
            ],
            dtype=np.float64,
        )
        orig = np.asarray(origin_px, dtype=np.float64)
        cf = (corners - orig[None, :]) @ V_inv
        n1_min, n1_max = int(np.floor(cf[:, 0].min())) - 1, int(np.ceil(cf[:, 0].max())) + 1
        n2_min, n2_max = int(np.floor(cf[:, 1].min())) - 1, int(np.ceil(cf[:, 1].max())) + 1
        if (n1_max - n1_min + 1) * (n2_max - n2_min + 1) > 25000:
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
        g1, g2 = np.meshgrid(
            np.arange(n1_min, n1_max + 1, dtype=np.float64),
            np.arange(n2_min, n2_max + 1, dtype=np.float64),
            indexing="ij",
        )
        n1 = g1.ravel()
        n2 = g2.ravel()
        pts = orig[None, :] + np.stack([n1, n2], axis=1) @ V
        return pts, n1, n2

    def render_motif_basis_with_sigma(
        self,
        v1_px: np.ndarray,
        v2_px: np.ndarray,
        origin_px: np.ndarray,
        motif_frac: np.ndarray,
        blur_sigma_px: float = 1.0,
        return_cache: bool = False,
    ):
        """Batched float32 rendering of K unit-weight periodic motif columns."""
        h, w = self.cfg.output_size
        eps_px = self.cfg.eps / self.cfg.px_scale
        motif_frac = np.asarray(motif_frac, dtype=np.float64)
        K = len(motif_frac)
        lattice_pts, n1, n2 = self._enumerate_lattice_grid(v1_px, v2_px, origin_px, eps_px)
        if len(lattice_pts) == 0 or K == 0:
            basis = np.zeros((K, h, w), dtype=np.float64)
            return (basis, None) if return_cache else basis

        V = np.vstack([np.asarray(v1_px, float), np.asarray(v2_px, float)])
        delta_stack = np.zeros((K,) + self.pad_shape, dtype=np.float32)
        m = self.margin
        any_valid = np.zeros(K, dtype=bool)
        per_col_in_view: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for k in range(K):
            shift_k = motif_frac[k] @ V
            pts = lattice_pts + shift_k[None, :]
            in_view = (
                (pts[:, 0] > -eps_px)
                & (pts[:, 0] < h - 1.0 + eps_px)
                & (pts[:, 1] > -eps_px)
                & (pts[:, 1] < w - 1.0 + eps_px)
            )
            pts_in = pts[in_view]
            if len(pts_in) > 0:
                pts_pad = pts_in + m
                delta_stack[k] = _splat_f32(pts_pad, self.pad_shape)
                any_valid[k] = True
                per_col_in_view.append(
                    (pts_pad, n1[in_view] + motif_frac[k, 0], n2[in_view] + motif_frac[k, 1])
                )
            else:
                per_col_in_view.append((np.zeros((0, 2)), np.zeros(0), np.zeros(0)))

        probe_rf = self.probe_rfft_for_sigma(blur_sigma_px)
        basis = np.zeros((K, h, w), dtype=np.float64)
        F_cols = np.zeros((K,) + probe_rf.shape, dtype=np.complex64)
        if np.any(any_valid):
            F_valid = rfft2(delta_stack[any_valid], axes=(-2, -1)) * probe_rf[None, :, :]
            F_cols[any_valid] = F_valid
            conv = irfft2(F_valid, s=self.pad_shape, axes=(-2, -1))
            basis[any_valid] = conv[:, m:-m, m:-m].astype(np.float64)

        if not return_cache:
            return basis
        cache = {
            "F_cols": F_cols,
            "probe_rf": probe_rf,
            "per_col_in_view": per_col_in_view,
            "v1": np.asarray(v1_px, float),
            "v2": np.asarray(v2_px, float),
            "sigma": float(np.clip(blur_sigma_px, 0.2, 3.0)),
        }
        return basis, cache

    def compute_kaufman_vp_jacobian(
        self,
        cache: Dict[str, Any],
        weights: np.ndarray,
        basis: np.ndarray,
        eval_mask: np.ndarray,
        allow_lattice_opt: bool = True,
    ) -> np.ndarray:
        """Exact analytical Fourier-Kaufman Variable Projection Jacobian on ``eval_mask``.

        Computes derivatives of ``pred = sum_k w_k Phi_k + b`` w.r.t.
        ``[v1_y, v1_x, v2_y, v2_x (if allow_lattice_opt), orig_y, orig_x, sigma, u_1..u_{K-1}]``,
        then projects orthogonal to the linear basis ``[Phi_1..Phi_K, 1]`` (Kaufman VarPro).
        """
        K = len(weights)
        n_free_motif = max(0, K - 1)
        n_eval = int(eval_mask.sum())
        n_params = (4 if allow_lattice_opt else 0) + 3 + 2 * n_free_motif
        J = np.zeros((n_eval, n_params), dtype=np.float64)
        if cache is None:
            return J

        F_cols = cache["F_cols"]  # (K, Hp, Wp//2+1)
        probe_rf = cache["probe_rf"]
        per_col = cache["per_col_in_view"]
        v1 = cache["v1"]
        v2 = cache["v2"]
        sigma = cache["sigma"]
        m = self.margin

        # Weighted total spectrum F_pred = sum_k w_k * F_cols[k]
        w_f32 = weights.astype(np.float32)
        F_pred = np.tensordot(w_f32, F_cols, axes=(0, 0))  # (Hp, Wp//2+1)

        # Build stack of Fourier derivative arrays for one batched irfft2.
        deriv_specs: List[np.ndarray] = []
        col_map: List[str] = []

        if allow_lattice_opt:
            # Splat w_k * (n1 + u_k1) and w_k * (n2 + u_k2) across all active columns
            grid_n1 = np.zeros(self.pad_shape, dtype=np.float32)
            grid_n2 = np.zeros(self.pad_shape, dtype=np.float32)
            for k in range(K):
                wk = float(weights[k])
                pts_pad, c1, c2 = per_col[k]
                if wk > 0.0 and len(pts_pad) > 0:
                    grid_n1 += _splat_f32(pts_pad, self.pad_shape, wk * c1)
                    grid_n2 += _splat_f32(pts_pad, self.pad_shape, wk * c2)
            F_n12 = rfft2(np.stack([grid_n1, grid_n2], axis=0), axes=(-2, -1)) * probe_rf[None, :, :]
            deriv_specs.append(F_n12[0] * self._neg_2pi_i_fy)  # dv1_y
            deriv_specs.append(F_n12[0] * self._neg_2pi_i_fx)  # dv1_x
            deriv_specs.append(F_n12[1] * self._neg_2pi_i_fy)  # dv2_y
            deriv_specs.append(F_n12[1] * self._neg_2pi_i_fx)  # dv2_x
            col_map.extend(["v1_y", "v1_x", "v2_y", "v2_x"])

        # orig_y, orig_x, sigma
        deriv_specs.append(F_pred * self._neg_2pi_i_fy)
        deriv_specs.append(F_pred * self._neg_2pi_i_fx)
        deriv_specs.append(F_pred * np.float32(-4.0 * (np.pi ** 2) * sigma) * self._q2)
        col_map.extend(["orig_y", "orig_x", "sigma"])

        # Motif columns k = 1..K-1: dPhi_k/dy and dPhi_k/dx
        for k in range(1, K):
            deriv_specs.append(F_cols[k] * self._neg_2pi_i_fy)
            deriv_specs.append(F_cols[k] * self._neg_2pi_i_fx)

        # Single batched float32 irfft2 for all spatial derivative maps.
        D_stack = irfft2(np.stack(deriv_specs, axis=0), s=self.pad_shape, axes=(-2, -1))
        D_crop = D_stack[:, m:-m, m:-m]

        n_direct = len(col_map)
        for j in range(n_direct):
            J[:, j] = D_crop[j][eval_mask]

        idx_d = n_direct
        for k in range(1, K):
            wk = float(weights[k])
            d_dy = D_crop[idx_d][eval_mask]
            d_dx = D_crop[idx_d + 1][eval_mask]
            idx_d += 2
            p_col = n_direct + 2 * (k - 1)
            J[:, p_col] = wk * (v1[0] * d_dy + v1[1] * d_dx)
            J[:, p_col + 1] = wk * (v2[0] * d_dy + v2[1] * d_dx)

        # Kaufman Variable Projection: project J orthogonal to active linear basis [B_active, 1]
        active = weights > 1e-7
        cols_lin = [basis[k][eval_mask] for k in range(K) if active[k]]
        cols_lin.append(np.ones(n_eval, dtype=np.float64))
        A_lin = np.column_stack(cols_lin)
        # Fast QR projection: J <- J - Q (Q^T J)
        Q, _ = np.linalg.qr(A_lin, mode="reduced")
        J -= Q @ (Q.T @ J)
        return J


def solve_fast_cholesky_nnls(
    basis: np.ndarray,
    target_img: np.ndarray,
    fit_mask: np.ndarray,
    ridge: float = 1e-6,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Solve ``min_{w >= 0, b >= 0} ||sum_k w_k basis_k + b - target||^2`` via (K+1)x(K+1) Cholesky-NNLS."""
    K, h, w = basis.shape
    mask_flat = fit_mask.ravel()
    B_m = basis.reshape(K, -1)[:, mask_flat]
    y_m = target_img.ravel()[mask_flat]
    n_m = float(len(y_m))

    G = np.empty((K + 1, K + 1), dtype=np.float64)
    G[:K, :K] = B_m @ B_m.T
    col_sums = np.sum(B_m, axis=1)
    G[:K, K] = col_sums
    G[K, :K] = col_sums
    G[K, K] = n_m

    rhs = np.empty(K + 1, dtype=np.float64)
    rhs[:K] = B_m @ y_m
    rhs[K] = float(np.sum(y_m))

    scale = max(float(np.mean(np.diag(G)[:K])), 1.0)
    G[np.diag_indices_from(G)] += ridge * scale

    try:
        U = np.linalg.cholesky(G).T
        z = solve_triangular(U.T, rhs, lower=True)
        params, _ = nnls(U, z)
    except np.linalg.LinAlgError:
        X = np.vstack([B_m, np.ones((1, int(n_m)), dtype=np.float64)]).T
        params, _ = nnls(X, y_m)

    weights = params[:K]
    bg = float(params[K])
    pred_full = np.tensordot(weights, basis, axes=(0, 0)) + bg
    return weights, bg, pred_full


def _make_masks(h: int, w: int, inset: int = 12) -> Dict[str, np.ndarray]:
    full = np.zeros((h, w), dtype=bool)
    full[inset : h - inset, inset : w - inset] = True
    left = full.copy()
    left[:, w // 2 :] = False
    right = full.copy()
    right[:, : w // 2] = False
    top = full.copy()
    top[h // 2 :, :] = False
    bot = full.copy()
    bot[: h // 2, :] = False
    return {"full": full, "left": left, "right": right, "top": top, "bot": bot}


def discover_residual_column(
    residual_img: np.ndarray,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    origin_px: np.ndarray,
    existing_frac: np.ndarray,
    inset: int = 12,
    grid_n: int = 32,
    min_dist_px: float = 10.0,
) -> Tuple[Optional[np.ndarray], float]:
    """Fold residual image into unit cell (v1, v2) to discover faint weak-Z missing columns."""
    h, w = residual_img.shape
    V = np.vstack([v1_px, v2_px])
    if abs(np.linalg.det(V)) < 20.0:
        return None, 0.0
    V_inv = np.linalg.inv(V)

    yy, xx = np.meshgrid(
        np.arange(inset, h - inset, dtype=np.float64),
        np.arange(inset, w - inset, dtype=np.float64),
        indexing="ij",
    )
    pts = np.stack([yy.ravel(), xx.ravel()], axis=1)
    vals = residual_img[inset : h - inset, inset : w - inset].ravel()

    frac = ((pts - origin_px[None, :]) @ V_inv) % 1.0
    gi = np.clip((frac[:, 0] * grid_n).astype(np.int32), 0, grid_n - 1)
    gj = np.clip((frac[:, 1] * grid_n).astype(np.int32), 0, grid_n - 1)

    sum_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    cnt_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    np.add.at(sum_grid, (gi, gj), vals)
    np.add.at(cnt_grid, (gi, gj), 1.0)
    mean_grid = np.where(cnt_grid > 0, sum_grid / np.maximum(cnt_grid, 1.0), 0.0)
    smooth_grid = ndi.gaussian_filter(mean_grid, sigma=1.2, mode="wrap")

    u_coords = (np.arange(grid_n) + 0.5) / grid_n
    uu, vv = np.meshgrid(u_coords, u_coords, indexing="ij")
    cand_frac = np.stack([uu.ravel(), vv.ravel()], axis=1)
    valid = np.ones(len(cand_frac), dtype=bool)
    for ef in existing_frac:
        d = cand_frac - ef[None, :]
        d = d - np.round(d)
        dist_px = np.linalg.norm(d @ V, axis=1)
        valid &= dist_px >= min_dist_px

    if not np.any(valid):
        return None, 0.0
    masked_s = np.where(valid, smooth_grid.ravel(), -np.inf)
    best_idx = int(np.argmax(masked_s))
    best_val = float(masked_s[best_idx])

    res_std = float(np.std(vals))
    n_cells = max((h - 2 * inset) * (w - 2 * inset) / abs(np.linalg.det(V)), 1.0)
    noise_floor = res_std / np.sqrt(max(n_cells * 6.0, 1.0))
    snr = best_val / max(noise_floor, 1e-6)
    if snr < 3.0 or best_val <= 0.012:
        return None, float(snr)
    return cand_frac[best_idx].copy(), float(snr)


@dataclass
class RefinementResult:
    v1_px: np.ndarray
    v2_px: np.ndarray
    len1_A: float
    len2_A: float
    gamma_deg: float
    origin_px: np.ndarray
    motif_frac: np.ndarray
    weights: np.ndarray
    background: float
    blur_sigma_px: float
    full_rmse: float
    full_r2: float
    cal_rmse: float
    xpred_lr_rmse: float
    xpred_tb_rmse: float
    xpred_mean_rmse: float
    xpred_r2: float
    bic_score: float
    n_cols: int
    n_active_cols: int
    nfev: int
    runtime_ms: float


def refine_lattice_and_motif(
    img: np.ndarray,
    v1_init_px: np.ndarray,
    v2_init_px: np.ndarray,
    renderer: Optional[VariableWidthSTEMRenderer] = None,
    max_cols: int = 6,
    discover_weak_cols: bool = True,
    use_clipped_calibration: bool = True,
    fit_mask_override: Optional[np.ndarray] = None,
    subsample_stride: int = 2,
    max_nfev: int = 12,
    inset: int = 12,
    allow_lattice_opt: bool = True,
) -> RefinementResult:
    """Jointly optimize (v1, v2, origin, K motif positions, kernel_width) via analytical-Jacobian VarPro LM."""
    t0 = time.perf_counter()
    if renderer is None:
        renderer = VariableWidthSTEMRenderer()

    img_norm = normalize_image_float(img)
    h, w = img_norm.shape
    masks = _make_masks(h, w, inset=inset)
    fit_mask = masks["full"] if fit_mask_override is None else fit_mask_override
    eval_mask = fit_mask.copy()
    if subsample_stride > 1:
        sub = np.zeros((h, w), dtype=bool)
        sub[::subsample_stride, ::subsample_stride] = True
        eval_mask = fit_mask & sub

    v1_0 = np.asarray(v1_init_px, dtype=np.float64).copy()
    v2_0 = np.asarray(v2_init_px, dtype=np.float64).copy()
    origin_0, motif_0 = extract_unit_cell_motif_peaks(
        img_norm, v1_0, v2_0, max_cols=max(1, max_cols - (1 if discover_weak_cols else 0))
    )
    if len(motif_0) == 0:
        motif_0 = np.zeros((1, 2), dtype=np.float64)
    else:
        shift0 = motif_0[0].copy()
        motif_0 = (motif_0 - shift0[None, :]) % 1.0
        motif_0[0] = 0.0
        origin_0 = origin_0 + shift0 @ np.vstack([v1_0, v2_0])

    # Optional weak-Z column discovery from folded residual (gated by withheld-half improvement)
    if discover_weak_cols and len(motif_0) < max_cols:
        basis_init = renderer.render_motif_basis_with_sigma(v1_0, v2_0, origin_0, motif_0, 1.0)
        _, _, pred_init = solve_fast_cholesky_nnls(basis_init, img_norm, fit_mask)
        res_img = img_norm - pred_init
        for _ in range(min(2, max_cols - len(motif_0))):
            new_col, _ = discover_residual_column(
                res_img, v1_0, v2_0, origin_0, motif_0, inset=inset
            )
            if new_col is None:
                break
            motif_cand = np.vstack([motif_0, new_col[None, :]])
            b_old = renderer.render_motif_basis_with_sigma(v1_0, v2_0, origin_0, motif_0, 1.0)
            b_new = renderer.render_motif_basis_with_sigma(v1_0, v2_0, origin_0, motif_cand, 1.0)
            _, _, p_old_l = solve_fast_cholesky_nnls(b_old, img_norm, masks["left"])
            _, _, p_new_l = solve_fast_cholesky_nnls(b_new, img_norm, masks["left"])
            _, _, p_old_t = solve_fast_cholesky_nnls(b_old, img_norm, masks["top"])
            _, _, p_new_t = solve_fast_cholesky_nnls(b_new, img_norm, masks["top"])
            mse_old = 0.5 * (
                np.mean((img_norm[masks["right"]] - p_old_l[masks["right"]]) ** 2)
                + np.mean((img_norm[masks["bot"]] - p_old_t[masks["bot"]]) ** 2)
            )
            mse_new = 0.5 * (
                np.mean((img_norm[masks["right"]] - p_new_l[masks["right"]]) ** 2)
                + np.mean((img_norm[masks["bot"]] - p_new_t[masks["bot"]]) ** 2)
            )
            if mse_new < mse_old - 1e-4:
                motif_0 = motif_cand
                _, _, pred_new = solve_fast_cholesky_nnls(b_new, img_norm, fit_mask)
                res_img = img_norm - pred_new
            else:
                break

    K = len(motif_0)
    n_free_motif = max(0, K - 1)
    y_eval = img_norm[eval_mask]

    def unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        idx = 0
        if allow_lattice_opt:
            v1 = v1_0 + x[0:2]
            v2 = v2_0 + x[2:4]
            idx = 4
        else:
            v1 = v1_0
            v2 = v2_0
        orig = origin_0 + x[idx : idx + 2]
        sig = 1.0 + x[idx + 2]
        idx += 3
        mf = motif_0.copy()
        if n_free_motif > 0:
            mf[1:] = (motif_0[1:] + x[idx:].reshape(n_free_motif, 2)) % 1.0
        return v1, v2, orig, mf, float(sig)

    # Share state between residual_vec(x) and jac_mat(x) when called at the same x
    last_state: Dict[str, Any] = {"x": None}

    def _eval_at(x: np.ndarray) -> Dict[str, Any]:
        if last_state["x"] is not None and np.array_equal(x, last_state["x"]):
            return last_state
        v1, v2, orig, mf, sig = unpack(x)
        basis, cache = renderer.render_motif_basis_with_sigma(
            v1, v2, orig, mf, blur_sigma_px=sig, return_cache=True
        )
        weights, bg, pred = solve_fast_cholesky_nnls(basis, img_norm, eval_mask)
        last_state["x"] = x.copy()
        last_state["basis"] = basis
        last_state["cache"] = cache
        last_state["weights"] = weights
        last_state["pred"] = pred
        return last_state

    def residual_vec(x: np.ndarray) -> np.ndarray:
        st = _eval_at(x)
        return st["pred"][eval_mask] - y_eval

    def jac_mat(x: np.ndarray) -> np.ndarray:
        st = _eval_at(x)
        return renderer.compute_kaufman_vp_jacobian(
            st["cache"], st["weights"], st["basis"], eval_mask, allow_lattice_opt=allow_lattice_opt
        )

    max_dv1 = min(6.0, 0.06 * float(np.linalg.norm(v1_0)))
    max_dv2 = min(6.0, 0.06 * float(np.linalg.norm(v2_0)))
    lb_list: List[float] = []
    ub_list: List[float] = []
    if allow_lattice_opt:
        lb_list.extend([-max_dv1, -max_dv1, -max_dv2, -max_dv2])
        ub_list.extend([max_dv1, max_dv1, max_dv2, max_dv2])
    lb_list.extend([-4.0, -4.0, -0.25])
    ub_list.extend([4.0, 4.0, 0.45])
    for _ in range(n_free_motif):
        lb_list.extend([-0.08, -0.08])
        ub_list.extend([0.08, 0.08])

    x0 = np.zeros(len(lb_list), dtype=np.float64)
    ls_res = least_squares(
        residual_vec,
        x0,
        jac=jac_mat,
        bounds=(np.array(lb_list), np.array(ub_list)),
        method="trf",
        x_scale="jac",
        ftol=1e-5,
        xtol=1e-4,
        max_nfev=max_nfev,
    )

    v1_opt, v2_opt, orig_opt, mf_opt, sig_opt = unpack(ls_res.x)
    basis_opt = renderer.render_motif_basis_with_sigma(
        v1_opt, v2_opt, orig_opt, mf_opt, blur_sigma_px=sig_opt
    )
    weights, bg, pred_full = solve_fast_cholesky_nnls(basis_opt, img_norm, masks["full"])

    y_full = img_norm[masks["full"]]
    var_full = float(np.var(y_full))
    full_mse = float(np.mean((y_full - pred_full[masks["full"]]) ** 2))
    full_rmse = float(np.sqrt(max(full_mse, 0.0)))
    full_r2 = 1.0 - full_mse / var_full if var_full > 1e-12 else 0.0

    if use_clipped_calibration:
        basis_clean = renderer.render_motif_basis_with_sigma(
            v1_opt, v2_opt, orig_opt, mf_opt, blur_sigma_px=0.2
        )
        raw_est = np.tensordot(weights, basis_clean, axes=(0, 0))
        lo, hi = float(raw_est.min()), float(raw_est.max())
        u_clean = (raw_est - lo) / max(hi - lo, 1e-9)
        pred_cal = ndi.gaussian_filter(
            expected_clipped_gaussian(u_clean, var=0.02), sigma=1.0
        )
        cal_rmse = float(np.sqrt(np.mean((y_full - pred_cal[masks["full"]]) ** 2)))
    else:
        cal_rmse = full_rmse

    _, _, pred_lr = solve_fast_cholesky_nnls(basis_opt, img_norm, masks["left"])
    _, _, pred_tb = solve_fast_cholesky_nnls(basis_opt, img_norm, masks["top"])
    mse_lr = float(np.mean((img_norm[masks["right"]] - pred_lr[masks["right"]]) ** 2))
    mse_tb = float(np.mean((img_norm[masks["bot"]] - pred_tb[masks["bot"]]) ** 2))
    xpred_lr_rmse = float(np.sqrt(max(mse_lr, 0.0)))
    xpred_tb_rmse = float(np.sqrt(max(mse_tb, 0.0)))
    xpred_mean_mse = 0.5 * (mse_lr + mse_tb)
    xpred_mean_rmse = float(np.sqrt(max(xpred_mean_mse, 0.0)))
    xpred_r2 = 1.0 - xpred_mean_mse / var_full if var_full > 1e-12 else 0.0

    w_max = float(weights.max()) if len(weights) > 0 else 0.0
    n_active = int(np.sum(weights > 0.03 * max(w_max, 1e-9)))
    area_px2 = abs(float(v1_opt[0] * v2_opt[1] - v1_opt[1] * v2_opt[0]))
    n_eff_cells = max(float(masks["full"].sum()) / max(area_px2, 100.0), 1.0)
    bic_score = float(
        xpred_mean_mse
        + 0.0008 * var_full * (3 * n_active + 1) / np.sqrt(n_eff_cells)
        + 0.0005 * var_full * np.log(max(area_px2, 400.0) / 400.0)
    )

    l1 = float(np.linalg.norm(v1_opt))
    l2 = float(np.linalg.norm(v2_opt))
    cosg = float(np.clip((v1_opt @ v2_opt) / max(l1 * l2, 1e-9), -1.0, 1.0))
    gamma = float(np.degrees(np.arccos(cosg)))

    dt_ms = (time.perf_counter() - t0) * 1e3
    return RefinementResult(
        v1_px=v1_opt,
        v2_px=v2_opt,
        len1_A=l1 * PX_SCALE_EXACT,
        len2_A=l2 * PX_SCALE_EXACT,
        gamma_deg=gamma,
        origin_px=orig_opt,
        motif_frac=mf_opt,
        weights=weights,
        background=bg,
        blur_sigma_px=sig_opt,
        full_rmse=full_rmse,
        full_r2=full_r2,
        cal_rmse=cal_rmse,
        xpred_lr_rmse=xpred_lr_rmse,
        xpred_tb_rmse=xpred_tb_rmse,
        xpred_mean_rmse=xpred_mean_rmse,
        xpred_r2=xpred_r2,
        bic_score=bic_score,
        n_cols=K,
        n_active_cols=n_active,
        nfev=int(ls_res.nfev),
        runtime_ms=float(dt_ms),
    )


def strict_half_image_cross_predict(
    img: np.ndarray,
    v1_px: np.ndarray,
    v2_px: np.ndarray,
    renderer: Optional[VariableWidthSTEMRenderer] = None,
    max_cols: int = 8,
    inset: int = 12,
) -> Dict[str, float]:
    """Withheld-half cross-prediction test for periodic motif generalization.

    Fits motif positions and weights on the left (resp. top) interior half and evaluates
    RMSE and R^2 on the disjoint right (resp. bottom) interior half.
    """
    if renderer is None:
        renderer = VariableWidthSTEMRenderer()
    img_norm = normalize_image_float(img)
    h, w = img_norm.shape
    masks = _make_masks(h, w, inset=inset)

    res_l = refine_lattice_and_motif(
        img_norm,
        v1_px,
        v2_px,
        renderer=renderer,
        max_cols=max_cols,
        discover_weak_cols=True,
        use_clipped_calibration=False,
        fit_mask_override=masks["left"],
        subsample_stride=3,
        max_nfev=10,
        inset=inset,
        allow_lattice_opt=False,
    )
    b_l = renderer.render_motif_basis_with_sigma(
        res_l.v1_px, res_l.v2_px, res_l.origin_px, res_l.motif_frac, res_l.blur_sigma_px
    )
    _, _, pred_l = solve_fast_cholesky_nnls(b_l, img_norm, masks["left"])
    train_l_rmse = float(np.sqrt(np.mean((img_norm[masks["left"]] - pred_l[masks["left"]]) ** 2)))
    test_r_rmse = float(np.sqrt(np.mean((img_norm[masks["right"]] - pred_l[masks["right"]]) ** 2)))

    res_t = refine_lattice_and_motif(
        img_norm,
        v1_px,
        v2_px,
        renderer=renderer,
        max_cols=max_cols,
        discover_weak_cols=True,
        use_clipped_calibration=False,
        fit_mask_override=masks["top"],
        subsample_stride=3,
        max_nfev=10,
        inset=inset,
        allow_lattice_opt=False,
    )
    b_t = renderer.render_motif_basis_with_sigma(
        res_t.v1_px, res_t.v2_px, res_t.origin_px, res_t.motif_frac, res_t.blur_sigma_px
    )
    _, _, pred_t = solve_fast_cholesky_nnls(b_t, img_norm, masks["top"])
    train_t_rmse = float(np.sqrt(np.mean((img_norm[masks["top"]] - pred_t[masks["top"]]) ** 2)))
    test_b_rmse = float(np.sqrt(np.mean((img_norm[masks["bot"]] - pred_t[masks["bot"]]) ** 2)))

    var_full = float(np.var(img_norm[masks["full"]]))
    train_rmse = 0.5 * (train_l_rmse + train_t_rmse)
    test_rmse = 0.5 * (test_r_rmse + test_b_rmse)
    return {
        "train_half_rmse": train_rmse,
        "test_half_rmse": test_rmse,
        "generalization_gap": test_rmse - train_rmse,
        "test_half_r2": 1.0 - (test_rmse ** 2) / max(var_full, 1e-12),
        "n_cols_fit": 0.5 * (res_l.n_cols + res_t.n_cols),
    }


def compare_lattice_hypotheses(
    img: np.ndarray,
    hypotheses: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    renderer: Optional[VariableWidthSTEMRenderer] = None,
    max_cols: int = 6,
) -> List[Dict[str, Any]]:
    """Refine & rank competing 2D lattice hypotheses using BIC + withheld-half xpred."""
    if renderer is None:
        renderer = VariableWidthSTEMRenderer()
    out = []
    for name, v1, v2 in hypotheses:
        r = refine_lattice_and_motif(
            img,
            v1,
            v2,
            renderer=renderer,
            max_cols=max_cols,
            discover_weak_cols=True,
            use_clipped_calibration=True,
        )
        out.append(
            {
                "name": name,
                "len1_A": r.len1_A,
                "len2_A": r.len2_A,
                "gamma_deg": r.gamma_deg,
                "full_rmse_255": r.full_rmse * 255.0,
                "cal_rmse_255": r.cal_rmse * 255.0,
                "xpred_rmse_255": r.xpred_mean_rmse * 255.0,
                "xpred_r2": r.xpred_r2,
                "bic_score": r.bic_score,
                "n_cols": r.n_cols,
                "n_active_cols": r.n_active_cols,
                "blur_sigma_px": r.blur_sigma_px,
                "runtime_ms": r.runtime_ms,
                "result": r,
            }
        )
    out.sort(key=lambda d: d["bic_score"])
    return out
