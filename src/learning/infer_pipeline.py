"""Clean end-to-end leak-free Phase 2 / Phase 3 inference pipeline (`(image, question, composition) -> float`).

Strict Data Separation:
  - Predictive functions accept ONLY `(image, question, composition)` — NEVER `id` or labels.
  - Auto-detects Phase 3 (`phase3_model_bundle.pkl`, 10-model `5 rep + 5 group` Dual-View ensemble)
    vs Phase 2 (`phase2_model_bundle.pkl`, 5-model `rep` ensemble) directly from `bundle["version"]`.
  - Shares `src/learning/phase3_features.py` (and `phase2_features.py`) identically with OOF training
    (`0` train/inference drift).
  - Supports fast parallel batch inference (`predict_batch`) running 352 images in <30s on CPU.
  - CLI NEVER runs on `audit_ids` or `test` unless explicitly authorized later; default mode runs
    only a live-vs-OOF parity smoke test strictly on `dev_train_ids`.
"""

import argparse
import multiprocessing as mp
import os
import pickle
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import logit

from src.data_interface.loader import REPO_ROOT, parse_composition_from_question
from src.learning.composition_features import extract_composition_features, extract_composition_meta
from src.learning.image_features import extract_cross_modal_features, extract_image_features
from src.learning.mlp_models import PureFloat32L1MLP, PureFloat32ListwiseMLP
from src.learning.phase2_features import (
    LIVE_CAND_NUM_COLS,
    LIVE_SUM_NUM_COLS,
    P2_CTX_COMP_COLS,
    P2_CTX_IMG_COLS,
    P2_CTX_SUM_COLS,
    build_phase2_candidate_feature_matrix,
)
from src.learning.phase2_selector import build_stage2_dualview_features
from src.learning.phase3_features import (
    P3_CTX_COMP_COLS,
    P3_CTX_IMG_COLS,
    P3_CTX_SUM_COLS,
    P3_LIVE_CAND_NUM_COLS,
    P3_LIVE_SUM_NUM_COLS,
    P3_STAGE0_SUM_COLS,
    PolymorphPriorLookup,
    build_phase3_candidate_feature_matrix,
    empty_poly_feats,
    sanitize_stage0_priors,
)
from src.learning.posterior_median import (
    cluster_candidates_to_modes,
    posterior_grid_l1_optimal,
    posterior_map,
    posterior_mean,
    posterior_quantile_laplace_mixture,
)
from src.learning.special_regimes import is_tm_chalcohalide_111
from src.solver.phase2_pipeline import (
    extract_phase2_batch,
    extract_phase2_candidates_and_solver_features,
)

PHASE2_BUNDLE_PATH = REPO_ROOT / "src" / "learning" / "outputs" / "phase2_model_bundle.pkl"
PHASE3_BUNDLE_PATH = REPO_ROOT / "src" / "learning" / "outputs" / "phase3_model_bundle.pkl"
DEFAULT_BUNDLE_PATH = PHASE3_BUNDLE_PATH


def _to_uint8_gray(image: Union[Image.Image, np.ndarray]) -> np.ndarray:
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        arr = arr.astype(np.uint8)
    return arr


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def _worker_img_feats(arr: np.ndarray) -> Dict[str, float]:
    return extract_image_features(arr)


class Phase2Predictor:
    """End-to-end leak-free predictor mapping `(image, question, composition) -> float`.

    Seamlessly supports both Phase 3 (`phase3_model_bundle.pkl`, 10-model `5 rep + 5 group`)
    and Phase 2 (`phase2_model_bundle.pkl`, 5-model) bundles via `bundle["version"]`.
    """

    def __init__(
        self,
        bundle_path: Union[str, Path] = DEFAULT_BUNDLE_PATH,
        decision_mode: str = "grid_l1_opt",
        use_calibrated: bool = False,
        route_edge_on_mxy: bool = True,
        run_selective_lm: bool = True,
    ) -> None:
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Missing model bundle at {self.bundle_path}")
        with open(self.bundle_path, "rb") as f:
            bundle = pickle.load(f)
        self.version: str = str(bundle.get("version", "unknown"))
        self.is_phase3: bool = self.version.startswith("phase3_")
        self.folds: List[Dict[str, Any]] = list(bundle["folds"])
        self.decision_mode = decision_mode
        self.use_calibrated = use_calibrated
        self.route_edge_on_mxy = route_edge_on_mxy
        self.run_selective_lm = run_selective_lm

    def _score_one_with_extracted(
        self,
        img_arr: np.ndarray,
        composition: str,
        p2_res: Dict[str, Any],
        img_feats: Optional[Dict[str, float]] = None,
        fold_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Run serialized Dual-View fold model(s) on pre-extracted solver output."""
        comp_feats = extract_composition_features(composition)
        comp_meta = extract_composition_meta(composition)
        if img_feats is None:
            img_feats = extract_image_features(img_arr)

        sum_dict = p2_res["summary"]
        cand_list = p2_res["candidates"]
        is_ls = int(bool(sum_dict.get("is_low_signal", False)))
        is_eo = int(bool(sum_dict.get("is_edge_on_stripe", False)))
        is_eo_mxy = int(is_eo > 0 and is_tm_chalcohalide_111(composition))
        b_vis = float(sum_dict.get("b_vis", 0.0) or 0.0)
        if not np.isfinite(b_vis):
            b_vis = 0.0

        selected_folds = self.folds if fold_indices is None else [self.folds[i] for i in fold_indices]
        key_val = "item_0"

        ctx_comp_cols = P3_CTX_COMP_COLS if self.is_phase3 else P2_CTX_COMP_COLS
        ctx_img_cols = P3_CTX_IMG_COLS if self.is_phase3 else P2_CTX_IMG_COLS
        ctx_sum_cols = P3_CTX_SUM_COLS if self.is_phase3 else P2_CTX_SUM_COLS
        live_sum_cols = P3_STAGE0_SUM_COLS if self.is_phase3 else LIVE_SUM_NUM_COLS
        live_cand_cols = P3_LIVE_CAND_NUM_COLS if self.is_phase3 else LIVE_CAND_NUM_COLS

        # Preserve exact NaN semantics for ctx_row (matches df_sum in training!) while sanitizing +-inf -> 0.0
        ctx_row: Dict[str, Any] = {"item_key": key_val}
        for c in ctx_comp_cols:
            ctx_row[c] = float(comp_feats[c])
        for c in ctx_img_cols:
            ctx_row[c] = float(img_feats[c])
        for c in ctx_sum_cols:
            val = sum_dict.get(c, np.nan)
            if val is None:
                ctx_row[c] = np.nan
            else:
                fval = float(val)
                ctx_row[c] = np.nan if np.isnan(fval) else (0.0 if np.isinf(fval) else fval)
        img_ctx_df = pd.DataFrame([ctx_row])

        x_sum_vec = np.array([
            0.0 if (sum_dict.get(c, 0.0) is None or not np.isfinite(float(sum_dict.get(c, 0.0))))
            else float(sum_dict.get(c, 0.0))
            for c in live_sum_cols
        ], dtype=np.float64)[None, :]

        cand_df: Optional[pd.DataFrame] = None
        if is_ls == 0 and len(cand_list) > 0:
            c_rows = []
            for cd in cand_list:
                row = {"item_key": key_val, "cand_type": str(cd.get("cand_type", ""))}
                for c in live_cand_cols:
                    v = cd.get(c, np.nan)
                    row[c] = np.nan if v is None else float(v)
                c_rows.append(row)
            cand_df = pd.DataFrame(c_rows)

        fold_spec_preds: List[float] = []
        fold_fb_preds: List[float] = []
        fold_fb_scales: List[float] = []
        fold_scaled_logits: List[np.ndarray] = []
        fold_ca_cal: List[np.ndarray] = []
        fold_vote_alphas: List[float] = []
        fold_pmiss_base: List[float] = []

        rf_str = comp_meta["reduced_formula"]

        for fb in selected_folds:
            s0 = fb["stage0"]
            comp_cols = s0["comp_cols"]
            img_cols = s0["img_cols"]
            prior_cols = s0["prior_cols"]
            pm_cols = s0["pm_cols"]

            pdict_raw = s0["priors_full"].transform(
                [composition], exclude_self_knn=False,
                precomputed_comp_feats=[comp_feats], precomputed_metas=[comp_meta],
            )[0]
            pdict = sanitize_stage0_priors(pdict_raw) if self.is_phase3 else pdict_raw
            xm = extract_cross_modal_features(comp_feats, img_feats, prior_feats=pdict)
            pm_dict = dict(pdict)
            pm_dict.update(xm)

            x_comp = np.array([[float(comp_feats[c]) for c in comp_cols]], dtype=np.float64)
            x_img = np.array([[float(img_feats[c]) for c in img_cols]], dtype=np.float64)
            x_pri = np.array([[float(pm_dict[c]) for c in prior_cols]], dtype=np.float64)
            x_pm = np.array([[float(pm_dict[c]) for c in pm_cols]], dtype=np.float64)

            Xc = np.hstack([x_comp, x_pri])
            Xf = np.hstack([x_comp, x_img, x_sum_vec, x_pm])

            aux_comp = float(s0["m_comp"].predict(Xc)[0])
            aux_hgb = float(s0["m_hgb"].predict(Xf)[0])
            aux_mlp = float(np.mean([m.predict(Xf)[0] for m in s0["m_mlps"]]))
            aux_q25 = float(s0["m_q25"].predict(Xf)[0])
            aux_q75 = float(s0["m_q75"].predict(Xf)[0])
            aux_blend = 0.55 * aux_mlp + 0.45 * aux_hgb
            aux_iqr = max(aux_q75 - aux_q25, 0.02)
            aux_spec, _, _ = s0["special_model"].predict_one(composition, is_ls, is_eo_mxy, b_vis, aux_comp)

            fold_spec_preds.append(float(aux_spec))
            fb_a = float(aux_spec) if (is_ls > 0 or is_eo_mxy > 0) else float(aux_blend)
            fb_scale = 0.14 if (is_ls > 0 or is_eo_mxy > 0) else max(aux_iqr * 0.70, 0.20)
            fold_fb_preds.append(fb_a)
            fold_fb_scales.append(fb_scale)
            fold_vote_alphas.append(float(fb["vote_alpha"]))
            fold_pmiss_base.append(float(fb["p_miss_base"]))

            if cand_df is not None:
                aux_row = dict(pm_dict)
                aux_row.update({
                    "item_key": key_val,
                    "aux_comp_a": aux_comp,
                    "aux_learn_hgb_a": aux_hgb,
                    "aux_learn_mlp_a": aux_mlp,
                    "aux_learn_q25": aux_q25,
                    "aux_learn_q75": aux_q75,
                    "aux_special_a": float(aux_spec),
                    "aux_learn_blend_a": aux_blend,
                    "aux_learn_iqr": aux_iqr,
                })
                aux_df = pd.DataFrame([aux_row])
                ca_raw = cand_df["cand_a_A"].to_numpy(dtype=np.float64)

                if self.is_phase3:
                    poly_lookup: Optional[PolymorphPriorLookup] = fb.get("poly_lookup")
                    if poly_lookup is not None:
                        poly_feats = poly_lookup.transform_candidates([rf_str] * len(cand_df), ca_raw)
                    else:
                        poly_feats = empty_poly_feats(len(cand_df))
                    X_c, _ = build_phase3_candidate_feature_matrix(
                        cand_df, img_ctx_df, aux_df,
                        fb["ct_p05"], fb["ct_p01"], fb["global_h05"], fb["global_h01"],
                        poly_feats=poly_feats,
                        key_col="item_key",
                    )
                else:
                    X_c, _ = build_phase2_candidate_feature_matrix(
                        cand_df, img_ctx_df, aux_df,
                        fb["ct_p05"], fb["ct_p01"], fb["global_h05"], fb["global_h01"],
                        key_col="item_key",
                    )

                X_rf = X_c[:, fb["rf_idx"]]
                Z_s1 = np.column_stack([
                    np.mean([_safe_logit(m.predict_proba(X_c)[:, 1]) for m in fb["m_full_a"]], axis=0),
                    np.mean([_safe_logit(m.predict_proba(X_c)[:, 1]) for m in fb["m_full_b"]], axis=0),
                    np.mean([m.predict(X_c) for m in fb["m_full_c"]], axis=0),
                    np.mean([m.predict_logits(X_c) for m in fb["m_full_d"]], axis=0),
                    np.mean([_safe_logit(m.predict_proba(X_rf)[:, 1]) for m in fb["m_rf_a"]], axis=0),
                    np.mean([_safe_logit(m.predict_proba(X_rf)[:, 1]) for m in fb["m_rf_b"]], axis=0),
                    np.mean([m.predict_logits(X_rf) for m in fb["m_rf_d"]], axis=0),
                ])

                c_ids = cand_df["item_key"].to_numpy()
                s2_dyn = build_stage2_dualview_features(c_ids, ca_raw, Z_s1)
                X_s2 = np.hstack([s2_dyn, X_c[:, fb["s2_key_idx"]]])
                z_s2 = _safe_logit(fb["m_s2"].predict_proba(X_s2)[:, 1])
                z_comb = np.column_stack([Z_s1, z_s2]) @ fb["w_opt"]
                delta_c = np.clip(fb["m_cal"].predict(X_c[:, fb["cal_idx"]]), -0.015, 0.015)

                fold_scaled_logits.append(z_comb / float(fb["temp"]))
                fold_ca_cal.append(ca_raw + delta_c)

        spec_ens = float(np.median(fold_spec_preds))
        fb_ens = float(np.median(fold_fb_preds))
        fb_scale_ens = float(np.median(fold_fb_scales))

        if is_ls > 0 or cand_df is None or (self.route_edge_on_mxy and is_eo_mxy > 0):
            pred_cont = spec_ens
            pred_grid = round(spec_ens, 2)
            pred_val = pred_grid if self.decision_mode == "grid_l1_opt" else pred_cont
            return {
                "prediction": float(pred_val),
                "post_median": float(pred_cont),
                "grid_l1_opt": float(pred_grid),
                "regime": "special_low_signal" if is_ls > 0 else "special_edge_on_mxy",
            }

        ca_raw = cand_df["cand_a_A"].to_numpy(dtype=np.float64)
        ca_cal_ens = np.mean(fold_ca_cal, axis=0)
        z_ens = np.mean(fold_scaled_logits, axis=0)
        v_alpha = float(np.mean(fold_vote_alphas))
        p_miss_b = float(np.mean(fold_pmiss_base))

        ca_use = ca_cal_ens if self.use_calibrated else ca_raw
        if len(selected_folds) == 1:
            t0 = float(selected_folds[0]["temp"])
            ma, mlg, _ = cluster_candidates_to_modes(
                ca_use, z_ens * t0, cluster_radius=0.018, vote_alpha=float(selected_folds[0]["vote_alpha"])
            )
            mlg = mlg / t0
        else:
            ma, mlg, _ = cluster_candidates_to_modes(ca_use, z_ens, cluster_radius=0.018, vote_alpha=v_alpha)

        ex = np.exp(np.clip(mlg - float(np.max(mlg)), -40.0, 0.0))
        mp_prob = ex / (float(np.sum(ex)) + 1e-12)
        top1_p = float(mp_prob.max())

        min_d_learn = float(np.min(np.abs(ma - fb_ens)))
        p_miss = p_miss_b if min_d_learn < 0.7 else min(0.20, p_miss_b + 0.06 * (1.0 - top1_p))

        probs_mix = np.concatenate([[p_miss], (1.0 - p_miss) * mp_prob])
        mus = np.concatenate([[fb_ens], ma])
        scales = np.concatenate([[fb_scale_ens], np.full(len(ma), 0.0018, dtype=np.float64)])

        pred_med = posterior_quantile_laplace_mixture(probs_mix, mus, scales, q=0.5)
        pred_grid = posterior_grid_l1_optimal(probs_mix, mus, scales, grid_step=0.01)
        pred_map = posterior_map(probs_mix, mus)
        pred_mean = posterior_mean(probs_mix, mus)

        if self.decision_mode == "grid_l1_opt":
            pred_val = pred_grid
        elif self.decision_mode == "post_median":
            pred_val = pred_med
        elif self.decision_mode == "mode_map":
            pred_val = pred_map
        else:
            raise ValueError(f"Unknown decision_mode: {self.decision_mode!r}")

        return {
            "prediction": float(pred_val),
            "post_median": float(pred_med),
            "grid_l1_opt": float(pred_grid),
            "mode_map": float(pred_map),
            "post_mean": float(pred_mean),
            "top1_mode_prob": top1_p,
            "regime": "visual_hybrid",
        }

    def predict_one(
        self,
        image: Union[Image.Image, np.ndarray],
        question: str,
        composition: str,
    ) -> float:
        """Strictly leak-free single-example inference accepting ONLY `(image, question, composition)`."""
        comp = composition.strip() if composition else parse_composition_from_question(question)
        img_arr = _to_uint8_gray(image)
        p2_res = extract_phase2_candidates_and_solver_features(
            img_arr, comp, run_selective_lm=self.run_selective_lm
        )
        out = self._score_one_with_extracted(img_arr, comp, p2_res)
        return float(out["prediction"])

    def predict_batch(
        self,
        inputs_list: Sequence[Tuple[Union[Image.Image, np.ndarray], str, str]],
        max_workers: int = 32,
    ) -> List[float]:
        """Fast parallel leak-free batch inference over `(image, question, composition)` tuples."""
        items: List[Tuple[np.ndarray, str]] = []
        for image, question, composition in inputs_list:
            comp = composition.strip() if composition else parse_composition_from_question(question)
            items.append((_to_uint8_gray(image), comp))

        p2_results = extract_phase2_batch(
            items, max_workers=max_workers, run_selective_lm=self.run_selective_lm
        )

        img_arrs = [x[0] for x in items]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(max_workers, len(img_arrs), 24), mp_context=ctx) as ex:
            img_feats_list = list(ex.map(_worker_img_feats, img_arrs, chunksize=8))

        preds: List[float] = []
        for (arr, comp), p2_res, imf in zip(items, p2_results, img_feats_list):
            out = self._score_one_with_extracted(arr, comp, p2_res, img_feats=imf)
            preds.append(float(out["prediction"]))
        return preds


Phase3Predictor = Phase2Predictor


def _smoke_test_dev_parity(n_samples: int = 10, bundle_path: Union[str, Path] = DEFAULT_BUNDLE_PATH) -> None:
    """Smoke-test live inference strictly on `dev_train_ids` ONLY (0 audit / 0 test IDs touched!)."""
    from src.data_interface.loader import load_train_records

    pred_cont = Phase2Predictor(bundle_path=bundle_path, decision_mode="post_median", use_calibrated=False, route_edge_on_mxy=True)
    pred_grid = Phase2Predictor(bundle_path=bundle_path, decision_mode="grid_l1_opt", use_calibrated=False, route_edge_on_mxy=True)

    oof_csv = (
        REPO_ROOT / "src" / "learning" / "outputs" / "phase3_oof_predictions.csv"
        if pred_cont.is_phase3
        else REPO_ROOT / "src" / "learning" / "outputs" / "phase2_oof_predictions.csv"
    )
    oof_df = pd.read_csv(oof_csv)
    dev_map = oof_df.set_index("id")
    all_recs = [r for r in load_train_records(as_numpy=True) if r.id in dev_map.index]

    chosen = []
    for cond, cap in [
        (lambda r: int(dev_map.loc[r.id, "is_low_signal"]) == 1, 1),
        (lambda r: int(dev_map.loc[r.id, "is_edge_on_stripe"]) == 1, 1),
        (lambda r: r.composition in ("Sn3Sb", "Sb2Sn6", "Te2Ir", "CaFeSi"), 3),
        (lambda r: r.a > r.b + 0.5, 2),
        (lambda r: r.a < r.b - 0.5, 2),
    ]:
        added = 0
        for r in all_recs:
            if len(chosen) >= n_samples or added >= cap:
                break
            if cond(r) and r.id not in {x.id for x in chosen}:
                chosen.append(r)
                added += 1
    for r in all_recs:
        if len(chosen) >= n_samples:
            break
        if r.id not in {x.id for x in chosen}:
            chosen.append(r)

    rep_fold_idx = {fb["fold"]: i for i, fb in enumerate(pred_cont.folds) if fb.get("cv_scheme", "rep") == "rep"}
    grp_fold_idx = {fb["fold"]: i for i, fb in enumerate(pred_cont.folds) if fb.get("cv_scheme") == "group"}

    print(
        f"Smoke-testing live {pred_cont.version} ({len(pred_cont.folds)} folds) on "
        f"{len(chosen)} dev_train records ONLY (0 audit / 0 test)..."
    )
    max_rep_cont_diff = 0.0
    max_rep_grid_diff = 0.0
    max_grp_cont_diff = 0.0
    max_grp_grid_diff = 0.0
    for r in chosen:
        k_rep = int(dev_map.loc[r.id, "rep_fold"])
        k_grp = int(dev_map.loc[r.id, "group_fold"])
        p2_res = extract_phase2_candidates_and_solver_features(r.image_array, r.composition)

        live_rep = pred_cont._score_one_with_extracted(r.image_array, r.composition, p2_res, fold_indices=[rep_fold_idx[k_rep]])
        oof_rep_c = float(dev_map.loc[r.id, "pred_rep_continuous"])
        oof_rep_g = float(dev_map.loc[r.id, "pred_rep_primary"])
        d_rc = abs(live_rep["post_median"] - oof_rep_c)
        d_rg = abs(live_rep["grid_l1_opt"] - oof_rep_g)
        max_rep_cont_diff = max(max_rep_cont_diff, d_rc)
        max_rep_grid_diff = max(max_rep_grid_diff, d_rg)

        grp_str = ""
        if k_grp in grp_fold_idx:
            live_grp = pred_cont._score_one_with_extracted(r.image_array, r.composition, p2_res, fold_indices=[grp_fold_idx[k_grp]])
            oof_grp_c = float(dev_map.loc[r.id, "pred_grp_continuous"])
            oof_grp_g = float(dev_map.loc[r.id, "pred_grp_primary"])
            d_gc = abs(live_grp["post_median"] - oof_grp_c)
            d_gg = abs(live_grp["grid_l1_opt"] - oof_grp_g)
            max_grp_cont_diff = max(max_grp_cont_diff, d_gc)
            max_grp_grid_diff = max(max_grp_grid_diff, d_gg)
            grp_str = f" | grp_f{k_grp}_diff={d_gc:.2e}(grid={d_gg:.2e})"

        img, q, comp = r.inputs
        p_full = pred_grid.predict_one(img, q, comp)
        print(
            f"  {r.id[:20]:20s} {r.composition:8s} a={r.a:5.2f} | "
            f"rep_f{k_rep}_diff={d_rc:.2e}(grid={d_rg:.2e}){grp_str} | ens_grid={p_full:.2f}"
        )

    t1 = time.time()
    batch_preds = pred_grid.predict_batch([r.inputs for r in chosen], max_workers=min(8, len(chosen)))
    dt_batch = time.time() - t1
    batch_rev = pred_grid.predict_batch([r.inputs for r in reversed(chosen)], max_workers=min(8, len(chosen)))
    max_order_diff = max(abs(a - b) for a, b in zip(batch_preds, reversed(batch_rev)))

    print(f"\nMax single-fold rep parity diff: continuous={max_rep_cont_diff:.3e} A | 0.01-grid={max_rep_grid_diff:.3e} A")
    if grp_fold_idx:
        print(f"Max single-fold grp parity diff: continuous={max_grp_cont_diff:.3e} A | 0.01-grid={max_grp_grid_diff:.3e} A")
    print(f"Batch-order invariance max diff: {max_order_diff:.3e} A")
    print(f"Batch inference ({len(chosen)} dev imgs): {dt_batch:.2f}s ({1000*dt_batch/len(chosen):.1f} ms/img)")
    assert max_rep_cont_diff < 1e-4 and max_rep_grid_diff == 0.0, f"Rep parity mismatch: {max_rep_cont_diff}, {max_rep_grid_diff}"
    if grp_fold_idx:
        assert max_grp_cont_diff < 1e-4 and max_grp_grid_diff == 0.0, f"Grp parity mismatch: {max_grp_cont_diff}, {max_grp_grid_diff}"
    assert max_order_diff == 0.0, f"Order invariance mismatch: {max_order_diff}"
    assert all(np.isfinite(x) and 1.5 <= x <= 12.0 for x in batch_preds)
    print("LIVE INFERENCE PARITY, DETERMINISM & SMOKE TEST PASSED 100%!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2/3 leak-free MicroscopyGPT lattice-a inference CLI.")
    parser.add_argument("--mode", choices=["smoke-dev"], default="smoke-dev")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    args = parser.parse_args()
    if args.mode == "smoke-dev":
        _smoke_test_dev_parity(n_samples=args.n, bundle_path=args.bundle)


if __name__ == "__main__":
    main()
