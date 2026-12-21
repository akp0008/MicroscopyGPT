#!/usr/bin/env python3
"""Single-command resumable pure-neural GPU master pipeline (`CrystalFlowNet-V4`).

Executes all three end-to-end phases inside one Python process with atomic per-fold
checkpointing and `--resume` support:

  Stage 1 — Complete 10-Fold Pure-Neural 2D Cell & Multiplicity OOF (`n = 2,766` each):
    - Trains 10-fold (`5 rep_folds + 5 group_folds`) `NeuralCellMultiplicityNetV2` (`n2e`)
      + regime-conditioned blank `NeuralCompositionPriorNet` (strictly out-of-fold).
    - Projects the already-trained 10-fold `V1` (`n1`) checkpoints cleanly onto exact
      non-grid indices (eliminating `grid_0p01_int_gamma` copy-count inflation) without
      retraining `V1`.
    - Performs strictly nested training-only OOF selection of the pure-neural `V1 + V2`
      posterior ensemble weight `w_v2` per fold (zero OOF leakage), emitting full error
      budget, quantile (`P50/P90/P95/P99/max`), regime, and mechanism diagnostics.

  Stage 2 — Complete 10-Fold Pure-Neural 3D Reconstruction (`5 rep + 5 group`, `n = 2,766` each):
    - Upgrades `dev_train_ids` to machine-epsilon proper `SO(3)` targets once in memory.
    - Trains `NeuralMultiModeCrystalFlowModel` (`K = 6` learned polymorph modes + `SO(3)`
      flow transformer, zero templates) and multi-seed `NeuralSlabCNet` on all 10 folds
      (automatically reusing saved Fold-0 `n1` checkpoints if present and skipping completed
      folds under `--resume`).
    - Evaluates every fold AND the complete `n = 2,766` `rep_folds` + `n = 2,766`
      `group_folds` OOF sets with official `pymatgen` `StructureMatcher(stol=0.5,
      angle_tol=10, ltol=0.3)` (`RAW_NEURAL_FLOW` vs upgraded neural-prior-anchored
      trust-region `REFINED_NEURAL_FLOW`, `prior_weight = None -> 0.75`, `0.000000 A` drift).

  Stage 3 — Freeze Bundle + In-Process Compliance Gate + Quarantined 352-Test Archives:
    - Packs pure-PyTorch `src/neural_gen/models/outputs/crystalflownet_v4_neural_bundle.pt.gz`
      (pure tensors + configs only; zero `sklearn`, zero trees, zero templates).
    - Runs `verify_neural_eligibility.py` in-process over all code + notes + frozen bundle
      + fold checkpoints, asserting `overall_neural_eligibility_passed == True` (`0` violations,
      `0` prose hits).
    - Runs `predict_neural_submission.run_test_submission()` in-process on quarantined
      `load_test_inputs()` (`n = 352`), writing all 7 deterministic
      `AI-AtomGen-stem*-c2db-test-*.csv.zip` archives + SHA256 manifest (zero test targets).
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from predict_neural_submission import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_OUTPUT_DIR,
    run_test_submission,
    save_neural_bundle_gz,
)
from run_neural_fold0_baseline import (
    ALIGNED_SO3_PATH,
    COND_OUT_DIR,
    MODEL_OUT_DIR,
    SPLITS_PATH,
    _compact_eval_summary,
    _print_eval_line,
    _serialize_eval_rows,
    _worker_extract_field,
    _worker_refine_neural_one,
    _write_jsonl,
)
from src.data_interface.loader import load_train_records
from src.generative.evaluation import evaluate_predictions
from src.neural_gen.compliance.verify_neural_eligibility import (
    scan_checkpoint_file,
    scan_code_and_transitive_imports,
)
from src.neural_gen.crystallography.symmetry_and_chemistry import build_aligned_dev_dataset_so3
from src.neural_gen.models.neural_cell_net import TorchNeuralCellTrainer
from src.neural_gen.models.neural_cell_net_v2 import (
    NeuralCellV2Config,
    TorchNeuralCellV2Trainer,
    decode_neural_cell_v2_proposals,
    train_blank_comp_priors,
)
from src.neural_gen.models.neural_crystal_flow import (
    NeuralCrystalFlowConfig,
    TorchNeuralCrystalFlowTrainer,
)
from src.neural_gen.models.neural_slab_c_net import (
    NeuralSlabCConfig,
    TorchNeuralSlabCTrainer,
)
from src.neural_gen.models.periodic_table import (
    ELEM_FEAT_DIM,
    Z_MULT_CLASSES,
    expand_species_for_zmult,
)
from train_neural_cell_10fold import (
    _evaluate_oof_predictions,
    _load_dev_train_tensors as _load_v1_dev_tensors,
)
from train_neural_cell_v2_10fold import (
    MAX_DEDUP_HYPS,
    _load_v2_dev_tensors,
    _slice_v2,
)


def _atomic_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _error_quantiles(preds_by_id: Dict[str, Dict[str, Any]], ids: Sequence[str], rec_by_id: Dict[str, Any]) -> Dict[str, float]:
    aes = np.array([abs(float(preds_by_id[rid]["top_k"][0]["a"]) - float(rec_by_id[rid].a)) for rid in ids], dtype=np.float64)
    bes = np.array([abs(float(preds_by_id[rid]["top_k"][0]["b"]) - float(rec_by_id[rid].b)) for rid in ids], dtype=np.float64)
    return {
        "a_p50": round(float(np.percentile(aes, 50)), 5),
        "a_p90": round(float(np.percentile(aes, 90)), 5),
        "a_p95": round(float(np.percentile(aes, 95)), 5),
        "a_p99": round(float(np.percentile(aes, 99)), 5),
        "a_max": round(float(np.max(aes)), 5),
        "b_p50": round(float(np.percentile(bes, 50)), 5),
        "b_p95": round(float(np.percentile(bes, 95)), 5),
        "b_max": round(float(np.max(bes)), 5),
    }


def _collect_v1_nongrid_raw_oof(
    scheme: str,
    fold_map: Dict[str, int],
    dev_ids: Sequence[str],
    v1_data: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    device: str,
    resume: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Load saved 10-fold V1 (`n1`) checkpoints and project raw posteriors onto exact non-grid indices."""
    n = len(dev_ids)
    fold_arr = np.array([int(fold_map[rid]) for rid in dev_ids], dtype=np.int32)
    p1_ng = np.zeros((n, MAX_DEDUP_HYPS), dtype=np.float32)
    pz1_ng = np.zeros((n, MAX_DEDUP_HYPS, 3), dtype=np.float32)
    dab1_ng = np.zeros((n, MAX_DEDUP_HYPS, 2), dtype=np.float32)

    ng_raw_idxs: List[List[int]] = []
    for rid in dev_ids:
        hs = hyps_by_id[rid]["hypotheses"][:MAX_DEDUP_HYPS]
        non_grid = [j for j, h in enumerate(hs) if "grid_0p01_int_gamma" not in set(h.get("tags", ()))]
        ng_raw_idxs.append((non_grid if non_grid else list(range(len(hs))))[:MAX_DEDUP_HYPS])

    for fold in range(5):
        ckpt_p = MODEL_OUT_DIR / f"neural_cell_{scheme}_fold{fold}.pt"
        if not ckpt_p.exists():
            print(f"[Stage1] V1 checkpoint missing ({ckpt_p.name}); skipping V1 projection for {scheme}.", flush=True)
            return p1_ng, pz1_ng, dab1_ng, False

        cache_p = MODEL_OUT_DIR / f"neural_cell_v1_{scheme}_fold{fold}_n1_raw_oof.npz"
        va_idx = np.where(fold_arr == fold)[0]
        if resume and cache_p.exists():
            z = np.load(cache_p, allow_pickle=False)
            p1_ng[va_idx] = z["p_ng"]
            pz1_ng[va_idx] = z["pz_ng"]
            dab1_ng[va_idx] = z["dab_ng"]
            continue

        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        cp_acc = np.zeros((len(va_idx), MAX_DEDUP_HYPS), dtype=np.float64)
        zp_acc = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 3), dtype=np.float64)
        dab_acc = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 2), dtype=np.float64)
        models_list = ck["models"]
        for mb in models_list:
            tr1 = TorchNeuralCellTrainer.from_state_dict_bundle(mb, device=device)
            rp = tr1.predict_raw(
                v1_data["imgs_f16"][va_idx],
                v1_data["elem_z"][va_idx],
                v1_data["elem_feat"][va_idx],
                v1_data["elem_mask"][va_idx],
                v1_data["glob_raw"][va_idx],
                v1_data["hyp_raw"][va_idx],
                v1_data["hyp_abg"][va_idx],
                v1_data["hyp_geom_aux"][va_idx],
                v1_data["hyp_mask"][va_idx],
            )
            cp_acc += rp["cand_probs"]
            zp_acc += rp["zmult_cond_probs"]
            dab_acc += rp["delta_ab"]
            del tr1
        inv_m = 1.0 / float(max(len(models_list), 1))
        cp_acc *= inv_m
        zp_acc *= inv_m
        dab_acc *= inv_m

        f_p = np.zeros((len(va_idx), MAX_DEDUP_HYPS), dtype=np.float32)
        f_pz = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 3), dtype=np.float32)
        f_dab = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 2), dtype=np.float32)
        for li, gi in enumerate(va_idx):
            uidx = ng_raw_idxs[int(gi)]
            if not uidx:
                continue
            sub_p = np.maximum(cp_acc[li, uidx], 1e-12)
            sub_p = sub_p / float(np.sum(sub_p))
            f_p[li, : len(uidx)] = sub_p.astype(np.float32)
            f_pz[li, : len(uidx)] = zp_acc[li, uidx].astype(np.float32)
            f_dab[li, : len(uidx)] = dab_acc[li, uidx].astype(np.float32)

        np.savez_compressed(cache_p, va_idx=va_idx, p_ng=f_p, pz_ng=f_pz, dab_ng=f_dab)
        p1_ng[va_idx] = f_p
        pz1_ng[va_idx] = f_pz
        dab1_ng[va_idx] = f_dab
        _cleanup_gpu()

    return p1_ng, pz1_ng, dab1_ng, True


def run_stage1_10fold_cells(
    splits: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    img_by_id: Dict[str, np.ndarray],
    rec_by_id: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Dict[str, Any]]:
    """Stage 1: Complete 10-fold V2-n2e + V1 non-grid projection + strictly nested V1+V2 selection."""
    t_s1 = time.perf_counter()
    dev_ids = list(splits["dev_train_ids"])
    v2_data = _load_v2_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)
    v1_data = _load_v1_dev_tensors(dev_ids, hyps_by_id, img_by_id, rec_by_id)

    cfg = NeuralCellV2Config(
        img_channels=4,
        elem_feat_dim=ELEM_FEAT_DIM,
        glob_feat_dim=int(v2_data["d_glob"]),
        hyp_feat_dim=int(v2_data["d_hyp"]),
        d_model=int(args.cell_d_model),
        n_layers=3,
        n_heads=4,
        d_ff=int(args.cell_d_model) * 2,
        dropout=0.10,
        max_delta_ab_A=0.04,
    )

    final_preds_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    v2_solo_preds_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    stage1_report: Dict[str, Any] = {"tag": args.cell_tag, "schemes": {}}
    w_grid = (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
    chosen_ws_global: List[float] = []

    for scheme in ("rep_folds", "group_folds"):
        t_sc = time.perf_counter()
        fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]
        fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)
        n = len(dev_ids)

        p2_all = np.zeros((n, MAX_DEDUP_HYPS), dtype=np.float32)
        pz2_all = np.zeros((n, MAX_DEDUP_HYPS, 3), dtype=np.float32)
        dab2_all = np.zeros((n, MAX_DEDUP_HYPS, 2), dtype=np.float32)
        cp_all = np.zeros((n, 10), dtype=np.float32)

        for fold in range(5):
            tf0 = time.perf_counter()
            tr_idx = np.where(fold_arr != fold)[0]
            va_idx = np.where(fold_arr == fold)[0]
            ckpt_p = MODEL_OUT_DIR / f"neural_cell_v2_{scheme}_fold{fold}_{args.cell_tag}.pt"
            raw_cache_p = MODEL_OUT_DIR / f"neural_cell_v2_{scheme}_fold{fold}_{args.cell_tag}_raw_oof.npz"

            if args.resume and ckpt_p.exists() and raw_cache_p.exists():
                z = np.load(raw_cache_p, allow_pickle=False)
                p2_all[va_idx] = z["cand_probs"]
                pz2_all[va_idx] = z["zmult_cond_probs"]
                dab2_all[va_idx] = z["delta_ab"]
                cp_all[va_idx] = z["comp_prior"]
                print(f"[Stage1 RESUME] Loaded {ckpt_p.name} + raw OOF cache.", flush=True)
                continue

            tr = _slice_v2(v2_data, tr_idx)
            va = _slice_v2(v2_data, va_idx)

            comp_models = train_blank_comp_priors(
                tr["elem_z"], tr["elem_feat"], tr["elem_mask"], tr["form_phys"],
                tr["regime_vec"], tr["gt_abg"], tr["gt_zidx"],
                device=args.device, n_models=3, seed=42 + fold * 53,
            )
            va_cp = np.mean(
                [cm.predict(va["elem_z"], va["elem_feat"], va["elem_mask"], va["form_phys"], va["regime_vec"]) for cm in comp_models],
                axis=0,
            ).astype(np.float32)

            ens_cp = np.zeros((len(va_idx), MAX_DEDUP_HYPS), dtype=np.float64)
            ens_zp = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 3), dtype=np.float64)
            ens_dab = np.zeros((len(va_idx), MAX_DEDUP_HYPS, 2), dtype=np.float64)
            saved_bundles: List[Dict[str, Any]] = []

            for s_i in range(int(args.cell_seeds)):
                seed_val = 42 + fold * 131 + s_i * 41
                trainer = TorchNeuralCellV2Trainer(cfg=cfg, device=args.device, seed=seed_val)
                trainer.fit(
                    tr["img_128"], tr["elem_z"], tr["elem_feat"], tr["elem_mask"],
                    tr["glob_raw"], tr["form_phys"], tr["hyp_raw"], tr["hyp_abg"],
                    tr["hyp_aux"], tr["hyp_mask"], tr["gt_abg"], tr["gt_zidx"], tr["is_low"],
                    n_epochs=int(args.cell_epochs), batch_size=int(args.cell_batch_size),
                    lr=float(args.cell_lr), weight_decay=1.5e-3, seed=seed_val,
                    verbose=(s_i == 0 and fold == 0),
                )
                rp = trainer.predict_raw_tta(
                    va["img_128"], va["elem_z"], va["elem_feat"], va["elem_mask"],
                    va["glob_raw"], va["form_phys"], va["hyp_raw"], va["hyp_abg"],
                    va["hyp_aux"], va["hyp_mask"], use_c2_tta=False, batch_size=int(args.cell_batch_size),
                )
                ens_cp += rp["cand_probs"]
                ens_zp += rp["zmult_cond_probs"]
                ens_dab += rp["delta_ab"]
                saved_bundles.append(trainer.state_dict_bundle())
                del trainer
                _cleanup_gpu()

            inv_s = 1.0 / float(args.cell_seeds)
            ens_cp = (ens_cp * inv_s).astype(np.float32)
            ens_zp = (ens_zp * inv_s).astype(np.float32)
            ens_dab = (ens_dab * inv_s).astype(np.float32)

            _atomic_torch_save(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "tag": args.cell_tag,
                    "n_seeds": int(args.cell_seeds),
                    "comp_prior_models": [cm.state_dict_bundle() for cm in comp_models],
                    "cell_models": saved_bundles,
                },
                ckpt_p,
            )
            np.savez_compressed(
                raw_cache_p,
                va_idx=va_idx,
                cand_probs=ens_cp,
                zmult_cond_probs=ens_zp,
                delta_ab=ens_dab,
                comp_prior=va_cp,
            )
            p2_all[va_idx] = ens_cp
            pz2_all[va_idx] = ens_zp
            dab2_all[va_idx] = ens_dab
            cp_all[va_idx] = va_cp

            # Quick fold printout
            f_ae = []
            for li, gi in enumerate(va_idx):
                dec = decode_neural_cell_v2_proposals(
                    ens_cp[li], ens_zp[li], ens_dab[li], v2_data["hyps_list"][int(gi)], va_cp[li],
                    is_low_signal=bool(v2_data["is_low"][int(gi)]),
                    is_edge_on_stripe=bool(v2_data["is_edge"][int(gi)]),
                    top_k=5, use_delta_ab=False, snap_0p01=True,
                )
                f_ae.append(abs(float(dec["top_k"][0]["a"]) - float(v2_data["gt_abg"][int(gi), 0])))
            print(
                f"[Stage1 V2-{args.cell_tag} {scheme} fold {fold}] n={len(va_idx)} "
                f"a_mae={np.mean(f_ae):.5f}A time={time.perf_counter()-tf0:.1f}s",
                flush=True,
            )
            del comp_models, saved_bundles
            _cleanup_gpu()

        # Collect V1 (`n1`) non-grid projected OOF posteriors (zero retraining!)
        p1_ng, pz1_ng, dab1_ng, has_v1 = _collect_v1_nongrid_raw_oof(
            scheme, fmap, dev_ids, v1_data, hyps_by_id, args.device, args.resume
        )

        # Evaluate each pure-neural blend weight w_v2 across all 2,766 records for nested fold-out selection
        def _decode_for_w(w2: float, idxs: Sequence[int]) -> Dict[str, Dict[str, Any]]:
            out_d: Dict[str, Dict[str, Any]] = {}
            for gi in idxs:
                i = int(gi)
                rid = dev_ids[i]
                if has_v1:
                    pm = (1.0 - w2) * p1_ng[i] + w2 * p2_all[i]
                    pzm = (1.0 - w2) * pz1_ng[i] + w2 * pz2_all[i]
                    dab = (1.0 - w2) * dab1_ng[i] + w2 * dab2_all[i]
                else:
                    pm, pzm, dab = p2_all[i], pz2_all[i], dab2_all[i]
                out_d[rid] = decode_neural_cell_v2_proposals(
                    pm, pzm, dab, v2_data["hyps_list"][i], cp_all[i],
                    is_low_signal=bool(v2_data["is_low"][i]),
                    is_edge_on_stripe=bool(v2_data["is_edge"][i]),
                    top_k=5, use_delta_ab=False, snap_0p01=True,
                )
            return out_d

        v2_solo_preds = _decode_for_w(1.0, range(n))
        v2_solo_preds_all[scheme] = v2_solo_preds
        v2_eval = _evaluate_oof_predictions(v2_solo_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        v2_eval["quantiles"] = _error_quantiles(v2_solo_preds, dev_ids, rec_by_id)

        v1_ng_eval = None
        if has_v1:
            v1_ng_preds = _decode_for_w(0.0, range(n))
            v1_ng_eval = _evaluate_oof_predictions(v1_ng_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            v1_ng_eval["quantiles"] = _error_quantiles(v1_ng_preds, dev_ids, rec_by_id)

        # Strictly nested training-only OOF selection of w_v2 per held-out fold!
        nested_preds: Dict[str, Dict[str, Any]] = {}
        nested_w_by_fold: Dict[str, float] = {}
        if has_v1:
            # Pre-decode each w in w_grid once (fast!) so nested selection is exact and instantaneous
            grid_ae = {}
            grid_decoded = {}
            for w2 in w_grid:
                dec_w = _decode_for_w(w2, range(n))
                grid_decoded[w2] = dec_w
                grid_ae[w2] = np.array(
                    [abs(float(dec_w[dev_ids[i]]["top_k"][0]["a"]) - float(v2_data["gt_abg"][i, 0])) for i in range(n)],
                    dtype=np.float64,
                )
            for fold in range(5):
                tr_mask = fold_arr != fold
                va_idx = np.where(fold_arr == fold)[0]
                best_w = min(w_grid, key=lambda w: float(np.mean(grid_ae[w][tr_mask])))
                nested_w_by_fold[f"fold_{fold}"] = float(best_w)
                chosen_ws_global.append(float(best_w))
                for gi in va_idx:
                    rid = dev_ids[int(gi)]
                    nested_preds[rid] = grid_decoded[best_w][rid]
        else:
            nested_preds = v2_solo_preds
            for fold in range(5):
                nested_w_by_fold[f"fold_{fold}"] = 1.0
                chosen_ws_global.append(1.0)

        final_preds_all[scheme] = nested_preds
        final_eval = _evaluate_oof_predictions(nested_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
        final_eval["quantiles"] = _error_quantiles(nested_preds, dev_ids, rec_by_id)
        final_eval_l1 = _evaluate_oof_predictions(nested_preds, dev_ids, rec_by_id, hyps_by_id, fmap, "a_l1")

        stage1_report["schemes"][scheme] = {
            "elapsed_s": round(time.perf_counter() - t_sc, 2),
            "nested_w_v2_by_fold": nested_w_by_fold,
            "v2_solo_top1": v2_eval,
            "v1_nongrid_plus_blank_top1": v1_ng_eval,
            "nested_v1_v2_ensemble_top1": final_eval,
            "nested_v1_v2_ensemble_a_l1": final_eval_l1,
        }
        print(
            f"==> [Stage1 {scheme}] V2-{args.cell_tag} a_mae={v2_eval['a_mae']:.5f}A zmult={v2_eval['zmult_exact_rate']:.4f} | "
            + (f"V1_ng a_mae={v1_ng_eval['a_mae']:.5f}A | " if v1_ng_eval else "")
            + f"NESTED_ENS a_mae={final_eval['a_mae']:.5f}A (a_l1={final_eval_l1['a_mae']:.5f}A, "
            f"b={final_eval['b_mae']:.5f}A, g={final_eval['gamma_mae']:.4f}, z={final_eval['zmult_exact_rate']:.4f}, "
            f"w_v2={nested_w_by_fold})",
            flush=True,
        )

    stage1_report["recommended_w_v2_frozen"] = round(float(np.median(chosen_ws_global)), 3) if chosen_ws_global else 1.0
    stage1_report["elapsed_total_s"] = round(time.perf_counter() - t_s1, 2)

    _atomic_json_dump(stage1_report, MODEL_OUT_DIR / "neural_cell_final_10fold_oof.json")
    _atomic_json_dump(final_preds_all, MODEL_OUT_DIR / "neural_cell_final_10fold_oof_preds.json")
    _atomic_json_dump(v2_solo_preds_all, MODEL_OUT_DIR / f"neural_cell_v2_{args.cell_tag}_10fold_oof_preds.json")
    del v1_data, v2_data
    _cleanup_gpu()
    return final_preds_all, stage1_report


def run_stage2_10fold_3d(
    splits: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    rec_by_id: Dict[str, Any],
    cell_preds_all: Dict[str, Dict[str, Dict[str, Any]]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Stage 2: Complete 10-fold pure-neural 3D Flow + SlabC + trust-region refiner + pymatgen OOF."""
    t_s2 = time.perf_counter()
    dev_ids = list(splits["dev_train_ids"])
    t_so3 = time.perf_counter()
    with open(ALIGNED_SO3_PATH, "rb") as f:
        aligned_raw = pickle.load(f)
    aligned_by_id = build_aligned_dev_dataset_so3([rec_by_id[rid] for rid in dev_ids], aligned_raw)
    del aligned_raw
    print(f"[Stage2] Built {len(aligned_by_id)} proper SO(3) dev_train targets in {time.perf_counter()-t_so3:.1f}s", flush=True)

    mp_ctx = multiprocessing.get_context("spawn")
    schemes_3d = [s.strip() for s in args.schemes_3d.split(",") if s.strip()]
    stage2_report: Dict[str, Any] = {"tag": args.flow_tag, "schemes": {}}

    for scheme in schemes_3d:
        fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]
        scheme_raw_rows: List[Dict[str, Any]] = []
        scheme_ref_rows: List[Dict[str, Any]] = []
        per_fold_summaries: Dict[str, Any] = {}

        for fold in range(5):
            tf0 = time.perf_counter()
            tr_ids = [rid for rid in dev_ids if int(fmap[rid]) != fold]
            va_ids = [rid for rid in dev_ids if int(fmap[rid]) == fold]

            flow_p = MODEL_OUT_DIR / f"neural_flow_{scheme}_fold{fold}_{args.flow_tag}.pt"
            slab_p = MODEL_OUT_DIR / f"neural_slab_c_{scheme}_fold{fold}_{args.flow_tag}.pt"
            raw_jsonl = MODEL_OUT_DIR / f"neural_{scheme}_fold{fold}_{args.flow_tag}_raw.jsonl"
            ref_jsonl = MODEL_OUT_DIR / f"neural_{scheme}_fold{fold}_{args.flow_tag}_refined.jsonl"
            eval_json = MODEL_OUT_DIR / f"neural_{scheme}_fold{fold}_{args.flow_tag}_eval.json"

            # Reuse already-trained verified Fold-0 n1 Flow & SlabC weights if present and target doesn't exist
            n1_flow_p = MODEL_OUT_DIR / f"neural_flow_{scheme}_fold{fold}_n1.pt"
            n1_slab_p = MODEL_OUT_DIR / f"neural_slab_c_{scheme}_fold{fold}_n1.pt"
            use_flow_p = flow_p if flow_p.exists() else (n1_flow_p if n1_flow_p.exists() else flow_p)
            use_slab_p = slab_p if slab_p.exists() else (n1_slab_p if n1_slab_p.exists() else slab_p)

            if args.resume and eval_json.exists() and raw_jsonl.exists() and ref_jsonl.exists() and use_flow_p.exists() and use_slab_p.exists():
                with open(eval_json, "r", encoding="utf-8") as f:
                    per_fold_summaries[f"fold_{fold}"] = json.load(f)
                with open(raw_jsonl, "r", encoding="utf-8") as f:
                    scheme_raw_rows.extend(json.loads(ln) for ln in f if ln.strip())
                with open(ref_jsonl, "r", encoding="utf-8") as f:
                    scheme_ref_rows.extend(json.loads(ln) for ln in f if ln.strip())
                print(f"[Stage2 RESUME] Loaded completed {scheme} fold {fold} ({eval_json.name}).", flush=True)
                continue

            # 1. Load or train NeuralMultiModeCrystalFlowModel
            if use_flow_p.exists():
                ck_f = torch.load(use_flow_p, map_location="cpu", weights_only=False)
                flow_trainer = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(ck_f["bundle"], device=args.device)
                if use_flow_p != flow_p:
                    _atomic_torch_save(ck_f, flow_p)
                print(f"[Stage2 {scheme} fold {fold}] Loaded existing flow weights {use_flow_p.name}", flush=True)
            else:
                tr_items = [aligned_by_id[rid] for rid in tr_ids]
                fcfg = NeuralCrystalFlowConfig()
                flow_trainer = TorchNeuralCrystalFlowTrainer(cfg=fcfg, device=args.device, seed=101 + fold * 37)
                t_f = time.perf_counter()
                stats = flow_trainer.fit(
                    tr_items,
                    n_init_epochs=int(args.init_epochs),
                    n_flow_epochs=int(args.flow_epochs),
                    batch_size=int(args.flow_batch_size),
                    seed=101 + fold * 37,
                    verbose=(fold == 0),
                )
                _atomic_torch_save(
                    {"scheme": scheme, "fold": fold, "tag": args.flow_tag, "stats": stats, "bundle": flow_trainer.state_dict_bundle()},
                    flow_p,
                )
                print(f"[Stage2 {scheme} fold {fold}] Trained flow ({flow_p.name}) in {time.perf_counter()-t_f:.1f}s", flush=True)

            # 2. Load or train NeuralSlabCNet ensemble
            if use_slab_p.exists():
                ck_s = torch.load(use_slab_p, map_location="cpu", weights_only=False)
                slab_trainers = [TorchNeuralSlabCTrainer.from_state_dict_bundle(b, device=args.device) for b in ck_s["models"]]
                if use_slab_p != slab_p:
                    _atomic_torch_save(ck_s, slab_p)
                print(f"[Stage2 {scheme} fold {fold}] Loaded existing SlabC weights {use_slab_p.name}", flush=True)
            else:
                tr_glob = np.stack([np.asarray(hyps_by_id[rid]["global_vector"], dtype=np.float32) for rid in tr_ids], axis=0)
                tr_c_recs = [
                    {
                        "composition": aligned_by_id[rid]["composition"],
                        "a": float(aligned_by_id[rid]["a"]),
                        "b": float(aligned_by_id[rid]["b"]),
                        "gamma": float(aligned_by_id[rid]["gamma"]),
                        "z_mult": int(aligned_by_id[rid]["z_mult"]),
                        "species": list(aligned_by_id[rid]["species"]),
                        "dz": np.asarray(aligned_by_id[rid]["dz"], dtype=np.float32),
                        "c": float(aligned_by_id[rid]["c"]),
                        "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
                        "is_edge_on_stripe": bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                    }
                    for rid in tr_ids
                ]
                scfg = NeuralSlabCConfig(glob_feat_dim=int(tr_glob.shape[1]), d_model=128)
                slab_trainers = []
                t_sc = time.perf_counter()
                for s_i in range(int(args.slab_seeds)):
                    st = TorchNeuralSlabCTrainer(cfg=scfg, device=args.device, seed=303 + fold * 43 + s_i * 17)
                    st.fit(tr_c_recs, tr_glob, n_epochs=int(args.slab_epochs), batch_size=96, lr=1.5e-3, seed=303 + fold * 43 + s_i * 17, verbose=False)
                    slab_trainers.append(st)
                _atomic_torch_save(
                    {"scheme": scheme, "fold": fold, "tag": args.flow_tag, "models": [st.state_dict_bundle() for st in slab_trainers]},
                    slab_p,
                )
                print(f"[Stage2 {scheme} fold {fold}] Trained {len(slab_trainers)}-seed SlabC in {time.perf_counter()-t_sc:.1f}s", flush=True)

            # 3. Extract Phi_cell for strictly-OOF predicted Top-1 cells
            cpreds = cell_preds_all[scheme]
            fld_tasks = [
                (
                    rid, rec_by_id[rid].image_path,
                    cpreds[rid]["top_k"][0]["va_rc_px"], cpreds[rid]["top_k"][0]["vb_rc_px"],
                    bool(hyps_by_id[rid]["is_low_signal"]),
                )
                for rid in va_ids
            ]
            with ProcessPoolExecutor(max_workers=min(int(args.workers), len(fld_tasks)), mp_context=mp_ctx) as ex:
                fld_by_id = {r[0]: (r[1], r[2], r[3], r[4]) for r in ex.map(_worker_extract_field, fld_tasks, chunksize=16)}

            # 4. Generate 10 pure-neural 3D draws per crystal (6 modes + 4 analytical orbits)
            sample_items = []
            for rid in va_ids:
                prop0 = cpreds[rid]["top_k"][0]
                comp = rec_by_id[rid].composition
                zm = int(prop0["z_mult"])
                phi, pks, _orig, _nf = fld_by_id[rid]
                sample_items.append(
                    {
                        "composition": comp,
                        "a": float(prop0["a"]),
                        "b": float(prop0["b"]),
                        "gamma": float(prop0["gamma_deg"]),
                        "z_mult": zm,
                        "species": expand_species_for_zmult(comp, zm),
                        "phi_cell": phi,
                        "peak_tokens": pks,
                        "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
                    }
                )
            draws_list = flow_trainer.sample_batch_multimode(sample_items, n_col_draws=4, n_ode_steps=28, seed=119 + fold * 13)
            del flow_trainer
            _cleanup_gpu()

            va_glob = np.stack([np.asarray(hyps_by_id[rid]["global_vector"], dtype=np.float32) for rid in va_ids], axis=0)

            def _pred_c_fold(structs: Dict[str, Dict[str, Any]]) -> np.ndarray:
                recs = [
                    {
                        "composition": rec_by_id[rid].composition,
                        **structs[rid],
                        "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
                        "is_edge_on_stripe": bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                    }
                    for rid in va_ids
                ]
                return np.median([st.predict(recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)

            raw_structs = {
                rid: {
                    "a": float(cpreds[rid]["top_k"][0]["a"]),
                    "b": float(cpreds[rid]["top_k"][0]["b"]),
                    "gamma": float(cpreds[rid]["top_k"][0]["gamma_deg"]),
                    "z_mult": int(cpreds[rid]["top_k"][0]["z_mult"]),
                    "species": sample_items[i]["species"],
                    "uv": draws_list[i][0]["uv"],
                    "dz": draws_list[i][0]["dz"],
                }
                for i, rid in enumerate(va_ids)
            }
            c_raw = _pred_c_fold(raw_structs)
            raw_rows, max_disc_raw = _serialize_eval_rows(va_ids, raw_structs, c_raw)
            _write_jsonl(raw_jsonl, raw_rows)

            # 5. Template-free neural-prior-anchored trust-region refinement (prior_weight=None -> 0.75)
            ref_tasks = [
                (
                    rid, rec_by_id[rid].composition, rec_by_id[rid].image_path,
                    float(cpreds[rid]["top_k"][0]["a"]), float(cpreds[rid]["top_k"][0]["b"]),
                    float(cpreds[rid]["top_k"][0]["gamma_deg"]), float(c_raw[i]),
                    int(cpreds[rid]["top_k"][0]["z_mult"]), sample_items[i]["species"],
                    cpreds[rid]["top_k"][0]["va_rc_px"], cpreds[rid]["top_k"][0]["vb_rc_px"],
                    fld_by_id[rid][2], fld_by_id[rid][0], fld_by_id[rid][3],
                    bool(hyps_by_id[rid]["is_low_signal"]), bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                    draws_list[i], 4,
                )
                for i, rid in enumerate(va_ids)
            ]
            with ProcessPoolExecutor(max_workers=min(int(args.workers), len(ref_tasks)), mp_context=mp_ctx) as ex:
                ref_structs = dict(ex.map(_worker_refine_neural_one, ref_tasks, chunksize=8))

            c_ref = _pred_c_fold(ref_structs)
            ref_rows, max_disc_ref = _serialize_eval_rows(va_ids, ref_structs, c_ref)
            _write_jsonl(ref_jsonl, ref_rows)
            del slab_trainers
            _cleanup_gpu()

            # 6. Official pymatgen StructureMatcher fold evaluation
            ev_raw = evaluate_predictions(raw_rows, split="dev_train", fold=fold, fold_scheme=scheme, backend="auto")
            ev_ref = evaluate_predictions(ref_rows, split="dev_train", fold=fold, fold_scheme=scheme, backend="auto")
            _print_eval_line(f"{scheme}/f{fold} RAW", ev_raw)
            _print_eval_line(f"{scheme}/f{fold} REF", ev_ref)

            max_drift = max(
                max(abs(ref_structs[rid]["a"] - raw_structs[rid]["a"]), abs(ref_structs[rid]["b"] - raw_structs[rid]["b"]))
                for rid in va_ids
            )
            f_sum = {
                "scheme": scheme,
                "fold": fold,
                "n_val": len(va_ids),
                "elapsed_s": round(time.perf_counter() - tf0, 2),
                "max_stage3_ab_drift_A": float(max_drift),
                "max_poscar_disc_A": float(max(max_disc_raw, max_disc_ref)),
                "raw_neural_flow": _compact_eval_summary(ev_raw),
                "refined_neural_flow": _compact_eval_summary(ev_ref),
            }
            _atomic_json_dump(f_sum, eval_json)
            per_fold_summaries[f"fold_{fold}"] = f_sum
            scheme_raw_rows.extend(raw_rows)
            scheme_ref_rows.extend(ref_rows)

        # Complete scheme-wide official pymatgen OOF evaluation (all n = 2,766!)
        ev_all_raw = evaluate_predictions(scheme_raw_rows, split="dev_train", fold=None, fold_scheme=scheme, backend="auto")
        ev_all_ref = evaluate_predictions(scheme_ref_rows, split="dev_train", fold=None, fold_scheme=scheme, backend="auto")
        _print_eval_line(f"ALL {scheme} (n={len(scheme_raw_rows)}) RAW", ev_all_raw)
        _print_eval_line(f"ALL {scheme} (n={len(scheme_ref_rows)}) REF", ev_all_ref)
        _write_jsonl(MODEL_OUT_DIR / f"neural_{scheme}_all_{args.flow_tag}_raw.jsonl", scheme_raw_rows)
        _write_jsonl(MODEL_OUT_DIR / f"neural_{scheme}_all_{args.flow_tag}_refined.jsonl", scheme_ref_rows)

        stage2_report["schemes"][scheme] = {
            "n_total": len(scheme_ref_rows),
            "per_fold": per_fold_summaries,
            "all_oof_raw_neural_flow": _compact_eval_summary(ev_all_raw),
            "all_oof_refined_neural_flow": _compact_eval_summary(ev_all_ref),
        }

    stage2_report["elapsed_total_s"] = round(time.perf_counter() - t_s2, 2)
    _atomic_json_dump(stage2_report, MODEL_OUT_DIR / "neural_3d_complete_10fold_oof_eval.json")
    return stage2_report


def run_stage3_freeze_verify_and_submit(
    stage1_report: Dict[str, Any],
    stage2_report: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Stage 3: Pack frozen pure-PyTorch bundle -> Compliance Gate -> Quarantined 352-test archives."""
    t_s3 = time.perf_counter()
    v1_models: List[Dict[str, Any]] = []
    v2_models: List[Dict[str, Any]] = []
    v3_models: List[Dict[str, Any]] = []
    v31_models: List[Dict[str, Any]] = []
    cp3_models: List[Dict[str, Any]] = []
    cp31_models: List[Dict[str, Any]] = []
    blank_v31_models: List[Dict[str, Any]] = []
    blank_models: List[Dict[str, Any]] = []
    flow_models: List[Dict[str, Any]] = []
    slab_models: List[Dict[str, Any]] = []

    frozen_w = stage1_report.get("ensemble_weights_frozen")
    if isinstance(frozen_w, dict):
        pool_mode = str(frozen_w.get("pool_mode", "poe"))
        poe_eps = float(frozen_w.get("poe_eps", 5e-3))
        blank_mode = str(frozen_w.get("blank_mode", "cur"))
        w_v1_f = float(frozen_w.get("w_v1", 0.15))
        w_v2_f = float(frozen_w.get("w_v2", 0.15))
        w_v3_f = float(frozen_w.get("w_v3", 0.25))
        w_v31_f = float(frozen_w.get("w_v31", 0.45))
    else:
        pool_mode = "lin"
        poe_eps = 5e-3
        blank_mode = "cur"
        w_v2_leg = float(stage1_report.get("recommended_w_v2_frozen", 0.65))
        w_v1_f, w_v2_f, w_v3_f, w_v31_f = 1.0 - w_v2_leg, w_v2_leg, 0.0, 0.0

    for scheme in ("rep_folds", "group_folds"):
        for fold in range(5):
            if w_v1_f > 1e-6:
                p_v1 = MODEL_OUT_DIR / f"neural_cell_{scheme}_fold{fold}.pt"
                if p_v1.exists():
                    ck1 = torch.load(p_v1, map_location="cpu", weights_only=False)
                    v1_models.extend(ck1["models"])

            p_v2 = MODEL_OUT_DIR / f"neural_cell_v2_{scheme}_fold{fold}_{args.cell_tag}.pt"
            if p_v2.exists() and (w_v2_f > 1e-6 or blank_mode in ("avg", "v2")):
                ck2 = torch.load(p_v2, map_location="cpu", weights_only=False)
                if w_v2_f > 1e-6:
                    v2_models.extend(ck2["cell_models"])
                if blank_mode in ("avg", "v2"):
                    blank_models.extend(ck2["comp_prior_models"])

            if blank_mode == "blank_v31":
                p_bv31 = MODEL_OUT_DIR / f"neural_blank_v31_{scheme}_fold{fold}_{args.cell_v31_tag}.pt"
                if p_bv31.exists():
                    ckb = torch.load(p_bv31, map_location="cpu", weights_only=False)
                    blank_v31_models.extend(ckb["models"])

            if w_v3_f > 1e-6:
                p_v3 = MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_{args.cell_v3_tag}.pt"
                if p_v3.exists():
                    ck3 = torch.load(p_v3, map_location="cpu", weights_only=False)
                    v3_models.extend(ck3["cell_models"])
                    cp3_models.extend(ck3["comp_prior_models"])

            if w_v31_f > 1e-6:
                p_v31 = MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_{args.cell_v31_tag}.pt"
                if p_v31.exists():
                    ck31 = torch.load(p_v31, map_location="cpu", weights_only=False)
                    v31_models.extend(ck31["cell_models"])
                    cp31_models.extend(ck31["comp_prior_models"])

            p_fl = MODEL_OUT_DIR / f"neural_flow_{scheme}_fold{fold}_{args.flow_tag}.pt"
            if not p_fl.exists():
                p_fl = MODEL_OUT_DIR / f"neural_flow_{scheme}_fold{fold}_n1.pt"
            if p_fl.exists():
                ckf = torch.load(p_fl, map_location="cpu", weights_only=False)
                flow_models.append(ckf["bundle"])

            p_sl = MODEL_OUT_DIR / f"neural_slab_c_{scheme}_fold{fold}_{args.flow_tag}.pt"
            if not p_sl.exists():
                p_sl = MODEL_OUT_DIR / f"neural_slab_c_{scheme}_fold{fold}_n1.pt"
            if p_sl.exists():
                cks = torch.load(p_sl, map_location="cpu", weights_only=False)
                slab_models.extend(cks["models"])

    bundle_payload = {
        "model_name": "CrystalFlowNet-V4-PureNeural",
        "bundle_format": "crystalflownet_v4_pure_neural_pt_gz",
        "ensemble_config": {
            "pool_mode": pool_mode,
            "poe_eps": poe_eps,
            "blank_mode": blank_mode,
            "w_v1": w_v1_f,
            "w_v2": w_v2_f,
            "w_v3": w_v3_f,
            "w_v31": w_v31_f,
            "n_cell_v1": len(v1_models),
            "n_cell_v2": len(v2_models),
            "n_cell_v3": len(v3_models),
            "n_cell_v31": len(v31_models),
            "n_comp_prior_v3": len(cp3_models),
            "n_comp_prior_v31": len(cp31_models),
            "n_blank_v31_comp": len(blank_v31_models),
            "n_blank_comp": len(blank_models),
            "n_flow": len(flow_models),
            "n_slab_c": len(slab_models),
        },
        "cell_v1_models": v1_models,
        "cell_v2_models": v2_models,
        "cell_v3_models": v3_models,
        "cell_v31_models": v31_models,
        "comp_prior_v3_models": cp3_models,
        "comp_prior_v31_models": cp31_models,
        "blank_v31_comp_prior_models": blank_v31_models,
        "blank_comp_prior_models": blank_models,
        "flow_models": flow_models,
        "slab_c_models": slab_models,
    }
    bundle_path = Path(args.bundle_out)
    pack_meta = save_neural_bundle_gz(bundle_payload, bundle_path, compresslevel=6)
    print(
        f"[Stage3] Packed pure-PyTorch bundle {bundle_path.name}: "
        f"{pack_meta['gz_bytes'] / (1 << 20):.2f} MiB (SHA256={pack_meta['sha256'][:16]}...)",
        flush=True,
    )
    del bundle_payload, v1_models, v2_models, v3_models, v31_models, cp3_models, cp31_models, blank_v31_models, blank_models, flow_models, slab_models
    _cleanup_gpu()

    # In-process Pure-Neural Compliance Gate (code + prose + frozen bundle!)
    code_audit = scan_code_and_transitive_imports(
        code_paths=[REPO_ROOT / "src/neural_gen", REPO_ROOT / "scripts/neural_gen"],
        repo_root=REPO_ROOT,
        notes_paths=[REPO_ROOT / "notes/neural_gen"],
        check_prose_hygiene=True,
    )
    bundle_audit = scan_checkpoint_file(bundle_path)
    compliance_ok = (
        bool(code_audit["code_scan_passed"])
        and int(code_audit["prose_hygiene_hits_count"]) == 0
        and bool(bundle_audit["checkpoint_passed"])
    )
    print(
        f"[Stage3 Compliance] code_passed={code_audit['code_scan_passed']} prose_hits={code_audit['prose_hygiene_hits_count']} "
        f"bundle_passed={bundle_audit['checkpoint_passed']} params={bundle_audit.get('total_floating_params', 0)}",
        flush=True,
    )
    if not compliance_ok:
        raise RuntimeError(
            f"Compliance gate FAILED! code={code_audit['code_scan_passed']}, "
            f"prose={code_audit['prose_hygiene_hits_count']}, bundle={bundle_audit}"
        )

    # In-process Quarantined 352-Test Archive Generation
    out_dir = Path(args.submission_dir)
    manifest_p = out_dir / "submission_manifest.json"
    manifest = run_test_submission(
        bundle_path=bundle_path,
        output_dir=out_dir,
        manifest_json=manifest_p,
        device=args.device,
        workers=int(args.workers),
        expected_sha256=pack_meta["sha256"],
    )
    stage3_summary = {
        "pack_meta": pack_meta,
        "compliance_passed": compliance_ok,
        "bundle_floating_params": int(bundle_audit.get("total_floating_params", 0)),
        "code_files_scanned": int(code_audit["total_transitive_python_files_scanned"]),
        "submission_manifest_path": str(manifest_p),
        "submission_n_rows": int(manifest["n_rows"]),
        "elapsed_s": round(time.perf_counter() - t_s3, 2),
    }
    _atomic_json_dump(stage3_summary, MODEL_OUT_DIR / "neural_pipeline_stage3_summary.json")
    return stage3_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-command resumable pure-neural CrystalFlowNet-V4 master pipeline.")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--workers", type=int, default=24)
    # Stage 1 (2D Cell V2-n2e / V3-n3 / V3.1-n3b)
    ap.add_argument("--cell-tag", type=str, default="n2e")
    ap.add_argument("--cell-v3-tag", type=str, default="n3")
    ap.add_argument("--cell-v31-tag", type=str, default="n3b")
    ap.add_argument("--cell-seeds", type=int, default=2)
    ap.add_argument("--cell-epochs", type=int, default=75)
    ap.add_argument("--cell-d-model", type=int, default=128)
    ap.add_argument("--cell-batch-size", type=int, default=96)
    ap.add_argument("--cell-lr", type=float, default=1.6e-3)
    # Stage 2 (10-fold 3D Flow + SlabC)
    ap.add_argument("--flow-tag", type=str, default="n2")
    ap.add_argument("--schemes-3d", type=str, default="rep_folds,group_folds")
    ap.add_argument("--init-epochs", type=int, default=95)
    ap.add_argument("--flow-epochs", type=int, default=180)
    ap.add_argument("--flow-batch-size", type=int, default=64)
    ap.add_argument("--slab-seeds", type=int, default=2)
    ap.add_argument("--slab-epochs", type=int, default=110)
    # Stage 3 (Freeze + Submit)
    ap.add_argument("--bundle-out", type=str, default=str(DEFAULT_BUNDLE_PATH))
    ap.add_argument("--submission-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--skip-stage3", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)

    with open(COND_OUT_DIR / "dev_train_analytical_hyps.pkl", "rb") as f:
        hyps_by_id = pickle.load(f)["by_id"]
    rec_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}

    if args.skip_stage1:
        with open(MODEL_OUT_DIR / "neural_cell_final_10fold_oof_preds.json", "r", encoding="utf-8") as f:
            cell_preds_all = json.load(f)
        with open(MODEL_OUT_DIR / "neural_cell_final_10fold_oof.json", "r", encoding="utf-8") as f:
            stage1_report = json.load(f)
    else:
        npz = np.load(COND_OUT_DIR / "dev_train_spatial_spectral_128_f16.npz", allow_pickle=False)
        img_ids = [str(rid) for rid in npz["ids"]]
        img_arr = npz["image_tensors_f16"]
        img_by_id = {rid: img_arr[i] for i, rid in enumerate(img_ids)}
        del npz, img_arr
        cell_preds_all, stage1_report = run_stage1_10fold_cells(splits, hyps_by_id, img_by_id, rec_by_id, args)
        del img_by_id
        _cleanup_gpu()

    if args.skip_stage2:
        p_s2 = MODEL_OUT_DIR / "neural_3d_complete_10fold_oof_eval.json"
        stage2_report = json.loads(p_s2.read_text(encoding="utf-8")) if p_s2.exists() else {}
    else:
        stage2_report = run_stage2_10fold_3d(splits, hyps_by_id, rec_by_id, cell_preds_all, args)

    if not args.skip_stage3:
        stage3_report = run_stage3_freeze_verify_and_submit(stage1_report, stage2_report, args)
    else:
        stage3_report = {}

    print(
        f"\n[COMPLETE] Pure-Neural CrystalFlowNet-V4 master pipeline finished in {time.perf_counter()-t_all:.1f}s "
        f"(stage3={stage3_report.get('compliance_passed', 'skipped')}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
