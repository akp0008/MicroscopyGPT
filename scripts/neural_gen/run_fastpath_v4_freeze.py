#!/usr/bin/env python3
"""Fast-path pure-neural V4 freeze, joint 10-fold validation, compliance gate, and 7-archive runner.

Executes strictly on CPU while the GPU continues training group_folds 3D checkpoints undisturbed:
  1. Fits 10-fold `BlankCompPriorV3.2` (`TorchBlankCompPriorV32Trainer`, 3 seeds/fold) and evaluates
     the exact component ablation on `rep_folds` (`n = 2,766`) and `group_folds` (`n = 2,766`) under
     both `STRICTLY NESTED OOF` and `FIXED-POLICY OOF`:
       - frozen 4-expert pure-neural PoE (`V1_folded + V2_clustered + V3-n3 + V3.1-n3b`),
       - `+ BlankCompPriorV3.2`,
       - `+ poe_dab_1.0` subpixel cluster displacement pooling (vs `v1_centroid` and `no_dab`),
       - `+ EquivalenceClassInvRenderNet` (`TorchEquivalenceClassInvRenderTrainer`, strictly nested
         inner-4-fold selection over identity no-op + regularized physics-tempered/residual configs,
         promoted into the frozen bundle ONLY if it passes a zero-regression training-only gate across
         both CV schemes).
  2. Reports `rep_folds` (`n = 2,766`) and formula-disjoint `group_folds` (`n = 2,766`) strictly separately,
     and `STRICTLY NESTED OOF` strictly separately from `FIXED-POLICY OOF`, plus updated `n = 2,766`
     `rep_folds` official `pymatgen` 3D `StructureMatcher` OOF (reusing saved `fold0..fold4` proper-`SO(3)`
     `NeuralMultiModeCrystalFlowModel` + `NeuralSlabCNet` checkpoints; re-sampling only the subset whose
     Stage-1 `(a, b, gamma_deg, z_mult)` changed).
  3. Packs pure-PyTorch `/tmp/v4_fastpath_freeze/crystalflownet_v4_neural_bundle.pt.gz` and asserts
     100% PASS on `verify_neural_eligibility.py` (code + prose + frozen `.pt.gz` bundle, `0` violations).
  4. Runs target-free, ID-free 352-test inference (`predict_neural_submission.run_test_submission`) into
     `/tmp/v4_fastpath_freeze/archives/`, asserts `verify_archive_dir(..., scalar_consistency_tol=1e-12)`,
     and ONLY AFTER bundle + 7 archives + SHA256 manifest are frozen on disk, invokes the single post-freeze
     official evaluator once.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import os
import pickle
import subprocess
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
GEN_SCRIPT_DIR = REPO_ROOT / "scripts" / "generative"
for _p in (str(REPO_ROOT), str(SCRIPT_DIR), str(GEN_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predict_neural_submission import (
    _cluster_v2_nongrid_dab,
    _fold_v1_cluster_dab,
    run_test_submission,
    save_neural_bundle_gz,
)
from run_neural_fold0_baseline import (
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
from src.neural_gen.conditioning.stoich_z17_invrender import (
    apply_invrender_rerank_to_clusters,
    compute_crystal_invrender_features,
)
from src.neural_gen.models.blank_comp_prior_v32 import (
    TorchBlankCompPriorV32Trainer,
    combine_blank_v31_and_v32_priors,
    extract_blank_v32_batch,
)
from src.neural_gen.models.invrender_equiv_net import (
    InvRenderEquivConfig,
    TorchEquivalenceClassInvRenderTrainer,
    average_invrender_logits,
    build_dev_train_invrender_targets,
    pack_invrender_batch,
)
from src.neural_gen.models.neural_cell_net_v3 import (
    COMP_PRIOR_V3_DIM,
    cluster_deduplicate_hypotheses,
    cluster_mean_nongrid_probs,
    decode_clustered_cell_proposals,
    fold_raw_probs_onto_clusters,
    pool_cluster_posteriors,
)
from src.neural_gen.models.neural_crystal_flow import TorchNeuralCrystalFlowTrainer
from src.neural_gen.models.neural_slab_c_net import TorchNeuralSlabCTrainer
from src.neural_gen.models.periodic_table import (
    ELEM_FEAT_DIM,
    MAX_UNIQUE_SPECIES,
    Z_MULT_CLASSES,
    encode_composition_tokens_np,
    expand_species_for_zmult,
    parse_reduced_formula,
)
from train_neural_cell_10fold import _evaluate_oof_predictions
from train_neural_cell_v3_10fold import _atomic_json_dump, _atomic_torch_save, _error_quantiles
from verify_generative_archives import verify_archive_dir

MAX_HYPS = 20
_Z_TO_IDX = {1: 0, 2: 1, 4: 2}
DEFAULT_OUT_ROOT = Path("/tmp/v4_fastpath_freeze")
DEFAULT_INVRENDER_CACHE = Path("/tmp/v4_independent_invrender/invrender_cache_2766.pkl")
DEFAULT_POSTFREEZE_EVAL_SCRIPT = Path("/tmp/v4_neural_pkg_prep/run_postfreeze_official_rebuild_eval.py")


def _worker_build_invrender_item(task: Tuple[Any, ...]) -> Tuple[int, Dict[str, Any]]:
    idx, img_path, comp, c_hyps, pm, pzm, p_exps, pz_exps, cached_map = task
    img_u8 = None
    if img_path:
        from PIL import Image
        img_u8 = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
    feat = compute_crystal_invrender_features(
        img_uint8=img_u8,
        composition=comp,
        cluster_hyps=c_hyps,
        p_cell=pm,
        pz_cond=pzm,
        p_experts=p_exps,
        pz_experts=pz_exps,
        k_lat=4,
        max_eq_cands=12,
        eps_poe_base=5e-4,
        cached_inv_map=cached_map,
    )
    return int(idx), feat


def train_and_evaluate_v4_stage1(
    splits: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    rec_by_id: Dict[str, Any],
    inv_cache: Optional[Dict[str, Any]],
    out_root: Path,
    device: str,
    workers: int,
    resume: bool,
    no_invrender: bool = False,
) -> Dict[str, Any]:
    """Fit 10-fold BlankCompPriorV3.2 (+ optional InvRenderNet) and compute exact joint Stage-1 OOF."""
    t0 = time.perf_counter()
    dev_ids = list(splits["dev_train_ids"])
    n = len(dev_ids)

    with open(MODEL_OUT_DIR / "neural_cell_final_10fold_oof.json", "r", encoding="utf-8") as f:
        s1_prev = json.load(f)

    # Precompute composition tokens, global vectors, GT lattice/Z, and exact deduplicated clusters
    compositions = [str(rec_by_id[rid].composition) for rid in dev_ids]
    glob_raw = np.stack([np.asarray(hyps_by_id[rid]["global_vector"], dtype=np.float32) for rid in dev_ids], axis=0)
    elem_z = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.int64)
    elem_feat = np.zeros((n, MAX_UNIQUE_SPECIES, ELEM_FEAT_DIM), dtype=np.float32)
    elem_mask = np.zeros((n, MAX_UNIQUE_SPECIES), dtype=np.bool_)
    gt_abg = np.zeros((n, 3), dtype=np.float32)
    gt_zidx = np.zeros((n,), dtype=np.int64)
    gt_zmult = np.zeros((n,), dtype=np.int64)
    is_low = np.zeros((n,), dtype=np.bool_)
    is_edge = np.zeros((n,), dtype=np.bool_)

    raw_hyps_list: List[List[Dict[str, Any]]] = []
    ng_hyps_list: List[List[Dict[str, Any]]] = []
    cluster_hyps_list: List[List[Dict[str, Any]]] = []
    cluster_ng_members_list: List[List[List[int]]] = []

    for i, rid in enumerate(dev_ids):
        rec = rec_by_id[rid]
        ent = hyps_by_id[rid]
        ez, ef, em = encode_composition_tokens_np(compositions[i])
        elem_z[i], elem_feat[i], elem_mask[i] = ez, ef, em
        gt_abg[i] = [float(rec.a), float(rec.b), float(rec.gamma)]
        n_red = sum(parse_reduced_formula(compositions[i]).values())
        zm = max(int(round(float(rec.num_atoms) / float(max(n_red, 1)))), 1)
        if zm not in _Z_TO_IDX:
            zm = min(_Z_TO_IDX.keys(), key=lambda zc: abs(zc - zm))
        gt_zidx[i] = _Z_TO_IDX[zm]
        gt_zmult[i] = zm
        is_low[i] = bool(ent["is_low_signal"])
        is_edge[i] = bool(ent["is_edge_on_stripe"])

        r_hs = list(ent["hypotheses"][:MAX_HYPS])
        raw_hyps_list.append(r_hs)
        dd = cluster_deduplicate_hypotheses(
            ent["hypotheses"],
            ent["hyp_geom_vectors"],
            ent["hyp_physics_vectors"],
            max_hyps=MAX_HYPS,
        )
        cluster_hyps_list.append(dd["hypotheses"])
        cluster_ng_members_list.append(dd["cluster_ng_members"])
        ng_hyps_list.append([ent["hypotheses"][idx] for idx in dd["ng_raw_idxs"]])

    form_b32, reg_b32, scale_b32 = extract_blank_v32_batch(compositions, glob_raw)
    ckpt_dir = out_root / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mp_ctx = multiprocessing.get_context("spawn")

    inv_cfg_pool: Dict[str, Optional[InvRenderEquivConfig]] = {
        "off": None,
        "temp_r0.24_l5_d16": InvRenderEquivConfig(
            d_hid=16, use_temp_gate=True, weight_decay=6e-2, w_l1_loss=5.0, w_delta_reg=0.24
        ),
        "notemp_r0.30_l5_d16": InvRenderEquivConfig(
            d_hid=16, use_temp_gate=False, weight_decay=6e-2, w_l1_loss=5.0, w_delta_reg=0.30
        ),
    }
    inv_pool_order = ("off", "temp_r0.24_l5_d16", "notemp_r0.30_l5_d16")
    inv_seeds = (11, 23, 37)
    fixed_w = (0.15, 0.15, 0.25, 0.45)

    stage1_report: Dict[str, Any] = {
        "poe_eps": 5e-3,
        "subpx_mode": "poe_dab",
        "blank_mode": "blank_v32",
        "blank_v31_non_mxene_weight": 0.75,
        "schemes": {},
    }
    blank_v32_all_bundles: List[Dict[str, Any]] = []
    invrender_all_bundles: List[Dict[str, Any]] = []
    nested_preds_base_by_scheme: Dict[str, Dict[str, Dict[str, Any]]] = {}
    nested_preds_inv_by_scheme: Dict[str, Dict[str, Dict[str, Any]]] = {}
    chosen_cfgs_global: List[str] = []

    for scheme in ("rep_folds", "group_folds"):
        t_sc = time.perf_counter()
        fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]
        fold_arr = np.array([int(fmap[rid]) for rid in dev_ids], dtype=np.int32)
        nested_w_meta = s1_prev["schemes"][scheme]["nested_poe_weights_by_fold"]

        # Load exact saved 4-expert raw OOF caches + BlankV3.1 OOF
        p1_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz1_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        dab1_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        p2_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz2_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        dab2_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        p3_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz3_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        dab3_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        p31_cl = np.zeros((n, MAX_HYPS), dtype=np.float64)
        pz31_cl = np.zeros((n, MAX_HYPS, 3), dtype=np.float64)
        dab31_cl = np.zeros((n, MAX_HYPS, 2), dtype=np.float64)
        cp_blank_v31 = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)

        for fold in range(5):
            zb = np.load(MODEL_OUT_DIR / f"neural_blank_v31_{scheme}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
            cp_blank_v31[zb["va_idx"]] = zb["comp_prior_blank"]

            z1 = np.load(MODEL_OUT_DIR / f"neural_cell_v1_{scheme}_fold{fold}_n1_full20_oof.npz", allow_pickle=False)
            for li, gi in enumerate(z1["va_idx"]):
                i = int(gi)
                c_hyps = cluster_hyps_list[i]
                if not c_hyps:
                    continue
                pc, pzc = fold_raw_probs_onto_clusters(z1["cand_probs"][li], z1["zmult_cond_probs"][li], raw_hyps_list[i], c_hyps)
                nc = len(c_hyps)
                p1_cl[i, :nc] = pc
                pz1_cl[i, :nc] = pzc
                dab1_cl[i, :nc] = _fold_v1_cluster_dab(z1["cand_probs"][li], raw_hyps_list[i], c_hyps)

            z2 = np.load(MODEL_OUT_DIR / f"neural_cell_v2_{scheme}_fold{fold}_n2e_raw_oof.npz", allow_pickle=False)
            for li, gi in enumerate(z2["va_idx"]):
                i = int(gi)
                members = cluster_ng_members_list[i]
                if not members:
                    continue
                pc, pzc = cluster_mean_nongrid_probs(z2["cand_probs"][li], z2["zmult_cond_probs"][li], members)
                nc = len(members)
                p2_cl[i, :nc] = pc
                pz2_cl[i, :nc] = pzc
                dab2_cl[i, :nc] = _cluster_v2_nongrid_dab(
                    z2["cand_probs"][li], z2["delta_ab"][li], ng_hyps_list[i], cluster_hyps_list[i], members
                )

            z3 = np.load(MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_n3_raw_oof.npz", allow_pickle=False)
            p3_cl[z3["va_idx"]] = z3["cand_probs"]
            pz3_cl[z3["va_idx"]] = z3["zmult_cond_probs"]
            dab3_cl[z3["va_idx"]] = z3["delta_ab"]

            z31 = np.load(MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_n3b_raw_oof.npz", allow_pickle=False)
            p31_cl[z31["va_idx"]] = z31["cand_probs"]
            pz31_cl[z31["va_idx"]] = z31["zmult_cond_probs"]
            dab31_cl[z31["va_idx"]] = z31["delta_ab"]

        # Step 1a: Fit/load 5-fold pure-PyTorch BlankCompPriorV3.2 (3 seeds/fold)
        cp_blank_v32_raw = np.zeros((n, COMP_PRIOR_V3_DIM), dtype=np.float32)
        for fold in range(5):
            tr_idx = np.where(fold_arr != fold)[0]
            va_idx = np.where(fold_arr == fold)[0]
            ck_b32 = ckpt_dir / f"neural_blank_v32_{scheme}_fold{fold}_n3b.pt"
            ca_b32 = ckpt_dir / f"neural_blank_v32_{scheme}_fold{fold}_n3b_oof.npz"
            if resume and ck_b32.exists() and ca_b32.exists():
                ck = torch.load(ck_b32, map_location="cpu", weights_only=False)
                blank_v32_all_bundles.extend(ck["models"])
                cp_blank_v32_raw[va_idx] = np.load(ca_b32, allow_pickle=False)["comp_prior_blank_v32"]
                continue

            models_f = []
            preds_f = []
            for s_i in range(3):
                s_val = 900 + fold * 41 + s_i * 17
                tr_b = TorchBlankCompPriorV32Trainer(d_model=128, device=device, seed=s_val)
                tr_b.fit_tensors(
                    elem_z[tr_idx], elem_feat[tr_idx], elem_mask[tr_idx],
                    form_b32[tr_idx], reg_b32[tr_idx], scale_b32[tr_idx],
                    gt_abg[tr_idx], gt_zidx[tr_idx],
                    n_epochs=95, batch_size=128, lr=2.5e-3, blank_sample_weight=2.5, seed=s_val,
                )
                preds_f.append(
                    tr_b.predict_tensors(
                        elem_z[va_idx], elem_feat[va_idx], elem_mask[va_idx],
                        form_b32[va_idx], reg_b32[va_idx], scale_b32[va_idx],
                    )
                )
                models_f.append(tr_b.state_dict_bundle())
            va_b32 = np.mean(preds_f, axis=0).astype(np.float32)
            _atomic_torch_save({"scheme": scheme, "fold": fold, "models": models_f}, ck_b32)
            np.savez_compressed(ca_b32, va_idx=va_idx, comp_prior_blank_v32=va_b32)
            blank_v32_all_bundles.extend(models_f)
            cp_blank_v32_raw[va_idx] = va_b32

        cp_blank_combined = combine_blank_v31_and_v32_priors(
            cp_blank_v31, cp_blank_v32_raw, compositions, v31_non_mxene_weight=0.75
        )
        bl_idxs = [i for i in range(n) if bool(is_low[i])]
        bl_ae = sum(
            abs(
                round(
                    0.5 * (float(cp_blank_combined[i, 0]) + float(cp_blank_combined[i, 1]))
                    if float(cp_blank_combined[i, 3]) < 0.35
                    else float(cp_blank_combined[i, 0]),
                    2,
                )
                - float(gt_abg[i, 0])
            )
            for i in bl_idxs
        )
        print(f"[Stage1 {scheme:11s}] BlankCompPriorV3.2 combined n={len(bl_idxs)} sumAE={bl_ae:.2f}A", flush=True)

        # Evaluate BOTH STRICTLY NESTED OOF and FIXED-POLICY OOF separately
        scheme_out: Dict[str, Any] = {
            "blank_v32_combined_sum_ae_A": round(float(bl_ae), 3),
        }

        for policy_name in ("strictly_nested_oof", "fixed_policy_oof"):
            # Build base PoE posteriors & dab_poe for this policy
            base_p_list: List[np.ndarray] = []
            base_pz_list: List[np.ndarray] = []
            dab_poe_list: List[np.ndarray] = []
            dab_v1_list: List[np.ndarray] = []

            for i in range(n):
                nc = len(cluster_hyps_list[i])
                if policy_name == "fixed_policy_oof":
                    wt = fixed_w
                else:
                    fw = nested_w_meta[f"fold_{fold_arr[i]}"]
                    wt = (float(fw["w_v1"]), float(fw["w_v2"]), float(fw["w_v3"]), float(fw["w_v31"]))
                if nc > 0:
                    pm, pzm = pool_cluster_posteriors(
                        [p1_cl[i, :nc], p2_cl[i, :nc], p3_cl[i, :nc], p31_cl[i, :nc]],
                        [pz1_cl[i, :nc], pz2_cl[i, :nc], pz3_cl[i, :nc], pz31_cl[i, :nc]],
                        wt,
                        mode="poe",
                        eps=5e-3,
                    )
                    dab_p = (
                        wt[0] * dab1_cl[i, :nc]
                        + wt[1] * dab2_cl[i, :nc]
                        + wt[2] * dab3_cl[i, :nc]
                        + wt[3] * dab31_cl[i, :nc]
                    )
                    dab_v1 = dab1_cl[i, :nc]
                else:
                    pm = np.zeros((0,), dtype=np.float64)
                    pzm = np.zeros((0, 3), dtype=np.float64)
                    dab_p = np.zeros((0, 2), dtype=np.float64)
                    dab_v1 = np.zeros((0, 2), dtype=np.float64)
                base_p_list.append(pm)
                base_pz_list.append(pzm)
                dab_poe_list.append(dab_p)
                dab_v1_list.append(dab_v1)

            # Helper to decode predictions for any (p_list, pz_list, cp_arr, subpx_tag)
            def _decode_all(
                p_src: Sequence[np.ndarray],
                pz_src: Sequence[np.ndarray],
                cp_src: np.ndarray,
                subpx_tag: str,
            ) -> Dict[str, Dict[str, Any]]:
                out_p: Dict[str, Dict[str, Any]] = {}
                for i, rid in enumerate(dev_ids):
                    if subpx_tag == "poe_dab":
                        dab_u, use_d = dab_poe_list[i], True
                    elif subpx_tag == "v1_centroid":
                        dab_u, use_d = dab_v1_list[i], True
                    else:
                        dab_u, use_d = np.zeros((len(cluster_hyps_list[i]), 2), dtype=np.float64), False
                    out_p[rid] = decode_clustered_cell_proposals(
                        p_src[i],
                        pz_src[i],
                        dab_u,
                        cluster_hyps_list[i],
                        cp_src[i],
                        is_low_signal=bool(is_low[i]),
                        is_edge_on_stripe=bool(is_edge[i]),
                        top_k=5,
                        use_delta_ab=use_d,
                        snap_0p01=True,
                    )
                return out_p

            # Exact clean ablation BEFORE InvRenderNet
            preds_v31_base = _decode_all(base_p_list, base_pz_list, cp_blank_v31, "none")
            preds_b32_nodab = _decode_all(base_p_list, base_pz_list, cp_blank_combined, "none")
            preds_b32_v1c = _decode_all(base_p_list, base_pz_list, cp_blank_combined, "v1_centroid")
            preds_b32_poedab = _decode_all(base_p_list, base_pz_list, cp_blank_combined, "poe_dab")

            ev_v31_base = _evaluate_oof_predictions(preds_v31_base, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            ev_b32_nodab = _evaluate_oof_predictions(preds_b32_nodab, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            ev_b32_v1c = _evaluate_oof_predictions(preds_b32_v1c, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            ev_b32_poedab = _evaluate_oof_predictions(preds_b32_poedab, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            ev_b32_poedab["quantiles"] = _error_quantiles(preds_b32_poedab, dev_ids, rec_by_id)

            print(
                f"==> [V4 CORE  {scheme:11s} | {policy_name:19s}] "
                f"v31={ev_v31_base['a_mae']:.6f}A -> +BlankV3.2={ev_b32_nodab['a_mae']:.6f}A -> "
                f"+v1_cent={ev_b32_v1c['a_mae']:.6f}A -> +poe_dab={ev_b32_poedab['a_mae']:.6f}A "
                f"[{ev_b32_poedab['a_mae_4dp']:.4f}] b={ev_b32_poedab['b_mae']:.5f}A "
                f"g={ev_b32_poedab['gamma_mae']:.4f} Z={ev_b32_poedab['zmult_exact_rate']:.4f} "
                f"(Z4={ev_b32_poedab['zmult_4_exact']})",
                flush=True,
            )

            if no_invrender:
                scheme_out[policy_name] = {
                    "invrender_cfg_by_fold": {f"fold_{f}": "off" for f in range(5)},
                    "ablation_v31_baseline_top1": ev_v31_base,
                    "ablation_blank_v32_only_top1": ev_b32_nodab,
                    "ablation_blank_v32_v1_centroid_top1": ev_b32_v1c,
                    "core_v4_blank_v32_poe_dab_top1": ev_b32_poedab,
                }
                if policy_name == "strictly_nested_oof":
                    nested_preds_base_by_scheme[scheme] = preds_b32_poedab
                    nested_preds_inv_by_scheme[scheme] = preds_b32_poedab
                    chosen_cfgs_global.extend(["off"] * 5)
                continue

            # Build InvRender feature items for all non-blank crystals (reusing cached 2,748 renders!)
            inv_tasks = []
            nonblank_idxs = []
            inv_cache_map = inv_cache or {}
            for i, rid in enumerate(dev_ids):
                nc = len(cluster_hyps_list[i])
                if bool(is_low[i]) or nc == 0:
                    continue
                nonblank_idxs.append(i)
                inv_tasks.append((
                    i,
                    str(rec_by_id[rid].image_path),
                    compositions[i],
                    cluster_hyps_list[i],
                    base_p_list[i],
                    base_pz_list[i],
                    [p1_cl[i, :nc], p2_cl[i, :nc], p3_cl[i, :nc], p31_cl[i, :nc]],
                    [pz1_cl[i, :nc], pz2_cl[i, :nc], pz3_cl[i, :nc], pz31_cl[i, :nc]],
                    inv_cache_map.get(rid),
                ))

            with ProcessPoolExecutor(max_workers=min(workers, 8), mp_context=mp_ctx) as ex:
                inv_feat_map = dict(ex.map(_worker_build_invrender_item, inv_tasks, chunksize=64))

            inv_items = [inv_feat_map[i] for i in nonblank_idxs]
            inv_batch = pack_invrender_batch(inv_items, use_aux_feats=True)
            nb_idx_arr = np.array(nonblank_idxs, dtype=np.int64)
            inv_tgts = build_dev_train_invrender_targets(
                inv_items,
                gt_abg[nb_idx_arr, 0],
                gt_abg[nb_idx_arr, 1],
                gt_abg[nb_idx_arr, 2],
                gt_zmult[nb_idx_arr],
                lat_err_tol=0.15,
            )
            nb_folds = fold_arr[nb_idx_arr]

            # Fit 5-fold EquivalenceClassInvRenderNet with identity no-op ("off") in inner-CV grid
            reranked_p_list = [p.copy() for p in base_p_list]
            reranked_pz_list = [pz.copy() for pz in base_pz_list]
            chosen_cfg_by_fold: Dict[str, str] = {}

            for fold in range(5):
                tr_m = np.where(nb_folds != fold)[0]
                va_m = np.where(nb_folds == fold)[0]

                if policy_name == "strictly_nested_oof":
                    inner_folds = sorted(int(f) for f in set(nb_folds[tr_m].tolist()))
                    cfg_scores: Dict[str, float] = {}
                    # Exact inner baseline score ("off" = identity no-op)
                    off_ae = [
                        abs(float(preds_b32_poedab[dev_ids[int(nb_idx_arr[nb_pos])]]["top_k"][0]["a"]) - float(gt_abg[int(nb_idx_arr[nb_pos]), 0]))
                        for nb_pos in tr_m
                    ]
                    cfg_scores["off"] = float(np.mean(off_ae))
                    for cname in inv_pool_order:
                        cfg_in = inv_cfg_pool[cname]
                        if cfg_in is None:
                            continue
                        in_ae = []
                        for inf in inner_folds:
                            itr = tr_m[nb_folds[tr_m] != inf]
                            iva = tr_m[nb_folds[tr_m] == inf]
                            tr_in = TorchEquivalenceClassInvRenderTrainer(cfg=cfg_in, device=device, seed=11 + fold * 13 + inf)
                            tr_in.fit(
                                inv_batch["X"][itr], inv_batch["X_health"][itr], inv_batch["mask"][itr],
                                inv_batch["base_log_poe"][itr], inv_tgts["target_k"][itr],
                                inv_tgts["a_errs"][itr], inv_tgts["valid_mask"][itr],
                            )
                            pr_in = tr_in.predict(
                                inv_batch["X"][iva], inv_batch["X_health"][iva],
                                inv_batch["mask"][iva], inv_batch["base_log_poe"][iva],
                            )["probs"]
                            for lk, nb_pos in enumerate(iva):
                                gi = int(nb_idx_arr[nb_pos])
                                it = inv_items[int(nb_pos)]
                                k_i = int(it["K"])
                                if k_i <= 0:
                                    continue
                                pm_n, pzm_n = apply_invrender_rerank_to_clusters(
                                    cluster_hyps_list[gi], base_p_list[gi], base_pz_list[gi],
                                    it["entries"], pr_in[lk, :k_i],
                                )
                                dec_in = decode_clustered_cell_proposals(
                                    pm_n, pzm_n, dab_poe_list[gi], cluster_hyps_list[gi], cp_blank_combined[gi],
                                    is_low_signal=False, is_edge_on_stripe=bool(is_edge[gi]),
                                    top_k=1, use_delta_ab=True, snap_0p01=True,
                                )
                                in_ae.append(abs(float(dec_in["top_k"][0]["a"]) - float(gt_abg[gi, 0])))
                        cfg_scores[cname] = float(np.mean(in_ae))
                    # Require strict improvement over "off" to prefer active InvRenderNet over identity
                    best_cname = min(
                        inv_pool_order,
                        key=lambda cn: (round(cfg_scores[cn], 7), 0 if cn == "off" else 1),
                    )
                else:
                    best_cname = "temp_r0.24_l5_d16"

                chosen_cfg_by_fold[f"fold_{fold}"] = best_cname
                cfg_out = inv_cfg_pool[best_cname]

                if cfg_out is not None:
                    fold_logits = []
                    fold_bundles = []
                    for sd in inv_seeds:
                        tr_out = TorchEquivalenceClassInvRenderTrainer(cfg=cfg_out, device=device, seed=int(sd) + fold * 100)
                        tr_out.fit(
                            inv_batch["X"][tr_m], inv_batch["X_health"][tr_m], inv_batch["mask"][tr_m],
                            inv_batch["base_log_poe"][tr_m], inv_tgts["target_k"][tr_m],
                            inv_tgts["a_errs"][tr_m], inv_tgts["valid_mask"][tr_m],
                        )
                        pr_out = tr_out.predict(
                            inv_batch["X"][va_m], inv_batch["X_health"][va_m],
                            inv_batch["mask"][va_m], inv_batch["base_log_poe"][va_m],
                        )["logits"]
                        fold_logits.append(pr_out)
                        fold_bundles.append(tr_out.state_dict_bundle())

                    probs_va, _ = average_invrender_logits(fold_logits, inv_batch["mask"][va_m])
                    for lk, nb_pos in enumerate(va_m):
                        gi = int(nb_idx_arr[nb_pos])
                        it = inv_items[int(nb_pos)]
                        k_i = int(it["K"])
                        if k_i <= 0:
                            continue
                        pm_n, pzm_n = apply_invrender_rerank_to_clusters(
                            cluster_hyps_list[gi], base_p_list[gi], base_pz_list[gi],
                            it["entries"], probs_va[lk, :k_i],
                        )
                        reranked_p_list[gi] = pm_n
                        reranked_pz_list[gi] = pzm_n

                    if policy_name == "strictly_nested_oof":
                        _atomic_torch_save(
                            {"scheme": scheme, "fold": fold, "cfg_name": best_cname, "models": fold_bundles},
                            ckpt_dir / f"neural_invrender_{scheme}_fold{fold}_m5.pt",
                        )
                        invrender_all_bundles.extend(fold_bundles)

                if policy_name == "strictly_nested_oof":
                    chosen_cfgs_global.append(best_cname)

            preds_inv_poedab = _decode_all(reranked_p_list, reranked_pz_list, cp_blank_combined, "poe_dab")
            preds_inv_v1c = _decode_all(reranked_p_list, reranked_pz_list, cp_blank_combined, "v1_centroid")
            preds_inv_nodab = _decode_all(reranked_p_list, reranked_pz_list, cp_blank_combined, "none")

            ev_inv_poedab = _evaluate_oof_predictions(preds_inv_poedab, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            ev_inv_poedab["quantiles"] = _error_quantiles(preds_inv_poedab, dev_ids, rec_by_id)
            ev_inv_v1c = _evaluate_oof_predictions(preds_inv_v1c, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")
            ev_inv_nodab = _evaluate_oof_predictions(preds_inv_nodab, dev_ids, rec_by_id, hyps_by_id, fmap, "top1")

            scheme_out[policy_name] = {
                "invrender_cfg_by_fold": chosen_cfg_by_fold,
                "ablation_v31_baseline_top1": ev_v31_base,
                "ablation_blank_v32_only_top1": ev_b32_nodab,
                "ablation_blank_v32_v1_centroid_top1": ev_b32_v1c,
                "core_v4_blank_v32_poe_dab_top1": ev_b32_poedab,
                "plus_invrender_poe_dab_top1": ev_inv_poedab,
                "plus_invrender_v1_centroid_top1": ev_inv_v1c,
                "plus_invrender_no_dab_top1": ev_inv_nodab,
            }
            if policy_name == "strictly_nested_oof":
                nested_preds_base_by_scheme[scheme] = preds_b32_poedab
                nested_preds_inv_by_scheme[scheme] = preds_inv_poedab

            print(
                f"==> [V4 +INV  {scheme:11s} | {policy_name:19s}] "
                f"poe_dab: a={ev_inv_poedab['a_mae']:.6f}A [{ev_inv_poedab['a_mae_4dp']:.4f}] "
                f"b={ev_inv_poedab['b_mae']:.5f}A g={ev_inv_poedab['gamma_mae']:.4f} "
                f"Z={ev_inv_poedab['zmult_exact_rate']:.4f} (Z4={ev_inv_poedab['zmult_4_exact']}) | "
                f"delta_vs_core={ev_inv_poedab['a_mae'] - ev_b32_poedab['a_mae']:+.6f}A | "
                f"cfg={chosen_cfg_by_fold}",
                flush=True,
            )

        scheme_out["elapsed_s"] = round(time.perf_counter() - t_sc, 2)
        stage1_report["schemes"][scheme] = scheme_out

    # Hard training-only promotion gate for InvRenderNet:
    # Promote ONLY if enabled and it achieves >= -3e-5 A improvement on at least one CV scheme
    # with ZERO regression (> +1e-5 A) across BOTH rep_folds & group_folds (nested & fixed)
    # and non-degrading Z_mult exact accuracy.
    inv_deltas: Dict[str, float] = {}
    inv_z_deltas: Dict[str, float] = {}
    if not no_invrender:
        for sc in ("rep_folds", "group_folds"):
            for pol in ("strictly_nested_oof", "fixed_policy_oof"):
                c_ev = stage1_report["schemes"][sc][pol]["core_v4_blank_v32_poe_dab_top1"]
                i_ev = stage1_report["schemes"][sc][pol]["plus_invrender_poe_dab_top1"]
                key = f"{sc}_{pol}"
                inv_deltas[key] = round(float(i_ev["a_mae"]) - float(c_ev["a_mae"]), 7)
                inv_z_deltas[key] = round(float(i_ev["zmult_exact_rate"]) - float(c_ev["zmult_exact_rate"]), 7)

    promote_invrender = (
        (not no_invrender)
        and len(invrender_all_bundles) > 0
        and all(d <= 1e-5 for d in inv_deltas.values())
        and min(inv_deltas.values()) <= -3e-5
        and all(dz >= -1e-6 for dz in inv_z_deltas.values())
    )
    selected_preds = nested_preds_inv_by_scheme if promote_invrender else nested_preds_base_by_scheme
    selected_inv_bundles = invrender_all_bundles if promote_invrender else []
    selected_label = "v4_core_plus_invrender" if promote_invrender else "v4_core_blank_v32_poe_dab"

    for sc in ("rep_folds", "group_folds"):
        for pol in ("strictly_nested_oof", "fixed_policy_oof"):
            src_key = "plus_invrender_poe_dab_top1" if promote_invrender else "core_v4_blank_v32_poe_dab_top1"
            stage1_report["schemes"][sc][pol]["frozen_selected_top1"] = stage1_report["schemes"][sc][pol][src_key]

    stage1_report["invrender_promotion_gate"] = {
        "promoted": bool(promote_invrender),
        "selected_config": selected_label,
        "a_mae_deltas_inv_minus_core": inv_deltas,
        "zmult_deltas_inv_minus_core": inv_z_deltas,
        "nested_chosen_cfgs": chosen_cfgs_global,
        "n_invrender_models_frozen": len(selected_inv_bundles),
    }
    print(
        f"[Stage1 Promotion Gate] selected={selected_label} promote_invrender={promote_invrender} "
        f"a_deltas={inv_deltas} z_deltas={inv_z_deltas}",
        flush=True,
    )

    stage1_report["elapsed_total_s"] = round(time.perf_counter() - t0, 2)
    _atomic_json_dump(selected_preds, out_root / "v4_stage1_nested_oof_preds.json")

    return {
        "stage1_report": stage1_report,
        "nested_preds_by_scheme": selected_preds,
        "blank_v32_models": blank_v32_all_bundles,
        "invrender_models": selected_inv_bundles,
        "prev_frozen_w": dict(s1_prev.get("ensemble_weights_frozen") or {}),
    }


def evaluate_updated_scheme_3d(
    splits: Dict[str, Any],
    hyps_by_id: Dict[str, Dict[str, Any]],
    rec_by_id: Dict[str, Any],
    new_scheme_preds: Dict[str, Dict[str, Any]],
    out_root: Path,
    device: str,
    workers: int,
    scheme: str = "rep_folds",
) -> Dict[str, Any]:
    """Update full `n = 2,766` 3D OOF for `scheme` reusing saved `fold0..fold4` Flow & SlabC `.pt` weights."""
    t0 = time.perf_counter()
    dev_ids = list(splits["dev_train_ids"])
    fmap = splits["id_to_rep_fold" if scheme == "rep_folds" else "id_to_group_fold"]

    with open(MODEL_OUT_DIR / "neural_cell_final_10fold_oof_preds.json", "r", encoding="utf-8") as f:
        old_scheme_preds = json.load(f)[scheme]

    old_raw_p = MODEL_OUT_DIR / f"neural_{scheme}_all_n2_raw.jsonl"
    old_ref_p = MODEL_OUT_DIR / f"neural_{scheme}_all_n2_refined.jsonl"
    old_raw_by_id: Dict[str, Dict[str, Any]] = {}
    old_ref_by_id: Dict[str, Dict[str, Any]] = {}
    if old_raw_p.exists() and old_ref_p.exists():
        with open(old_raw_p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    row = json.loads(ln)
                    old_raw_by_id[str(row["id"])] = row
        with open(old_ref_p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    row = json.loads(ln)
                    old_ref_by_id[str(row["id"])] = row

    # Identify exact subset whose Stage-1 Top-1 cell changed
    changed_by_fold: Dict[int, List[str]] = {f: [] for f in range(5)}
    for rid in dev_ids:
        np0 = new_scheme_preds[rid]["top_k"][0]
        op0 = old_scheme_preds[rid]["top_k"][0]
        same = (
            rid in old_raw_by_id
            and rid in old_ref_by_id
            and abs(float(np0["a"]) - float(op0["a"])) < 1e-6
            and abs(float(np0["b"]) - float(op0["b"])) < 1e-6
            and abs(float(np0["gamma_deg"]) - float(op0["gamma_deg"])) < 1e-6
            and int(np0["z_mult"]) == int(op0["z_mult"])
        )
        if not same:
            changed_by_fold[int(fmap[rid])].append(rid)

    n_changed = sum(len(v) for v in changed_by_fold.values())
    print(f"[Stage2 3D Update] Re-sampling {n_changed}/{len(dev_ids)} changed {scheme} crystals across fold0..fold4 ...", flush=True)

    new_raw_by_id = dict(old_raw_by_id)
    new_ref_by_id = dict(old_ref_by_id)
    mp_ctx = multiprocessing.get_context("spawn")

    for fold in range(5):
        c_ids = changed_by_fold[fold]
        if not c_ids:
            continue
        ck_f = torch.load(MODEL_OUT_DIR / f"neural_flow_{scheme}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)
        flow_trainer = TorchNeuralCrystalFlowTrainer.from_state_dict_bundle(ck_f["bundle"], device=device)
        ck_s = torch.load(MODEL_OUT_DIR / f"neural_slab_c_{scheme}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)
        slab_trainers = [TorchNeuralSlabCTrainer.from_state_dict_bundle(b, device=device) for b in ck_s["models"]]

        fld_tasks = [
            (
                rid,
                rec_by_id[rid].image_path,
                new_scheme_preds[rid]["top_k"][0]["va_rc_px"],
                new_scheme_preds[rid]["top_k"][0]["vb_rc_px"],
                bool(hyps_by_id[rid]["is_low_signal"]),
            )
            for rid in c_ids
        ]
        with ProcessPoolExecutor(max_workers=min(workers, len(fld_tasks)), mp_context=mp_ctx) as ex:
            fld_by_id = {r[0]: (r[1], r[2], r[3], r[4]) for r in ex.map(_worker_extract_field, fld_tasks, chunksize=4)}

        sample_items = []
        for rid in c_ids:
            prop0 = new_scheme_preds[rid]["top_k"][0]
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
        va_glob = np.stack([np.asarray(hyps_by_id[rid]["global_vector"], dtype=np.float32) for rid in c_ids], axis=0)

        def _pred_c(structs: Dict[str, Dict[str, Any]]) -> np.ndarray:
            recs = [
                {
                    "composition": rec_by_id[rid].composition,
                    **structs[rid],
                    "is_low_signal": bool(hyps_by_id[rid]["is_low_signal"]),
                    "is_edge_on_stripe": bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                }
                for rid in c_ids
            ]
            return np.median([st.predict(recs, va_glob, snap_0p01=False) for st in slab_trainers], axis=0)

        raw_structs = {
            rid: {
                "a": float(new_scheme_preds[rid]["top_k"][0]["a"]),
                "b": float(new_scheme_preds[rid]["top_k"][0]["b"]),
                "gamma": float(new_scheme_preds[rid]["top_k"][0]["gamma_deg"]),
                "z_mult": int(new_scheme_preds[rid]["top_k"][0]["z_mult"]),
                "species": sample_items[i]["species"],
                "uv": draws_list[i][0]["uv"],
                "dz": draws_list[i][0]["dz"],
            }
            for i, rid in enumerate(c_ids)
        }
        c_raw = _pred_c(raw_structs)
        raw_rows, _ = _serialize_eval_rows(c_ids, raw_structs, c_raw)

        ref_tasks = [
            (
                rid, rec_by_id[rid].composition, rec_by_id[rid].image_path,
                float(new_scheme_preds[rid]["top_k"][0]["a"]), float(new_scheme_preds[rid]["top_k"][0]["b"]),
                float(new_scheme_preds[rid]["top_k"][0]["gamma_deg"]), float(c_raw[i]),
                int(new_scheme_preds[rid]["top_k"][0]["z_mult"]), sample_items[i]["species"],
                new_scheme_preds[rid]["top_k"][0]["va_rc_px"], new_scheme_preds[rid]["top_k"][0]["vb_rc_px"],
                fld_by_id[rid][2], fld_by_id[rid][0], fld_by_id[rid][3],
                bool(hyps_by_id[rid]["is_low_signal"]), bool(hyps_by_id[rid]["is_edge_on_stripe"]),
                draws_list[i], 4,
            )
            for i, rid in enumerate(c_ids)
        ]
        with ProcessPoolExecutor(max_workers=min(workers, len(ref_tasks)), mp_context=mp_ctx) as ex:
            ref_structs = dict(ex.map(_worker_refine_neural_one, ref_tasks, chunksize=4))
        c_ref = _pred_c(ref_structs)
        ref_rows, _ = _serialize_eval_rows(c_ids, ref_structs, c_ref)

        for r_row in raw_rows:
            new_raw_by_id[str(r_row["id"])] = r_row
        for r_row in ref_rows:
            new_ref_by_id[str(r_row["id"])] = r_row
        del flow_trainer, slab_trainers
        gc.collect()

    all_raw_rows = [new_raw_by_id[rid] for rid in dev_ids]
    all_ref_rows = [new_ref_by_id[rid] for rid in dev_ids]
    _write_jsonl(out_root / f"v4_{scheme}_all_raw.jsonl", all_raw_rows)
    _write_jsonl(out_root / f"v4_{scheme}_all_refined.jsonl", all_ref_rows)

    ev_raw = evaluate_predictions(all_raw_rows, split="dev_train", fold=None, fold_scheme=scheme, backend="auto")
    ev_ref = evaluate_predictions(all_ref_rows, split="dev_train", fold=None, fold_scheme=scheme, backend="auto")
    _print_eval_line(f"V4 ALL {scheme} (n=2766) RAW", ev_raw)
    _print_eval_line(f"V4 ALL {scheme} (n=2766) REF", ev_ref)
    return {
        "n_total": len(dev_ids),
        "n_changed_resampled": int(n_changed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_oof_raw_neural_flow": _compact_eval_summary(ev_raw),
        "all_oof_refined_neural_flow": _compact_eval_summary(ev_ref),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast-path V4 pure-neural freeze, validation, compliance, and 7-archive runner.")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--out-root", type=str, default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--invrender-cache", type=str, default=str(DEFAULT_INVRENDER_CACHE))
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-invrender", action="store_true", help="Skip InvRenderNet and freeze clean 4-Expert PoE + BlankCompPriorV3.2 + poe_dab_1.0 directly.")
    ap.add_argument("--skip-postfreeze-eval", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if args.device == "cpu":
        torch.set_num_threads(max(1, int(args.torch_threads)))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    with open(COND_OUT_DIR / "dev_train_analytical_hyps.pkl", "rb") as f:
        hyps_by_id = pickle.load(f)["by_id"]
    rec_by_id = {r.id: r for r in load_train_records(as_numpy=False) if r.id in dev_set}
    inv_cache: Optional[Dict[str, Any]] = None
    if not args.no_invrender:
        with open(args.invrender_cache, "rb") as f:
            inv_cache = pickle.load(f)

    # 1. Fit/load 10-fold BlankV3.2 (+ optional InvRenderNet) and compute joint 10-fold OOF
    s1_res = train_and_evaluate_v4_stage1(
        splits=splits,
        hyps_by_id=hyps_by_id,
        rec_by_id=rec_by_id,
        inv_cache=inv_cache,
        out_root=out_root,
        device=args.device,
        workers=int(args.workers),
        resume=bool(args.resume),
        no_invrender=bool(args.no_invrender),
    )

    # 2. Compute updated n=2,766 rep_folds (+ group_folds if all 5 group_folds 3D ckpts & jsonls exist) 3D OOF
    s2_rep_3d = evaluate_updated_scheme_3d(
        splits=splits,
        hyps_by_id=hyps_by_id,
        rec_by_id=rec_by_id,
        new_scheme_preds=s1_res["nested_preds_by_scheme"]["rep_folds"],
        out_root=out_root,
        device=args.device,
        workers=int(args.workers),
        scheme="rep_folds",
    )
    has_all_group_3d = all(
        (MODEL_OUT_DIR / f"neural_flow_group_folds_fold{f}_n2.pt").exists()
        and (MODEL_OUT_DIR / f"neural_slab_c_group_folds_fold{f}_n2.pt").exists()
        for f in range(5)
    )
    has_group_jsonl = (
        (MODEL_OUT_DIR / "neural_group_folds_all_n2_raw.jsonl").exists()
        and (MODEL_OUT_DIR / "neural_group_folds_all_n2_refined.jsonl").exists()
    )
    s2_grp_3d: Optional[Dict[str, Any]] = None
    if has_all_group_3d and has_group_jsonl:
        s2_grp_3d = evaluate_updated_scheme_3d(
            splits=splits,
            hyps_by_id=hyps_by_id,
            rec_by_id=rec_by_id,
            new_scheme_preds=s1_res["nested_preds_by_scheme"]["group_folds"],
            out_root=out_root,
            device=args.device,
            workers=int(args.workers),
            scheme="group_folds",
        )

    val_report: Dict[str, Any] = {
        "model_name": "CrystalFlowNet-V4.0-PureNeural",
        "stage1_10fold_oof": s1_res["stage1_report"],
        "stage2_rep_folds_3d_oof": s2_rep_3d,
    }
    if s2_grp_3d is not None:
        val_report["stage2_group_folds_3d_oof"] = s2_grp_3d
    _atomic_json_dump(val_report, out_root / "v4_complete_validation_report.json")
    print(f"[Freeze Step 1 DONE] Wrote {out_root / 'v4_complete_validation_report.json'}", flush=True)

    # 3. Pack frozen pure-PyTorch bundle + verify 100% compliance (code + prose + bundle)
    v1_models: List[Dict[str, Any]] = []
    v2_models: List[Dict[str, Any]] = []
    v3_models: List[Dict[str, Any]] = []
    v31_models: List[Dict[str, Any]] = []
    cp3_models: List[Dict[str, Any]] = []
    cp31_models: List[Dict[str, Any]] = []
    blank_v31_models: List[Dict[str, Any]] = []

    for scheme in ("rep_folds", "group_folds"):
        for fold in range(5):
            ck1 = torch.load(MODEL_OUT_DIR / f"neural_cell_{scheme}_fold{fold}.pt", map_location="cpu", weights_only=False)
            v1_models.extend(ck1["models"])
            ck2 = torch.load(MODEL_OUT_DIR / f"neural_cell_v2_{scheme}_fold{fold}_n2e.pt", map_location="cpu", weights_only=False)
            v2_models.extend(ck2["cell_models"])
            ck3 = torch.load(MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_n3.pt", map_location="cpu", weights_only=False)
            v3_models.extend(ck3["cell_models"])
            cp3_models.extend(ck3["comp_prior_models"])
            ck31 = torch.load(MODEL_OUT_DIR / f"neural_cell_v3_{scheme}_fold{fold}_n3b.pt", map_location="cpu", weights_only=False)
            v31_models.extend(ck31["cell_models"])
            cp31_models.extend(ck31["comp_prior_models"])
            ckb31 = torch.load(MODEL_OUT_DIR / f"neural_blank_v31_{scheme}_fold{fold}_n3b.pt", map_location="cpu", weights_only=False)
            blank_v31_models.extend(ckb31["models"])

    flow_schemes = ["rep_folds", "group_folds"] if has_all_group_3d else ["rep_folds"]
    flow_models: List[Dict[str, Any]] = []
    slab_models: List[Dict[str, Any]] = []
    for f_sc in flow_schemes:
        for fold in range(5):
            ckf = torch.load(MODEL_OUT_DIR / f"neural_flow_{f_sc}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)
            flow_models.append(ckf["bundle"])
            cks = torch.load(MODEL_OUT_DIR / f"neural_slab_c_{f_sc}_fold{fold}_n2.pt", map_location="cpu", weights_only=False)
            slab_models.extend(cks["models"])

    prev_w = s1_res["prev_frozen_w"]
    bundle_payload = {
        "model_name": "CrystalFlowNet-V4.0-PureNeural",
        "bundle_format": "crystalflownet_v4_pure_neural_pt_gz",
        "ensemble_config": {
            "pool_mode": "poe",
            "poe_eps": 5e-3,
            "blank_mode": "blank_v32",
            "blank_v31_non_mxene_weight": 0.75,
            "use_delta_ab": True,
            "subpx_mode": "poe_dab",
            "w_v1": float(prev_w.get("w_v1", 0.135)),
            "w_v2": float(prev_w.get("w_v2", 0.155)),
            "w_v3": float(prev_w.get("w_v3", 0.260)),
            "w_v31": float(prev_w.get("w_v31", 0.450)),
            "cell_schemes": ["rep_folds", "group_folds"],
            "flow_schemes": flow_schemes,
            "n_cell_v1": len(v1_models),
            "n_cell_v2": len(v2_models),
            "n_cell_v3": len(v3_models),
            "n_cell_v31": len(v31_models),
            "n_comp_prior_v3": len(cp3_models),
            "n_comp_prior_v31": len(cp31_models),
            "n_blank_v31_comp": len(blank_v31_models),
            "n_blank_v32_comp": len(s1_res["blank_v32_models"]),
            "n_invrender_res": len(s1_res["invrender_models"]),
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
        "blank_v32_comp_prior_models": s1_res["blank_v32_models"],
        "invrender_res_models": s1_res["invrender_models"],
        "flow_models": flow_models,
        "slab_c_models": slab_models,
    }
    bundle_path = out_root / "crystalflownet_v4_neural_bundle.pt.gz"
    pack_meta = save_neural_bundle_gz(bundle_payload, bundle_path, compresslevel=6)
    print(
        f"[Freeze Step 2] Packed pure-PyTorch bundle {bundle_path}: "
        f"{pack_meta['gz_bytes'] / (1 << 20):.2f} MiB (SHA256={pack_meta['sha256']})",
        flush=True,
    )
    del bundle_payload, v1_models, v2_models, v3_models, v31_models, cp3_models, cp31_models, blank_v31_models, flow_models, slab_models
    gc.collect()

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
        f"[Freeze Compliance] passed={compliance_ok} code={code_audit['code_scan_passed']} "
        f"prose_hits={code_audit['prose_hygiene_hits_count']} bundle={bundle_audit['checkpoint_passed']} "
        f"floating_params={bundle_audit.get('total_floating_params', 0):,}",
        flush=True,
    )
    if not compliance_ok:
        raise RuntimeError(f"Compliance gate FAILED: code={code_audit}, bundle={bundle_audit}")

    # 4. Run target-free, ID-free 352-record archive generation & verify scalar_consistency_tol=1e-12
    archive_dir = out_root / "archives"
    manifest_p = out_root / "submission_manifest.json"
    manifest = run_test_submission(
        bundle_path=bundle_path,
        output_dir=archive_dir,
        manifest_json=manifest_p,
        device=args.device,
        workers=int(args.workers),
        expected_sha256=pack_meta["sha256"],
    )
    arch_check = verify_archive_dir(archive_dir, expected_rows=352, scalar_consistency_tol=1e-12)
    arch_check.pop("_loaded", None)
    arch_ok = bool(arch_check.get("poscar_to_scalar_consistent", False))
    arch_check["passed"] = arch_ok
    print(
        f"[Freeze Step 3 Archives] verified={arch_ok} "
        f"max_scalar_disc={arch_check.get('max_poscar_to_scalar_abs_diff', {})} "
        f"n_rows={manifest['n_rows']}",
        flush=True,
    )
    if not arch_ok:
        raise RuntimeError(f"Archive verification FAILED: {arch_check}")

    # 5. Strictly post-freeze single official evaluation (ONLY AFTER frozen bundle & archives verified!)
    postfreeze_json = out_root / "postfreeze_official_eval.json"
    if not args.skip_postfreeze_eval:
        print("[Freeze Step 4] Invoking single post-freeze official rebuild evaluator ONCE ...", flush=True)
        sub_env = dict(os.environ)
        sub_env["PYTHONPATH"] = str(REPO_ROOT) + (":" + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else "")
        subprocess.run(
            [
                sys.executable,
                str(DEFAULT_POSTFREEZE_EVAL_SCRIPT),
                "--archive-dir",
                str(archive_dir),
                "--out-json",
                str(postfreeze_json),
            ],
            cwd=str(REPO_ROOT),
            env=sub_env,
            check=True,
        )
        pf = json.loads(postfreeze_json.read_text(encoding="utf-8"))
        print(
            f"==> [POST-FREEZE OFFICIAL EVAL] n={pf['n_total']} match={pf['matched_count']}/{pf['n_total']} "
            f"({100.0*pf['match_rate']:.2f}%) rms={pf['matched_rms_dist_mean']:.5f} [{pf['matched_rms_dist_official_4dp']:.4f}] "
            f"med={pf['matched_rms_dist_median']:.5f} ovlp={pf['covalent_overlap_count']}/{pf['n_total']} | "
            f"MAE a={pf['lattice_mae']['a']:.5f} [{pf['lattice_mae_4dp']['a']:.4f}] "
            f"b={pf['lattice_mae']['b']:.5f} [{pf['lattice_mae_4dp']['b']:.4f}] "
            f"c={pf['lattice_mae']['c']:.5f} [{pf['lattice_mae_4dp']['c']:.4f}] "
            f"al={pf['lattice_mae']['alpha']:.5f} be={pf['lattice_mae']['beta']:.5f} "
            f"ga={pf['lattice_mae']['gamma']:.4f}",
            flush=True,
        )

    freeze_summary = {
        "pack_meta": pack_meta,
        "compliance_passed": compliance_ok,
        "bundle_floating_params": int(bundle_audit.get("total_floating_params", 0)),
        "archive_verification": arch_check,
        "validation_report_path": str(out_root / "v4_complete_validation_report.json"),
        "submission_manifest_path": str(manifest_p),
        "postfreeze_eval_path": str(postfreeze_json) if postfreeze_json.exists() else None,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
    }
    _atomic_json_dump(freeze_summary, out_root / "v4_fastpath_freeze_summary.json")
    print(f"[COMPLETE] Fast-path V4 freeze finished in {freeze_summary['elapsed_total_s']}s.", flush=True)


if __name__ == "__main__":
    main()
