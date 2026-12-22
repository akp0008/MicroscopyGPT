#!/usr/bin/env python3
"""10-fold training script for `V5RectSwapCNN` (256x256 antisymmetric rectangular axis-swap model).

Trains 10-fold (`5 rep_folds_3155` + `5 group_folds_3155`) `V5RectSwapCNN` ensembles on
training-fold structures whose ground-truth cell belongs to a mutual anisotropic
`(a, b) <-> (b, a)` candidate swap pair, then writes out-of-fold pair logits
`delta_logit(i, j)` (`oof_pair_logits_<scheme>.pkl`) for all active mutual swap pairs
(`p_i + p_j >= 0.03`) across the 3,155 training records.

CLI usage:
  python scripts/train_axis_classifier.py --gate2-dir <dir> --schemes rep_folds_3155,group_folds_3155 [--resume]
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
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.crystalflownet.data.loader import load_train_records
from src.crystalflownet.models.cell_periodic_features import extract_v3_periodic_and_regime_features, pool_cluster_posteriors
from src.crystalflownet.models.periodic_table import encode_composition_tokens_np
from src.crystalflownet.models.axis_swap_cnn import TorchV5RectSwapTrainer, V5RectSwapConfig, apply_rect_swap_refinement, extract_fullres_256_tensor, find_disjoint_mutual_swap_pairs, prepare_swap_pair_visuals
from train_cell_ranker import SPLITS_V5_PATH, VARPRO_BIC_PHYS_IDX

ORBITS_3155_PKL = REPO_ROOT / "data" / "cache" / "train_orbits.pkl"
CONV_3155_PKL = REPO_ROOT / "data" / "cache" / "train_conventions.pkl"
DEFAULT_GATE2_DIR = REPO_ROOT / "outputs" / "checkpoints_10fold"
MAX_HYPS_V5 = 28


def _atomic_torch_write(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_pickle_write(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _worker_extract_crystal_pairs(
    task: Tuple[str, str, List[Tuple[int, int]], List[Dict[str, Any]]]
) -> Tuple[str, Dict[Tuple[int, int], Tuple[np.ndarray, ...]]]:
    rid, img_path, pairs, hyps = task
    from PIL import Image

    img_u8 = np.asarray(Image.open(img_path), dtype=np.uint8)
    img256 = extract_fullres_256_tensor(img_u8)
    out: Dict[Tuple[int, int], Tuple[np.ndarray, ...]] = {}
    for i, j in pairs:
        out[(i, j)] = prepare_swap_pair_visuals(img256, hyps[i], hyps[j])
    return rid, out


def _build_cand_and_form_arrays(
    comp: str, oent: Dict[str, Any], cent: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hyps = list(oent["hypotheses"][:MAX_HYPS_V5])
    m = len(hyps)
    gv_o = np.asarray(oent["global_vector"], dtype=np.float32)
    chem_c = np.asarray(cent["chem_vec"], dtype=np.float32)
    fv, _rv, _sc = extract_v3_periodic_and_regime_features(comp, gv_o, hyps, v3_ver="v31")
    form_vec = np.concatenate([fv, chem_c], axis=0).astype(np.float32)
    ez, ef, em = encode_composition_tokens_np(comp)

    gm = np.asarray(oent["hyp_geom_vectors"][:m], dtype=np.float32)
    pm = np.asarray(oent["hyp_physics_vectors"][:m], dtype=np.float32).copy()
    if pm.shape[1] > VARPRO_BIC_PHYS_IDX:
        pm[:, VARPRO_BIC_PHYS_IDX] = 0.0
    oh = np.asarray(oent["hyp_orbit_onehot"][:m], dtype=np.float32)
    mrel = np.asarray(oent["hyp_M_rel_prim"][:m], dtype=np.float32).reshape(m, 4)
    drel = np.log(np.maximum(np.abs(np.asarray(oent["hyp_det_rel_prim"][:m], dtype=np.float32)), 0.125)).reshape(m, 1)
    cvec = np.asarray(cent["cand_vec"][:m], dtype=np.float32)
    cand_mat = np.concatenate([gm, oh, mrel, drel, pm, cvec], axis=-1).astype(np.float32)
    pair_asym = np.asarray(cent["pair_asym"][:m, :m, :], dtype=np.float32)
    return cand_mat, pair_asym, form_vec, ez, ef, em


def _assemble_pair_batch(
    items: Sequence[Tuple[str, int, int]],
    vis_by_rid: Dict[str, Dict[Tuple[int, int], Tuple[np.ndarray, ...]]],
    tab_by_rid: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    n = len(items)
    if n == 0:
        return {}
    s_rid, s_i, s_j = items[0]
    s_vis = vis_by_rid[s_rid][(s_i, s_j)]
    s_tab = tab_by_rid[s_rid]
    c_dim = s_tab[0].shape[-1]
    p_dim = s_tab[1].shape[-1]
    f_dim = s_tab[2].shape[-1]

    img_i = np.empty((n, *s_vis[0].shape), dtype=np.float16)
    img_j = np.empty((n, *s_vis[1].shape), dtype=np.float16)
    strip_i = np.empty((n, *s_vis[2].shape), dtype=np.float32)
    strip_j = np.empty((n, *s_vis[3].shape), dtype=np.float32)
    phi_i = np.empty((n, *s_vis[4].shape), dtype=np.float32)
    phi_j = np.empty((n, *s_vis[5].shape), dtype=np.float32)
    geom_i = np.empty((n, *s_vis[6].shape), dtype=np.float32)
    geom_j = np.empty((n, *s_vis[7].shape), dtype=np.float32)
    cand_i = np.empty((n, c_dim), dtype=np.float32)
    cand_j = np.empty((n, c_dim), dtype=np.float32)
    pair_ij = np.empty((n, p_dim), dtype=np.float32)
    pair_ji = np.empty((n, p_dim), dtype=np.float32)
    form_vec = np.empty((n, f_dim), dtype=np.float32)
    elem_z = np.empty((n, *s_tab[3].shape), dtype=np.int64)
    elem_feat = np.empty((n, *s_tab[4].shape), dtype=np.float32)
    elem_mask = np.empty((n, *s_tab[5].shape), dtype=np.bool_)

    for idx, (rid, i, j) in enumerate(items):
        v = vis_by_rid[rid][(i, j)]
        cand_mat, pair_asym, fv, ez, ef, em = tab_by_rid[rid]
        img_i[idx], img_j[idx] = v[0], v[1]
        strip_i[idx], strip_j[idx] = v[2], v[3]
        phi_i[idx], phi_j[idx] = v[4], v[5]
        geom_i[idx], geom_j[idx] = v[6], v[7]
        cand_i[idx], cand_j[idx] = cand_mat[i], cand_mat[j]
        pair_ij[idx], pair_ji[idx] = pair_asym[i, j], pair_asym[j, i]
        form_vec[idx] = fv
        elem_z[idx], elem_feat[idx], elem_mask[idx] = ez, ef, em

    return {
        "img_i": img_i,
        "img_j": img_j,
        "strip_i": strip_i,
        "strip_j": strip_j,
        "phi_i": phi_i,
        "phi_j": phi_j,
        "geom_i": geom_i,
        "geom_j": geom_j,
        "cand_i": cand_i,
        "cand_j": cand_j,
        "pair_ij": pair_ij,
        "pair_ji": pair_ji,
        "elem_z": elem_z,
        "elem_feat": elem_feat,
        "elem_mask": elem_mask,
        "form_vec": form_vec,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True

    ap = argparse.ArgumentParser(description="Train 10-fold full-3,155 V5RectSwapCNN specialist.")
    ap.add_argument("--gate2-dir", default=str(DEFAULT_GATE2_DIR))
    ap.add_argument("--schemes", default="rep_folds_3155,group_folds_3155")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    gate2_dir = Path(args.gate2_dir)
    out_dir = gate2_dir / "rect_swap_cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]

    with open(SPLITS_V5_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    all_ids: List[str] = list(splits["all_train_ids"])
    recs = {r.id: r for r in load_train_records(as_numpy=False)}
    with open(ORBITS_3155_PKL, "rb") as f:
        orb_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)["by_id"]
    with open(CONV_3155_PKL, "rb") as f:
        conv_by_id: Dict[str, Dict[str, Any]] = pickle.load(f)["by_id"]

    # Load base orbit-ranking posteriors to identify active swap pairs for OOF evaluation
    base_p_by_scheme: Dict[str, np.ndarray] = {}
    for sc in schemes:
        zp = np.load(gate2_dir / f"stage1_3155_{sc}_posteriors.npz")
        p_rm = np.array(zp["oof_p_pair_resmlp"])
        p_ft = np.array(zp["oof_p_ple_ft"])
        z_rm = np.array(zp["oof_z_pair_resmlp"])
        z_ft = np.array(zp["oof_z_ple_ft"])
        poe_p = np.zeros_like(p_rm)
        for idx, rid in enumerate(all_ids):
            nc = len(orb_by_id[rid]["hypotheses"][:MAX_HYPS_V5])
            if nc > 0:
                pm, _ = pool_cluster_posteriors(
                    [p_rm[idx, :nc], p_ft[idx, :nc]],
                    [z_rm[idx, :nc], z_ft[idx, :nc]],
                    [0.75, 0.25],
                    mode="poe",
                    eps=3e-3,
                )
                poe_p[idx, :nc] = pm
        base_p_by_scheme[sc] = poe_p

    # Collect ground-truth labeled swap pairs for training and active pairs for OOF inference
    gt_pair_by_rid: Dict[str, Tuple[int, int, float, float]] = {}
    needed_pairs_by_rid: Dict[str, set] = {}

    for idx, rid in enumerate(all_ids):
        r = recs[rid]
        o = orb_by_id[rid]
        c = conv_by_id[rid]
        hyps = list(o["hypotheses"][:MAX_HYPS_V5])
        if bool(c["is_low_signal"] or o["is_low_signal"]) or len(hyps) < 2:
            continue

        # Active disjoint mutual swap pairs under each CV scheme (p_i + p_j >= 0.03)
        for sc in schemes:
            p_sc = base_p_by_scheme[sc][idx, : len(hyps)]
            for i, j in find_disjoint_mutual_swap_pairs(hyps, probs=p_sc):
                if float(p_sc[i] + p_sc[j]) >= 0.03:
                    needed_pairs_by_rid.setdefault(rid, set()).add((i, j))
        p_union = np.max([base_p_by_scheme[sc][idx, : len(hyps)] for sc in schemes], axis=0)
        pairs_all = find_disjoint_mutual_swap_pairs(hyps, probs=p_union)

        # Ground-truth labeled mutual swap pair for supervised training
        best_gt_pair = None
        best_gt_err = 0.12
        for i, j in pairs_all:
            ai, bi, gi = float(hyps[i]["a"]), float(hyps[i]["b"]), float(hyps[i]["gamma_deg"])
            aj, bj, gj = float(hyps[j]["a"]), float(hyps[j]["b"]), float(hyps[j]["gamma_deg"])
            di = abs(ai - r.a) + abs(bi - r.b) + 0.02 * abs(gi - r.gamma)
            dj = abs(aj - r.a) + abs(bj - r.b) + 0.02 * abs(gj - r.gamma)
            if min(di, dj) <= best_gt_err and abs(di - dj) >= 0.05:
                best_gt_err = min(di, dj)
                y_i = 1.0 if di < dj else 0.0
                w_pair = 1.0 + 0.6 * min(abs(ai - bi), 2.0)
                best_gt_pair = (i, j, y_i, w_pair)
        if best_gt_pair is not None:
            gt_pair_by_rid[rid] = best_gt_pair
            needed_pairs_by_rid.setdefault(rid, set()).add((best_gt_pair[0], best_gt_pair[1]))

    print(
        f"[V5RectSwapCNN] Labeled GT swap crystals={len(gt_pair_by_rid)} | "
        f"Total crystals w/ active/GT swap pairs={len(needed_pairs_by_rid)} "
        f"({sum(len(v) for v in needed_pairs_by_rid.values())} total pairs)",
        flush=True,
    )

    # Extract 256x256 crops, boundary strips, and 64x64 unit-cell fields across CPU workers
    t_ex = time.perf_counter()
    tasks = [
        (rid, recs[rid].image_path, sorted(plist), list(orb_by_id[rid]["hypotheses"][:MAX_HYPS_V5]))
        for rid, plist in needed_pairs_by_rid.items()
    ]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(tasks)), mp_context=mp_ctx) as ex:
        vis_by_rid = dict(ex.map(_worker_extract_crystal_pairs, tasks, chunksize=8))

    tab_by_rid = {
        rid: _build_cand_and_form_arrays(recs[rid].composition, orb_by_id[rid], conv_by_id[rid])
        for rid in needed_pairs_by_rid
    }
    s_tab = next(iter(tab_by_rid.values()))
    cand_dim, pair_dim, form_dim = s_tab[0].shape[-1], s_tab[1].shape[-1], s_tab[2].shape[-1]
    print(
        f"[V5RectSwapCNN] Extracted 256x256 + phi64 visuals in {time.perf_counter()-t_ex:.1f}s "
        f"(cand_dim={cand_dim}, pair_dim={pair_dim}, form_dim={form_dim})",
        flush=True,
    )

    summary: Dict[str, Any] = {"n_labeled_gt_pairs": len(gt_pair_by_rid), "schemes": {}}

    for scheme in schemes:
        print(f"\n================ V5RectSwapCNN (10-FOLD): {scheme} ================", flush=True)
        fold_map = splits[scheme]
        oof_logits_by_rid: Dict[str, Dict[Tuple[int, int], float]] = {}
        gt_val_correct, gt_val_total = 0, 0

        for fk_i in range(5):
            fk = f"fold_{fk_i}"
            t_f = time.perf_counter()
            val_set = set(fold_map[fk])

            tr_items: List[Tuple[str, int, int]] = []
            tr_y: List[float] = []
            tr_w: List[float] = []
            for rid, (i, j, y_i, w_p) in gt_pair_by_rid.items():
                if rid not in val_set:
                    tr_items.append((rid, i, j))
                    tr_y.append(y_i)
                    tr_w.append(w_p)

            va_items: List[Tuple[str, int, int]] = []
            for rid in fold_map[fk]:
                if rid in needed_pairs_by_rid:
                    for i, j in sorted(needed_pairs_by_rid[rid]):
                        va_items.append((rid, i, j))

            ckpt_path = out_dir / f"v5_rect_swap_3155_{scheme}_{fk}.pt"
            va_batch = _assemble_pair_batch(va_items, vis_by_rid, tab_by_rid)

            if args.resume and ckpt_path.exists():
                bundles = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                preds = []
                for b in bundles:
                    tr = TorchV5RectSwapTrainer.from_state_dict_bundle(b, device=args.device)
                    if va_items:
                        preds.append(tr.predict_logits(**va_batch))
                    del tr
                va_logits = np.mean(preds, axis=0) if preds else np.zeros((0,), dtype=np.float32)
            else:
                tr_batch = _assemble_pair_batch(tr_items, vis_by_rid, tab_by_rid)
                y_arr = np.asarray(tr_y, dtype=np.float32)
                w_arr = np.asarray(tr_w, dtype=np.float32)
                bundles = []
                preds = []
                for si in range(int(args.n_seeds)):
                    cfg = V5RectSwapConfig(
                        cand_feat_dim=cand_dim,
                        pair_asym_dim=pair_dim,
                        form_dim=form_dim,
                        d_model=int(args.d_model),
                        ple_bins=4,
                        dropout=0.25,
                    )
                    seed_v = 8100 + fk_i * 73 + si * 29 + (0 if scheme.startswith("rep") else 1000)
                    tr = TorchV5RectSwapTrainer(cfg, device=args.device, seed=seed_v)
                    tr.fit(
                        **tr_batch,
                        y_bin=y_arr,
                        sample_weights=w_arr,
                        n_epochs=int(args.epochs),
                        batch_size=int(args.batch_size),
                        lr=float(args.lr),
                        weight_decay=3e-2,
                        label_smooth=0.05,
                    )
                    if va_items:
                        preds.append(tr.predict_logits(**va_batch))
                    bundles.append(tr.state_dict_bundle())
                    del tr
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                _atomic_torch_write(bundles, ckpt_path)
                va_logits = np.mean(preds, axis=0) if preds else np.zeros((0,), dtype=np.float32)

            f_ok, f_tot = 0, 0
            for (rid, i, j), lg in zip(va_items, va_logits):
                oof_logits_by_rid.setdefault(rid, {})[(i, j)] = float(lg)
                if rid in gt_pair_by_rid:
                    gi, gj, gy, _ = gt_pair_by_rid[rid]
                    if (i, j) == (gi, gj):
                        pred_y = 1.0 if float(lg) >= 0.0 else 0.0
                        f_ok += int(pred_y == gy)
                        f_tot += 1
            gt_val_correct += f_ok
            gt_val_total += f_tot
            print(
                f"  [{scheme} {fk}] n_tr={len(tr_items)} n_va_pairs={len(va_items)} "
                f"gt_swap_acc={f_ok}/{f_tot} ({100.0*f_ok/max(f_tot,1):.2f}%) ({time.perf_counter()-t_f:.1f}s)",
                flush=True,
            )

        _atomic_pickle_write(oof_logits_by_rid, out_dir / f"oof_pair_logits_{scheme}.pkl")

        # OOF sensitivity sweep over swap-logit weight w_swap_cnn
        base_p = base_p_by_scheme[scheme]
        sweep: Dict[str, Any] = {}
        dev_set = set(splits["dev_train_ids"])
        for w_sw in (0.0, 0.15, 0.25, 0.35, 0.50, 0.70):
            ea, ead, eau, eb = [], [], [], []
            for idx, rid in enumerate(all_ids):
                r = recs[rid]
                o = orb_by_id[rid]
                c = conv_by_id[rid]
                hyps = list(o["hypotheses"][:MAX_HYPS_V5])
                if bool(c["is_low_signal"] or o["is_low_signal"]) or len(hyps) == 0:
                    continue
                pm = apply_rect_swap_refinement(base_p[idx, : len(hyps)], hyps, oof_logits_by_rid.get(rid, {}), w_sw)
                abg = np.array([[float(h["a"]), float(h["b"]), float(round(float(h["gamma_deg"])))] for h in hyps])
                dm = np.abs(abg[:, 0:1] - abg[None, :, 0]) + 0.35 * np.abs(abg[:, 1:2] - abg[None, :, 1]) + 0.01 * np.abs(abg[:, 2:3] - abg[None, :, 2])
                bm = int(np.argmin(dm @ pm))
                da = abs(round(float(abg[bm, 0]), 2) - r.a)
                db = abs(round(float(abg[bm, 1]), 2) - r.b)
                ea.append(da)
                eb.append(db)
                if rid in dev_set:
                    ead.append(da)
                else:
                    eau.append(da)
            sweep[f"w_{w_sw:.2f}"] = {
                "nonblank_a_mae": round(float(np.mean(ea)), 5),
                "nonblank_b_mae": round(float(np.mean(eb)), 5),
                "dev_nonblank_a": round(float(np.mean(ead)), 5),
                "aud_nonblank_a": round(float(np.mean(eau)), 5),
            }
            print(
                f"  >>> {scheme} w_swap={w_sw:.2f} | nonblank a={np.mean(ea):.5f} b={np.mean(eb):.5f} "
                f"| DEV={np.mean(ead):.5f} | AUD={np.mean(eau):.5f}",
                flush=True,
            )

        summary["schemes"][scheme] = {
            "gt_swap_oof_acc": f"{gt_val_correct}/{gt_val_total} ({100.0*gt_val_correct/max(gt_val_total,1):.2f}%)",
            "w_swap_sweep": sweep,
        }

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    with open(out_dir / "v5_rect_swap_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[V5RectSwapCNN DONE] Completed in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
