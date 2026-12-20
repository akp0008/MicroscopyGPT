#!/usr/bin/env python3
"""Phase G3 Exp C5: Controlled Test of 3D Forward-STEM Competing-Cell Discriminator on Uncertain Cells.

Tests `compare_competing_cells_with_3d_render` (with top-2 fold-strict `WyckoffPrototypeBankV3`
modes per competing cell) strictly on high-uncertainty top-view crystals (`prob_cell < 0.72` and
`|a_1 - a_2| > 0.05 A`) across BOTH `rep_folds` and `group_folds` (`n = 2,766` each) on top of
Factor-1 v4 C4 (`0.00837 / 0.00787 A`).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.generative.conditioning.cell_field import compute_cell_conditioning_field
from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import fit_wyckoff_prototype_bank
from src.generative.refinement.refiner_v3 import (
    RefinerV3Config,
    compare_competing_cells_with_3d_render,
)


def _worker_compare(task: Tuple[Any, ...]) -> Dict[str, Any]:
    rid, comp, img_u8, cands, gt_a, gt_b, gt_g, gt_zm, bank = task
    modes_per_cell = []
    for pr in cands:
        fld = compute_cell_conditioning_field(img_u8, tuple(pr["va_rc_px"]), tuple(pr["vb_rc_px"]), grid_size=32)
        pks = [pk.to_dict() if hasattr(pk, "to_dict") else dict(pk) for pk in fld.peak_tokens]
        mds = bank.propose_structural_modes(
            comp, float(pr["a"]), float(pr["b"]), float(pr["gamma_deg"]), int(pr["z_mult"]),
            peak_tokens=pks if pks else None, phi_cell=fld.phi_cell.astype(np.float32), max_modes=2,
        )
        modes_per_cell.append(mds)

    res = compare_competing_cells_with_3d_render(
        img_u8, comp, cands,
        extra_modes_per_cell=modes_per_cell,
        cfg=RefinerV3Config(),
        max_refine_per_cell=1,
    )
    feats = res["per_cell_features"]
    w_idx = int(res["winner_idx"])
    bic0 = float(feats[0]["r3d_bic_score"])
    bic_w = float(feats[w_idx]["r3d_bic_score"])
    bic_margin = bic0 - bic_w  # > 0 means winner beats cell 0!
    pw = cands[w_idx]
    p0 = cands[0]
    return {
        "rid": rid, "comp": comp,
        "gt": [gt_a, gt_b, gt_g, gt_zm],
        "p0": [p0["a"], p0["b"], round(p0["gamma_deg"], 1), p0["z_mult"], round(p0["prob_cell"], 3)],
        "pw": [pw["a"], pw["b"], round(pw["gamma_deg"], 1), pw["z_mult"], round(pw["prob_cell"], 3)],
        "ae0": round(abs(p0["a"] - gt_a), 4),
        "aew": round(abs(pw["a"] - gt_a), 4),
        "winner_idx": w_idx,
        "bic_margin": round(bic_margin, 3),
        "n_cands": len(cands),
    }


def main() -> None:
    t0 = time.perf_counter()
    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    with open(REPO_ROOT / "src/generative/model/outputs/dev_train_aligned_phi_v2.pkl", "rb") as f:
        al = pickle.load(f)
    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond = pickle.load(f)
    c4_preds = json.loads(
        (REPO_ROOT / "src/generative/model/outputs/factor1_v4_c4_10fold_oof_preds.json").read_text(encoding="utf-8")
    )["oof_preds"]

    all_recs = {r.id: r for r in load_train_records()}
    c5_preds = {"rep_folds": {}, "group_folds": {}}

    for sc in ("rep_folds", "group_folds"):
        for rid, val in c4_preds[sc].items():
            c5_preds[sc][rid] = {"top_k": [dict(p) for p in val["top_k"]]}
        tasks = []
        for fl in range(5):
            fk = f"fold_{fl}"
            vids = list(splits[sc][fk])
            vset = set(vids)
            tr_recs = [all_recs[rid] for rid in splits["dev_train_ids"] if rid not in vset]
            cand_rids = []
            for rid in vids:
                if cond[rid]["is_low_signal"] or cond[rid]["is_edge_on_stripe"]:
                    continue
                tk = c4_preds[sc][rid]["top_k"]
                if len(tk) < 2:
                    continue
                p0 = tk[0]
                distinct = [p0]
                for px in tk[1:3]:
                    if abs(float(px["a"]) - float(p0["a"])) > 0.05 or abs(float(px["b"]) - float(p0["b"])) > 0.05:
                        if float(px["prob_cell"]) >= 0.05:
                            distinct.append(px)
                if float(p0["prob_cell"]) < 0.72 and len(distinct) >= 2:
                    cand_rids.append((rid, distinct))
            if not cand_rids:
                continue
            bank = fit_wyckoff_prototype_bank(tr_recs)
            for rid, distinct in cand_rids:
                r = al[rid]
                tasks.append((
                    rid, r["composition"], all_recs[rid].image_array,
                    distinct, float(r["a"]), float(r["b"]), float(r["gamma"]), int(r["z_mult"]), bank,
                ))

        print(f"\n=== Exp C5-top3 [{sc}] Uncertain top-view crystals (p0 < 0.72): n={len(tasks)} ===", flush=True)
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
            rows = list(ex.map(_worker_compare, tasks))

        base_mae = float(np.mean([abs(c4_preds[sc][rid]["top_k"][0]["a"] - al[rid]["a"]) for rid in splits["dev_train_ids"]]))
        print(f"  Base C4 a_MAE = {base_mae:.5f} A", flush=True)
        for m_th in (0.0, 0.15, 0.25, 0.50, 1.50, 3.0):
            wins, losses, net = 0, 0, 0.0
            for rw in rows:
                if rw["winner_idx"] > 0 and rw["bic_margin"] > m_th:
                    dae = rw["aew"] - rw["ae0"]
                    net += dae
                    if dae < -0.02: wins += 1
                    elif dae > 0.02: losses += 1
            new_mae = base_mae + net / len(splits["dev_train_ids"])
            print(f"  bic_margin > {m_th:4.2f}: W/L={wins:2d}/{losses:2d} | net={net:+6.3f}A | new a_MAE={new_mae:.5f}A", flush=True)

        # Apply clean bic_margin > 0.20 promotion for C5 predictions
        for rw in rows:
            if rw["winner_idx"] > 0 and rw["bic_margin"] > 0.20:
                rid = rw["rid"]
                tk = c5_preds[sc][rid]["top_k"]
                # Find matching proposal in tk and swap to position 0
                for k in range(1, len(tk)):
                    if abs(tk[k]["a"] - rw["pw"][0]) <= 0.02 and abs(tk[k]["b"] - rw["pw"][1]) <= 0.02:
                        tk[0], tk[k] = tk[k], tk[0]
                        break

        print("  Winner != 0 details:")
        for rw in sorted([x for x in rows if x["winner_idx"] > 0], key=lambda x: -x["bic_margin"]):
            dae = rw["aew"] - rw["ae0"]
            print(
                f"    bic_m={rw['bic_margin']:+7.2f} d_ae={dae:+6.3f} ({rw['ae0']:.2f}->{rw['aew']:.2f}) "
                f"{rw['rid']:30s} {rw['comp']:9s} p0={rw['p0']} pw={rw['pw']}"
            )

    out_p = REPO_ROOT / "src/generative/model/outputs/factor1_v4_c5_10fold_oof_preds.json"
    out_p.write_text(json.dumps({"oof_preds": c5_preds}), encoding="utf-8")
    print(f"\n[Done] Exp C5-top3 saved {out_p} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
