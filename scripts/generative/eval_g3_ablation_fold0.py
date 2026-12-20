#!/usr/bin/env python3
"""Phase G3 Controlled Integration & Ablation Benchmark on Fold 0 (official pymatgen StructureMatcher).

Compares strictly fold-trained components on `rep_folds` Fold 0 (`n = 556`) or `group_folds` Fold 0 (`n = 546`):
  1. `A_wyckoff6_refv3`: Fold-strict `WyckoffPrototypeBankV3 (max_modes=6)` + `refiner_v3` + `predict_slab_c` (0 neural draws)
  2. `B_flow_only_refv3`: `ColumnModeFlowV3` (8-ch `Phi_cell_v3`, K=6 draws) + `refiner_v3` + `predict_slab_c` (0 Wyckoff modes)
  3. `C_joint_flow_plus_wyckoff6_f1v3`: Joint `ColumnModeFlowV3` + `WyckoffPrototypeBankV3 (6)` + `refiner_v3` + `predict_slab_c` (Factor-1 v3 cells)
  4. `D_joint_flow_plus_wyckoff6_f1v4c4`: Same joint system on Factor-1 v4 C4 cells (`SquareScaleArbiter` + `Edge-On M4X4Y4`)
  5. `E_joint_prior_tuned_f1v4c4`: Same with light `prior_weight=0.25, wyckoff_prior_scale=1.0` screening prior
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import time
from collections import Counter
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_interface.loader import load_train_records
from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import fit_wyckoff_prototype_bank
from src.generative.evaluation import evaluate_predictions
from src.generative.model.column_mode_flow_v3 import TorchColumnModeFlowV3
from src.generative.model.pipeline_v3 import G3PipelineConfig, generate_and_refine_v3


def _summarize(ev: Dict[str, Any], label: str, extra_str: str = "") -> Dict[str, Any]:
    val = ev["validity"]
    st = ev["stoichiometry_and_multiplicity"]
    sm = ev["structure_matcher"]
    lm = ev["lattice_metrics"]
    print(
        f"  [{label:36s}] parse={val['parseable_rate']:.4f} steric={val['steric_valid_0p5A_rate_of_total']:.4f} "
        f"ovlp={val['covalent_overlap_rate_of_parseable']:.4f} Z_mult={st['exact_atom_count_zmult_rate']:.4f} | "
        f"MATCH={sm['match_rate']:.4f} ({sm['matched_count']}/{ev['n_total']}) "
        f"rms={sm['matched_rms_dist_mean']:.4f} (med={sm['matched_rms_dist_median']:.4f}, "
        f"cart={sm.get('matched_rms_dist_angstrom_mean', float('nan')):.4f}A, pen={sm['penalized_rms_dist_mean']:.4f}) | "
        f"a={lm['a']['mae']:.5f} b={lm['b']['mae']:.5f} c={lm['c']['mae']:.4f}{extra_str}",
        flush=True,
    )
    return {
        "backend_used": ev["backend_used"],
        "n_total": ev["n_total"],
        "validity": val,
        "stoichiometry_and_multiplicity": st,
        "structure_matcher": sm,
        "lattice_metrics": lm,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase G3 Controlled Fold-0 Integration Benchmark.")
    ap.add_argument("--scheme", default="rep_folds", choices=("rep_folds", "group_folds"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--flow-ckpt", default="src/generative/model/outputs/g3_exp_d2_phiv3_fold0_ckpt.pkl")
    ap.add_argument("--f1v3-json", default="src/generative/model/outputs/factor1_v3_10fold_oof_preds.json")
    ap.add_argument("--f1v4-json", default="src/generative/model/outputs/factor1_v4_c4_10fold_oof_preds.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="src/generative/model/outputs/g3_integration_fold0_summary.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    val_ids = list(splits[args.scheme][f"fold_{args.fold}"])
    val_set = set(val_ids)
    train_set = set(splits["dev_train_ids"]) - val_set

    all_recs = load_train_records()
    tr_recs = [r for r in all_recs if r.id in train_set]
    val_map = {r.id: r for r in all_recs if r.id in val_set}
    val_recs = [val_map[rid] for rid in val_ids]

    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    f1v3_preds = json.loads((REPO_ROOT / args.f1v3_json).read_text(encoding="utf-8"))["oof_preds"][args.scheme]
    f1v4_preds = json.loads((REPO_ROOT / args.f1v4_json).read_text(encoding="utf-8"))["oof_preds"][args.scheme]

    t_b0 = time.perf_counter()
    wyck_bank = fit_wyckoff_prototype_bank(tr_recs)
    print(f"[Bank] Fitted fold-strict WyckoffPrototypeBankV3 on {len(tr_recs)} train crystals in {time.perf_counter() - t_b0:.1f}s", flush=True)

    with open(REPO_ROOT / args.flow_ckpt, "rb") as f:
        ckpt = pickle.load(f)
    flow_model = TorchColumnModeFlowV3.from_state_dict(ckpt["flow_state"], device=args.device)
    phi_ch = int(flow_model.cfg.phi_channels)
    print(f"[Flow] Loaded {args.flow_ckpt} (phi_ch={phi_ch}, params={flow_model.count_parameters():,}, dev={flow_model.device})", flush=True)

    variants = [
        (
            "A_wyckoff6_refv3_f1v3",
            f1v3_preds,
            G3PipelineConfig(
                phi_channels=phi_ch, include_flow_draws=False, include_wyckoff_modes=True,
                max_wyckoff_modes=6, top_m_refine=3, prior_weight=0.0, use_predict_slab_c=True,
            ),
        ),
        (
            "B_flow_only_refv3_f1v3",
            f1v3_preds,
            G3PipelineConfig(
                phi_channels=phi_ch, include_flow_draws=True, include_wyckoff_modes=False,
                n_flow_col_draws=6, top_m_refine=3, prior_weight=0.0, use_predict_slab_c=True,
            ),
        ),
        (
            "C_joint_flow_wyckoff6_f1v3",
            f1v3_preds,
            G3PipelineConfig(
                phi_channels=phi_ch, include_flow_draws=True, include_wyckoff_modes=True,
                max_wyckoff_modes=6, n_flow_col_draws=6, top_m_refine=3, prior_weight=0.0, use_predict_slab_c=True,
            ),
        ),
        (
            "D_joint_flow_wyckoff6_f1v4c4",
            f1v4_preds,
            G3PipelineConfig(
                phi_channels=phi_ch, include_flow_draws=True, include_wyckoff_modes=True,
                max_wyckoff_modes=6, n_flow_col_draws=6, top_m_refine=3, prior_weight=0.0, use_predict_slab_c=True,
            ),
        ),
        (
            "E_joint_prior0p25_f1v4c4",
            f1v4_preds,
            G3PipelineConfig(
                phi_channels=phi_ch, include_flow_draws=True, include_wyckoff_modes=True,
                max_wyckoff_modes=6, n_flow_col_draws=6, top_m_refine=3,
                prior_weight=0.25, wyckoff_prior_scale=1.0, flow_prior_bonus=0.5, use_predict_slab_c=True,
            ),
        ),
    ]

    print(f"\n=== Phase G3 Fold-0 Integration Benchmark ({args.scheme} fold_{args.fold}, n={len(val_recs)}) ===", flush=True)
    summary: Dict[str, Any] = {"scheme": args.scheme, "fold": args.fold, "n": len(val_recs), "variants": {}}
    for v_name, prop_map, pcfg in variants:
        tv0 = time.perf_counter()
        out_map = generate_and_refine_v3(
            val_recs, cond_by_id, prop_map,
            flow_model if pcfg.include_flow_draws else None,
            wyck_bank, cfg=pcfg, n_refine_workers=args.workers,
        )
        dt_v = time.perf_counter() - tv0
        poscars = {rid: out_map[rid]["refined_7"]["stem"] for rid in val_ids}
        ev = evaluate_predictions(poscars, split="dev_train", fold=None, subset_to_predictions=True)
        src_cnt = Counter(
            "flow" if str(out_map[rid]["winner_source"]).startswith("flow") else "wyckoff"
            for rid in val_ids
        )
        med_ms = float(np.median([out_map[rid]["elapsed_ms"] for rid in val_ids]))
        extra = f" | win={dict(src_cnt)} med={med_ms:.1f}ms ({dt_v:.1f}s)"
        res = _summarize(ev, v_name, extra_str=extra)
        res["winner_counts"] = dict(src_cnt)
        res["median_refine_ms"] = round(med_ms, 2)
        res["wall_s"] = round(dt_v, 2)
        summary["variants"][v_name] = res

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
