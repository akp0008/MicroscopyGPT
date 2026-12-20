#!/usr/bin/env python3
"""Evaluate locked Phase G3 Dual-Pool Post-Refinement across all 10 folds (n = 2,766 x 2).

Loads all 10 fold-strict trained `ColumnModeFlowV3` checkpoints (`g3_{scheme}_fold{0..4}_ckpt.pkl`),
fits fold-strict `WyckoffPrototypeBankV3` and `DirectSlabCRegressorV3(3-bag)` strictly on each fold's
`train_ids`, runs `generate_and_refine_v3(..., dual_pool_refine=True, wyckoff_energy_margin=0.35,
wyckoff_on_low_or_edge=True)` strictly on `val_ids`, evaluates via official `pymatgen`
`StructureMatcher`, exports `g3_{scheme}_all_dualpool_refv3.jsonl`, and updates
`src/generative/model/outputs/g3_10fold_oof_summary.json`.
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
from src.generative.model.pipeline_v3 import (
    DirectSlabCRegressorV3,
    G3PipelineConfig,
    generate_and_refine_v3,
)


def _strip_rec(r: Any) -> Dict[str, Any]:
    return {
        "composition": str(r.composition),
        "a": float(r.a),
        "b": float(r.b),
        "c": float(r.c),
        "gamma": float(r.gamma),
        "elements": list(r.elements),
        "frac_coords": np.asarray(r.frac_coords, dtype=np.float64),
    }


def _summarize(ev: Dict[str, Any], label: str, extra: str = "") -> Dict[str, Any]:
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
        f"MAE a={lm['a']['mae']:.5f} b={lm['b']['mae']:.5f} c={lm['c']['mae']:.4f} g={lm['gamma']['mae']:.3f}{extra}",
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
    ap = argparse.ArgumentParser(description="10-Fold Dual-Pool Post-Refinement Phase G3 Evaluator.")
    ap.add_argument("--wyckoff-margin", type=float, default=0.35)
    ap.add_argument("--direct-c-weight", type=float, default=0.60)
    ap.add_argument("--refine-workers", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "src/generative/model/outputs"
    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)

    all_dev_recs = {r.id: r for r in load_train_records() if r.id in dev_set}
    stripped = {rid: _strip_rec(r) for rid, r in all_dev_recs.items()}
    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        cond_by_id = pickle.load(f)
    with open(REPO_ROOT / "src/learning/outputs/dev_static_features.pkl", "rb") as f:
        static_df = pickle.load(f)
    with open(out_dir / "dev_train_aligned_phi_v2_so3.pkl", "rb") as f:
        aligned_so3 = pickle.load(f)
    f1_bundle = json.loads((out_dir / "factor1_v4_c5_10fold_oof_preds.json").read_text(encoding="utf-8"))

    sum_path = out_dir / "g3_10fold_oof_summary.json"
    summary_out = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}
    summary_out.setdefault("dualpool_config", vars(args))

    for scheme in ("rep_folds", "group_folds"):
        f1_scheme = f1_bundle["oof_preds"][scheme]
        all_out: Dict[str, Any] = {}
        win_tot: Counter = Counter()
        fold_evals: Dict[str, Any] = {}

        print(f"\n=== Phase G3 Dual-Pool Post-Refinement 5-Fold [{scheme}] (margin={args.wyckoff_margin:.2f}) ===", flush=True)
        for fold in range(5):
            tf0 = time.perf_counter()
            val_ids = list(splits[scheme][f"fold_{fold}"])
            val_set = set(val_ids)
            train_ids = [rid for rid in dev_ids if rid not in val_set]
            fold_seed = args.seed + fold + (0 if scheme == "rep_folds" else 100)

            bank = fit_wyckoff_prototype_bank([stripped[rid] for rid in train_ids])
            dc_reg = DirectSlabCRegressorV3(n_bags=3, seed=fold_seed).fit(
                train_ids, aligned_so3, cond_by_id, static_df
            )
            val_recs = [all_dev_recs[rid] for rid in val_ids]
            dc_map = dc_reg.predict_by_id(val_recs, f1_scheme, cond_by_id, static_df)

            ckpt_path = out_dir / f"g3_{scheme}_fold{fold}_ckpt.pkl"
            with open(ckpt_path, "rb") as f:
                ck = pickle.load(f)
            fm = TorchColumnModeFlowV3.from_state_dict(ck["flow_state"], device=args.device)

            out_dp = generate_and_refine_v3(
                val_recs,
                cond_by_id,
                f1_scheme,
                flow_model=fm,
                wyckoff_bank=bank,
                cfg=G3PipelineConfig(
                    phi_channels=5,
                    include_flow_draws=True,
                    include_wyckoff_modes=True,
                    use_mode_bridged_flow=True,
                    max_wyckoff_modes=6,
                    n_flow_mode_draws=6,
                    n_flow_col_draws=2,
                    n_ode_steps=28,
                    top_m_refine=3,
                    dual_pool_refine=True,
                    wyckoff_top_m_refine=2,
                    wyckoff_energy_margin=float(args.wyckoff_margin),
                    wyckoff_on_low_or_edge=True,
                    prior_weight=0.0,
                    use_predict_slab_c=True,
                    direct_c_weight=float(args.direct_c_weight),
                    seed=fold_seed,
                ),
                direct_c_by_id=dc_map,
                n_refine_workers=args.refine_workers,
            )
            fc = Counter(
                "flow" if str(out_dp[rid]["winner_source"]).startswith("flow") else "wyckoff"
                for rid in val_ids
            )
            win_tot.update(fc)
            all_out.update(out_dp)

            ev_f = evaluate_predictions(
                {rid: out_dp[rid]["refined_7"]["stem"] for rid in val_ids},
                split="dev_train", fold=None, subset_to_predictions=True,
            )
            fold_evals[f"fold_{fold}"] = _summarize(
                ev_f, f"{scheme}/f{fold} DualPool_RefV3",
                extra=f" | win={dict(fc)} ({time.perf_counter()-tf0:.1f}s)",
            )

        jsonl_path = out_dir / f"g3_{scheme}_all_dualpool_refv3.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rid in dev_ids:
                rec7 = all_out[rid]["refined_7"]
                f.write(json.dumps({"id": rid, "prediction": rec7["stem"], "atomgen_7": rec7}) + "\n")

        ev_all = evaluate_predictions(
            {rid: all_out[rid]["refined_7"]["stem"] for rid in dev_ids},
            split="dev_train", fold=None,
        )
        print(f"\n=== FULL 5-FOLD {scheme} DUAL-POOL PHASE G3 OOF (n={len(dev_ids)}) ===", flush=True)
        agg = _summarize(ev_all, f"{scheme} ALL 2766 DualPool_RefV3", extra=f" | win={dict(win_tot)}")
        summary_out.setdefault(f"{scheme}_all_2766", {})["dualpool_refv3_eval"] = agg
        summary_out.setdefault(f"{scheme}_all_2766", {})["dualpool_winner_totals"] = dict(win_tot)
        summary_out[f"{scheme}_dualpool_folds"] = fold_evals

        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(summary_out, f, indent=2)

    print(f"\n[Done] Completed 10-fold Dual-Pool evaluation in {time.perf_counter() - t0:.1f}s -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
