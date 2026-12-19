#!/usr/bin/env python3
"""Clean-checkout orchestrator for Stage [5/6] of training reproduction.

In a clean checkout, Stage [4/6] (`python -m src.crystallography.motif_and_rules`)
writes `src/crystallography/outputs/phase3_dev_cryst_features.pkl` directly
(without creating the historical Phase 2 artifact `phase2_dev_cryst_features.pkl`).
Because `src/solver/phase2_pipeline.py` is frozen, this wrapper drives its three
public functions with explicit paths:

  1. `run_dev_forward_only(...)`: computes per-candidate forward-model features
     (`fwd_rmse`, `cal_rmse`, `xpred_*`, `bic_score`, `weak_z_snr`, selective
     Trust-Region LM) strictly from `splits_v1.json` + `phase2_dev_candidates.pkl`
     (no crystallography dependency).
  2. `build_phase2_dev_merged(cryst_pkl_path=".../phase3_dev_cryst_features.pkl")`:
     materializes `src/solver/outputs/phase2_dev_merged.pkl` carrying all exact
     `id` + `solver_*` columns. (`phase3_dev_cryst_features.pkl` shares the exact
     `{"by_id", "metadata"}` schema, sets `basis_source="geometry_phase2_candidates"`,
     contains zero `solver_*` keys, and is compatible with 2-arg
     `annotate_candidates_with_cryst_rules`.)
  3. `build_phase3_dev_merged(...)`: reads only `id` + `solver_*` columns from
     `phase2_dev_merged.pkl`, then re-attaches the full Phase 3 crystallography
     summary, 4-arg candidate annotations (`cand_areas_A2`, `cand_active_cols`),
     and solver-crystallography site-capacity / covalent-packing cross-ratios to
     produce `src/solver/outputs/phase3_dev_merged.pkl`.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Stage [5/6] solver forward scoring and Phase 3 dev-train merge in a clean checkout."
    )
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--splits-path", type=str, default="data/splits/splits_v1.json")
    ap.add_argument(
        "--geom-pkl",
        type=str,
        default="src/geometry/outputs/phase2_dev_candidates.pkl",
    )
    ap.add_argument(
        "--cryst-p3-pkl",
        type=str,
        default="src/crystallography/outputs/phase3_dev_cryst_features.pkl",
    )
    ap.add_argument("--output-dir", type=str, default="src/solver/outputs")
    ap.add_argument(
        "--keep-forward-cache",
        action="store_true",
        help="Retain intermediate _phase2_dev_solver_forward.pkl after merge.",
    )
    args = ap.parse_args()

    from src.solver.phase2_pipeline import (
        build_phase2_dev_merged,
        build_phase3_dev_merged,
        run_dev_forward_only,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fwd_cache = str(out_dir / "_phase2_dev_solver_forward.pkl")
    p2_merged = str(out_dir / "phase2_dev_merged.pkl")

    t0 = time.perf_counter()
    print(f"[5a/6] Running solver forward-model scoring (workers={args.workers})...", flush=True)
    run_dev_forward_only(
        splits_path=args.splits_path,
        geom_pkl_path=args.geom_pkl,
        cache_path=fwd_cache,
        max_workers=args.workers,
    )
    t1 = time.perf_counter()

    print(
        f"[5b/6] Materializing solver columns in {p2_merged} using {args.cryst_p3_pkl}...",
        flush=True,
    )
    build_phase2_dev_merged(
        splits_path=args.splits_path,
        geom_pkl_path=args.geom_pkl,
        cryst_pkl_path=args.cryst_p3_pkl,
        forward_cache_path=fwd_cache,
        output_dir=str(out_dir),
        max_workers=args.workers,
    )
    t2 = time.perf_counter()

    print(
        "[5c/6] Building final Phase 3 merged dev table with full 4-arg annotations & cross-ratios...",
        flush=True,
    )
    metrics = build_phase3_dev_merged(
        splits_path=args.splits_path,
        geom_pkl_path=args.geom_pkl,
        cryst_p3_pkl_path=args.cryst_p3_pkl,
        phase2_merged_pkl_path=p2_merged,
        output_dir=str(out_dir),
    )
    t3 = time.perf_counter()

    if not args.keep_forward_cache:
        Path(fwd_cache).unlink(missing_ok=True)

    summary = {
        "forward_only_s": round(t1 - t0, 2),
        "phase2_materialization_s": round(t2 - t1, 2),
        "phase3_merge_s": round(t3 - t2, 2),
        "total_stage5_s": round(t3 - t0, 2),
        "summary_shape": metrics["summary_shape"],
        "candidates_shape": metrics["candidates_shape"],
        "cryst_rule_all_mae": metrics["cryst_rule_all_mae"],
        "all_2766_oracle_mae": metrics["all_2766_oracle_mae"],
    }
    print("[5/6] Solver dev-merge summary:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
