#!/usr/bin/env python3
"""Frozen Phase 3 official test inference & JARVIS-Leaderboard submission packager.

Strict Zero-Leakage Guarantee:
  - Loads official test inputs strictly via `src.data_interface.loader.load_test_inputs(as_numpy=True)`.
  - Passes ONLY `(image, question, composition)` tuples (`env.inputs`) to the frozen
    `Phase3Predictor` (`phase3_model_bundle.pkl`, `decision_mode="grid_l1_opt"`,
    `use_calibrated=True`, `route_edge_on_mxy=True`).
  - Never accesses any ground-truth test files, quarantined parquets, or benchmark archives.
  - Produces a deterministic ZIP archive containing sole member `AI-AtomGen-stem_a-c2db-test-mae.csv`
    with exact 2-column header `id,prediction` in canonical test ID order.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

from src.data_interface.loader import REPO_ROOT, load_test_inputs
from src.learning.infer_pipeline import PHASE3_BUNDLE_PATH, Phase3Predictor

OFFICIAL_ZIP_NAME = "AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
OFFICIAL_INNER_CSV_NAME = "AI-AtomGen-stem_a-c2db-test-mae.csv"
DEFAULT_CONTRIB_ZIP = REPO_ROOT / "contributions" / "iitr_physics_crystvarpro" / OFFICIAL_ZIP_NAME


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_deterministic_submission_zip(
    ids: List[str],
    preds: List[float],
    zip_path: Path,
) -> str:
    """Write deterministic 1-member zip containing `AI-AtomGen-stem_a-c2db-test-mae.csv`."""
    assert len(ids) == len(preds) == 352, f"Expected 352 official test rows, got {len(ids)} / {len(preds)}"
    arr = np.asarray(preds, dtype=np.float64)
    assert np.all(np.isfinite(arr)), "Non-finite prediction detected!"
    assert float(arr.min()) >= 1.5 and float(arr.max()) <= 20.0, f"Out-of-range predictions: [{arr.min()}, {arr.max()}]"

    buf = io.StringIO()
    buf.write("id,prediction\n")
    for rid, p in zip(ids, arr):
        buf.write(f"{rid},{float(p):.4f}\n" if abs(p - round(p, 2)) > 1e-9 else f"{rid},{float(p):.2f}\n")
    csv_bytes = buf.getvalue().encode("utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    zi = zipfile.ZipInfo(filename=OFFICIAL_INNER_CSV_NAME, date_time=(2026, 12, 19, 0, 0, 0))
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zi, csv_bytes)
    return sha256_file(zip_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen Phase 3 JARVIS-Leaderboard submission zip.")
    parser.add_argument("--bundle", type=str, default=str(PHASE3_BUNDLE_PATH), help="Path to frozen model bundle.")
    parser.add_argument("--output-zip", type=str, default=str(DEFAULT_CONTRIB_ZIP), help="Primary output .csv.zip path.")
    parser.add_argument("--copy-zip", type=str, default="", help="Optional mirror path to copy the generated .csv.zip.")
    parser.add_argument("--timing-json", type=str, default="", help="Optional JSON file to write measured runtime & SHA256.")
    parser.add_argument("--max-workers", type=int, default=32, help="Parallel worker count for feature extraction.")
    args = parser.parse_args()

    bundle_path = Path(args.bundle)
    out_zip = Path(args.output_zip)

    t0 = time.perf_counter()
    test_envs = load_test_inputs(as_numpy=True)
    test_ids = [env.id for env in test_envs]
    inputs_list = [env.inputs for env in test_envs]

    predictor = Phase3Predictor(
        bundle_path=bundle_path,
        decision_mode="grid_l1_opt",
        use_calibrated=True,
        route_edge_on_mxy=True,
        run_selective_lm=True,
    )
    preds = predictor.predict_batch(inputs_list, max_workers=args.max_workers)
    elapsed_s = time.perf_counter() - t0

    zip_sha = write_deterministic_submission_zip(test_ids, preds, out_zip)
    if args.copy_zip:
        copy_path = Path(args.copy_zip)
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_zip, copy_path)

    arr = np.asarray(preds, dtype=np.float64)
    summary = {
        "bundle_path": str(bundle_path),
        "bundle_version": predictor.version,
        "bundle_sha256": sha256_file(bundle_path),
        "n_folds": len(predictor.folds),
        "decision_mode": "grid_l1_opt",
        "use_calibrated": True,
        "route_edge_on_mxy": True,
        "n_test": len(test_ids),
        "output_zip": str(out_zip),
        "zip_sha256": zip_sha,
        "time_taken_seconds": round(elapsed_s, 2),
        "pred_stats": {
            "min": round(float(arr.min()), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(arr.mean()), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(arr.max()), 4),
            "std": round(float(arr.std()), 4),
            "frac_on_0p01_grid": round(float(np.mean(np.abs(arr - np.round(arr, 2)) <= 1e-9)), 4),
        },
    }
    if args.timing_json:
        tp = Path(args.timing_json)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
