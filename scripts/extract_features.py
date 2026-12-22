#!/usr/bin/env python3
"""Precompute training-split periodicity, basis-convention, and 128x128 image caches.

Reads the 3,155 training records via `src.crystalflownet.data.loader.load_train_records`
and writes:
  - `data/cache/train_img128.npz` (`(3155, 4, 128, 128)` FP16 4-channel STEM representation)
  - `data/cache/train_orbits.pkl` (candidate 2D unit-cell bases and symmetry/Fourier vectors)
  - `data/cache/train_conventions.pkl` (basis-convention, stoichiometry, and pairwise tensors)
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predict import MAX_HYPS_V5, extract_v5_img128_tensor
from src.crystalflownet.conditioning.orbit_proposals import extract_v5_orbit_measurements
from src.crystalflownet.crystallography.convention_features import extract_all_v5_convention_features
from src.crystalflownet.data.loader import load_train_records


def _worker(task: Tuple[str, np.ndarray, str]) -> Tuple[str, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    rid, img_u8, comp = task
    img128 = extract_v5_img128_tensor(img_u8)
    oent = extract_v5_orbit_measurements(
        img_u8,
        comp,
        max_clusters=MAX_HYPS_V5,
        image_out_size=128,
        grid_size=32,
        include_primary_unit_cell_field=False,
        compute_physics_vectors=True,
    )
    cent = extract_all_v5_convention_features(
        img_u8,
        comp,
        oent["hypotheses"],
        max_candidates=MAX_HYPS_V5,
    )
    return rid, img128, oent, cent


def main() -> None:
    ap = argparse.ArgumentParser(description="Build training feature caches for CrystalFlowNet.")
    ap.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "cache")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    records = load_train_records()
    tasks = [(str(r.id), np.asarray(r.image, dtype=np.uint8), str(r.composition)) for r in records]

    ids: List[str] = []
    imgs: List[np.ndarray] = []
    orbits_by_id: Dict[str, Dict[str, Any]] = {}
    convs_by_id: Dict[str, Dict[str, Any]] = {}

    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        for rid, img128, oent, cent in pool.map(_worker, tasks, chunksize=8):
            ids.append(rid)
            imgs.append(img128)
            orbits_by_id[rid] = oent
            convs_by_id[rid] = cent

    np.savez_compressed(
        args.cache_dir / "train_img128.npz",
        ids=np.asarray(ids),
        img_128_f16=np.stack(imgs, axis=0).astype(np.float16),
    )
    with open(args.cache_dir / "train_orbits.pkl", "wb") as f:
        pickle.dump({"by_id": orbits_by_id}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(args.cache_dir / "train_conventions.pkl", "wb") as f:
        pickle.dump({"by_id": convs_by_id}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Wrote feature caches for {len(ids)} training structures to {args.cache_dir}")


if __name__ == "__main__":
    main()
