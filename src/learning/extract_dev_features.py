"""Parallel extraction & caching of static composition + image features for dev_train_ids ONLY.

Strictly respects `data/splits/splits_v1.json`: `audit_ids` are NEVER loaded or processed here.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data_interface.loader import REPO_ROOT, load_train_records
from src.learning.composition_features import extract_composition_features, extract_composition_meta
from src.learning.image_features import extract_image_features

SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"
OUT_DIR = REPO_ROOT / "src" / "learning" / "outputs"
CACHE_PATH = OUT_DIR / "dev_static_features.pkl"


def _worker_extract(task: Tuple[str, str, str]) -> Tuple[str, Dict[str, float], Dict[str, float], Dict[str, str]]:
    """Worker: load image from path, extract composition + image features."""
    from PIL import Image

    rid, img_path, comp = task
    with Image.open(img_path) as im:
        arr = np.asarray(im, dtype=np.uint8)
    cf = extract_composition_features(comp)
    cm = extract_composition_meta(comp)
    imf = extract_image_features(arr)
    return rid, cf, imf, cm


def build_dev_feature_cache(max_workers: int = 24) -> Path:
    t0 = time.time()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    dev_ids = set(splits["dev_train_ids"])
    audit_ids = set(splits["audit_ids"])
    assert len(dev_ids & audit_ids) == 0

    all_recs = load_train_records(as_numpy=False)
    dev_recs = [r for r in all_recs if r.id in dev_ids]
    assert len(dev_recs) == len(dev_ids), f"Expected {len(dev_ids)}, got {len(dev_recs)}"

    tasks = [(r.id, r.image_path, r.composition) for r in dev_recs]
    rec_by_id = {r.id: r for r in dev_recs}

    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for rid, cf, imf, cm in ex.map(_worker_extract, tasks, chunksize=16):
            r = rec_by_id[rid]
            row: Dict[str, Any] = {
                "id": rid,
                "composition": r.composition,
                "a": float(r.a),
                "b": float(r.b),
                "c": float(r.c),
                "gamma": float(r.gamma),
                "rep_fold": int(splits["id_to_rep_fold"][rid]),
                "group_fold": int(splits["id_to_group_fold"][rid]),
            }
            for k, v in cm.items():
                row[f"meta_{k}"] = v
            row.update(cf)
            row.update(imf)
            rows.append(row)

    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(CACHE_PATH)
    dt = time.time() - t0
    comp_cols = [c for c in df.columns if c.startswith("comp_")]
    img_cols = [c for c in df.columns if c.startswith(("img_", "ac_", "ac2d_", "fft_", "col_", "motif_"))]
    print(
        f"Cached {len(df)} dev_train rows ({len(comp_cols)} comp + {len(img_cols)} img features) "
        f"to {CACHE_PATH} in {dt:.2f}s"
    )
    return CACHE_PATH


if __name__ == "__main__":
    build_dev_feature_cache()
