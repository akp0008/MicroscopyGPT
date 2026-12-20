#!/usr/bin/env python3
"""Pack the unified single-interpreter Phase G2/G3 generative model bundle.

Combines:
  - 10 Python-3.12 Factor-1 v3 fold models (`rep_folds` 0..4 + `group_folds` 0..4),
    omitting offline OOF prediction dictionaries.
  - 10 GPU-trained `CondCrystalFlowV2Net` fold models (`rep_folds` 0..4 + `group_folds` 0..4),
    storing only `cfg`, `final_loss`, and CPU float32 NumPy `ema` weights (omitting duplicate
    non-EMA `net` weights to keep the release asset compact and warning-free under `pickle.load`).
  - Frozen `FIXED-CELL REFINED` inference configuration and environment provenance.

Writes a deterministic gzip-compressed pickle (`mtime=0`) and prints exact byte size and SHA256.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensor_to_numpy_f32(val: Any) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return np.ascontiguousarray(val, dtype=np.float32)
    return np.ascontiguousarray(val.detach().cpu().numpy(), dtype=np.float32)


def pack_bundle(
    factor1_pkl: Path,
    flow_dir: Path,
    out_bundle: Path,
    compresslevel: int = 6,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not factor1_pkl.exists():
        raise FileNotFoundError(f"Factor-1 v3 pickle not found: {factor1_pkl}")

    print(f"[pack_bundle] Loading Factor-1 v3 10-fold models from {factor1_pkl}...", flush=True)
    with open(factor1_pkl, "rb") as f:
        f1_raw = pickle.load(f)
    models_src = f1_raw["models"] if "models" in f1_raw else f1_raw

    factor1_folds: List[Dict[str, Any]] = []
    flow_folds: List[Dict[str, Any]] = []

    for scheme in ("rep_folds", "group_folds"):
        if scheme not in models_src:
            raise KeyError(f"Missing scheme {scheme!r} in Factor-1 pickle")
        for fold in range(5):
            fk = f"fold_{fold}"
            if fk not in models_src[scheme]:
                raise KeyError(f"Missing {scheme}/{fk} in Factor-1 pickle")
            factor1_folds.append(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "model": models_src[scheme][fk],
                }
            )

            ckpt_path = flow_dir / f"g2_{scheme}_fold{fold}_ckpt.pkl"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing CondCrystalFlowV2 checkpoint: {ckpt_path}")
            with open(ckpt_path, "rb") as cf:
                ck = pickle.load(cf)
            fs = ck["flow_state"]
            ema_np = {k: _tensor_to_numpy_f32(v) for k, v in fs["ema"].items()}
            flow_folds.append(
                {
                    "scheme": scheme,
                    "fold": fold,
                    "final_loss": float(ck.get("final_loss", 0.0)),
                    "flow_state": {
                        "backend": str(fs.get("backend", "torch_v2")),
                        "cfg": dict(fs["cfg"]),
                        "ema": ema_np,
                    },
                }
            )

    pkg_versions: Dict[str, str] = {}
    for pkg in ("numpy", "scipy", "scikit-learn", "pandas", "Pillow", "ase", "torch", "jarvis-tools", "pymatgen"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pass

    bundle_obj: Dict[str, Any] = {
        "bundle_format": "condcrystalflow_v2_10fold_v1",
        "model_name": "CondCrystalFlowV2-FixedCellRefined",
        "frozen_policy": "fixed_refined",
        "inference_config": {
            "n_ode_steps": 28,
            "top_m_refine": 4,
            "refine_lattice": False,
            "refine_max_iter": 35,
            "snap_grid_0p01": True,
            "use_ema": True,
            "steric_push": True,
            "seed": 42,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": pkg_versions,
        },
        "n_factor1_folds": len(factor1_folds),
        "n_flow_folds": len(flow_folds),
        "factor1_folds": factor1_folds,
        "flow_folds": flow_folds,
    }

    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_bundle.with_suffix(out_bundle.suffix + ".tmp")
    print(f"[pack_bundle] Writing compressed bundle to {out_bundle} (gzip level={compresslevel})...", flush=True)
    with open(tmp_path, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=compresslevel, mtime=0) as gz_f:
            pickle.dump(bundle_obj, gz_f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, out_bundle)

    size_bytes = out_bundle.stat().st_size
    digest = sha256_file(out_bundle)
    elapsed_s = round(time.perf_counter() - t0, 2)
    info = {
        "bundle_path": str(out_bundle),
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1 << 20), 2),
        "sha256": digest,
        "n_factor1_folds": len(factor1_folds),
        "n_flow_folds": len(flow_folds),
        "elapsed_s": elapsed_s,
    }
    print(f"[pack_bundle] Done in {elapsed_s:.2f}s: {info['size_mib']} MiB ({size_bytes} bytes), SHA256={digest}", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack unified CondCrystalFlow v2 10-fold bundle.")
    ap.add_argument(
        "--factor1-pkl",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/factor1_v3_10fold_py312.pkl"),
    )
    ap.add_argument(
        "--flow-dir",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs"),
    )
    ap.add_argument(
        "--out-bundle",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/condcrystalflow_v2_bundle.pkl.gz"),
    )
    ap.add_argument("--compresslevel", type=int, default=6)
    ap.add_argument("--meta-json", type=str, default="")
    args = ap.parse_args()

    info = pack_bundle(
        factor1_pkl=Path(args.factor1_pkl),
        flow_dir=Path(args.flow_dir),
        out_bundle=Path(args.out_bundle),
        compresslevel=int(args.compresslevel),
    )
    if args.meta_json:
        mp = Path(args.meta_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
