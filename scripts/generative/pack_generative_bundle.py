#!/usr/bin/env python3
"""Pack the unified single-interpreter Phase G3 (`v3.0.0-atomgen`) generative model bundle.

Combines strictly from `dev_train_ids` (`5 rep_folds + 5 group_folds`, zero `audit_ids` or test reads):
  - 10 Python-3.12 Factor-1 v3 fold models (`rep_folds` 0..4 + `group_folds` 0..4),
    omitting offline OOF prediction dictionaries.
  - 10 fold-strict `SurgicalCellArbitersV4` models (`SquareScaleArbiter` + `SpecialRegimePhysicsModel`
    for Edge-On `M4X4Y4` and blank frames).
  - 10 fold-strict `WyckoffPrototypeBankV3` models (`zero_formula_memorization = True`, pure-NumPy
    dual-head `predict_slab_c` trees + universal-role Wyckoff/centering modes).
  - 10 fold-strict `DirectSlabCRegressorV3` (3-seed bagged L1 `HistGradientBoostingRegressor`).
  - 10 GPU-trained `TorchColumnModeFlowV3` fold models (`g3_{scheme}_fold{0..4}_ckpt.pkl`),
    storing only `cfg`, `final_loss`, and CPU float32 NumPy `ema` weights.
  - Frozen `DualPool_RefV3` (`d = 0.35`, `C5` 3D competing-cell BIC reranker, `0.60/0.40` slab-c blend)
    inference configuration and environment provenance.

Writes a deterministic gzip-compressed pickle (`mtime=0`) and prints exact byte size and SHA256.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import pickle
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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


def fit_strip_rec_for_bank(r: Any) -> Dict[str, Any]:
    return {
        "composition": str(r.composition),
        "a": float(r.a),
        "b": float(r.b),
        "c": float(r.c),
        "gamma": float(r.gamma),
        "elements": list(r.elements),
        "frac_coords": np.asarray(r.frac_coords, dtype=np.float64),
    }


_G_SPLITS: Dict[str, Any] = {}
_G_STRIPPED: Dict[str, Dict[str, Any]] = {}
_G_ALIGNED_SO3: Dict[str, Dict[str, Any]] = {}
_G_COND: Dict[str, Dict[str, Any]] = {}
_G_CRYST: Dict[str, Dict[str, Any]] = {}
_G_VARPRO: Dict[str, Dict[str, Any]] = {}
_G_V3OBS: Dict[str, Dict[str, Any]] = {}
_G_STATIC_DF: Any = None


def fit_v3_fold_components_worker(task: Tuple[str, int, int]) -> Dict[str, Any]:
    scheme, fold, seed = task
    from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import fit_wyckoff_prototype_bank
    from src.generative.model.cell_arbiters_v4 import SurgicalCellArbitersV4
    from src.generative.model.pipeline_v3 import DirectSlabCRegressorV3

    t0 = time.perf_counter()
    fk = f"fold_{fold}"
    val_set = set(_G_SPLITS[scheme][fk])
    train_ids = [rid for rid in _G_SPLITS["dev_train_ids"] if rid not in val_set]

    # 1. Fold-strict SurgicalCellArbitersV4
    tr_aligned_rows = [_G_ALIGNED_SO3[rid] for rid in train_ids]
    arb = SurgicalCellArbitersV4(seed=seed)
    arb_info = arb.fit(tr_aligned_rows, _G_COND, _G_CRYST, _G_VARPRO, _G_V3OBS)

    # 2. Fold-strict WyckoffPrototypeBankV3 (zero formula memorization)
    bank = fit_wyckoff_prototype_bank([_G_STRIPPED[rid] for rid in train_ids])

    # 3. Fold-strict DirectSlabCRegressorV3 (3-seed bagged L1 HGB)
    dc_reg = DirectSlabCRegressorV3(n_bags=3, seed=seed).fit(
        train_ids, _G_ALIGNED_SO3, _G_COND, _G_STATIC_DF
    )

    return {
        "scheme": scheme,
        "fold": fold,
        "arbiter": arb,
        "arb_info": arb_info,
        "bank": bank,
        "direct_c": dc_reg,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _load_factor1_folds(factor1_pkl: Path, fallback_bundle: Path) -> List[Dict[str, Any]]:
    if factor1_pkl.exists():
        print(f"[pack_bundle_v3] Loading Factor-1 v3 10-fold models from {factor1_pkl}...", flush=True)
        with open(factor1_pkl, "rb") as f:
            f1_raw = pickle.load(f)
        models_src = f1_raw["models"] if "models" in f1_raw else f1_raw
        folds: List[Dict[str, Any]] = []
        for scheme in ("rep_folds", "group_folds"):
            if scheme not in models_src:
                raise KeyError(f"Missing scheme {scheme!r} in Factor-1 pickle")
            for fold in range(5):
                fk = f"fold_{fold}"
                if fk not in models_src[scheme]:
                    raise KeyError(f"Missing {scheme}/{fk} in Factor-1 pickle")
                folds.append({"scheme": scheme, "fold": fold, "model": models_src[scheme][fk]})
        return folds

    if fallback_bundle.exists():
        print(
            f"[pack_bundle_v3] Reading Factor-1 v3 10-fold models (read-only) from {fallback_bundle}...",
            flush=True,
        )
        with gzip.open(fallback_bundle, "rb") as f:
            b2 = pickle.load(f)
        folds = list(b2["factor1_folds"])
        if len(folds) != 10:
            raise ValueError(f"Expected 10 factor1_folds in {fallback_bundle}, got {len(folds)}")
        return folds

    raise FileNotFoundError(
        f"Neither Factor-1 pickle ({factor1_pkl}) nor fallback bundle ({fallback_bundle}) exists."
    )


def fit_and_pack_bundle_v3(
    factor1_pkl: Path,
    fallback_v2_bundle: Path,
    flow_dir: Path,
    out_bundle: Path,
    compresslevel: int = 6,
    workers: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    global _G_SPLITS, _G_STRIPPED, _G_ALIGNED_SO3, _G_COND, _G_CRYST, _G_VARPRO, _G_V3OBS, _G_STATIC_DF
    from src.data_interface.loader import load_train_records

    t0 = time.perf_counter()

    # 1. Load 10 Factor-1 v3 fold models
    factor1_folds = _load_factor1_folds(factor1_pkl, fallback_v2_bundle)

    # 2. Load 10 TorchColumnModeFlowV3 EMA checkpoints
    flow_folds: List[Dict[str, Any]] = []
    for scheme in ("rep_folds", "group_folds"):
        for fold in range(5):
            ckpt_path = flow_dir / f"g3_{scheme}_fold{fold}_ckpt.pkl"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing ColumnModeFlowV3 checkpoint: {ckpt_path}")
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
                        "backend": str(fs.get("backend", "torch_v3")),
                        "cfg": dict(fs["cfg"]),
                        "ema": ema_np,
                    },
                }
            )
    print(f"[pack_bundle_v3] Loaded {len(flow_folds)} ColumnModeFlowV3 EMA checkpoints.", flush=True)

    # 3. Fit 10 fold-strict v3 components (SurgicalCellArbitersV4 + WyckoffPrototypeBankV3 + DirectSlabCRegressorV3)
    print("[pack_bundle_v3] Fitting 10 fold-strict arbiters, WyckoffPrototypeBankV3, and DirectSlabCRegressorV3...", flush=True)
    _G_SPLITS = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    dev_set = set(_G_SPLITS["dev_train_ids"])
    _G_STRIPPED = {r.id: fit_strip_rec_for_bank(r) for r in load_train_records(as_numpy=False) if r.id in dev_set}
    with open(flow_dir / "dev_train_aligned_phi_v2_so3.pkl", "rb") as f:
        _G_ALIGNED_SO3 = pickle.load(f)
    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_hypotheses_and_peaks.pkl", "rb") as f:
        _G_COND = pickle.load(f)
    with open(REPO_ROOT / "src/crystallography/outputs/phase3_dev_cryst_features.pkl", "rb") as f:
        cr = pickle.load(f)
    _G_CRYST = cr["by_id"] if "by_id" in cr else cr
    with open(REPO_ROOT / "src/generative/refinement/outputs/dev_train_hyp_varpro.pkl", "rb") as f:
        _G_VARPRO = pickle.load(f)["by_id"]
    with open(REPO_ROOT / "src/generative/conditioning/outputs/dev_train_v3_observables.pkl", "rb") as f:
        _G_V3OBS = pickle.load(f)["by_id"]
    with open(REPO_ROOT / "src/learning/outputs/dev_static_features.pkl", "rb") as f:
        _G_STATIC_DF = pickle.load(f)

    jobs: List[Tuple[str, int, int]] = []
    for scheme in ("rep_folds", "group_folds"):
        base_s = seed + (0 if scheme == "rep_folds" else 100)
        for fold in range(5):
            jobs.append((scheme, fold, base_s + fold))

    n_w = max(1, min(int(workers), len(jobs)))
    if n_w > 1 and sys.platform.startswith("linux"):
        ctx_fork = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx_fork) as ex:
            fitted_list = list(ex.map(fit_v3_fold_components_worker, jobs))
    else:
        fitted_list = [fit_v3_fold_components_worker(j) for j in jobs]

    arbiter_folds: List[Dict[str, Any]] = []
    wyckoff_folds: List[Dict[str, Any]] = []
    direct_c_folds: List[Dict[str, Any]] = []
    for res in fitted_list:
        print(
            f"  Fitted {res['scheme']}/fold_{res['fold']} in {res['elapsed_s']:.1f}s "
            f"(sq_n={int(res['arb_info']['sq_n_train'])}, rect_n={int(res['arb_info']['rect_n_train'])})",
            flush=True,
        )
        arbiter_folds.append({"scheme": res["scheme"], "fold": res["fold"], "arbiter": res["arbiter"]})
        wyckoff_folds.append({"scheme": res["scheme"], "fold": res["fold"], "bank": res["bank"]})
        direct_c_folds.append({"scheme": res["scheme"], "fold": res["fold"], "regressor": res["direct_c"]})

    pkg_versions: Dict[str, str] = {}
    for pkg in ("numpy", "scipy", "scikit-learn", "pandas", "Pillow", "ase", "torch", "jarvis-tools", "pymatgen"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pass

    bundle_obj: Dict[str, Any] = {
        "bundle_format": "condcrystalflow_v3_10fold_v1",
        "model_name": "CondCrystalFlowV3-DualPoolRefV3",
        "frozen_policy": "dualpool_refv3",
        "inference_config": {
            "sq_override_thresh": 0.82,
            "enable_rect_arbiter": False,
            "enable_sq_arbiter": True,
            "enable_edge_on_m4": True,
            "c5_prob_thresh": 0.72,
            "c5_bic_margin": 0.20,
            "max_wyckoff_modes": 6,
            "n_mode_bridged_folds": 8,
            "n_ode_steps": 28,
            "top_m_refine": 3,
            "dual_pool_refine": True,
            "wyckoff_top_m_refine": 2,
            "wyckoff_energy_margin": 0.35,
            "wyckoff_on_low_or_edge": True,
            "direct_c_weight": 0.60,
            "prior_weight": 0.0,
            "refine_lattice": False,
            "snap_grid_0p01": True,
            "use_ema": True,
            "steric_push": True,
            "seed": int(seed),
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": pkg_versions,
        },
        "n_factor1_folds": len(factor1_folds),
        "n_arbiter_folds": len(arbiter_folds),
        "n_wyckoff_folds": len(wyckoff_folds),
        "n_direct_c_folds": len(direct_c_folds),
        "n_flow_folds": len(flow_folds),
        "factor1_folds": factor1_folds,
        "arbiter_folds": arbiter_folds,
        "wyckoff_folds": wyckoff_folds,
        "direct_c_folds": direct_c_folds,
        "flow_folds": flow_folds,
    }

    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_bundle.with_suffix(out_bundle.suffix + ".tmp")
    print(f"[pack_bundle_v3] Writing compressed bundle to {out_bundle} (gzip level={compresslevel})...", flush=True)
    with open(tmp_path, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=compresslevel, mtime=0) as gz_f:
            pickle.dump(bundle_obj, gz_f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, out_bundle)

    size_bytes = out_bundle.stat().st_size
    digest = sha256_file(out_bundle)
    elapsed_s = round(time.perf_counter() - t0, 2)
    info = {
        "bundle_format": "condcrystalflow_v3_10fold_v1",
        "model_name": "CondCrystalFlowV3-DualPoolRefV3",
        "bundle_filename": out_bundle.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1 << 20), 2),
        "sha256": digest,
        "n_factor1_folds": len(factor1_folds),
        "n_arbiter_folds": len(arbiter_folds),
        "n_wyckoff_folds": len(wyckoff_folds),
        "n_direct_c_folds": len(direct_c_folds),
        "n_flow_folds": len(flow_folds),
        "elapsed_s": elapsed_s,
    }
    print(
        f"[pack_bundle_v3] Done in {elapsed_s:.2f}s: {info['size_mib']} MiB ({size_bytes} bytes), SHA256={digest}",
        flush=True,
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack unified CondCrystalFlowV3 10-fold bundle.")
    ap.add_argument(
        "--factor1-pkl",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/factor1_v3_10fold.pkl"),
    )
    ap.add_argument(
        "--fallback-v2-bundle",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/condcrystalflow_v2_bundle.pkl.gz"),
    )
    ap.add_argument(
        "--flow-dir",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs"),
    )
    ap.add_argument(
        "--out-bundle",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/condcrystalflow_v3_bundle.pkl.gz"),
    )
    ap.add_argument("--compresslevel", type=int, default=6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--meta-json",
        type=str,
        default=str(REPO_ROOT / "src/generative/model/outputs/condcrystalflow_v3_bundle_meta.json"),
    )
    args = ap.parse_args()

    info = fit_and_pack_bundle_v3(
        factor1_pkl=Path(args.factor1_pkl),
        fallback_v2_bundle=Path(args.fallback_v2_bundle),
        flow_dir=Path(args.flow_dir),
        out_bundle=Path(args.out_bundle),
        compresslevel=int(args.compresslevel),
        workers=int(args.workers),
        seed=int(args.seed),
    )
    if args.meta_json:
        mp = Path(args.meta_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
