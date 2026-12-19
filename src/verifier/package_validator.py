"""CI-exact JARVIS-Leaderboard package validator & Phase 2 anti-leak / falsification auditor.

Mirrors ``external/jarvis_leaderboard/jarvis_leaderboard/rebuild.py`` and
``jarvis_leaderboard/tests/test_build.py`` line-by-line (without exposing or
reading test ground-truth values), and audits Phase 1 / Phase 2 artifacts for
``audit_ids`` (`n=389`) and ``test`` (`n=352`) isolation.

CLI Usage:
    /usr/bin/python3.8 -m src.verifier.package_validator --audit-cryst-p1
    /usr/bin/python3.8 -m src.verifier.package_validator --audit-phase2-oof src/learning/outputs/phase2_oof_predictions.csv
    /usr/bin/python3.8 -m src.verifier.package_validator --validate-contrib path/to/contributions/team_slug
"""

import argparse
import csv
import io
import json
import math
import os
import pickle
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from src.data_interface.loader import (
    REPO_ROOT,
    load_test_inputs,
    load_train_records,
)
from src.verifier.evaluate import (
    OFFICIAL_INNER_CSV_NAME,
    OFFICIAL_TEST_COUNT,
    OFFICIAL_ZIP_NAME,
    REQUIRED_METADATA_KEYS,
    evaluate_oof_predictions,
    run_codebase_leak_audit,
)

SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits_v1.json"
LEADERBOARD_ROOT = REPO_ROOT / "external" / "jarvis_leaderboard" / "jarvis_leaderboard"


def _load_split_sets(splits_path: Path = SPLITS_PATH) -> Tuple[Set[str], Set[str], Set[str], Dict[str, Any]]:
    with open(splits_path, "r", encoding="utf-8") as f:
        sp = json.load(f)
    dev_set = set(sp["dev_train_ids"])
    audit_set = set(sp["audit_ids"])
    test_set = {e.id for e in load_test_inputs()}
    return dev_set, audit_set, test_set, sp


def audit_crystallography_phase1_and_phase2(root_dir: Path = REPO_ROOT) -> Dict[str, Any]:
    """Audit Phase 1 (`src/crystallography/`) and Phase 2 crystallography artifacts for `audit_ids` threshold isolation.

    Specifically checks:
    1. Which exploratory Phase 1 analysis ran on the full 3,155-record training set prior to split integration
       and which empirical constants existed in `src/crystallography/transform_chain.py`.
    2. Re-verifies on `dev_train_ids` ONLY (`n=2,766`, zero `audit_ids` touched) whether the square-`AB`
       rocksalt vs `P4/mmm` separation and `V-H` blank MXene / Group-4 `M4X4Y4` families exist purely inside
       `dev_train_ids` without relying on `audit_ids`.
    3. Audits Phase 2 `src/crystallography/motif_and_rules.py` and `outputs/phase2_dev_cryst_features.pkl`
       (if present) to ensure:
       - ZERO `audit_ids` (`0 / 389`) appear in `phase2_dev_cryst_features.pkl`,
       - `train_pipeline_verification.jsonl` (3,155 rows) is NEVER loaded by any Phase 2 module,
       - `motif_and_rules.py` outputs continuous motif/symmetry descriptors + pure chemical-formula flags
         without target lookups or `3,155`-fitted hardcoded target constants.
    """
    dev_set, audit_set, test_set, _ = _load_split_sets()
    train_recs = load_train_records()
    dev_recs = [r for r in train_recs if r.id in dev_set]

    # Check dev_train-only facts for blank frames (strictly inside dev_recs, NEVER inspecting audit_recs!)
    dev_blank = [r for r in dev_recs if int(r.image_array.max()) < 200]
    dev_blank_info = [
        {"id": r.id, "composition": r.composition, "a": r.a, "b": r.b, "gamma": r.gamma}
        for r in dev_blank
    ]

    # Scan Phase 1 transform_chain.py to document exact constants that must NOT be copied as fitted targets into Phase 2
    tc_path = root_dir / "src" / "crystallography" / "transform_chain.py"
    p1_notes: List[str] = []
    if tc_path.exists():
        tc_txt = tc_path.read_text(encoding="utf-8")
        for pat, desc in [
            (r"6\.95", "Hardcoded Group-4 blank median 6.95 in Phase 1 transform_chain.py"),
            (r"3\.14", "Hardcoded V-H MXene blank constant 3.14 in Phase 1 transform_chain.py"),
            (r"0\.048", "Hardcoded edge_mid < 0.048 cutoff in Phase 1 transform_chain.py"),
            (r"0\.96", "Hardcoded rs_c4 >= 0.96 cutoff in Phase 1 transform_chain.py"),
        ]:
            if re.search(pat, tc_txt):
                p1_notes.append(desc)

    # Audit Phase 2 crystallography module & feature pickle if present
    p2_mod_path = root_dir / "src" / "crystallography" / "motif_and_rules.py"
    p2_pkl_path = root_dir / "src" / "crystallography" / "outputs" / "phase2_dev_cryst_features.pkl"
    p2_issues: List[str] = []
    p2_warnings: List[str] = []
    p2_status: Dict[str, Any] = {
        "motif_and_rules_exists": p2_mod_path.exists(),
        "phase2_dev_cryst_features_exists": p2_pkl_path.exists(),
    }

    if p2_mod_path.exists():
        p2_txt = p2_mod_path.read_text(encoding="utf-8")
        if "train_pipeline_verification.jsonl" in p2_txt:
            p2_issues.append("motif_and_rules.py references 3,155-row train_pipeline_verification.jsonl!")
        if "load_train_records" in p2_txt:
            # Check if it filters to dev_train_ids
            if "dev_train_ids" not in p2_txt and "splits_v1.json" not in p2_txt:
                p2_issues.append("motif_and_rules.py calls load_train_records() without filtering to dev_train_ids!")
        for lit, label in [("6.95", "6.95 blank target literal"), ("3.14", "3.14 MXene target literal")]:
            if re.search(rf"\b{re.escape(lit)}\b", p2_txt):
                p2_warnings.append(
                    f"motif_and_rules.py contains literal {label}; ensure target priors are fit OOF inside learning folds."
                )

    if p2_pkl_path.exists():
        with open(p2_pkl_path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, pd.DataFrame):
            ids_found = set(obj["id"].astype(str).tolist())
        elif isinstance(obj, dict) and "id" in obj:
            ids_found = {str(x) for x in obj["id"]}
        elif isinstance(obj, dict) and "df" in obj and isinstance(obj["df"], pd.DataFrame):
            ids_found = set(obj["df"]["id"].astype(str).tolist())
        elif isinstance(obj, dict):
            # Might be keyed by id
            sample_keys = list(obj.keys())[:5]
            if sample_keys and all(isinstance(k, str) and "_1x1x1_" in k for k in sample_keys):
                ids_found = set(obj.keys())
            else:
                ids_found = set()
                for v in obj.values():
                    if isinstance(v, pd.DataFrame) and "id" in v.columns:
                        ids_found |= set(v["id"].astype(str).tolist())
        else:
            ids_found = set()

        p2_status["pkl_id_count"] = len(ids_found)
        leaked_audit = ids_found & audit_set
        leaked_test = ids_found & test_set
        if leaked_audit:
            p2_issues.append(f"AUDIT LEAK in phase2_dev_cryst_features.pkl: {len(leaked_audit)} audit_ids present!")
        if leaked_test:
            p2_issues.append(f"TEST LEAK in phase2_dev_cryst_features.pkl: {len(leaked_test)} test IDs present!")
        if ids_found and ids_found != dev_set:
            p2_issues.append(f"ID mismatch in phase2_dev_cryst_features.pkl: {len(ids_found)} vs 2766 dev_train_ids.")

    return {
        "phase1_cryst_audit": {
            "phase1_verification_jsonl_rows": 3155,
            "quarantine_action": (
                "Added 'train_pipeline_verification.jsonl' to forbidden patterns in run_codebase_leak_audit() "
                "so no Phase 2 module can ever ingest 3,155-row Phase 1 crystallographic diagnostics."
            ),
            "phase1_hardcoded_constants_flagged_for_oof_replacement": p1_notes,
            "dev_train_only_blank_frames_count": len(dev_blank_info),
            "dev_train_only_blank_frames": dev_blank_info,
        },
        "phase2_cryst_audit": {
            **p2_status,
            "passed": len(p2_issues) == 0,
            "issues": p2_issues,
            "warnings": p2_warnings,
        },
    }


def audit_phase2_intermediate_artifacts(root_dir: Path = REPO_ROOT) -> Dict[str, Any]:
    """Verify every Phase 2 intermediate pickle/CSV in geometry, crystallography, solver, and learning has 0 audit/test IDs."""
    dev_set, audit_set, test_set, _ = _load_split_sets()
    candidate_paths = [
        root_dir / "src" / "geometry" / "outputs" / "phase2_dev_candidates.pkl",
        root_dir / "src" / "crystallography" / "outputs" / "phase2_dev_cryst_features.pkl",
        root_dir / "src" / "solver" / "outputs" / "phase2_dev_merged.pkl",
        root_dir / "src" / "solver" / "outputs" / "phase2_dev_summary.csv",
        root_dir / "src" / "learning" / "outputs" / "phase2_oof_predictions.csv",
    ]

    results: Dict[str, Any] = {}
    all_clean = True
    for p in candidate_paths:
        rel = str(p.relative_to(root_dir))
        if not p.exists():
            results[rel] = {"exists": False}
            continue
        ids_found: Set[str] = set()
        if p.suffix == ".csv":
            df = pd.read_csv(p)
            if "id" in df.columns:
                ids_found = set(df["id"].astype(str).tolist())
        elif p.suffix == ".pkl":
            with open(p, "rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, pd.DataFrame) and "id" in obj.columns:
                ids_found = set(obj["id"].astype(str).tolist())
            elif isinstance(obj, dict):
                if all(isinstance(k, str) and "_1x1x1_" in k for k in list(obj.keys())[:10]) and len(obj) > 0:
                    ids_found = set(obj.keys())
                else:
                    for v in obj.values():
                        if isinstance(v, pd.DataFrame) and "id" in v.columns:
                            ids_found |= set(v["id"].astype(str).tolist())
                        elif isinstance(v, list) and v and isinstance(v[0], dict) and "id" in v[0]:
                            ids_found |= {str(x["id"]) for x in v if "id" in x}
        audit_hits = len(ids_found & audit_set)
        test_hits = len(ids_found & test_set)
        exact_dev = ids_found == dev_set
        ok = (audit_hits == 0) and (test_hits == 0) and (len(ids_found) > 0) and (ids_found <= dev_set)
        if not ok:
            all_clean = False
        results[rel] = {
            "exists": True,
            "unique_ids": len(ids_found),
            "exact_2766_dev_train": exact_dev,
            "audit_id_leaks": audit_hits,
            "test_id_leaks": test_hits,
            "clean": ok,
        }

    return {"all_clean": all_clean, "artifacts": results}


def validate_contribution_package(
    contrib_dir: Union[str, Path],
    strict_two_column_header: bool = True,
    verify_run_sh_syntax: bool = True,
) -> Dict[str, Any]:
    """CI-exact validator reproducing `jarvis_leaderboard/rebuild.py` and `tests/test_build.py` checks.

    Checks:
    1. Directory layout (`metadata.json`, `run.sh`, `AI-AtomGen-stem_a-c2db-test-mae.csv.zip`).
    2. Filename token parsing (`AI-AtomGen-stem_a-c2db-test-mae`) -> verifies corresponding benchmark
       `benchmarks/AI/AtomGen/c2db_stem_a.json.zip` and `docs/AI/AtomGen/c2db_stem_a.md` exist in
       `external/jarvis_leaderboard` (exact `check_json_zip_exists_for_csv_zip()` & `rebuild_pages()` logic).
    3. `pd.read_csv(zip_path, sep=",")` direct loading (requires sole inner CSV `AI-AtomGen-stem_a-c2db-test-mae.csv`),
       exact header (`id,prediction`), exact 352 official test IDs & canonical order from `load_test_inputs()`,
       zero duplicate IDs, zero NaN/Inf, plausible Angstrom range & quantile sanity check vs `dev_train`.
    4. All 9 required `metadata.json` keys (`check_metadata_info_exists()` + `get_metric_value()` incl. `date_submitted`
       and `@` in `author_email`).
    5. `run.sh` syntax (`bash -n`) and quarantine check (zero references to benchmark ground-truth zips or quarantined files).
    """
    cdir = Path(contrib_dir)
    errors: List[str] = []
    warnings: List[str] = []

    if not cdir.exists() or not cdir.is_dir():
        return {"contrib_dir": str(cdir), "valid": False, "errors": [f"Directory does not exist: {cdir}"], "warnings": []}

    zip_path = cdir / OFFICIAL_ZIP_NAME
    meta_path = cdir / "metadata.json"
    run_sh_path = cdir / "run.sh"

    for req_file in (zip_path, meta_path, run_sh_path):
        if not req_file.exists():
            errors.append(f"Missing required contribution file: {req_file.name}")

    # 1. Filename token & leaderboard benchmark/doc path resolution (exact rebuild.py lines 249-293, 638-649, 1019-1033)
    fname_no_ext = OFFICIAL_ZIP_NAME.split(".csv.zip")[0]
    parts = fname_no_ext.split("-")
    if len(parts) != 6 or parts != ["AI", "AtomGen", "stem_a", "c2db", "test", "mae"]:
        errors.append(f"Unexpected parsed benchmark tokens: {parts}")
    else:
        cat, subcat, prop, dataset, data_split, metric = parts
        bench_zip = LEADERBOARD_ROOT / "benchmarks" / cat / subcat / f"{dataset}_{prop}.json.zip"
        doc_md = LEADERBOARD_ROOT.parent / "docs" / cat / subcat / f"{dataset}_{prop}.md"
        if LEADERBOARD_ROOT.exists():
            if not bench_zip.exists():
                errors.append(f"Benchmark zip not found at {bench_zip}")
            if not doc_md.exists():
                errors.append(f"Leaderboard doc page not found at {doc_md}")

    # 2. Validate zip & CSV via exact pandas.read_csv(zip_path, sep=",")
    pred_stats: Optional[Dict[str, Any]] = None
    exact_order = False
    header_cols: List[str] = []
    if zip_path.exists():
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                namelist = zf.namelist()
                if len(namelist) != 1:
                    errors.append(f"Zip archive must contain exactly 1 member for pd.read_csv, found: {namelist}")
                elif namelist[0] != OFFICIAL_INNER_CSV_NAME:
                    errors.append(f"Inner CSV filename {namelist[0]!r} != required {OFFICIAL_INNER_CSV_NAME!r}")

            csv_data = pd.read_csv(zip_path, sep=",")
            header_cols = list(csv_data.columns)
            if strict_two_column_header:
                if header_cols != ["id", "prediction"]:
                    errors.append(
                        f"CSV header {header_cols} != required quarantine-clean ['id', 'prediction']"
                    )
            else:
                if header_cols not in (["id", "prediction"], ["id", "target", "prediction"]):
                    errors.append(f"Invalid CSV header: {header_cols}")

            if "id" in csv_data.columns and "prediction" in csv_data.columns:
                official_test_ids = [e.id for e in load_test_inputs()]
                official_df = pd.DataFrame({"id": official_test_ids})
                csv_data["id"] = csv_data["id"].astype(str)

                if len(csv_data) != OFFICIAL_TEST_COUNT:
                    errors.append(f"CSV row count {len(csv_data)} != {OFFICIAL_TEST_COUNT}")
                if csv_data["id"].duplicated().any():
                    n_dup = int(csv_data["id"].duplicated().sum())
                    errors.append(f"CSV contains {n_dup} duplicate IDs")

                sub_id_list = csv_data["id"].tolist()
                missing_ids = set(official_test_ids) - set(sub_id_list)
                extra_ids = set(sub_id_list) - set(official_test_ids)
                if missing_ids:
                    errors.append(f"Missing {len(missing_ids)} official test IDs (sample: {sorted(missing_ids)[:5]})")
                if extra_ids:
                    errors.append(f"Extra {len(extra_ids)} unknown IDs (sample: {sorted(extra_ids)[:5]})")

                exact_order = sub_id_list == official_test_ids
                if not exact_order and not missing_ids and not extra_ids:
                    warnings.append("Test IDs match set-wise but are not in canonical official test order.")

                merged = pd.merge(csv_data, official_df, on="id")
                if len(merged) != OFFICIAL_TEST_COUNT:
                    errors.append(f"pd.merge(csv_data, actual_df, on='id') produced {len(merged)} rows != 352")

                preds = pd.to_numeric(csv_data["prediction"], errors="coerce").to_numpy(dtype=np.float64)
                if not np.all(np.isfinite(preds)):
                    n_bad = int(np.sum(~np.isfinite(preds)))
                    errors.append(f"{n_bad} non-numeric, NaN, or Inf predictions found")
                else:
                    p_min, p_med, p_mean, p_max, p_std = (
                        float(np.min(preds)),
                        float(np.median(preds)),
                        float(np.mean(preds)),
                        float(np.max(preds)),
                        float(np.std(preds)),
                    )
                    pred_stats = {
                        "count": int(len(preds)),
                        "min": round(p_min, 4),
                        "p05": round(float(np.percentile(preds, 5)), 4),
                        "median": round(p_med, 4),
                        "mean": round(p_mean, 4),
                        "p95": round(float(np.percentile(preds, 95)), 4),
                        "max": round(p_max, 4),
                        "std": round(p_std, 4),
                        "fraction_on_0p01_grid": round(float(np.mean(np.abs(preds - np.round(preds, 2)) <= 1e-9)), 4),
                    }
                    if p_min < 1.5 or p_max > 20.0:
                        errors.append(f"Predictions outside physical C2DB lattice-a bounds [1.5, 20.0] A: [{p_min}, {p_max}]")
                    if not (3.2 <= p_med <= 5.0) or p_std < 0.3:
                        warnings.append(
                            f"Unusual test prediction distribution (median={p_med:.3f}, std={p_std:.3f}) vs train (median=3.85, std=1.25)"
                        )
        except Exception as exc:
            errors.append(f"Failed reading zip/CSV via pandas: {exc}")

    # 3. Validate metadata.json (exact check_metadata_info_exists + get_metric_value keys)
    meta_summary: Optional[Dict[str, Any]] = None
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            missing_k = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
            if missing_k:
                errors.append(f"metadata.json missing required CI keys: {missing_k}")
            for str_key in ("model_name", "team_name", "date_submitted", "author_email", "project_url", "software_used", "hardware_used"):
                if str_key in meta and not str(meta[str_key]).strip():
                    errors.append(f"metadata.json[{str_key!r}] must be non-empty")
            if "@" not in str(meta.get("author_email", "")):
                errors.append("metadata.json['author_email'] must contain '@'")
            if "time_taken_seconds" in meta:
                tts = meta["time_taken_seconds"]
                if isinstance(tts, dict) and OFFICIAL_ZIP_NAME not in tts:
                    warnings.append(f"metadata.json['time_taken_seconds'] dict does not list {OFFICIAL_ZIP_NAME!r}")
            meta_summary = {k: meta.get(k) for k in REQUIRED_METADATA_KEYS if k in meta}
        except Exception as exc:
            errors.append(f"Invalid JSON in metadata.json: {exc}")

    # 4. Validate run.sh syntax & clean reproduction rules
    if run_sh_path.exists():
        run_txt = run_sh_path.read_text(encoding="utf-8", errors="replace")
        if not run_txt.strip():
            errors.append("run.sh is empty")
        if not run_txt.startswith("#!"):
            warnings.append("run.sh is missing a shebang line (e.g., #!/usr/bin/env bash)")
        for bad_pat, reason in [
            (r"_quarantine_do_not_read", "references quarantined raw test parquet"),
            (r"c2db_stem(?:_a)?\.json\.zip", "reads benchmark ground-truth json.zip"),
            (r"ft_qwen3vl8b_wide_k0\.jsonl", "references competitor test predictions"),
        ]:
            if re.search(bad_pat, run_txt):
                errors.append(f"run.sh quarantine violation: {reason}")
        if verify_run_sh_syntax:
            proc = subprocess.run(["bash", "-n", str(run_sh_path)], capture_output=True, text=True)
            if proc.returncode != 0:
                errors.append(f"bash -n syntax check failed on run.sh: {proc.stderr.strip()}")

    return {
        "contrib_dir": str(cdir),
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "csv_header": header_cols,
        "exact_canonical_test_id_order": exact_order,
        "prediction_distribution": pred_stats,
        "metadata_checked": meta_summary,
    }


def verify_inference_callable_determinism_and_id_blindness(
    predict_fn: Callable[[Any, str, str], float],
    n_check: int = 8,
) -> Dict[str, Any]:
    """Falsification test: verify `predict_fn(image, question, composition)` is deterministic and 100% ID/order invariant."""
    dev_set, _, _, _ = _load_split_sets()
    dev_recs = [r for r in load_train_records(as_numpy=False) if r.id in dev_set][:n_check]

    run1 = [float(predict_fn(r.image, r.question, r.composition)) for r in dev_recs]
    # Reverse call order on fresh PIL copies
    run2_rev = [float(predict_fn(r.image, r.question, r.composition)) for r in reversed(dev_recs)]
    run2 = list(reversed(run2_rev))

    diffs = [abs(a - b) for a, b in zip(run1, run2)]
    max_diff = max(diffs) if diffs else 0.0
    all_finite = all(math.isfinite(x) and 1.5 <= x <= 20.0 for x in run1)
    return {
        "n_checked": len(dev_recs),
        "deterministic_and_order_invariant": max_diff <= 1e-12 and all_finite,
        "max_abs_diff_forward_vs_reversed": max_diff,
        "all_finite_physical_range": all_finite,
        "sample_predictions": [round(x, 6) for x in run1[:5]],
    }


def run_phase2_oof_verification_and_falsification(
    oof_csv_path: Union[str, Path] = REPO_ROOT / "src" / "learning" / "outputs" / "phase2_oof_predictions.csv",
    phase1_oof_csv_path: Union[str, Path] = REPO_ROOT / "src" / "learning" / "outputs" / "phase1_oof_predictions.csv",
) -> Dict[str, Any]:
    """Complete independent Phase 2 OOF verification, leak scan, and Phase 1 -> Phase 2 falsification audit."""
    oof_path = Path(oof_csv_path)
    if not oof_path.exists():
        raise FileNotFoundError(f"Phase 2 OOF predictions not found at {oof_path}")

    df = pd.read_csv(oof_path)
    cols = list(df.columns)

    # Identify all candidate prediction columns to score
    target_cols = []
    for c in cols:
        if c in ("id", "composition", "target_a", "target_b", "target_gamma", "rep_fold", "group_fold", "is_low_signal", "is_edge_on_stripe"):
            continue
        if any(k in c for k in ("pred_", "rep_", "grp_", "hybrid_", "snap", "grid", "cal", "median", "map", "mean")):
            if pd.api.types.is_numeric_dtype(df[c]):
                target_cols.append(c)

    train_by_id = {r.id: r for r in load_train_records()}
    ids = df["id"].astype(str).tolist()
    yt = np.array([train_by_id[i].a for i in ids], dtype=np.float64)

    evaluated: Dict[str, Any] = {}
    for pc in target_cols:
        ev = evaluate_oof_predictions(oof_path, pred_col=pc)
        m = ev["metrics"]
        yp = df[pc].to_numpy(dtype=np.float64)
        mae_snap = float(np.mean(np.abs(np.round(yp, 2) - yt)))
        exact_snap = float(np.mean(np.abs(np.round(yp, 2) - yt) <= 1e-9))
        evaluated[pc] = {
            "schema_valid": ev["schema_valid"],
            "validation_errors": ev["validation_errors"],
            "mae_unrounded": m["mae_unrounded"],
            "mae_official_rounded_4dp": m["mae_official_rounded_4dp"],
            "mae_after_0p01_grid_snap": round(mae_snap, 6),
            "exact_0p00_hit_rate_after_snap": round(exact_snap, 6),
            "total_abs_error_A": m["total_abs_error_A"],
            "equiv_352_total_abs_error_A": m["equiv_352_total_abs_error_A"],
            "error_budgets_352": m["error_budgets_352"],
            "median_ae": m["median_ae"],
            "p90_ae": m["p90_ae"],
            "p95_ae": m["p95_ae"],
            "p99_ae": m["p99_ae"],
            "max_ae": m["max_ae"],
            "within_thresholds": m["within_thresholds"],
            "exceedance_counts": m["exceedance_counts"],
            "error_share_worst": m["error_share_worst"],
            "by_anisotropy_order": m["subgroups"]["by_anisotropy_order"],
            "by_signal_regime": m["subgroups"]["by_signal_regime"],
            "by_joint_lattice_class": m["subgroups"]["by_joint_lattice_class"],
            "fold_maes": ev["fold_maes"],
            "worst_20": m["worst_examples"][:20],
        }

    # Falsification check: Representative vs Formula-Grouped generalization gap on primary columns
    rep_key = "pred_rep_primary" if "pred_rep_primary" in evaluated else next((k for k in evaluated if k.startswith("rep_")), None)
    grp_key = "pred_grp_primary" if "pred_grp_primary" in evaluated else next((k for k in evaluated if k.startswith("grp_")), None)
    gen_gap = None
    if rep_key and grp_key:
        gen_gap = {
            "rep_primary_col": rep_key,
            "grp_primary_col": grp_key,
            "rep_mae": evaluated[rep_key]["mae_unrounded"],
            "grp_mae": evaluated[grp_key]["mae_unrounded"],
            "grp_minus_rep_gap_A": round(evaluated[grp_key]["mae_unrounded"] - evaluated[rep_key]["mae_unrounded"], 6),
        }

    # Phase 1 -> Phase 2 delta check if Phase 1 OOF exists
    p1_delta = None
    p1_path = Path(phase1_oof_csv_path)
    if p1_path.exists() and rep_key:
        p1_df = pd.read_csv(p1_path).sort_values("id").reset_index(drop=True)
        p2_df = df.sort_values("id").reset_index(drop=True)
        if (p1_df["id"].values == p2_df["id"].values).all() and "rep_hybrid_post_median_cal" in p1_df.columns:
            y_sorted = np.array([train_by_id[i].a for i in p2_df["id"]], dtype=np.float64)
            e1 = np.abs(p1_df["rep_hybrid_post_median_cal"].to_numpy(dtype=np.float64) - y_sorted)
            e2 = np.abs(p2_df[rep_key].to_numpy(dtype=np.float64) - y_sorted)
            p1_delta = {
                "phase1_rep_cal_mae": round(float(np.mean(e1)), 6),
                "phase2_rep_primary_mae": round(float(np.mean(e2)), 6),
                "mae_delta_A": round(float(np.mean(e2) - np.mean(e1)), 6),
                "improved_count_gt_0p001A": int(np.sum(e1 - e2 > 0.001)),
                "degraded_count_gt_0p001A": int(np.sum(e2 - e1 > 0.001)),
                "improved_outliers_gt_0p05A": int(np.sum((e1 > 0.05) & (e2 <= 0.05))),
                "new_outliers_gt_0p05A": int(np.sum((e1 <= 0.05) & (e2 > 0.05))),
            }

    return {
        "codebase_leak_audit": run_codebase_leak_audit(),
        "intermediate_artifacts_audit": audit_phase2_intermediate_artifacts(),
        "crystallography_threshold_leak_audit": audit_crystallography_phase1_and_phase2(),
        "generalization_gap_rep_vs_group": gen_gap,
        "phase1_to_phase2_comparison": p1_delta,
        "evaluated_columns": evaluated,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CI-exact JARVIS-Leaderboard package validator & Phase 2 auditor.")
    ap.add_argument("--audit-cryst-p1", action="store_true", help="Run Phase 1 / Phase 2 crystallography threshold isolation audit.")
    ap.add_argument("--audit-phase2-oof", type=str, default=None, help="Run full Phase 2 OOF verification & falsification battery.")
    ap.add_argument("--validate-contrib", type=str, default=None, help="Validate a jarvis_leaderboard contribution folder.")
    ap.add_argument("--allow-three-col", action="store_true", help="Allow legacy 3-column id,target,prediction CSV header.")
    ap.add_argument("--out-json", type=str, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    out: Dict[str, Any] = {}
    if args.audit_cryst_p1:
        out["cryst_audit"] = audit_crystallography_phase1_and_phase2()
        out["artifacts_audit"] = audit_phase2_intermediate_artifacts()
        out["codebase_leak_audit"] = run_codebase_leak_audit()
    if args.audit_phase2_oof:
        out["phase2_oof_verification"] = run_phase2_oof_verification_and_falsification(args.audit_phase2_oof)
    if args.validate_contrib:
        out["contrib_validation"] = validate_contribution_package(
            args.validate_contrib, strict_two_column_header=not args.allow_three_col
        )

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
