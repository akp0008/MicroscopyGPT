"""Phase 3 pre-freeze auditor, one-time locked `audit_ids` (`n=389`) gate, and submission verifier.

SAFETY INTERLOCK:
  - `audit_ids` (`n=389`) are STRICTLY PROTECTED and CANNOT be evaluated unless
    `--mode run-locked-audit` AND `--authorize-one-time-audit-gate` are BOTH passed
    after explicit `@coordinator` freeze authorization.
  - Default `--mode audit-phase3-oof` evaluates ONLY `dev_train_ids` (`n=2,766`), scans
    all Phase 3 source modules for zero test/audit leakage AND zero per-material hardcoding,
    and checks binary bundle isolation + live inference determinism.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import pickle
import re
import time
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
    compute_error_budget_metrics,
    evaluate_oof_predictions,
    format_markdown_metrics_report,
    run_codebase_leak_audit,
)
from src.verifier.package_validator import (
    SPLITS_PATH,
    audit_crystallography_phase1_and_phase2,
    validate_contribution_package,
    verify_inference_callable_determinism_and_id_blindness,
)


def scan_for_material_hardcoding(root_dir: Path = REPO_ROOT) -> Dict[str, Any]:
    """Verify Phase 3 physics laws contain zero per-material ID or specific outlier formula hardcoding in predictive/training code."""
    import ast

    target_files = [
        root_dir / "src" / "crystallography" / "motif_and_rules.py",
        root_dir / "src" / "geometry" / "phase2_candidates.py",
        root_dir / "src" / "solver" / "phase2_pipeline.py",
        root_dir / "src" / "solver" / "cell_evaluator.py",
        root_dir / "src" / "learning" / "special_regimes.py",
        root_dir / "src" / "learning" / "phase2_features.py",
        root_dir / "src" / "learning" / "phase3_features.py",
        root_dir / "src" / "learning" / "phase3_selector.py",
        root_dir / "src" / "learning" / "infer_pipeline.py",
    ]

    specific_formulas = {
        "Sb2Sn6", "Sn3Sb", "As2Ge6", "Ge3As", "Ir4Te8", "Te2Ir", "IrTe2", "HgH2S2",
        "In4Br8", "InBr2", "Ge2I2Se2", "GeSeI", "Ga2Te4", "GaTe2",
        "Ca2Fe2Si2", "CaFeSi", "Ca2Mn2Sn2", "CaMnSn", "Ir2O6", "IrO3",
        "MoCr3Te8", "Cr3Te8Mo", "F2Li2S2", "LiSF", "F2Na2O2", "NaOF",
        "HfZrTe4", "MnHS2", "PtS2", "BaI", "CoS3", "SnSeBr", "PPb3",
    }
    id_hash_re = re.compile(r"[A-Za-z0-9]+-[0-9a-f]{12}_1x1x1_\d{3}")

    findings: List[Dict[str, Any]] = []
    smoke_only_mentions: List[Dict[str, Any]] = []
    scanned: List[str] = []

    def _walk_ast(node: ast.AST, rel: str, scope: Tuple[str, ...]) -> None:
        # Skip leading docstring Expr on Module / FunctionDef / AsyncFunctionDef / ClassDef
        body = getattr(node, "body", None)
        doc_node = None
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(getattr(first, "value", None), (ast.Constant, ast.Str))
            ):
                doc_node = first

        new_scope = scope
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            new_scope = scope + (node.name,)

        for child in ast.iter_child_nodes(node):
            if child is doc_node:
                continue
            s_val: Optional[str] = None
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                s_val = child.value
            elif isinstance(child, ast.Str):
                s_val = child.s

            if s_val is not None:
                lineno = getattr(child, "lineno", 0)
                is_smoke_scope = any(name.startswith("_smoke_test") for name in new_scope)
                for m in id_hash_re.finditer(s_val):
                    findings.append({
                        "file": rel, "line": lineno, "scope": ".".join(new_scope) or "<module>",
                        "type": "hardcoded_record_id", "match": m.group(0),
                    })
                if s_val in specific_formulas:
                    item = {
                        "file": rel, "line": lineno, "scope": ".".join(new_scope) or "<module>",
                        "type": "specific_formula_literal", "match": s_val,
                    }
                    if is_smoke_scope:
                        smoke_only_mentions.append(item)
                    else:
                        findings.append(item)
            _walk_ast(child, rel, new_scope)

    for p in target_files:
        if not p.exists():
            continue
        rel = str(p.relative_to(root_dir))
        scanned.append(rel)
        src_text = p.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src_text, filename=rel)
        _walk_ast(tree, rel, ())

    return {
        "files_scanned": scanned,
        "clean": len(findings) == 0,
        "findings": findings,
        "diagnostic_smoke_only_mentions": smoke_only_mentions,
    }


def audit_phase3_artifacts_and_bundle(
    bundle_path: Optional[Path] = None,
    root_dir: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Verify all Phase 3 artifacts & serialized model bundle contain strictly 2,766 dev_train_ids (0 audit / 0 test)."""
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        sp = json.load(f)
    dev_set = set(sp["dev_train_ids"])
    audit_set = set(sp["audit_ids"])
    test_set = {e.id for e in load_test_inputs()}

    artifact_paths = [
        root_dir / "src" / "crystallography" / "outputs" / "phase3_dev_cryst_features.pkl",
        root_dir / "src" / "solver" / "outputs" / "phase3_dev_merged.pkl",
        root_dir / "src" / "solver" / "outputs" / "phase3_dev_summary.csv",
        root_dir / "src" / "learning" / "outputs" / "phase3_oof_predictions.csv",
    ]

    art_report: Dict[str, Any] = {}
    all_clean = True
    for p in artifact_paths:
        rel = str(p.relative_to(root_dir))
        if not p.exists():
            art_report[rel] = {"exists": False}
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
        a_hits = len(ids_found & audit_set)
        t_hits = len(ids_found & test_set)
        ok = (a_hits == 0) and (t_hits == 0) and (len(ids_found) > 0) and (ids_found <= dev_set)
        if not ok:
            all_clean = False
        art_report[rel] = {
            "exists": True,
            "unique_ids": len(ids_found),
            "exact_2766_dev_train": ids_found == dev_set,
            "audit_id_leaks": a_hits,
            "test_id_leaks": t_hits,
            "clean": ok,
        }

    bundle_p = bundle_path or (root_dir / "src" / "learning" / "outputs" / "phase3_model_bundle.pkl")
    bundle_report: Dict[str, Any] = {"path": str(bundle_p), "exists": bundle_p.exists()}
    if bundle_p.exists():
        raw_bytes = bundle_p.read_bytes()
        audit_in_b = [aid for aid in audit_set if aid.encode("utf-8") in raw_bytes]
        test_in_b = [tid for tid in test_set if tid.encode("utf-8") in raw_bytes]
        with open(bundle_p, "rb") as f:
            b_obj = pickle.load(f)
        n_models = len(b_obj.get("folds", b_obj.get("models", []))) if isinstance(b_obj, dict) else None
        bundle_ok = (len(audit_in_b) == 0) and (len(test_in_b) == 0)
        if not bundle_ok:
            all_clean = False
        bundle_report.update({
            "size_mb": round(len(raw_bytes) / (1024 * 1024), 2),
            "version": b_obj.get("version") if isinstance(b_obj, dict) else None,
            "n_serialized_fold_models": n_models,
            "audit_ids_in_binary": len(audit_in_b),
            "test_ids_in_binary": len(test_in_b),
            "clean": bundle_ok,
        })

    return {
        "all_clean": all_clean,
        "artifacts": art_report,
        "bundle": bundle_report,
    }


def run_phase3_oof_audit(
    p3_oof_path: Path = REPO_ROOT / "src" / "learning" / "outputs" / "phase3_oof_predictions.csv",
    p2_oof_path: Path = REPO_ROOT / "src" / "learning" / "outputs" / "phase2_oof_predictions.csv",
) -> Dict[str, Any]:
    """Independently evaluate Phase 3 OOF predictions on dev_train_ids (n=2,766) and compare against Phase 2."""
    if not p3_oof_path.exists():
        raise FileNotFoundError(f"Missing Phase 3 OOF CSV at {p3_oof_path}")

    df3 = pd.read_csv(p3_oof_path)
    cols = list(df3.columns)
    skip_cols = {
        "id", "composition", "meta_reduced_formula", "target_a", "target_b", "target_gamma",
        "rep_fold", "group_fold", "is_low_signal", "is_edge_on_stripe", "is_eo_mxy", "oracle_ae",
    }
    pred_cols = [
        c for c in cols
        if c not in skip_cols
        and pd.api.types.is_numeric_dtype(df3[c])
        and not any(x in c for x in ("_iqr", "_entropy", "_prob", "_q25", "_q75"))
    ]

    train_by_id = {r.id: r for r in load_train_records()}
    ids = df3["id"].astype(str).tolist()
    yt = np.array([train_by_id[i].a for i in ids], dtype=np.float64)

    evaluated: Dict[str, Any] = {}
    for pc in pred_cols:
        ev = evaluate_oof_predictions(p3_oof_path, pred_col=pc)
        m = ev["metrics"]
        yp = df3[pc].to_numpy(dtype=np.float64)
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

    # Phase 2 -> Phase 3 head-to-head comparison on both rep_primary and grp_primary
    p2_vs_p3: Dict[str, Any] = {}
    if p2_oof_path.exists():
        df2 = pd.read_csv(p2_oof_path).sort_values("id").reset_index(drop=True)
        df3_s = df3.sort_values("id").reset_index(drop=True)
        if (df2["id"].values == df3_s["id"].values).all():
            y_s = np.array([train_by_id[i].a for i in df3_s["id"]], dtype=np.float64)
            for tag, col_name in [("rep_primary", "pred_rep_primary"), ("grp_primary", "pred_grp_primary")]:
                if col_name in df2.columns and col_name in df3_s.columns:
                    e2 = np.abs(df2[col_name].to_numpy(dtype=np.float64) - y_s)
                    e3 = np.abs(df3_s[col_name].to_numpy(dtype=np.float64) - y_s)
                    p2_vs_p3[tag] = {
                        "phase2_mae": round(float(np.mean(e2)), 6),
                        "phase3_mae": round(float(np.mean(e3)), 6),
                        "delta_mae_A": round(float(np.mean(e3) - np.mean(e2)), 6),
                        "relative_change_pct": round(100.0 * (float(np.mean(e3)) - float(np.mean(e2))) / max(float(np.mean(e2)), 1e-9), 2),
                        "fixed_outliers_gt_0p05A": int(np.sum((e2 > 0.05) & (e3 <= 0.05))),
                        "new_outliers_gt_0p05A": int(np.sum((e2 <= 0.05) & (e3 > 0.05))),
                        "net_exact_0p00_gain": int(np.sum(e3 <= 1e-9) - np.sum(e2 <= 1e-9)),
                    }

    return {
        "codebase_leak_audit": run_codebase_leak_audit(),
        "hardcoding_audit": scan_for_material_hardcoding(),
        "artifacts_and_bundle_audit": audit_phase3_artifacts_and_bundle(),
        "phase2_to_phase3_comparison": p2_vs_p3,
        "evaluated_columns": evaluated,
    }


def categorize_physical_failure_modes(
    records: Sequence[Any],
    preds: Sequence[float],
    include_item_details: bool = True,
) -> Dict[str, Any]:
    """Categorize errors by physical failure mechanism (exact<=0.01, small_0.01_0.05, blank, edge-on, a_vs_b_swap, multiplicity, other)."""
    mult_ratios = [
        ("mult_0p5x", 0.5),
        ("mult_2x", 2.0),
        ("mult_div_sqrt2", 1.0 / math.sqrt(2.0)),
        ("mult_mul_sqrt2", math.sqrt(2.0)),
        ("mult_div_sqrt3", 1.0 / math.sqrt(3.0)),
        ("mult_mul_sqrt3", math.sqrt(3.0)),
        ("mult_half_sqrt3", 0.5 * math.sqrt(3.0)),
    ]
    buckets: Dict[str, Dict[str, Any]] = {}
    outlier_details: List[Dict[str, Any]] = []
    n_total = max(len(records), 1)
    total_ae = 0.0

    for rec, p_raw in zip(records, preds):
        p = float(p_raw)
        ta = float(rec.a)
        tb = float(getattr(rec, "b", ta))
        tg = float(getattr(rec, "gamma", 90.0))
        ae = abs(p - ta)
        total_ae += ae

        arr = np.asarray(rec.image.convert("L"), dtype=np.float64) if hasattr(rec, "image") and rec.image is not None else np.asarray(rec.image_array, dtype=np.float64)
        im_min, im_max, im_std = float(arr.min()), float(arr.max()), float(arr.std())
        is_low = im_max < 180.0 or (im_max < 215.0 and im_std < 9.5)
        ptp = max(im_max - im_min, 1.0)
        col_act = float(np.mean((arr.max(axis=0) - arr.min(axis=0)) > 0.35 * ptp))
        row_act = float(np.mean((arr.max(axis=1) - arr.min(axis=1)) > 0.35 * ptp))
        is_stripe = (not is_low) and (col_act < 0.44 and row_act > 0.70)

        sub_note = ""
        if ae <= 0.01 + 1e-9:
            cat = "exact_hit_le_0p01"
        elif ae <= 0.05 + 1e-9:
            cat = "small_residual_0p01_0p05"
        elif is_low:
            cat = "noise_only_blank_frame"
        elif is_stripe:
            cat = "edge_on_1d_stripe"
        elif abs(ta - tb) > 0.05 and abs(p - tb) <= 0.055:
            cat = "anisotropy_a_vs_b_swap"
            sub_note = f"pred~b={tb:.2f}"
        else:
            matched_mult = None
            for mname, r in mult_ratios:
                if abs(p - ta * r) <= max(0.05, 0.02 * ta):
                    matched_mult = mname
                    break
            if matched_mult is None and abs(p - 0.5 * math.hypot(ta, tb)) <= 0.055:
                matched_mult = "mult_rhomb_half_hypot"
            if matched_mult is not None:
                cat = "supercell_or_subgrid_multiplicity"
                sub_note = matched_mult
            else:
                cat = "other_wrong_candidate"

        b_entry = buckets.setdefault(cat, {"count": 0, "abs_error_sum": 0.0})
        b_entry["count"] += 1
        b_entry["abs_error_sum"] += ae

        if include_item_details and ae > 0.05 + 1e-9:
            outlier_details.append({
                "id": str(rec.id),
                "composition": str(rec.composition),
                "true_a": round(ta, 4),
                "true_b": round(tb, 4),
                "true_gamma": round(tg, 2),
                "pred_a": round(p, 4),
                "abs_err": round(ae, 4),
                "category": cat,
                "note": sub_note,
            })

    summary_rows = {}
    for cat, st in sorted(buckets.items(), key=lambda kv: -kv[1]["abs_error_sum"]):
        summary_rows[cat] = {
            "count": st["count"],
            "fraction_of_dataset": round(st["count"] / n_total, 6),
            "mae_contribution_A": round(st["abs_error_sum"] / n_total, 6),
            "share_of_total_error": round(st["abs_error_sum"] / max(total_ae, 1e-12), 6),
        }
    outlier_details.sort(key=lambda x: -x["abs_err"])
    res: Dict[str, Any] = {
        "by_category": summary_rows,
        "exact_0p00_count": int(sum(1 for rec, p in zip(records, preds) if abs(float(p) - float(rec.a)) <= 1e-9)),
        "exact_0p00_rate": round(sum(1 for rec, p in zip(records, preds) if abs(float(p) - float(rec.a)) <= 1e-9) / n_total, 6),
        "le_0p01_tol_count": int(sum(1 for rec, p in zip(records, preds) if abs(float(p) - float(rec.a)) <= 0.01 + 1e-9)),
        "le_0p01_tol_rate": round(sum(1 for rec, p in zip(records, preds) if abs(float(p) - float(rec.a)) <= 0.01 + 1e-9) / n_total, 6),
    }
    if include_item_details:
        res["outliers_gt_0p05A"] = outlier_details
    return res


def run_one_time_locked_audit_evaluation(
    authorize_gate: bool,
    bundle_path: Path,
    predict_batch_fn: Callable[[Sequence[Tuple[Any, str, str]]], List[float]],
    out_json_path: Path = REPO_ROOT / "notes" / "verifier" / "locked_audit_389_evaluation.json",
    out_md_path: Path = REPO_ROOT / "notes" / "verifier" / "locked_audit_389_report.md",
) -> Dict[str, Any]:
    """ONE-TIME pre-freeze evaluation on the 389 untouched `audit_ids` (requires explicit gate flag)."""
    if not authorize_gate:
        raise PermissionError(
            "LOCKED AUDIT INTERLOCK: Refusing to touch `audit_ids` without explicit "
            "--authorize-one-time-audit-gate from @coordinator!"
        )

    # Pre-flight guarantee: verify model bundle contains ZERO audit_ids and ZERO test_ids before running!
    bundle_check = audit_phase3_artifacts_and_bundle(bundle_path=bundle_path)
    if not bundle_check["bundle"].get("clean", False):
        raise RuntimeError(f"PRE-FREEZE BUNDLE CONTAMINATION DETECTED: {bundle_check['bundle']}")

    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        sp = json.load(f)
    audit_ids = list(sp["audit_ids"])
    audit_set = set(audit_ids)
    assert len(audit_ids) == 389 and len(audit_set) == 389

    all_train = {r.id: r for r in load_train_records(as_numpy=False)}
    audit_recs = [all_train[aid] for aid in audit_ids]

    # Strip `id` and all labels: pass ONLY (PIL image, question, composition) to predictor!
    stripped_inputs = [(r.image, r.question, r.composition) for r in audit_recs]
    t0 = time.time()
    preds = [float(x) for x in predict_batch_fn(stripped_inputs)]
    elapsed_s = time.time() - t0

    if len(preds) != len(audit_recs) or not all(math.isfinite(p) for p in preds):
        raise RuntimeError("Invalid or non-finite predictions returned on audit_ids.")

    y_true = [r.a for r in audit_recs]
    metrics = compute_error_budget_metrics(
        y_true=y_true,
        y_pred=preds,
        ids=audit_ids,
        records_by_id=all_train,
        worst_k=20,
    )
    failure_modes = categorize_physical_failure_modes(audit_recs, preds, include_item_details=True)

    result = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_path": str(bundle_path),
        "bundle_precheck": bundle_check["bundle"],
        "audit_count": len(audit_recs),
        "wall_time_seconds": round(elapsed_s, 3),
        "ms_per_image": round(1000.0 * elapsed_s / len(audit_recs), 2),
        "metrics": metrics,
        "physical_failure_modes": failure_modes,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    md_text = "\n\n".join([
        "# One-Time Locked Audit Split (`n = 389`) Evaluation Report (`@verifier`)",
        f"- **Timestamp (UTC)**: `{result['timestamp_utc']}`",
        f"- **Frozen Dev-Train Bundle**: `{bundle_path}` (`0` `audit_ids` / `0` `test` IDs verified in binary)",
        f"- **Inference Runtime**: `{result['wall_time_seconds']:.2f} s` (`{result['ms_per_image']:.1f} ms/img`)",
        format_markdown_metrics_report("Locked Internal Audit (`n = 389`)", metrics),
    ]) + "\n"
    out_md_path.write_text(md_text, encoding="utf-8")
    return result


def _run_selftest() -> None:
    """Self-test interlocks, hardcoding scanner, and leak scanner WITHOUT touching audit_ids or test."""
    hc = scan_for_material_hardcoding()
    leak = run_codebase_leak_audit()
    assert leak["clean"], leak
    assert hc["clean"], hc

    # Verify interlock blocks unauthorized audit access
    blocked = False
    try:
        run_one_time_locked_audit_evaluation(
            authorize_gate=False,
            bundle_path=REPO_ROOT / "src" / "learning" / "outputs" / "phase2_model_bundle.pkl",
            predict_batch_fn=lambda xs: [3.85] * len(xs),
        )
    except PermissionError:
        blocked = True
    assert blocked, "Interlock failed to block unauthorized audit evaluation!"
    print("SELFTEST PASSED: Leak audit clean, hardcoding scan clean, audit_ids safety interlock verified!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 pre-freeze auditor & one-time locked audit gate.")
    ap.add_argument(
        "--mode",
        choices=["selftest", "audit-phase3-oof", "run-locked-audit", "verify-submission-package"],
        default="selftest",
    )
    ap.add_argument("--authorize-one-time-audit-gate", action="store_true", help="Explicit @coordinator gate flag.")
    ap.add_argument("--bundle-path", type=str, default=str(REPO_ROOT / "src" / "learning" / "outputs" / "phase3_model_bundle.pkl"))
    ap.add_argument("--use-calibrated", action="store_true", help="Use L1 residual-calibrated candidate coordinates (`use_calibrated=True`).")
    ap.add_argument("--oof-csv", type=str, default=str(REPO_ROOT / "src" / "learning" / "outputs" / "phase3_oof_predictions.csv"))
    ap.add_argument("--contrib-dir", type=str, default=None, help="Contribution directory for verify-submission-package.")
    ap.add_argument("--max-workers", type=int, default=24)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    if args.mode == "selftest":
        _run_selftest()
        return

    out: Dict[str, Any] = {}
    if args.mode == "audit-phase3-oof":
        out = run_phase3_oof_audit(p3_oof_path=Path(args.oof_csv))
    elif args.mode == "run-locked-audit":
        from src.learning.infer_pipeline import Phase2Predictor

        pred = Phase2Predictor(
            bundle_path=args.bundle_path,
            decision_mode="grid_l1_opt",
            use_calibrated=args.use_calibrated,
            route_edge_on_mxy=True,
        )
        out = run_one_time_locked_audit_evaluation(
            authorize_gate=args.authorize_one_time_audit_gate,
            bundle_path=Path(args.bundle_path),
            predict_batch_fn=lambda xs: pred.predict_batch(xs, max_workers=args.max_workers),
        )
    elif args.mode == "verify-submission-package":
        if not args.contrib_dir:
            raise ValueError("--contrib-dir is required for --mode verify-submission-package")
        out = validate_contribution_package(args.contrib_dir, strict_two_column_header=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
