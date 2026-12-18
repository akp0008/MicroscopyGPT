"""Independent verifier, error-budget evaluator, split auditor, and leak scanner.

Usage (CLI):
    /usr/bin/python3.8 -m src.verifier.evaluate --run-phase1-audit
    /usr/bin/python3.8 -m src.verifier.evaluate --oof-csv path/to/oof.csv --pred-col pred_a
    /usr/bin/python3.8 -m src.verifier.evaluate --validate-submission path/to/AI-AtomGen-stem_a-c2db-test-mae.csv.zip
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import zipfile
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.data_interface.loader import (
    REPO_ROOT,
    TrainRecord,
    load_test_inputs,
    load_train_records,
)

OFFICIAL_TEST_COUNT = 352
OFFICIAL_ZIP_NAME = "AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
OFFICIAL_INNER_CSV_NAME = "AI-AtomGen-stem_a-c2db-test-mae.csv"

REQUIRED_METADATA_KEYS = (
    "model_name",
    "team_name",
    "date_submitted",
    "author_email",
    "project_url",
    "git_url",
    "time_taken_seconds",
    "software_used",
    "hardware_used",
)

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula_counts(formula: str) -> Dict[str, int]:
    """Parse chemical formula string into element -> integer count map."""
    tokens = _FORMULA_TOKEN_RE.findall(formula.strip())
    if not tokens or "".join(el + cnt for el, cnt in tokens) != formula.strip():
        raise ValueError(f"Malformed chemical formula: {formula!r}")
    counts: Dict[str, int] = defaultdict(int)
    for el, cnt_str in tokens:
        counts[el] += int(cnt_str) if cnt_str else 1
    return dict(counts)


def reduce_chemical_formula(formula: str) -> str:
    """Canonical alphabetical reduced chemical formula (e.g. 'Al2Br4' -> 'AlBr2', 'MoSeS' -> 'MoSSe')."""
    counts = parse_formula_counts(formula)
    divisor = reduce(gcd, counts.values())
    parts = []
    for el in sorted(counts.keys()):
        c = counts[el] // divisor
        parts.append(f"{el}{c if c > 1 else ''}")
    return "".join(parts)


def stoichiometry_signature(formula: str) -> str:
    """Anonymous reduced stoichiometry signature sorted ascending (e.g. 'MoS2' -> 'AB2', 'MoSeS' -> 'ABC')."""
    counts = parse_formula_counts(formula)
    divisor = reduce(gcd, counts.values())
    vals = sorted(v // divisor for v in counts.values())
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    parts = []
    for idx, v in enumerate(vals):
        sym = letters[idx] if idx < len(letters) else f"E{idx}"
        parts.append(f"{sym}{v if v > 1 else ''}")
    return "".join(parts)


def classify_lattice_anisotropy(a: float, b: float, gamma: float, tol: float = 1e-6) -> Dict[str, str]:
    """Classify a 2D crystal record by anisotropy order and gamma angle class."""
    if abs(a - b) <= tol:
        order = "a_eq_b"
    elif a > b:
        order = "a_gt_b"
    else:
        order = "a_lt_b"

    g_int = int(round(gamma))
    if g_int == 90:
        gamma_class = "gamma_90"
    elif g_int == 120:
        gamma_class = "gamma_120"
    elif g_int == 60:
        gamma_class = "gamma_60"
    else:
        gamma_class = "gamma_oblique_other"

    if order == "a_eq_b":
        if g_int in (60, 120):
            joint_class = "isotropic_hex_60_120"
        elif g_int == 90:
            joint_class = "isotropic_square_90"
        else:
            joint_class = "isotropic_rhombic_other"
    else:
        if g_int == 90:
            joint_class = f"anisotropic_rect_90_{order}"
        else:
            joint_class = f"anisotropic_oblique_{order}"

    if a < 3.5:
        a_bucket = "a_lt_3p5"
    elif a < 5.0:
        a_bucket = "a_3p5_to_5p0"
    elif a < 7.0:
        a_bucket = "a_5p0_to_7p0"
    else:
        a_bucket = "a_ge_7p0"

    return {
        "order": order,
        "gamma_class": gamma_class,
        "joint_class": joint_class,
        "a_bucket": a_bucket,
    }


def _compute_core_metrics(y_true: np.ndarray, y_pred: np.ndarray, test_size_ref: int = OFFICIAL_TEST_COUNT) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape or y_t.ndim != 1 or len(y_t) == 0:
        raise ValueError(f"Invalid y_true/y_pred shapes: {y_t.shape} vs {y_p.shape}")
    if not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(y_p))):
        raise ValueError("Non-finite values detected in y_true or y_pred.")

    n = int(len(y_t))
    signed_err = y_p - y_t
    abs_err = np.abs(signed_err)
    mae = float(np.mean(abs_err))
    mae_rounded_4 = round(mae, 4)
    total_ae = float(np.sum(abs_err))
    scale_352 = float(test_size_ref) / float(n)
    equiv_total_ae_352 = total_ae * scale_352

    sorted_desc = np.sort(abs_err)[::-1]
    error_shares = {}
    for pct in (1, 5, 10):
        k = max(1, int(math.ceil((pct / 100.0) * n)))
        share = float(np.sum(sorted_desc[:k]) / total_ae) if total_ae > 0 else 0.0
        error_shares[f"worst_{pct}pct"] = {
            "top_k_count": k,
            "abs_error_sum": float(np.sum(sorted_desc[:k])),
            "share_of_total_error": share,
            "min_error_in_bucket": float(sorted_desc[k - 1]),
        }

    exceedance = {}
    for thr in (0.01, 0.05, 0.1, 0.5, 1.0):
        key = f"gt_{str(thr).replace('.', 'p')}A"
        cnt = int(np.sum(abs_err > thr))
        exceedance[key] = {"threshold_A": thr, "count": cnt, "fraction": cnt / n}

    within_hits = {}
    for thr, label in ((1e-9, "exact_0p000A"), (0.005, "le_0p005A"), (0.01, "le_0p01A"), (0.05, "le_0p05A"), (0.1, "le_0p1A")):
        cnt = int(np.sum(abs_err <= thr + 1e-12))
        within_hits[label] = {"threshold_A": thr, "count": cnt, "fraction": cnt / n}

    budgets = {
        "tier_100_lt_0p10A": {
            "nominal_budget_352_A": 35.20,
            "strict_4dp_budget_352_A": 35.1824,
            "equiv_352_total_ae_A": equiv_total_ae_352,
            "budget_utilization": equiv_total_ae_352 / 35.20,
            "passes_unrounded": mae < 0.10,
            "passes_official_4dp": mae_rounded_4 < 0.10,
        },
        "tier_500_lt_0p05A": {
            "nominal_budget_352_A": 17.60,
            "strict_4dp_budget_352_A": 17.5824,
            "equiv_352_total_ae_A": equiv_total_ae_352,
            "budget_utilization": equiv_total_ae_352 / 17.60,
            "passes_unrounded": mae < 0.05,
            "passes_official_4dp": mae_rounded_4 < 0.05,
        },
        "tier_1000_lt_0p01A": {
            "nominal_budget_352_A": 3.52,
            "strict_4dp_budget_352_A": 3.5024,
            "equiv_352_total_ae_A": equiv_total_ae_352,
            "budget_utilization": equiv_total_ae_352 / 3.52,
            "passes_unrounded": mae < 0.01,
            "passes_official_4dp": mae_rounded_4 < 0.01,
        },
    }

    return {
        "count": n,
        "mae_unrounded": mae,
        "mae_official_rounded_4dp": mae_rounded_4,
        "rmse": float(np.sqrt(np.mean(signed_err ** 2))),
        "bias_signed_mean": float(np.mean(signed_err)),
        "total_abs_error_A": total_ae,
        "equiv_352_total_abs_error_A": equiv_total_ae_352,
        "median_ae": float(np.median(abs_err)),
        "p75_ae": float(np.percentile(abs_err, 75)),
        "p90_ae": float(np.percentile(abs_err, 90)),
        "p95_ae": float(np.percentile(abs_err, 95)),
        "p99_ae": float(np.percentile(abs_err, 99)),
        "max_ae": float(np.max(abs_err)),
        "within_thresholds": within_hits,
        "exceedance_counts": exceedance,
        "error_share_worst": error_shares,
        "error_budgets_352": budgets,
    }


def compute_error_budget_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    ids: Optional[Sequence[str]] = None,
    records_by_id: Optional[Mapping[str, TrainRecord]] = None,
    worst_k: int = 20,
) -> Dict[str, Any]:
    """Compute complete error-budget report, subgroup breakdowns, and worst-K outlier diagnostics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    report = _compute_core_metrics(y_t, y_p)

    if ids is not None and records_by_id is not None:
        if len(ids) != len(y_t):
            raise ValueError(f"Length of ids ({len(ids)}) != len(y_true) ({len(y_t)})")
        total_ae = report["total_abs_error_A"]
        groups: Dict[str, Dict[str, List[int]]] = {
            "by_anisotropy_order": defaultdict(list),
            "by_gamma_class": defaultdict(list),
            "by_joint_lattice_class": defaultdict(list),
            "by_a_range": defaultdict(list),
            "by_signal_regime": defaultdict(list),
        }
        for idx, rec_id in enumerate(ids):
            rec = records_by_id[rec_id]
            cls = classify_lattice_anisotropy(rec.a, rec.b, rec.gamma)
            groups["by_anisotropy_order"][cls["order"]].append(idx)
            groups["by_gamma_class"][cls["gamma_class"]].append(idx)
            groups["by_joint_lattice_class"][cls["joint_class"]].append(idx)
            groups["by_a_range"][cls["a_bucket"]].append(idx)
            img_max = int(rec.image_array.max())
            sig_key = "low_signal_max_lt_200" if img_max < 200 else "normal_signal_max_ge_200"
            groups["by_signal_regime"][sig_key].append(idx)

        subgroups_out: Dict[str, Dict[str, Any]] = {}
        for axis_name, bucket_map in groups.items():
            subgroups_out[axis_name] = {}
            for b_name, idxs in sorted(bucket_map.items()):
                arr_idx = np.asarray(idxs, dtype=int)
                sub_err = np.abs(y_p[arr_idx] - y_t[arr_idx])
                sub_sum = float(np.sum(sub_err))
                subgroups_out[axis_name][b_name] = {
                    "count": int(len(arr_idx)),
                    "sample_share": float(len(arr_idx) / len(y_t)),
                    "mae": float(np.mean(sub_err)),
                    "median_ae": float(np.median(sub_err)),
                    "p90_ae": float(np.percentile(sub_err, 90)),
                    "p95_ae": float(np.percentile(sub_err, 95)),
                    "max_ae": float(np.max(sub_err)),
                    "total_ae_A": sub_sum,
                    "share_of_total_error": (sub_sum / total_ae) if total_ae > 0 else 0.0,
                    "gt_0p01_count": int(np.sum(sub_err > 0.01)),
                    "gt_0p05_count": int(np.sum(sub_err > 0.05)),
                    "gt_0p10_count": int(np.sum(sub_err > 0.10)),
                }
        report["subgroups"] = subgroups_out

        abs_err = np.abs(y_p - y_t)
        worst_idx = np.argsort(abs_err)[::-1][:worst_k]
        worst_list = []
        for rank, idx in enumerate(worst_idx, 1):
            rec_id = ids[int(idx)]
            rec = records_by_id[rec_id]
            pred_v = float(y_p[idx])
            true_v = float(y_t[idx])
            cls = classify_lattice_anisotropy(rec.a, rec.b, rec.gamma)
            worst_list.append(
                {
                    "rank": rank,
                    "id": rec_id,
                    "composition": rec.composition,
                    "reduced_formula": reduce_chemical_formula(rec.composition),
                    "true_a": true_v,
                    "true_b": rec.b,
                    "gamma": rec.gamma,
                    "joint_class": cls["joint_class"],
                    "pred_a": pred_v,
                    "abs_err": float(abs_err[idx]),
                    "signed_err": float(pred_v - true_v),
                    "pred_over_true_a": round(pred_v / true_v, 5) if true_v > 0 else None,
                    "pred_over_true_b": round(pred_v / rec.b, 5) if rec.b > 0 else None,
                    "image_max": int(rec.image_array.max()),
                }
            )
        report["worst_examples"] = worst_list

    return report


def _shift_invariant_fft_ncc(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute max periodic translation-invariant normalized cross-correlation between two 2D images."""
    a1 = img1.astype(np.float64)
    a2 = img2.astype(np.float64)
    a1 = a1 - a1.mean()
    a2 = a2 - a2.mean()
    n1 = np.linalg.norm(a1)
    n2 = np.linalg.norm(a2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cross = np.fft.ifft2(np.fft.fft2(a1) * np.conj(np.fft.fft2(a2))).real
    return float(np.max(cross) / (n1 * n2))


def audit_splits_integrity(splits_path: Union[str, Path] = REPO_ROOT / "data" / "splits" / "splits_v1.json") -> Dict[str, Any]:
    """Independently verify zero train/audit/fold/test leakage and duplicate grouping in splits_v1.json."""
    splits_path = Path(splits_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        sp = json.load(f)

    train_records = load_train_records()
    test_envelopes = load_test_inputs()
    train_by_id = {r.id: r for r in train_records}
    all_train_ids = set(train_by_id.keys())
    all_test_ids = {e.id for e in test_envelopes}

    audit_ids = list(sp["audit_ids"])
    dev_train_ids = list(sp["dev_train_ids"])
    audit_set = set(audit_ids)
    dev_set = set(dev_train_ids)

    issues: List[str] = []
    if len(audit_ids) != len(audit_set):
        issues.append("Duplicate IDs inside audit_ids.")
    if len(dev_train_ids) != len(dev_set):
        issues.append("Duplicate IDs inside dev_train_ids.")
    if audit_set & dev_set:
        issues.append(f"Overlap between audit_ids and dev_train_ids: {len(audit_set & dev_set)}")
    if (audit_set | dev_set) != all_train_ids:
        issues.append("Union of audit_ids and dev_train_ids does not equal the 3,155 training IDs.")
    if (audit_set | dev_set) & all_test_ids:
        issues.append("Test IDs detected inside training splits!")

    # Verify rep_folds
    rep_folds = sp["rep_folds"]
    id_to_rep = sp.get("id_to_rep_fold", {})
    rep_seen: set = set()
    for fk, fids in sorted(rep_folds.items()):
        fset = set(fids)
        if len(fids) != len(fset):
            issues.append(f"Duplicate IDs in rep_folds[{fk}]")
        if rep_seen & fset:
            issues.append(f"Overlap across rep_folds involving {fk}")
        if fset & audit_set:
            issues.append(f"audit_ids leaked into rep_folds[{fk}]")
        rep_seen |= fset
        fold_idx = int(fk.split("_")[-1]) if "_" in fk else int(fk)
        for rid in fids:
            if id_to_rep and int(id_to_rep.get(rid, -999)) != fold_idx:
                issues.append(f"id_to_rep_fold mismatch for {rid}")
                break
    if rep_seen != dev_set:
        issues.append("Union of rep_folds != dev_train_ids")

    # Verify group_folds and strict reduced-formula disjointness
    group_folds = sp["group_folds"]
    id_to_grp = sp.get("id_to_group_fold", {})
    grp_seen: set = set()
    fold_formulas: Dict[str, set] = {}
    for fk, fids in sorted(group_folds.items()):
        fset = set(fids)
        if len(fids) != len(fset):
            issues.append(f"Duplicate IDs in group_folds[{fk}]")
        if grp_seen & fset:
            issues.append(f"Overlap across group_folds involving {fk}")
        if fset & audit_set:
            issues.append(f"audit_ids leaked into group_folds[{fk}]")
        grp_seen |= fset
        rfs = {reduce_chemical_formula(train_by_id[rid].composition) for rid in fids}
        for prev_fk, prev_rfs in fold_formulas.items():
            overlap_rf = rfs & prev_rfs
            if overlap_rf:
                issues.append(f"Reduced formula leak between group_folds {prev_fk} and {fk}: {sorted(overlap_rf)[:5]}")
        fold_formulas[fk] = rfs
        fold_idx = int(fk.split("_")[-1]) if "_" in fk else int(fk)
        for rid in fids:
            if id_to_grp and int(id_to_grp.get(rid, -999)) != fold_idx:
                issues.append(f"id_to_group_fold mismatch for {rid}")
                break
    if grp_seen != dev_set:
        issues.append("Union of group_folds != dev_train_ids")

    # Independent exact hash checks (train images, train captions, and train-vs-test image SHA256)
    train_img_hashes: Dict[str, List[str]] = defaultdict(list)
    train_cap_hashes: Dict[str, List[str]] = defaultdict(list)
    rf_groups: Dict[str, List[str]] = defaultdict(list)
    for r in train_records:
        h_img = hashlib.sha256(r.image_array.tobytes()).hexdigest()
        h_cap = hashlib.sha256(" ".join(r.caption.strip().split()).encode("utf-8")).hexdigest()
        train_img_hashes[h_img].append(r.id)
        train_cap_hashes[h_cap].append(r.id)
        rf_groups[reduce_chemical_formula(r.composition)].append(r.id)

    test_img_hashes = {hashlib.sha256(e.image_array.tobytes()).hexdigest() for e in test_envelopes}
    train_test_exact_image_collisions = len(set(train_img_hashes.keys()) & test_img_hashes)

    exact_img_dup_groups = [v for v in train_img_hashes.values() if len(v) > 1]
    exact_cap_dup_groups = [v for v in train_cap_hashes.values() if len(v) > 1]

    # Independent near-duplicate shift-invariant FFT NCC check within same reduced formula
    cross_audit_dev_neardups_085 = []
    cross_audit_dev_neardups_080 = []
    cross_rep_fold_neardups_085 = []
    within_rf_pairs_checked = 0
    within_rf_edges_085 = 0

    def split_tag(rid: str) -> str:
        return "audit" if rid in audit_set else f"rep_{id_to_rep[rid]}"

    for rf, rids in rf_groups.items():
        if len(rids) < 2:
            continue
        for i in range(len(rids)):
            for j in range(i + 1, len(rids)):
                id1, id2 = rids[i], rids[j]
                within_rf_pairs_checked += 1
                ncc = _shift_invariant_fft_ncc(train_by_id[id1].image_array, train_by_id[id2].image_array)
                if ncc >= 0.85:
                    within_rf_edges_085 += 1
                    in_audit_1 = id1 in audit_set
                    in_audit_2 = id2 in audit_set
                    if in_audit_1 != in_audit_2:
                        cross_audit_dev_neardups_085.append((id1, id2, round(ncc, 4)))
                    elif not in_audit_1 and id_to_rep[id1] != id_to_rep[id2]:
                        cross_rep_fold_neardups_085.append((id1, id2, round(ncc, 4)))
                if ncc >= 0.80 and (id1 in audit_set) != (id2 in audit_set):
                    cross_audit_dev_neardups_080.append((id1, id2, round(ncc, 4)))

    if cross_audit_dev_neardups_085:
        issues.append(f"Near-duplicate (>=0.85) leak across audit vs dev_train: {cross_audit_dev_neardups_085[:5]}")
    if cross_rep_fold_neardups_085:
        issues.append(f"Near-duplicate (>=0.85) leak across rep_folds: {cross_rep_fold_neardups_085[:5]}")

    return {
        "splits_path": str(splits_path),
        "passed_all_checks": len(issues) == 0,
        "issues": issues,
        "counts": {
            "total_train": len(all_train_ids),
            "audit_ids": len(audit_set),
            "dev_train_ids": len(dev_set),
            "audit_fraction": round(len(audit_set) / len(all_train_ids), 6),
            "rep_folds": {k: len(v) for k, v in sorted(rep_folds.items())},
            "group_folds": {k: len(v) for k, v in sorted(group_folds.items())},
            "group_folds_unique_reduced_formulas": {k: len(v) for k, v in sorted(fold_formulas.items())},
        },
        "independent_duplicate_verification": {
            "exact_train_image_sha256_duplicate_groups": len(exact_img_dup_groups),
            "exact_train_caption_sha256_duplicate_groups": len(exact_cap_dup_groups),
            "train_vs_test_exact_image_sha256_collisions": train_test_exact_image_collisions,
            "within_reduced_formula_pairs_checked": within_rf_pairs_checked,
            "within_reduced_formula_ncc_ge_0p85_edges": within_rf_edges_085,
            "cross_audit_vs_dev_ncc_ge_0p85_leaks": len(cross_audit_dev_neardups_085),
            "cross_rep_folds_ncc_ge_0p85_leaks": len(cross_rep_fold_neardups_085),
            "cross_audit_vs_dev_ncc_0p80_to_0p85_borderline_pairs": len(cross_audit_dev_neardups_080),
            "borderline_0p80_pairs_sample": cross_audit_dev_neardups_080[:5],
        },
    }


def _subset_lattice_order_stats(records: Sequence[TrainRecord]) -> Dict[str, Any]:
    n = len(records)
    a = np.array([r.a for r in records], dtype=np.float64)
    b = np.array([r.b for r in records], dtype=np.float64)
    gamma = np.array([r.gamma for r in records], dtype=np.float64)

    eq_mask = np.abs(a - b) <= 1e-6
    gt_mask = a > b + 1e-6
    lt_mask = a < b - 1e-6

    min_ab = np.minimum(a, b)
    max_ab = np.maximum(a, b)
    mean_ab = 0.5 * (a + b)

    def mae(pred: np.ndarray) -> float:
        return float(np.mean(np.abs(pred - a)))

    by_joint: Dict[str, List[int]] = defaultdict(list)
    by_gamma: Dict[str, List[int]] = defaultdict(list)
    by_stoich: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        cls = classify_lattice_anisotropy(r.a, r.b, r.gamma)
        by_joint[cls["joint_class"]].append(idx)
        by_gamma[cls["gamma_class"]].append(idx)
        by_stoich[stoichiometry_signature(r.composition)].append(idx)

    def summarize_groups(gmap: Dict[str, List[int]], top_n: Optional[int] = None) -> Dict[str, Any]:
        items = sorted(gmap.items(), key=lambda kv: -len(kv[1]))
        if top_n is not None:
            items = items[:top_n]
        out = {}
        for k, idxs in items:
            ii = np.asarray(idxs, dtype=int)
            ak, bk = a[ii], b[ii]
            out[k] = {
                "count": int(len(ii)),
                "fraction": round(len(ii) / n, 6),
                "a_eq_b": int(np.sum(np.abs(ak - bk) <= 1e-6)),
                "a_gt_b": int(np.sum(ak > bk + 1e-6)),
                "a_lt_b": int(np.sum(ak < bk - 1e-6)),
                "oracle_min_ab_mae": round(float(np.mean(np.abs(np.minimum(ak, bk) - ak))), 6),
                "oracle_max_ab_mae": round(float(np.mean(np.abs(np.maximum(ak, bk) - ak))), 6),
                "oracle_mean_ab_mae": round(float(np.mean(np.abs(0.5 * (ak + bk) - ak))), 6),
            }
        return out

    return {
        "count": n,
        "counts": {
            "a_eq_b": int(np.sum(eq_mask)),
            "a_gt_b": int(np.sum(gt_mask)),
            "a_lt_b": int(np.sum(lt_mask)),
        },
        "fractions": {
            "a_eq_b": round(float(np.mean(eq_mask)), 6),
            "a_gt_b": round(float(np.mean(gt_mask)), 6),
            "a_lt_b": round(float(np.mean(lt_mask)), 6),
        },
        "anisotropic_only_a_gt_b_share": (
            round(float(np.sum(gt_mask) / (np.sum(gt_mask) + np.sum(lt_mask))), 6)
            if (np.sum(gt_mask) + np.sum(lt_mask)) > 0
            else 0.0
        ),
        "oracle_maes_A": {
            "predict_min_ab": round(mae(min_ab), 6),
            "predict_max_ab": round(mae(max_ab), 6),
            "predict_mean_ab": round(mae(mean_ab), 6),
            "predict_b": round(mae(b), 6),
            "predict_train_median_a": round(mae(np.full_like(a, np.median(a))), 6),
        },
        "anisotropic_diff_stats_when_a_gt_b": (
            {
                "count": int(np.sum(gt_mask)),
                "mean_a_minus_b": round(float(np.mean(a[gt_mask] - b[gt_mask])), 6),
                "median_a_minus_b": round(float(np.median(a[gt_mask] - b[gt_mask])), 6),
                "p90_a_minus_b": round(float(np.percentile(a[gt_mask] - b[gt_mask], 90)), 6),
                "max_a_minus_b": round(float(np.max(a[gt_mask] - b[gt_mask])), 6),
                "count_b_sqrt3_approx_a_within_0p03A": int(
                    np.sum(np.abs(a[gt_mask] - b[gt_mask] * math.sqrt(3.0)) <= 0.03)
                ),
            }
            if np.any(gt_mask)
            else {}
        ),
        "anisotropic_diff_stats_when_a_lt_b": (
            {
                "count": int(np.sum(lt_mask)),
                "mean_b_minus_a": round(float(np.mean(b[lt_mask] - a[lt_mask])), 6),
                "median_b_minus_a": round(float(np.median(b[lt_mask] - a[lt_mask])), 6),
                "p90_b_minus_a": round(float(np.percentile(b[lt_mask] - a[lt_mask], 90)), 6),
                "max_b_minus_a": round(float(np.max(b[lt_mask] - a[lt_mask])), 6),
                "count_a_sqrt3_approx_b_within_0p03A": int(
                    np.sum(np.abs(b[lt_mask] - a[lt_mask] * math.sqrt(3.0)) <= 0.03)
                ),
            }
            if np.any(lt_mask)
            else {}
        ),
        "by_gamma_class": summarize_groups(by_gamma),
        "by_joint_lattice_class": summarize_groups(by_joint),
        "top_10_stoichiometries": summarize_groups(by_stoich, top_n=10),
    }


def compute_train_lattice_order_statistics() -> Dict[str, Any]:
    """Independently compute lattice-order statistics on first 100 and all 3,155 training records."""
    records = load_train_records()
    # Also inspect caption decimal precision across all 3,155 captions
    len_decimals: Counter = Counter()
    ang_decimals: Counter = Counter()
    coord_decimals: Counter = Counter()
    for r in records:
        lines = [ln.strip() for ln in r.caption.strip().splitlines() if ln.strip()]
        for tok in lines[0].split():
            len_decimals[len(tok.split(".")[1]) if "." in tok else 0] += 1
        for tok in lines[1].split():
            ang_decimals[len(tok.split(".")[1]) if "." in tok else 0] += 1
        for ln in lines[2:]:
            clean = ln.split(". The miller")[0].strip()
            parts = clean.split()
            if len(parts) >= 4:
                for tok in parts[1:4]:
                    tok_clean = tok.rstrip(".")
                    coord_decimals[len(tok_clean.split(".")[1]) if "." in tok_clean else 0] += 1

    return {
        "caption_raw_token_decimal_places": {
            "lattice_lengths_abc": dict(sorted(len_decimals.items())),
            "lattice_angles_alphabetagamma": dict(sorted(ang_decimals.items())),
            "fractional_coordinates_xyz": dict(sorted(coord_decimals.items())),
        },
        "first_100_train": _subset_lattice_order_stats(records[:100]),
        "full_3155_train": _subset_lattice_order_stats(records),
    }


def evaluate_oof_predictions(
    oof_path: Union[str, Path],
    pred_col: str = "pred_a",
    id_col: str = "id",
    splits_path: Union[str, Path] = REPO_ROOT / "data" / "splits" / "splits_v1.json",
    allow_subset: bool = False,
) -> Dict[str, Any]:
    """Validate and score an OOF prediction CSV/JSONL against splits_v1.json and ground-truth train `a`."""
    oof_path = Path(oof_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        sp = json.load(f)
    audit_set = set(sp["audit_ids"])
    dev_set = set(sp["dev_train_ids"])

    train_by_id = {r.id: r for r in load_train_records()}
    test_ids = {e.id for e in load_test_inputs()}

    rows: List[Tuple[str, float]] = []
    available_cols: List[str] = []
    if oof_path.suffix.lower() == ".jsonl":
        with open(oof_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if not available_cols:
                    available_cols = list(obj.keys())
                rows.append((str(obj[id_col]), float(obj[pred_col])))
    else:
        with open(oof_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            available_cols = list(reader.fieldnames or [])
            if id_col not in available_cols or pred_col not in available_cols:
                raise KeyError(
                    f"Columns ({id_col!r}, {pred_col!r}) not found in {oof_path}. Available: {available_cols}"
                )
            for r in reader:
                rows.append((str(r[id_col]), float(r[pred_col])))

    ids = [r[0] for r in rows]
    preds = [r[1] for r in rows]
    id_set = set(ids)

    validation_errors: List[str] = []
    if len(ids) != len(id_set):
        validation_errors.append(f"Duplicate IDs found: {len(ids) - len(id_set)} duplicates.")
    leaked_audit = id_set & audit_set
    if leaked_audit:
        validation_errors.append(
            f"AUDIT SPLIT VIOLATION: {len(leaked_audit)} audit_ids present in OOF file! Sample: {sorted(leaked_audit)[:5]}"
        )
    leaked_test = id_set & test_ids
    if leaked_test:
        validation_errors.append(
            f"TEST SPLIT VIOLATION: {len(leaked_test)} official test IDs present in OOF file!"
        )
    unknown_ids = id_set - set(train_by_id.keys())
    if unknown_ids:
        validation_errors.append(f"Unknown IDs in OOF file: {sorted(unknown_ids)[:5]}")
    missing_dev = dev_set - id_set
    if missing_dev and not allow_subset:
        validation_errors.append(f"Missing {len(missing_dev)} dev_train_ids from OOF file.")
    if not np.all(np.isfinite(preds)):
        validation_errors.append("NaN or Inf predictions detected.")

    valid_pairs = [(i, p) for i, p in rows if i in train_by_id and np.isfinite(p)]
    v_ids = [x[0] for x in valid_pairs]
    v_preds = np.array([x[1] for x in valid_pairs], dtype=np.float64)
    v_true = np.array([train_by_id[i].a for i in v_ids], dtype=np.float64)

    metrics = compute_error_budget_metrics(v_true, v_preds, ids=v_ids, records_by_id=train_by_id)

    # Fold-by-fold MAE summary across rep_folds and group_folds if full dev_set is covered
    fold_maes: Dict[str, Dict[str, float]] = {}
    if id_set == dev_set:
        pred_map = dict(valid_pairs)
        for scheme in ("rep_folds", "group_folds"):
            f_out = {}
            for fk, fids in sorted(sp[scheme].items()):
                fe = [abs(pred_map[i] - train_by_id[i].a) for i in fids]
                f_out[fk] = round(float(np.mean(fe)), 6)
            f_vals = list(f_out.values())
            f_out["fold_mean"] = round(float(np.mean(f_vals)), 6)
            f_out["fold_std"] = round(float(np.std(f_vals)), 6)
            fold_maes[scheme] = f_out

    return {
        "oof_path": str(oof_path),
        "pred_col": pred_col,
        "available_columns": available_cols,
        "schema_valid": len(validation_errors) == 0,
        "validation_errors": validation_errors,
        "fold_maes": fold_maes,
        "metrics": metrics,
    }


def validate_submission_file(
    sub_path: Union[str, Path],
    check_contribution_dir: bool = False,
) -> Dict[str, Any]:
    """Validate a candidate test submission (.csv or .csv.zip) against jarvis_leaderboard rules."""
    sub_path = Path(sub_path)
    errors: List[str] = []
    warnings: List[str] = []

    official_test_ids = [e.id for e in load_test_inputs()]
    official_test_set = set(official_test_ids)

    if sub_path.name.endswith(".csv.zip"):
        if sub_path.name != OFFICIAL_ZIP_NAME:
            errors.append(f"Zip filename {sub_path.name!r} != required {OFFICIAL_ZIP_NAME!r}")
        with zipfile.ZipFile(sub_path, "r") as z:
            nl = z.namelist()
            if len(nl) != 1:
                errors.append(f"Zip must contain exactly 1 CSV member, found: {nl}")
            elif nl[0] != OFFICIAL_INNER_CSV_NAME:
                warnings.append(f"Inner CSV name {nl[0]!r} differs from canonical {OFFICIAL_INNER_CSV_NAME!r}")
            raw_csv = z.read(nl[0]).decode("utf-8")
    elif sub_path.name.endswith(".csv"):
        raw_csv = sub_path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported submission file extension: {sub_path}")

    reader = csv.DictReader(io.StringIO(raw_csv))
    fieldnames = list(reader.fieldnames or [])
    if fieldnames not in (["id", "prediction"], ["id", "target", "prediction"]):
        if "id" not in fieldnames or "prediction" not in fieldnames:
            errors.append(f"Missing required columns 'id' and 'prediction' in header: {fieldnames}")
        else:
            warnings.append(f"Non-standard extra columns in CSV header: {fieldnames}")
    if "target" in fieldnames:
        warnings.append("CSV includes 'target' column; prefer 2-column 'id,prediction' to maintain strict test quarantine.")

    sub_ids: List[str] = []
    sub_preds: List[float] = []
    for idx, row in enumerate(reader):
        rid = str(row.get("id", "")).strip()
        sub_ids.append(rid)
        try:
            val = float(row["prediction"])
            if not math.isfinite(val):
                errors.append(f"Non-finite prediction at row {idx} (id={rid}): {row['prediction']!r}")
            elif not (0.5 <= val <= 30.0):
                warnings.append(f"Out-of-typical-range lattice a={val} A at row {idx} (id={rid})")
            sub_preds.append(val)
        except Exception as exc:
            errors.append(f"Unparseable float prediction at row {idx} (id={rid}): {exc}")

    if len(sub_ids) != OFFICIAL_TEST_COUNT:
        errors.append(f"Row count {len(sub_ids)} != official test count {OFFICIAL_TEST_COUNT}")
    if len(set(sub_ids)) != len(sub_ids):
        errors.append(f"Duplicate IDs present ({len(sub_ids) - len(set(sub_ids))} duplicates)")
    missing = official_test_set - set(sub_ids)
    extra = set(sub_ids) - official_test_set
    if missing:
        errors.append(f"Missing {len(missing)} official test IDs (sample: {sorted(missing)[:5]})")
    if extra:
        errors.append(f"Unexpected {len(extra)} non-test IDs (sample: {sorted(extra)[:5]})")
    exact_order = sub_ids == official_test_ids
    if not exact_order and not missing and not extra:
        warnings.append("IDs match set-wise, though row order differs from canonical HF/benchmark test order.")

    if check_contribution_dir:
        cdir = sub_path.parent
        meta_file = cdir / "metadata.json"
        run_file = cdir / "run.sh"
        if not meta_file.exists():
            errors.append(f"Missing metadata.json in {cdir}")
        else:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            missing_keys = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
            if missing_keys:
                errors.append(f"metadata.json missing required keys: {missing_keys}")
            if "@" not in str(meta.get("author_email", "")):
                errors.append("metadata.json 'author_email' must contain '@'")
        if not run_file.exists():
            errors.append(f"Missing run.sh in {cdir}")

    return {
        "submission_path": str(sub_path),
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "header": fieldnames,
        "row_count": len(sub_ids),
        "exact_canonical_id_order": exact_order,
        "prediction_summary": (
            {
                "min": round(float(np.min(sub_preds)), 4),
                "median": round(float(np.median(sub_preds)), 4),
                "mean": round(float(np.mean(sub_preds)), 4),
                "max": round(float(np.max(sub_preds)), 4),
            }
            if sub_preds and len(errors) == 0
            else None
        ),
    }


def run_codebase_leak_audit(root_dir: Union[str, Path] = REPO_ROOT) -> Dict[str, Any]:
    """Static scan of predictive modules and splits for forbidden test-target or external C2DB leaks."""
    root = Path(root_dir)
    scan_dirs = [
        root / "src" / "geometry",
        root / "src" / "crystallography",
        root / "src" / "solver",
        root / "src" / "learning",
        root / "data" / "splits",
    ]

    forbidden_patterns = [
        ("_quarantine_do_not_read", re.compile(r"_quarantine_do_not_read")),
        ("raw_test_parquet", re.compile(r"test-00000-of-00001\.parquet")),
        ("benchmark_ground_truth_zip", re.compile(r"c2db_stem(?:_a|_b|_c|_alpha|_beta|_gamma)?\.json")),
        ("competitor_test_csv_zip", re.compile(r"AI-AtomGen-stem.*-test-(?:mae|rmse|rmsd)\.csv")),
        ("competitor_test_jsonl", re.compile(r"ft_qwen3vl8b_wide_k0\.jsonl")),
        ("external_c2db_lookup", re.compile(r"(?:cmr|c2db)\.fysik\.dtu\.dk")),
        ("direct_hf_load_dataset_bypass", re.compile(r"load_dataset\s*\(\s*['\"]knc6/microscopygpt-c2db-stem['\"]")),
        ("phase1_3155_cryst_jsonl_in_phase2", re.compile(r"train_pipeline_verification\.jsonl")),
    ]

    findings: List[Dict[str, Any]] = []
    files_scanned = 0
    for sdir in scan_dirs:
        if not sdir.exists():
            continue
        for p in sorted(sdir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".py", ".sh", ".json", ".yaml", ".yml"):
                continue
            # Skip large split json arrays for code regexes except checking test IDs via audit_splits_integrity
            if p.name == "splits_v1.json":
                continue
            files_scanned += 1
            text = p.read_text(encoding="utf-8", errors="replace")
            rel_p = str(p.relative_to(root))
            for rule_name, pat in forbidden_patterns:
                if rule_name == "phase1_3155_cryst_jsonl_in_phase2" and rel_p in (
                    "src/crystallography/verify_pipeline.py",
                    "src/crystallography/test_crystallography.py",
                ):
                    continue
                for m in pat.finditer(text):
                    line_no = text[: m.start()].count("\n") + 1
                    findings.append(
                        {
                            "file": rel_p,
                            "line": line_no,
                            "rule": rule_name,
                            "match": m.group(0),
                        }
                    )

    return {
        "files_scanned": files_scanned,
        "clean": len(findings) == 0,
        "findings": findings,
    }


def format_markdown_metrics_report(title: str, eval_result: Dict[str, Any]) -> str:
    """Render a clean Markdown summary table for an OOF or validation evaluation dictionary."""
    m = eval_result["metrics"] if "metrics" in eval_result else eval_result
    lines = [
        f"### {title}",
        "",
        "| Metric | Value | Notes |",
        "|---|---:|---|",
        f"| Count ($N$) | `{m['count']}` | Evaluated records |",
        f"| **Unrounded MAE** | **`{m['mae_unrounded']:.6f} Å`** | Primary continuous objective |",
        f"| **Official Rounded MAE (4 dp)** | **`{m['mae_official_rounded_4dp']:.4f} Å`** | `rebuild.py` `round(mae, 4)` |",
        f"| Total Absolute Error | `{m['total_abs_error_A']:.4f} Å` | Raw sum over $N$ |",
        f"| **352-Test Equivalent Total AE** | **`{m['equiv_352_total_abs_error_A']:.4f} Å`** | Budgets: `35.20` / `17.60` / `3.52` Å |",
        f"| Median AE | `{m['median_ae']:.6f} Å` | 50th percentile |",
        f"| P90 / P95 / P99 AE | `{m['p90_ae']:.4f}` / `{m['p95_ae']:.4f}` / `{m['p99_ae']:.4f} Å` | Tail quantiles |",
        f"| Max AE | `{m['max_ae']:.4f} Å` | Worst single error |",
        f"| RMSE / Signed Bias | `{m['rmse']:.4f} Å` / `{m['bias_signed_mean']:+.5f} Å` | L2 & systematic shift |",
        f"| Within `<= 0.005 Å` / `<= 0.01 Å` | `{m['within_thresholds']['le_0p005A']['count']}` (`{100*m['within_thresholds']['le_0p005A']['fraction']:.1f}%`) / `{m['within_thresholds']['le_0p01A']['count']}` (`{100*m['within_thresholds']['le_0p01A']['fraction']:.1f}%`) | Sub-centi-Å accuracy |",
        f"| Exceeding `> 0.01` / `0.05` / `0.1` / `0.5` / `1.0 Å` | `{m['exceedance_counts']['gt_0p01A']['count']}` / `{m['exceedance_counts']['gt_0p05A']['count']}` / `{m['exceedance_counts']['gt_0p1A']['count']}` / `{m['exceedance_counts']['gt_0p5A']['count']}` / `{m['exceedance_counts']['gt_1p0A']['count']}` | Outlier counts |",
        f"| Error Share of Worst `1%` / `5%` / `10%` | `{100*m['error_share_worst']['worst_1pct']['share_of_total_error']:.1f}%` / `{100*m['error_share_worst']['worst_5pct']['share_of_total_error']:.1f}%` / `{100*m['error_share_worst']['worst_10pct']['share_of_total_error']:.1f}%` | Tail dominance |",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verifier independent evaluation & audit tool.")
    ap.add_argument("--run-phase1-audit", action="store_true", help="Run split audit, train stats, and leak scan.")
    ap.add_argument("--oof-csv", type=str, default=None, help="Evaluate an OOF CSV/JSONL file.")
    ap.add_argument("--pred-col", type=str, default="pred_a", help="Prediction column name for --oof-csv.")
    ap.add_argument("--id-col", type=str, default="id", help="ID column name for --oof-csv.")
    ap.add_argument("--validate-submission", type=str, default=None, help="Validate a test submission csv/csv.zip.")
    ap.add_argument("--out-json", type=str, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    output: Dict[str, Any] = {}
    if args.run_phase1_audit:
        output["splits_audit"] = audit_splits_integrity()
        output["train_lattice_order_statistics"] = compute_train_lattice_order_statistics()
        output["codebase_leak_audit"] = run_codebase_leak_audit()
    if args.oof_csv:
        output["oof_evaluation"] = evaluate_oof_predictions(
            args.oof_csv, pred_col=args.pred_col, id_col=args.id_col
        )
    if args.validate_submission:
        output["submission_validation"] = validate_submission_file(args.validate_submission)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
