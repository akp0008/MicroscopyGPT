"""Independent Phase G2 10-fold (rep_folds + group_folds) & ablation verification driver.

Executes in parallel across CPU workers:
1. Official `pymatgen` `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` evaluation
   across all 6 full-2,766 OOF prediction files (`rep_folds` and `group_folds` x
   `{raw, fixed_refined, gated_refined}` = 16,596 generated 3D crystal structures),
   producing pooled 2,766 metrics and exact per-fold (`fold_0..fold_4`) breakdowns.
2. Exact POSCAR-to-`atomgen_7` self-consistency verification across all 16,596 rows,
   zero-drift verification between `raw` and `fixed_refined` lattices, and full
   7-archive `validate_atomgen_7file_dir` packaging validation.
3. Static AST + live poisoned-record (`StrictInputOnlyRecord`) inference purity audit
   across all Phase G2 modules (`v1`, `v2`, `v3`) and repository prose hygiene check.
4. Cryptographic SHA-256 verification against all 17 frozen `v1.0.2` entries in
   `notes/verifier/frozen_code_and_bundle_sha256.json`.
5. Independent cross-check of the Fold-0 5-way generator contribution ablation
   (`src/generative/model/outputs/g2_ablation_fold0.json`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generative.evaluation.audit_inference_purity import run_full_inference_purity_audit  # noqa: E402
from src.generative.evaluation.evaluate_structures import (  # noqa: E402
    LATTICE_KEYS,
    evaluate_oof_across_folds,
    parse_poscar_strict,
    validate_atomgen_7file_dir,
)


EVAL_JOBS: Tuple[Tuple[str, str, str], ...] = (
    ("rep_folds", "raw", "src/generative/model/outputs/g2_rep_folds_all_raw.jsonl"),
    ("rep_folds", "fixed_refined", "src/generative/model/outputs/g2_rep_folds_all_fixed_refined.jsonl"),
    ("rep_folds", "gated_refined", "src/generative/model/outputs/g2_rep_folds_all_gated_refined.jsonl"),
    ("group_folds", "raw", "src/generative/model/outputs/g2_group_folds_all_raw.jsonl"),
    ("group_folds", "fixed_refined", "src/generative/model/outputs/g2_group_folds_all_fixed_refined.jsonl"),
    ("group_folds", "gated_refined", "src/generative/model/outputs/g2_group_folds_all_gated_refined.jsonl"),
)


def _eval_one_job(task: Tuple[str, str, str, str]) -> Tuple[str, str, Dict[str, Any]]:
    scheme, policy, rel_path, backend = task
    p = REPO_ROOT / rel_path
    oof = evaluate_oof_across_folds(predictions=p, fold_scheme=scheme, backend=backend)

    # Extract top-15 err_a outliers and all unmatched records before dropping bulky per_record
    recs = oof.pop("per_record")
    top15_err_a = [
        {
            "id": r["id"],
            "err_a_A": round(float(r.get("err_a", 0.0)), 6),
            "err_b_A": round(float(r.get("err_b", 0.0)), 6),
            "err_gamma_deg": round(float(r.get("err_gamma", 0.0)), 6),
            "matched": bool(r["matched"]),
            "unmatched_reason": r["unmatched_reason"],
            "target_z_mult": r["target_z_mult"],
            "pred_z_mult": r.get("pred_z_mult"),
            "rms_dist_norm": round(float(r["rms_dist_norm"]), 6) if r["rms_dist_norm"] is not None else None,
            "rms_dist_A": round(float(r["rms_dist_A"]), 6) if r["rms_dist_A"] is not None else None,
        }
        for r in sorted(recs, key=lambda x: -float(x.get("err_a", 0.0)))[:15]
    ]
    unmatched_records = [
        {
            "id": r["id"],
            "unmatched_reason": r["unmatched_reason"],
            "target_reduced_formula": r["target_reduced_formula"],
            "target_z_mult": r["target_z_mult"],
            "pred_z_mult": r.get("pred_z_mult"),
            "err_a_A": round(float(r.get("err_a", 0.0)), 6),
            "d_min_A": round(float(r.get("d_min_A", 0.0)), 4),
        }
        for r in recs
        if not r["matched"]
    ]

    # Check row-by-row atomgen_7 vs parsed POSCAR consistency across all 2,766 lines
    max_self_diff = {k: 0.0 for k in LATTICE_KEYS}
    stem_mismatch_count = 0
    rows_by_id: Dict[str, Dict[str, Any]] = {}
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = str(obj["id"])
            pred_str = str(obj["prediction"])
            ag7 = obj["atomgen_7"]
            rows_by_id[cid] = ag7
            if pred_str != str(ag7["stem"]):
                stem_mismatch_count += 1
            parsed, err = parse_poscar_strict(pred_str, crystal_id=cid)
            if parsed is None:
                raise RuntimeError(f"Unparseable POSCAR in {rel_path} for {cid}: {err}")
            for k in LATTICE_KEYS:
                d = abs(parsed.lattice_dict[k] - float(ag7[f"stem_{k}"]))
                if d > max_self_diff[k]:
                    max_self_diff[k] = d

    # Package into 7 official `.csv.zip` archives if fixed_refined
    packaging_check = None
    if policy == "fixed_refined":
        tmpdir = tempfile.mkdtemp(prefix=f"g2_7file_{scheme}_")
        try:
            ordered_ids = list(rows_by_id.keys())
            specs = [
                ("AI-AtomGen-stem-c2db-test-rmse", "stem"),
                ("AI-AtomGen-stem_a-c2db-test-mae", "stem_a"),
                ("AI-AtomGen-stem_b-c2db-test-mae", "stem_b"),
                ("AI-AtomGen-stem_c-c2db-test-mae", "stem_c"),
                ("AI-AtomGen-stem_alpha-c2db-test-mae", "stem_alpha"),
                ("AI-AtomGen-stem_beta-c2db-test-mae", "stem_beta"),
                ("AI-AtomGen-stem_gamma-c2db-test-mae", "stem_gamma"),
            ]
            for base_fn, key7 in specs:
                lines = ["id,prediction"]
                for cid in ordered_ids:
                    lines.append(f"{cid},{rows_by_id[cid][key7]}")
                with zipfile.ZipFile(os.path.join(tmpdir, base_fn + ".csv.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr(base_fn + ".csv", "\n".join(lines) + "\n")
            packaging_check = validate_atomgen_7file_dir(tmpdir, expected_ids=ordered_ids, scalar_tol=1e-3)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    oof["top_15_err_a_outliers"] = top15_err_a
    oof["unmatched_records_count"] = len(unmatched_records)
    oof["unmatched_records_sample_40"] = unmatched_records[:40]
    oof["poscar_to_atomgen7_self_consistency"] = {
        "rows_checked": len(rows_by_id),
        "stem_field_mismatch_count": stem_mismatch_count,
        "max_poscar_vs_scalar_diff": max_self_diff,
        "all_within_1e3": all(v <= 1e-3 for v in max_self_diff.values()) and stem_mismatch_count == 0,
    }
    if packaging_check is not None:
        oof["atomgen_7archive_packaging_audit"] = packaging_check

    return scheme, policy, oof


def _verify_zero_drift_raw_vs_fixed(rel_raw: str, rel_fix: str) -> Dict[str, Any]:
    raw_map: Dict[str, Dict[str, Any]] = {}
    with open(REPO_ROOT / rel_raw, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                raw_map[str(o["id"])] = o["atomgen_7"]
    max_diffs = {"a": 0.0, "b": 0.0, "gamma": 0.0, "alpha": 0.0, "beta": 0.0}
    c_diffs: List[float] = []
    with open(REPO_ROOT / rel_fix, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                cid = str(o["id"])
                f7 = o["atomgen_7"]
                r7 = raw_map[cid]
                for k in max_diffs:
                    d = abs(float(f7[f"stem_{k}"]) - float(r7[f"stem_{k}"]))
                    if d > max_diffs[k]:
                        max_diffs[k] = d
                c_diffs.append(abs(float(f7["stem_c"]) - float(r7["stem_c"])))
    return {
        "n_compared": len(raw_map),
        "max_abs_diff_inplane_and_angles": max_diffs,
        "zero_inplane_lattice_drift": all(v == 0.0 for v in max_diffs.values()),
        "mean_c_vacuum_adjustment_A": round(float(sum(c_diffs) / max(len(c_diffs), 1)), 6),
    }


def _verify_frozen_v1_0_2_preservation() -> Dict[str, Any]:
    manifest = json.loads((REPO_ROOT / "notes/verifier/frozen_code_and_bundle_sha256.json").read_text())
    sha_map = manifest["sha256"]
    mismatches = []
    for rel, info in sha_map.items():
        exp = info["sha256"] if isinstance(info, dict) else info
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        if actual != exp:
            mismatches.append({"file": rel, "expected": exp, "actual": actual})

    master_sha = subprocess.check_output(["git", "rev-parse", "master"], cwd=REPO_ROOT, text=True).strip()
    v102_sha = subprocess.check_output(["git", "rev-parse", "v1.0.2"], cwd=REPO_ROOT, text=True).strip()
    diff_out = subprocess.check_output(
        [
            "git",
            "diff",
            "--stat",
            "master",
            "--",
            "src/geometry",
            "src/crystallography",
            "src/solver",
            "src/learning",
            "src/verifier",
            "src/data_interface",
            "contributions",
            "data/splits",
        ],
        cwd=REPO_ROOT,
        text=True,
    ).strip()

    ckpts_present = sorted(
        p.name for p in (REPO_ROOT / "src/generative/model/outputs").glob("g2_*_fold*_ckpt.pkl")
    )
    return {
        "master_commit": master_sha,
        "v1_0_2_tag_commit": v102_sha,
        "master_equals_v1_0_2": master_sha == v102_sha == "77097b9a9360737e5ada0f554ae020dc277bb5f5",
        "frozen_sha256_entries_checked": len(sha_map),
        "frozen_sha256_mismatches": mismatches,
        "git_diff_v1_0_2_paths_empty": diff_out == "",
        "saved_g2_fold_checkpoints_count": len(ckpts_present),
        "saved_g2_fold_checkpoints": ckpts_present,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full Phase G2 10-fold independent verification.")
    ap.add_argument("--backend", default="pymatgen", choices=["auto", "pymatgen", "sandbox"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--out-json",
        default="notes/generative/verifier/g2_10fold_independent_verification.json",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[1/4] Verifying v1.0.2 SHA-256 freeze manifest & git preservation...", flush=True)
    preservation = _verify_frozen_v1_0_2_preservation()
    assert preservation["master_equals_v1_0_2"] and len(preservation["frozen_sha256_mismatches"]) == 0
    assert preservation["git_diff_v1_0_2_paths_empty"]

    print("[2/4] Running static AST + live StrictInputOnlyRecord inference purity audit...", flush=True)
    purity = run_full_inference_purity_audit(
        out_json=str(REPO_ROOT / "notes/generative/verifier/inference_purity_audit.json")
    )
    assert purity["overall_inference_purity_passed"], "Inference purity audit failed!"

    print(f"[3/4] Evaluating all 6 x 2,766 = 16,596 OOF crystal predictions (backend={args.backend})...", flush=True)
    job_args = [(s, pol, path, args.backend) for (s, pol, path) in EVAL_JOBS]
    results_grid: Dict[str, Dict[str, Any]] = {"rep_folds": {}, "group_folds": {}}
    if args.workers <= 1:
        job_outs = [_eval_one_job(ja) for ja in job_args]
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(job_args)), mp_context=mp_ctx) as ex:
            job_outs = list(ex.map(_eval_one_job, job_args))

    for scheme, policy, rep in job_outs:
        results_grid[scheme][policy] = rep
        p = rep["pooled_oof_2766"]
        sm = p["structure_matcher"]
        la = p["lattice_metrics"]["a"]
        phy = p["validity"]["physical_validity"]
        print(
            f"  [{scheme:11s} | {policy:13s}] match={100*sm['match_rate']:.2f}% ({sm['matched_count']}/{p['n_total']}) "
            f"rms={sm['matched_rms_dist_official_4dp']:.4f} (cart={sm['matched_cartesian_rmsd_A']['mean']:.4f}A, "
            f"diag_pen={sm['penalized_rms_dist_4dp']:.4f}) | "
            f"a_MAE={la['mae']:.6f} ({la['mae_official_4dp']:.4f}, <=0.01:{100*la['within_0p01A_rate']:.2f}%, "
            f"352_bud={la['equiv_352_test_total_error_A']:.4f}A) | "
            f"Z_mult={100*p['stoichiometry_and_multiplicity']['exact_atom_count_zmult_rate']:.2f}% "
            f"phys_valid={100*phy['all_physically_valid_rate']:.2f}%",
            flush=True,
        )

    zero_drift = {
        "rep_folds_raw_vs_fixed": _verify_zero_drift_raw_vs_fixed(
            "src/generative/model/outputs/g2_rep_folds_all_raw.jsonl",
            "src/generative/model/outputs/g2_rep_folds_all_fixed_refined.jsonl",
        ),
        "group_folds_raw_vs_fixed": _verify_zero_drift_raw_vs_fixed(
            "src/generative/model/outputs/g2_group_folds_all_raw.jsonl",
            "src/generative/model/outputs/g2_group_folds_all_fixed_refined.jsonl",
        ),
    }

    print("[4/4] Checking Fold-0 5-way generator contribution ablation...", flush=True)
    ablation_path = REPO_ROOT / "src/generative/model/outputs/g2_ablation_fold0.json"
    ablation_cross_check: Dict[str, Any] = {"present": ablation_path.is_file()}
    if ablation_path.is_file():
        ab_obj = json.loads(ablation_path.read_text(encoding="utf-8"))
        ind_f0_raw = results_grid["rep_folds"]["raw"]["per_fold"]["fold_0"]
        ind_f0_fix = results_grid["rep_folds"]["fixed_refined"]["per_fold"]["fold_0"]
        ind_f0_gat = results_grid["rep_folds"]["gated_refined"]["per_fold"]["fold_0"]

        ab4 = ab_obj["ablations"]["4_trained_flow_raw_full_image"]
        ab5 = ab_obj["ablations"]["5_trained_flow_fixed_cell_refined"]
        compact_table = {}
        for k_ab, v_ab in ab_obj["ablations"].items():
            compact_table[k_ab] = {
                "match_rate": v_ab["structure_matcher"]["match_rate"],
                "matched_count": v_ab["structure_matcher"]["matched_count"],
                "matched_rms_dist_official_4dp": v_ab["structure_matcher"]["matched_rms_dist_official_4dp"],
                "matched_rms_dist_mean": v_ab["structure_matcher"]["matched_rms_dist_mean"],
                "matched_cartesian_rmsd_A_mean": v_ab["structure_matcher"]["matched_rms_dist_angstrom_mean"],
                "diagnostic_penalized_rms_dist_4dp": v_ab["structure_matcher"]["penalized_rms_dist_4dp"],
                "covalent_overlap_rate": v_ab["validity"]["covalent_overlap_rate_of_parseable"],
                "exact_z_mult_rate": v_ab["stoichiometry_and_multiplicity"]["exact_atom_count_zmult_rate"],
                "mae_a": v_ab["lattice_metrics"]["a"]["mae"],
                "mae_c": v_ab["lattice_metrics"]["c"]["mae"],
            }
        ablation_cross_check.update(
            {
                "n": ab_obj["n"],
                "raw_match_rate_diff_vs_independent_fold0": abs(
                    ab4["structure_matcher"]["match_rate"] - ind_f0_raw["match_rate"]
                ),
                "fixed_match_rate_diff_vs_independent_fold0": abs(
                    ab5["structure_matcher"]["match_rate"] - ind_f0_fix["match_rate"]
                ),
                "fixed_rms_dist_diff_vs_independent_fold0": abs(
                    ab5["structure_matcher"]["matched_rms_dist_mean"] - ind_f0_fix["matched_rms_dist_mean"]
                ),
                "fixed_mae_a_diff_vs_independent_fold0": abs(
                    ab5["lattice_metrics"]["a"]["mae"] - ind_f0_fix["mae_a"]
                ),
                "independent_fold0_gated_match_rate": ind_f0_gat["match_rate"],
                "ablation_modes_summary": compact_table,
            }
        )

    final_report = {
        "phase": "G2_10fold_complete",
        "branch": "gen-atomgen",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "backend_used": results_grid["rep_folds"]["fixed_refined"]["backend_used"],
        "preservation_audit": preservation,
        "inference_purity_audit": purity,
        "zero_lattice_drift_audit": zero_drift,
        "oof_evaluations": results_grid,
        "fold0_5way_ablation_audit": ablation_cross_check,
    }

    out_p = REPO_ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote complete independent audit to {out_p} in {final_report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
