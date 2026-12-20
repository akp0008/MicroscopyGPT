"""Independent Phase G3 10-fold (rep_folds + group_folds) verification driver.

Executes in parallel across CPU workers:
1. Preservation and git hygiene audit against frozen v1.0.2 and v2.0.0-atomgen refs,
   plus verification of all 10 Phase G3 fold checkpoints.
2. Extended static AST, strict prose/path hygiene, and live monkey-patched
   StrictInputOnlyRecord runtime purity audit covering all Phase G3 modules
   (cell_field_v3, wyckoff_and_prototypes_v3, refiner_v3, column_mode_flow_v3,
   cell_arbiters_v4, lattice_zmult_v4, pipeline_v3).
3. Split integrity, zero audit/test leakage, unseen-formula group_folds check,
   and WyckoffPrototypeBankV3 zero-formula-memorization inspection.
4. Official pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3) evaluation
   across all 8 full-2,766 OOF prediction files (rep_folds and group_folds x
   {raw_nopush, flow_only_refv3, joint_refv3, dualpool_refv3} = 22,128 generated
   3D crystal structures), POSCAR-to-atomgen_7 self-consistency, zero in-plane
   lattice drift, and 7-archive packaging validation.
5. Fair neural generator contribution comparison and fold-by-fold stability check.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing
import os
import pickle
import re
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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generative.evaluation.audit_inference_purity import (  # noqa: E402
    StrictInputOnlyRecord,
    _make_synthetic_stem_image,
    run_full_inference_purity_audit,
)
from src.generative.evaluation.evaluate_structures import (  # noqa: E402
    LATTICE_KEYS,
    evaluate_oof_across_folds,
    parse_poscar_strict,
    validate_atomgen_7file_dir,
)


EVAL_JOBS: Tuple[Tuple[str, str, str], ...] = (
    ("rep_folds", "raw_nopush", "src/generative/model/outputs/g3_rep_folds_all_raw_nopush.jsonl"),
    ("rep_folds", "flow_only_refv3", "src/generative/model/outputs/g3_rep_folds_all_flow_only_refv3.jsonl"),
    ("rep_folds", "joint_refv3", "src/generative/model/outputs/g3_rep_folds_all_joint_refv3.jsonl"),
    ("rep_folds", "dualpool_refv3", "src/generative/model/outputs/g3_rep_folds_all_dualpool_refv3.jsonl"),
    ("group_folds", "raw_nopush", "src/generative/model/outputs/g3_group_folds_all_raw_nopush.jsonl"),
    ("group_folds", "flow_only_refv3", "src/generative/model/outputs/g3_group_folds_all_flow_only_refv3.jsonl"),
    ("group_folds", "joint_refv3", "src/generative/model/outputs/g3_group_folds_all_joint_refv3.jsonl"),
    ("group_folds", "dualpool_refv3", "src/generative/model/outputs/g3_group_folds_all_dualpool_refv3.jsonl"),
)


def _eval_one_job(task: Tuple[str, str, str, str]) -> Tuple[str, str, Dict[str, Any]]:
    scheme, policy, rel_path, backend = task
    p = REPO_ROOT / rel_path
    oof = evaluate_oof_across_folds(predictions=p, fold_scheme=scheme, backend=backend)

    recs = oof.pop("per_record")
    top15_err_a = [
        {
            "id": r["id"],
            "formula": r["target_reduced_formula"],
            "err_a_A": round(float(r.get("err_a", 0.0)), 6),
            "err_b_A": round(float(r.get("err_b", 0.0)), 6),
            "err_c_A": round(float(r.get("err_c", 0.0)), 6),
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
    unmatched_reason_counts: Dict[str, int] = {}
    for ur in unmatched_records:
        key_r = str(ur["unmatched_reason"] or "unknown")
        unmatched_reason_counts[key_r] = unmatched_reason_counts.get(key_r, 0) + 1

    zmult4_recs = [r for r in recs if int(r["target_z_mult"]) == 4]
    zmult4_exact = sum(1 for r in zmult4_recs if int(r.get("pred_z_mult") or -1) == 4)
    zmult4_matched = sum(1 for r in zmult4_recs if bool(r["matched"]))

    # Error-mechanism buckets on lattice a
    exact_0p00 = sum(1 for r in recs if float(r.get("err_a", 0.0)) <= 1e-6)
    sub_0p01 = sum(1 for r in recs if 1e-6 < float(r.get("err_a", 0.0)) <= 0.01 + 1e-9)
    mid_0p01_0p05 = sum(1 for r in recs if 0.01 + 1e-9 < float(r.get("err_a", 0.0)) <= 0.05 + 1e-9)
    tail_gt_0p05 = sum(1 for r in recs if float(r.get("err_a", 0.0)) > 0.05 + 1e-9)
    tail_sum_A = sum(float(r.get("err_a", 0.0)) for r in recs if float(r.get("err_a", 0.0)) > 0.05 + 1e-9)
    total_sum_A = sum(float(r.get("err_a", 0.0)) for r in recs)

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

    packaging_check = None
    if policy == "dualpool_refv3":
        tmpdir = tempfile.mkdtemp(prefix=f"g3_7file_{scheme}_")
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

    oof["zmult4_breakdown"] = {
        "n_total": len(zmult4_recs),
        "exact_zmult4_count": zmult4_exact,
        "matched_count": zmult4_matched,
    }
    oof["a_error_budget_breakdown"] = {
        "exact_0p00A_count": exact_0p00,
        "sub_0p01A_nonzero_count": sub_0p01,
        "mid_0p01_to_0p05A_count": mid_0p01_0p05,
        "tail_gt_0p05A_count": tail_gt_0p05,
        "total_abs_err_a_A": round(total_sum_A, 4),
        "tail_gt_0p05A_abs_err_sum_A": round(tail_sum_A, 4),
        "tail_gt_0p05A_share": round(tail_sum_A / max(total_sum_A, 1e-12), 4),
    }
    oof["top_15_err_a_outliers"] = top15_err_a
    oof["unmatched_records_count"] = len(unmatched_records)
    oof["unmatched_reason_counts"] = unmatched_reason_counts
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


def _verify_preservation_and_checkpoints() -> Dict[str, Any]:
    manifest = json.loads((REPO_ROOT / "notes/verifier/frozen_code_and_bundle_sha256.json").read_text(encoding="utf-8"))
    sha_map = manifest["sha256"]
    mismatches = []
    for rel, info in sha_map.items():
        exp = info["sha256"] if isinstance(info, dict) else info
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        if actual != exp:
            mismatches.append({"file": rel, "expected": exp, "actual": actual})

    v102_sha = subprocess.check_output(["git", "rev-parse", "v1.0.2"], cwd=REPO_ROOT, text=True).strip()
    v200_sha = subprocess.check_output(["git", "rev-parse", "v2.0.0-atomgen"], cwd=REPO_ROOT, text=True).strip()
    gen_v2_sha = subprocess.check_output(["git", "rev-parse", "gen-atomgen"], cwd=REPO_ROOT, text=True).strip()
    cur_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    diff_vs_v2 = subprocess.check_output(
        ["git", "diff", "--name-only", "99de1c155767fd9437725ac12cc157b16bb4ba95"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()

    out_dir = REPO_ROOT / "src/generative/model/outputs"
    ckpt_details = []
    for scheme in ("rep_folds", "group_folds"):
        for fi in range(5):
            cp = out_dir / f"g3_{scheme}_fold{fi}_ckpt.pkl"
            if not cp.is_file():
                raise FileNotFoundError(f"Missing Phase G3 fold checkpoint: {cp}")
            with open(cp, "rb") as f:
                obj = pickle.load(f)
            st = obj["flow_state"]
            w_map = st.get("ema_weights") or st.get("model_weights") or {}
            n_params = int(sum(int(np.prod(v.shape)) for v in w_map.values()))
            ckpt_details.append(
                {
                    "name": cp.name,
                    "bytes": int(cp.stat().st_size),
                    "n_params": n_params,
                    "final_loss": round(float(obj.get("final_loss", 0.0)), 6),
                    "train_time_s": round(float(obj.get("train_time_s", 0.0)), 2),
                }
            )

    # Check live submission scripts status (whether still wired to v2 vs v3 bundle)
    pred_sub_src = (REPO_ROOT / "scripts/generative/predict_generative_submission.py").read_text(encoding="utf-8")
    live_sub_still_v2 = "condcrystalflow_v2_bundle" in pred_sub_src and "pipeline_v3" not in pred_sub_src

    return {
        "current_branch": cur_branch,
        "v1_0_2_tag_commit": v102_sha,
        "v2_0_0_atomgen_tag_commit": v200_sha,
        "gen_atomgen_branch_commit": gen_v2_sha,
        "v1_0_2_preserved": v102_sha == "77097b9a9360737e5ada0f554ae020dc277bb5f5" and len(mismatches) == 0,
        "v2_0_0_atomgen_preserved": (
            v200_sha == "99de1c155767fd9437725ac12cc157b16bb4ba95"
            and gen_v2_sha == "99de1c155767fd9437725ac12cc157b16bb4ba95"
            and diff_vs_v2 == ""
        ),
        "frozen_v1_0_2_sha256_checked": len(sha_map),
        "frozen_v1_0_2_sha256_mismatches": mismatches,
        "modified_tracked_files_vs_v2": [] if not diff_vs_v2 else diff_vs_v2.splitlines(),
        "g3_fold_checkpoints_count": len(ckpt_details),
        "g3_fold_checkpoints": ckpt_details,
        "packaging_note_live_submission_entrypoint_currently_v2": live_sub_still_v2,
    }


def _run_extended_v3_purity_and_hygiene_audit() -> Dict[str, Any]:
    base_purity = run_full_inference_purity_audit(
        out_json=str(REPO_ROOT / "notes/generative/verifier/inference_purity_audit_g3.json")
    )

    # Extended prose and local user-path scan across all generative .py and .md files
    py_files = sorted(
        glob.glob(str(REPO_ROOT / "src" / "generative" / "**" / "*.py"), recursive=True)
        + glob.glob(str(REPO_ROOT / "scripts" / "generative" / "**" / "*.py"), recursive=True)
    )
    md_files = sorted(
        glob.glob(str(REPO_ROOT / "notes" / "generative" / "**" / "*.md"), recursive=True)
    )
    roles = ("verifier", "learning", "solver", "geometry", "crystallography", "coordinator", "monitor")
    handle_pat = re.compile("@(?:" + "|".join(roles) + r")\b")
    board_pat = re.compile(r"(?<!PR )(?<!PR `#)(?<!pull request `)#\b(?:79|[89][0-9]|1[0-9]{2})\b")
    local_prefix = "/" + "home" + "/" + "ayush"

    ext_prose_hits: List[Dict[str, Any]] = []
    local_path_hits: List[Dict[str, Any]] = []
    for fpath in sorted(py_files + md_files):
        rel = str(Path(fpath).relative_to(REPO_ROOT))
        if rel in (
            "src/generative/evaluation/audit_inference_purity.py",
            "src/generative/evaluation/run_g3_independent_audit.py",
        ):
            continue
        txt = Path(fpath).read_text(encoding="utf-8")
        for idx_ln, ln in enumerate(txt.splitlines(), 1):
            if handle_pat.search(ln) or board_pat.search(ln):
                ext_prose_hits.append({"file": rel, "line": idx_ln, "snippet": ln.strip()[:120]})
            if local_prefix in ln:
                local_path_hits.append({"file": rel, "line": idx_ln, "snippet": ln.strip()[:120]})

    # Live runtime monkey-patched v3 pipeline purity execution on StrictInputOnlyRecord
    import src.data_interface.loader as loader_mod
    from src.generative.conditioning import extract_generative_conditioning, propose_2d_lattice_hypotheses
    from src.generative.conditioning.cell_field_v3 import (
        compute_atom_visibility_snr,
        compute_cell_conditioning_field_v3,
        extract_image_hypotheses_v3_observables,
    )
    from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import (
        extract_rectangular_convention_priors,
        fit_wyckoff_prototype_bank,
    )
    from src.generative.model.column_mode_flow_v3 import (
        ColumnModeFlowV3Config,
        TorchColumnModeFlowV3,
        build_column_anchor_bank,
    )
    from src.generative.model.pipeline_v3 import G3PipelineConfig, generate_and_refine_v3
    from src.generative.refinement.refiner_v3 import RefinerV3Config, compare_competing_cells_with_3d_render

    synth_train_dicts = [
        {
            "composition": "MoS2",
            "a": 3.19,
            "b": 3.19,
            "c": 18.13,
            "gamma": 120.0,
            "elements": ["Mo", "S", "S"],
            "frac_coords": np.array([[0.0, 0.0, 0.5], [1 / 3, 2 / 3, 0.586], [1 / 3, 2 / 3, 0.414]]),
        },
        {
            "composition": "GeSe",
            "a": 3.85,
            "b": 4.38,
            "c": 17.60,
            "gamma": 90.0,
            "elements": ["Ge", "Ge", "Se", "Se"],
            "frac_coords": np.array(
                [[0.0, 0.12, 0.57], [0.5, 0.62, 0.43], [0.0, 0.50, 0.43], [0.5, 0.00, 0.57]]
            ),
        },
    ]
    synth_bank = fit_wyckoff_prototype_bank(synth_train_dicts)
    small_flow_v3 = TorchColumnModeFlowV3(
        cfg=ColumnModeFlowV3Config(phi_channels=5, d_model=32, n_layers=1, n_heads=2, d_ff=64, d_hi_field=16),
        device="cpu",
        seed=11,
    )

    orig_load_train = loader_mod.load_train_records

    def _forbidden_loader(*_a: Any, **_kw: Any) -> Any:
        raise PermissionError("Runtime purity violation: load_train_records called during v3 inference")

    loader_mod.load_train_records = _forbidden_loader  # type: ignore[assignment]
    try:
        synth_cases = [
            ("SYNTH_V3_MoS2", "MoS2", _make_synthetic_stem_image(3.19, 3.19, 120.0)),
            ("SYNTH_V3_GeSe", "GeSe", _make_synthetic_stem_image(3.85, 4.38, 90.0)),
            ("SYNTH_V3_BLANK", "ZrS2", np.full((256, 256), 12, dtype=np.uint8)),
        ]
        strict_recs = [StrictInputOnlyRecord(rid, comp, img) for rid, comp, img in synth_cases]
        cond_map: Dict[str, Dict[str, Any]] = {}
        prop_map: Dict[str, Dict[str, Any]] = {}

        for sr in strict_recs:
            obs_out = extract_image_hypotheses_v3_observables(sr.image_array, sr.composition)
            assert obs_out["hyp_observables"].ndim == 2 and obs_out["hyp_observables"].shape[1] == 39
            vis_out = compute_atom_visibility_snr(sr.composition, folded_noise_floor=0.025)
            assert "per_element" in vis_out
            rcp = extract_rectangular_convention_priors(sr.composition, 3.85, 4.38)
            assert "rect_unswapped_sa_chem_pref" in rcp

            hyps, _p2, _sc = propose_2d_lattice_hypotheses(sr.image_array, sr.composition)
            ext = extract_generative_conditioning(sr.image_array, sr.composition, top_k_fields=2)
            is_low = bool(ext["is_low_signal"]) if isinstance(ext, dict) else bool(ext.is_low_signal)

            if hyps and not is_low:
                h0 = hyps[0]
                fld3 = compute_cell_conditioning_field_v3(
                    sr.image_array, h0.va_rc_px, h0.vb_rc_px, composition=sr.composition, grid_size=32
                )
                assert fld3.phi_cell_v3.shape == (8, 32, 32)
                top_props = [
                    {
                        "hypothesis_id": idx_h,
                        "mechanism": str(h.mechanism),
                        "a": float(h.a),
                        "b": float(h.b),
                        "gamma_deg": float(h.gamma_deg),
                        "z_mult": 1,
                        "c_vac": 15.0,
                        "log_prob": -0.1 * idx_h,
                        "prob_cell": 0.7 if idx_h == 0 else 0.3,
                        "prob_zmult": 0.95,
                        "va_rc_px": list(h.va_rc_px),
                        "vb_rc_px": list(h.vb_rc_px),
                        "is_fallback": False,
                    }
                    for idx_h, h in enumerate(hyps[:2])
                ]
                if len(top_props) >= 2:
                    cmp3d = compare_competing_cells_with_3d_render(
                        sr.image_array, sr.composition, top_props, cfg=RefinerV3Config(), max_refine_per_cell=1
                    )
                    assert "winner_idx" in cmp3d and len(cmp3d["per_cell_features"]) == len(top_props)
                anchor_b = build_column_anchor_bank(
                    ["Mo", "S", "S"] if sr.composition == "MoS2" else ["Ge", "Se"],
                    sr.composition,
                    1,
                    float(h0.a),
                    float(h0.b),
                    float(h0.gamma_deg),
                    [],
                    is_low_signal=False,
                )
                assert "anchor_uv" in anchor_b
            else:
                top_props = [
                    {
                        "hypothesis_id": -1,
                        "mechanism": "composition_fallback",
                        "a": 3.65,
                        "b": 3.65,
                        "gamma_deg": 120.0,
                        "z_mult": 1,
                        "c_vac": 15.0,
                        "log_prob": 0.0,
                        "prob_cell": 1.0,
                        "prob_zmult": 1.0,
                        "va_rc_px": [73.0, 0.0],
                        "vb_rc_px": [-36.5, 63.22],
                        "is_fallback": True,
                    }
                ]
            cond_map[sr.id] = {
                "is_low_signal": is_low,
                "is_edge_on_stripe": False,
                "hypotheses": top_props,
                "top1_peaks": [],
            }
            prop_map[sr.id] = {"top_k": top_props}

        out_v3 = generate_and_refine_v3(
            strict_recs,
            cond_by_id=cond_map,
            proposals_by_id=prop_map,
            flow_model=small_flow_v3,
            wyckoff_bank=synth_bank,
            cfg=G3PipelineConfig(
                phi_channels=5,
                max_wyckoff_modes=3,
                n_flow_mode_draws=2,
                n_flow_col_draws=1,
                n_ode_steps=4,
                top_m_refine=1,
                wyckoff_top_m_refine=1,
                dual_pool_refine=True,
            ),
            n_refine_workers=1,
        )
        assert set(out_v3.keys()) == {sr.id for sr in strict_recs}
        for sr in strict_recs:
            ag7 = out_v3[sr.id]["refined_7"]
            parsed, err = parse_poscar_strict(ag7["stem"], crystal_id=sr.id)
            assert parsed is not None, f"Live v3 POSCAR parse failed on {sr.id}: {err}"
            for k in LATTICE_KEYS:
                assert abs(parsed.lattice_dict[k] - float(ag7[f"stem_{k}"])) <= 1e-3
    finally:
        loader_mod.load_train_records = orig_load_train  # type: ignore[assignment]

    return {
        "base_purity_passed": bool(base_purity["overall_inference_purity_passed"]),
        "python_files_scanned": len(py_files),
        "markdown_files_scanned": len(md_files),
        "extended_prose_hygiene_hits_count": len(ext_prose_hits),
        "extended_prose_hygiene_hits": ext_prose_hits,
        "local_user_path_hits_count": len(local_path_hits),
        "local_user_path_hits": local_path_hits,
        "live_v3_pipeline_monkeypatched_purity_passed": True,
        "all_purity_and_hygiene_checks_passed": (
            bool(base_purity["overall_inference_purity_passed"])
            and len(ext_prose_hits) == 0
            and len(local_path_hits) == 0
        ),
    }


def _audit_splits_and_formula_blindness() -> Dict[str, Any]:
    from src.data_interface.loader import load_train_records
    from src.generative.crystal_repr.wyckoff_and_prototypes_v3 import fit_wyckoff_prototype_bank
    from src.generative.model.lattice_zmult_v3 import canonical_formula_str

    splits = json.loads((REPO_ROOT / "data/splits/splits_v1.json").read_text(encoding="utf-8"))
    dev_ids = list(splits["dev_train_ids"])
    dev_set = set(dev_ids)
    audit_set = set(splits["audit_ids"])

    all_train = {r.id: r for r in load_train_records()}
    assert len(dev_set & audit_set) == 0

    # Check all 8 jsonl files cover exact dev_train_ids with zero audit/test IDs
    jsonl_id_checks: Dict[str, bool] = {}
    for scheme, pol, rel in EVAL_JOBS:
        ids_seen = []
        with open(REPO_ROOT / rel, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    ids_seen.append(str(json.loads(ln)["id"]))
        jsonl_id_checks[f"{scheme}_{pol}"] = (
            len(ids_seen) == 2766 and set(ids_seen) == dev_set and len(set(ids_seen) & audit_set) == 0
        )

    # Check unseen formula strictness on group_folds
    group_fold_formula_overlaps: Dict[str, int] = {}
    for fi in range(5):
        v_ids = set(splits["group_folds"][f"fold_{fi}"])
        t_ids = dev_set - v_ids
        v_forms = {canonical_formula_str(all_train[rid].composition) for rid in v_ids}
        t_forms = {canonical_formula_str(all_train[rid].composition) for rid in t_ids}
        group_fold_formula_overlaps[f"fold_{fi}"] = len(v_forms & t_forms)

    # Inspect fitted WyckoffPrototypeBankV3 on group_folds fold_0 train_ids to verify zero formula strings stored
    f0_val = set(splits["group_folds"]["fold_0"])
    f0_train_recs = [
        {
            "composition": str(all_train[rid].composition),
            "a": float(all_train[rid].a),
            "b": float(all_train[rid].b),
            "c": float(all_train[rid].c),
            "gamma": float(all_train[rid].gamma),
            "elements": list(all_train[rid].elements),
            "frac_coords": np.asarray(all_train[rid].frac_coords, dtype=np.float64),
        }
        for rid in dev_ids
        if rid not in f0_val
    ]
    bank0 = fit_wyckoff_prototype_bank(f0_train_recs)
    f0_val_formulas = {canonical_formula_str(all_train[rid].composition) for rid in f0_val if len(all_train[rid].composition) >= 3}
    raw_bytes = pickle.dumps(bank0)
    leaked_val_formulas_in_bank = [fm for fm in sorted(f0_val_formulas) if fm.encode("utf-8") in raw_bytes]

    return {
        "dev_train_count": len(dev_ids),
        "audit_holdout_count": len(audit_set),
        "dev_audit_overlap": len(dev_set & audit_set),
        "all_8_jsonl_exact_2766_dev_ids": all(jsonl_id_checks.values()),
        "jsonl_id_checks": jsonl_id_checks,
        "group_folds_train_val_formula_overlaps": group_fold_formula_overlaps,
        "group_folds_100pct_unseen_formulas": all(v == 0 for v in group_fold_formula_overlaps.values()),
        "wyckoff_bank_leaked_val_formulas_count": len(leaked_val_formulas_in_bank),
        "wyckoff_bank_zero_formula_memorization": len(leaked_val_formulas_in_bank) == 0,
    }


def _verify_zero_drift_inplane(rel_raw: str, rel_ref: str) -> Dict[str, Any]:
    raw_map: Dict[str, Dict[str, Any]] = {}
    with open(REPO_ROOT / rel_raw, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                raw_map[str(o["id"])] = o["atomgen_7"]
    max_diffs = {"a": 0.0, "b": 0.0, "gamma": 0.0, "alpha": 0.0, "beta": 0.0}
    a_diff_nonzero = 0
    c_diffs: List[float] = []
    with open(REPO_ROOT / rel_ref, "r", encoding="utf-8") as f:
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
                if abs(float(f7["stem_a"]) - float(r7["stem_a"])) > 1e-6:
                    a_diff_nonzero += 1
                c_diffs.append(abs(float(f7["stem_c"]) - float(r7["stem_c"])))
    return {
        "n_compared": len(raw_map),
        "max_abs_diff_inplane_and_angles": max_diffs,
        "a_nonzero_diff_count": a_diff_nonzero,
        "mean_c_diff_A": round(float(sum(c_diffs) / max(len(c_diffs), 1)), 6),
    }


def _audit_nested_cv_threshold_stability() -> Dict[str, Any]:
    """Check whether C4/C5/DualPool global scalar hyperparameter choices overfit across the 5 folds."""
    g3_sum = json.loads((REPO_ROOT / "src/generative/model/outputs/g3_10fold_oof_summary.json").read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}
    for scheme in ("rep_folds", "group_folds"):
        dp_folds = g3_sum.get(f"{scheme}_dualpool_folds", {})
        fl_rates = []
        dp_rates = []
        fl_rms = []
        dp_rms = []
        for fi in range(5):
            fk = f"fold_{fi}"
            f_fl = g3_sum[scheme][fk]["flow_only_refv3_eval"]["structure_matcher"]
            f_dp = dp_folds[fk]["structure_matcher"]
            fl_rates.append(float(f_fl["match_rate"]))
            dp_rates.append(float(f_dp["match_rate"]))
            fl_rms.append(float(f_fl["matched_rms_dist_mean"]))
            dp_rms.append(float(f_dp["matched_rms_dist_mean"]))
        out[scheme] = {
            "dualpool_beats_or_ties_flowonly_match_folds": sum(1 for d, f in zip(dp_rates, fl_rates) if d >= f - 1e-9),
            "dualpool_beats_or_ties_flowonly_rms_folds": sum(1 for d, f in zip(dp_rms, fl_rms) if d <= f + 1e-4),
            "per_fold_dualpool_match_rates": [round(x, 4) for x in dp_rates],
            "per_fold_flowonly_match_rates": [round(x, 4) for x in fl_rates],
            "per_fold_dualpool_rms_dist": [round(x, 4) for x in dp_rms],
            "per_fold_flowonly_rms_dist": [round(x, 4) for x in fl_rms],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full Phase G3 10-fold independent verification.")
    ap.add_argument("--backend", default="pymatgen", choices=["auto", "pymatgen", "sandbox"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--out-json",
        default="notes/generative/verifier/g3_10fold_independent_verification.json",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[1/5] Verifying v1.0.2 & v2.0.0-atomgen preservation and 10 G3 checkpoints...", flush=True)
    preservation = _verify_preservation_and_checkpoints()
    assert preservation["v1_0_2_preserved"], "v1.0.2 preservation failed"
    assert preservation["v2_0_0_atomgen_preserved"], "v2.0.0-atomgen preservation failed"

    print("[2/5] Auditing split integrity, unseen-formula strictness, and Wyckoff bank formula blindness...", flush=True)
    split_audit = _audit_splits_and_formula_blindness()
    assert split_audit["all_8_jsonl_exact_2766_dev_ids"], "JSONL ID coverage mismatch"
    assert split_audit["group_folds_100pct_unseen_formulas"], "group_folds unseen formula violation"
    assert split_audit["wyckoff_bank_zero_formula_memorization"], "Wyckoff bank formula leakage"

    print("[3/5] Running extended static AST, strict prose/path hygiene, and live monkey-patched v3 purity audit...", flush=True)
    purity = _run_extended_v3_purity_and_hygiene_audit()
    assert purity["all_purity_and_hygiene_checks_passed"], f"Purity/hygiene failed: {purity}"

    print(f"[4/5] Evaluating all 8 x 2,766 = 22,128 OOF crystal predictions (backend={args.backend})...", flush=True)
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
        lc = p["lattice_metrics"]["c"]
        phy = p["validity"]["physical_validity"]
        print(
            f"  [{scheme:11s} | {policy:15s}] match={100*sm['match_rate']:.2f}% ({sm['matched_count']}/{p['n_total']}) "
            f"rms={sm['matched_rms_dist_official_4dp']:.4f} (med={sm['matched_rms_dist_median']:.4f}, "
            f"cart={sm['matched_cartesian_rmsd_A']['mean']:.4f}A, pen={sm['penalized_rms_dist_4dp']:.4f}) | "
            f"a={la['mae']:.6f} ({la['mae_official_4dp']:.4f}, <=0.01:{100*la['within_0p01A_rate']:.2f}%) "
            f"c={lc['mae']:.4f} | "
            f"Z_mult={100*p['stoichiometry_and_multiplicity']['exact_atom_count_zmult_rate']:.2f}% "
            f"ovlp={100*p['validity']['covalent_overlap_rate_of_parseable']:.2f}% "
            f"phys_valid={100*phy['all_physically_valid_rate']:.2f}%",
            flush=True,
        )

    print("[5/5] Cross-checking v2 baseline deltas, lattice drift, and per-fold stability...", flush=True)
    lattice_drift = {
        "rep_folds_raw_vs_dualpool": _verify_zero_drift_inplane(
            "src/generative/model/outputs/g3_rep_folds_all_raw_nopush.jsonl",
            "src/generative/model/outputs/g3_rep_folds_all_dualpool_refv3.jsonl",
        ),
        "group_folds_raw_vs_dualpool": _verify_zero_drift_inplane(
            "src/generative/model/outputs/g3_group_folds_all_raw_nopush.jsonl",
            "src/generative/model/outputs/g3_group_folds_all_dualpool_refv3.jsonl",
        ),
    }
    fold_stability = _audit_nested_cv_threshold_stability()

    v2_ref_path = REPO_ROOT / "notes/generative/verifier/g2_10fold_independent_verification.json"
    v2_deltas: Dict[str, Any] = {}
    if v2_ref_path.is_file():
        v2_obj = json.loads(v2_ref_path.read_text(encoding="utf-8"))
        for sc in ("rep_folds", "group_folds"):
            v2_p = v2_obj["oof_evaluations"][sc]["fixed_refined"]["pooled_oof_2766"]
            v3_p = results_grid[sc]["dualpool_refv3"]["pooled_oof_2766"]
            v2_raw_p = v2_obj["oof_evaluations"][sc]["raw"]["pooled_oof_2766"]
            v3_raw_p = results_grid[sc]["raw_nopush"]["pooled_oof_2766"]
            v2_deltas[sc] = {
                "v2_match_rate": v2_p["structure_matcher"]["match_rate"],
                "v3_match_rate": v3_p["structure_matcher"]["match_rate"],
                "delta_match_rate_pp": round(
                    100.0 * (v3_p["structure_matcher"]["match_rate"] - v2_p["structure_matcher"]["match_rate"]), 2
                ),
                "v2_matched_rms_dist": v2_p["structure_matcher"]["matched_rms_dist_mean"],
                "v3_matched_rms_dist": v3_p["structure_matcher"]["matched_rms_dist_mean"],
                "rel_reduction_rms_dist_pct": round(
                    100.0
                    * (
                        1.0
                        - v3_p["structure_matcher"]["matched_rms_dist_mean"]
                        / v2_p["structure_matcher"]["matched_rms_dist_mean"]
                    ),
                    2,
                ),
                "v2_raw_overlap_rate": v2_raw_p["validity"]["covalent_overlap_rate_of_parseable"],
                "v3_raw_overlap_rate": v3_raw_p["validity"]["covalent_overlap_rate_of_parseable"],
                "v2_mae_a": v2_p["lattice_metrics"]["a"]["mae"],
                "v3_mae_a": v3_p["lattice_metrics"]["a"]["mae"],
                "v2_mae_c": v2_p["lattice_metrics"]["c"]["mae"],
                "v3_mae_c": v3_p["lattice_metrics"]["c"]["mae"],
            }

    final_report = {
        "phase": "G3_10fold_complete",
        "branch": preservation["current_branch"],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "backend_used": results_grid["rep_folds"]["dualpool_refv3"]["backend_used"],
        "preservation_and_checkpoints_audit": preservation,
        "split_and_formula_blindness_audit": split_audit,
        "inference_purity_and_hygiene_audit": purity,
        "lattice_drift_audit": lattice_drift,
        "per_fold_dualpool_stability": fold_stability,
        "v3_vs_v2_baseline_comparison": v2_deltas,
        "oof_evaluations": results_grid,
    }

    out_p = REPO_ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote complete Phase G3 independent audit to {out_p} in {final_report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
