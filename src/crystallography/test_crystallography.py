"""Comprehensive unit and integration test suite for `src/crystallography/`."""

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.crystallography.caption_stats import (
    anonymous_stoichiometry,
    compute_caption_precision_audit,
    compute_full_task1_report,
    compute_lattice_order_stats,
)
from src.crystallography.transform_chain import (
    PX_SCALE_ANGSTROM,
    classify_invertibility_taxonomy,
    evaluate_seven_basis_predictors,
    forward_c2db_to_surface,
    generate_crystallographic_candidates,
)
from src.data_interface.loader import load_train_records


def test_task1_precision_and_statistics():
    recs = load_train_records(as_numpy=False)
    assert len(recs) == 3155

    # 1. Precision audit
    audit = compute_caption_precision_audit(recs)
    assert audit["max_target_a_vs_caption_a_diff"] == 0.0
    assert audit["a_decimal_places"] == {2: 3155}
    assert audit["b_decimal_places"] == {2: 3155}
    assert audit["c_decimal_places"] == {2: 3155}
    assert audit["angle_decimal_places"] == {0: 9465}
    assert audit["coord_decimal_places"] == {3: 48375}
    assert audit["truncated_119_total"] == 624
    assert audit["truncated_119_exact_a_eq_b"] == 526
    assert audit["truncated_119_within_0p01"] == 590
    assert audit["truncated_59_total"] == 2

    # 2. First 100 preliminary finding reproduction
    f100 = compute_lattice_order_stats(recs[:100])
    assert f100["n"] == 100
    assert f100["a_eq_b"] == 77
    assert f100["a_gt_b"] == 12
    assert f100["a_lt_b"] == 11
    assert abs(f100["mae_min"] - 0.136300) < 1e-9
    assert abs(f100["mae_max"] - 0.132900) < 1e-9
    assert abs(f100["mae_avg"] - 0.134600) < 1e-9

    # 3. Full 3,155 training-set statistics
    full = compute_lattice_order_stats(recs)
    assert full["n"] == 3155
    assert full["a_eq_b"] == 2370
    assert full["a_gt_b"] == 423
    assert full["a_lt_b"] == 362
    assert abs(full["mae_min"] - 0.1378034865) < 1e-8
    assert abs(full["mae_max"] - 0.1351442155) < 1e-8
    assert abs(full["mae_avg"] - 0.1364738510) < 1e-8
    print("[PASS] Task 1 precision audit, first-100 reproduction, and full 3,155 statistics verified.")


def test_task2_forward_transformation_archetypes():
    assert PX_SCALE_ANGSTROM == 0.05
    recs = {r.id: r for r in load_train_records(as_numpy=False)}

    # Archetype 1: Hexagonal/trigonal 120 deg preservation -> v1 = (20*a, 0) along vertical rows
    r_mosse = recs["MoSSe-de7ac5fc6945_1x1x1_001"]
    f_mosse = forward_c2db_to_surface(
        r_mosse.a, r_mosse.b, r_mosse.c, r_mosse.alpha, r_mosse.beta, r_mosse.gamma,
        r_mosse.elements, r_mosse.frac_coords,
    )
    assert f_mosse["lattice_system"] == "hexagonal"
    assert abs(f_mosse["surf_angles"][2] - 120.0) < 1e-3
    assert abs(f_mosse["v1_row_col_px"][0] - 20.0 * 3.25) < 1e-3
    assert abs(f_mosse["v1_row_col_px"][1]) < 1e-6
    assert abs(f_mosse["v2_row_col_px"][0] - (-10.0 * 3.25)) < 1e-2
    assert abs(f_mosse["v2_row_col_px"][1] - (10.0 * math.sqrt(3.0) * 3.25)) < 1e-2

    # Archetype 2: Truncated gamma=119 hexagonal recovery (SnO2 1T)
    r_sno2 = recs["SnO2-9c24e87a3dde_1x1x1_001"]
    f_sno2 = forward_c2db_to_surface(
        r_sno2.a, r_sno2.b, r_sno2.c, r_sno2.alpha, r_sno2.beta, r_sno2.gamma,
        r_sno2.elements, r_sno2.frac_coords, detruncate_caption_angle=True,
    )
    assert f_sno2["lattice_system"] == "hexagonal"
    assert abs(f_sno2["surf_abc"][0] - 3.22) < 1e-3

    # Archetype 3: P-orthorhombic sorting -> surf_a = min(a,b) along rows, surf_b = max(a,b) along cols
    r_pt = recs["Br2Pt2S2-558eb4508dfa_1x1x1_001"]  # a=5.25 > b=3.54
    f_pt = forward_c2db_to_surface(
        r_pt.a, r_pt.b, r_pt.c, r_pt.alpha, r_pt.beta, r_pt.gamma, r_pt.elements, r_pt.frac_coords,
    )
    assert f_pt["crystal_system"] == "orthorhombic"
    assert abs(f_pt["surf_abc"][0] - 3.54) < 1e-3
    assert abs(f_pt["surf_abc"][1] - 5.25) < 1e-3

    # Archetype 4: P-monoclinic (in-plane unique axis) opposite sorting -> surf_a = max(a,b), surf_b = min(a,b)
    r_moo2 = recs["Mo2O4-2ac13b092c4c_1x1x1_001"]  # a=2.94 < b=5.02
    f_moo2 = forward_c2db_to_surface(
        r_moo2.a, r_moo2.b, r_moo2.c, r_moo2.alpha, r_moo2.beta, r_moo2.gamma, r_moo2.elements, r_moo2.frac_coords,
    )
    assert f_moo2["crystal_system"] == "monoclinic"
    assert abs(f_moo2["surf_abc"][0] - 5.02) < 1e-3
    assert abs(f_moo2["surf_abc"][1] - 2.94) < 1e-3

    # Archetype 5: Diagonal-mirror C-orthorhombic 45-deg sqrt(2) enlargement (CuBr2Ca2S2, a=4.51 -> surf=6.38)
    r_cu = recs["CuBr2Ca2S2-a47d85d61400_1x1x1_001"]
    f_cu = forward_c2db_to_surface(
        r_cu.a, r_cu.b, r_cu.c, r_cu.alpha, r_cu.beta, r_cu.gamma, r_cu.elements, r_cu.frac_coords,
    )
    assert abs(f_cu["surf_abc"][0] - 4.51 * math.sqrt(2.0)) < 0.02
    assert abs(f_cu["prim2d_p1_A"] - 4.51) < 0.02

    # Archetype 6: Flat rocksalt AB square 1/sqrt(2) reduction (S2Sb2, a=5.39 -> surf=3.81)
    r_sbs = recs["S2Sb2-cb47aae74f4a_1x1x1_001"]
    f_sbs = forward_c2db_to_surface(
        r_sbs.a, r_sbs.b, r_sbs.c, r_sbs.alpha, r_sbs.beta, r_sbs.gamma, r_sbs.elements, r_sbs.frac_coords,
    )
    assert abs(f_sbs["surf_abc"][0] - 5.39 / math.sqrt(2.0)) < 0.02

    # Archetype 7: Out-of-plane monoclinic u_mono || z -> vacuum c rotated into surf_b (Hf4I4S4, c=19.19)
    r_hf = recs["Hf4I4S4-8bfbfea3fb65_1x1x1_001"]
    f_hf = forward_c2db_to_surface(
        r_hf.a, r_hf.b, r_hf.c, r_hf.alpha, r_hf.beta, 120.0, r_hf.elements, r_hf.frac_coords,
    )
    assert f_hf["is_edge_on_vacuum_in_plane"] is True
    assert abs(f_hf["surf_abc"][1] - 19.19) < 0.02

    # Candidate generator check
    cands = generate_crystallographic_candidates(3.81, 3.81, 90.0, "SbS")
    assert any(abs(c["cand_a"] - 5.39) < 0.02 for c in cands)
    print("[PASS] Task 2 all 7 forward crystallographic transformation archetypes verified.")


def test_task3_full_dataset_predictors_and_taxonomy():
    ver_path = REPO_ROOT / "notes" / "crystallography" / "train_pipeline_verification.jsonl"
    with open(ver_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 3155

    # Compute fast real-space unit-cell features ONLY for the ~683 square (|sa-sb|<0.03, gamma~90) records!
    from src.crystallography.transform_chain import realspace_unitcell_features
    recs = load_train_records(as_numpy=True)
    motif_feats = []
    for r, row in zip(recs, rows):
        sa, sb, sgam = row["surf_abc"][0], row["surf_abc"][1], row["surf_ang"][2]
        if not row["real_is_low_sig"] and abs(sgam - 90.0) < 0.6 and abs(sa - sb) < 0.03:
            motif_feats.append(realspace_unitcell_features(r.image_array, sa, sb, sgam))
        else:
            motif_feats.append({"rs_c4": 0.0, "edge_mid": 0.5})

    res = evaluate_seven_basis_predictors(rows, unitcell_motif_features=motif_feats)
    tax = classify_invertibility_taxonomy(rows, res)

    print("\n=== Final Verified Task 3 Basis Predictors (n = 3,155) ===")
    for p in res["predictors"]:
        a3 = p["all_3155"]
        v3 = p["visual_3142"]
        print(
            f"  {p['name']:46s} | All3155 MAE={a3['mae']:.4f} A (<=0.01: {100*a3['hit_0p01']:5.2f}%, <=0.05: {100*a3['hit_0p05']:5.2f}%) "
            f"| Vis3142 MAE={v3['mae']:.4f} A (<=0.01: {100*v3['hit_0p01']:5.2f}%)"
        )

    print("\n=== Final Verified Task 3 Invertibility Taxonomy ===")
    for k, v in tax.items():
        print(" ", k, "->", v)

    p_vii_mae = res["predictors"][-1]["all_3155"]["mae"]
    assert p_vii_mae < 0.045, f"Expected OOF predictor (vii) MAE < 0.045 A, got {p_vii_mae}"

    # Save clean final Task 3 summary JSON for report
    out_json = {
        "predictors": res["predictors"],
        "subcategories": res["subcategories"],
        "invertibility_taxonomy": tax,
    }
    with open(REPO_ROOT / "notes" / "crystallography" / "task3_final_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print("[PASS] Task 3 full 3,155-record 7-predictor evaluation and invertibility taxonomy saved.")


if __name__ == "__main__":
    test_task1_precision_and_statistics()
    test_task2_forward_transformation_archetypes()
    test_task3_full_dataset_predictors_and_taxonomy()
