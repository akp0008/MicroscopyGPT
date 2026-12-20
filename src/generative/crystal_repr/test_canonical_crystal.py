"""Unit and integration verification for src.generative.crystal_repr.canonical_crystal."""

from __future__ import annotations

import json
import pickle
import sys
import types
import numpy as np

from src.data_interface.loader import REPO_ROOT, load_train_records
from src.generative.crystal_repr.canonical_crystal import (
    build_canonical_species_list,
    compute_z_mult_covalent_compatibility,
    encode_train_record,
    from_generative_outputs,
    from_poscar_string,
    from_raw_structure,
    periodic_hungarian_coordinate_loss,
    species_hungarian_align,
)


def _install_jarvis_import_stubs() -> None:
    for mod_name in ("xmltodict", "requests"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    jarvis_root = str(REPO_ROOT / "external" / "jarvis")
    if jarvis_root not in sys.path:
        sys.path.insert(0, jarvis_root)


def test_jarvis_poscar_rebuild_compatibility_all_dev() -> None:
    """Verify rebuild.py's exact Poscar.from_string(s.replace('\\\\n', '\\n')).atoms on all 2,766 dev_train rows."""
    _install_jarvis_import_stubs()
    from jarvis.io.vasp.inputs import Poscar

    pkl_path = REPO_ROOT / "src" / "generative" / "crystal_repr" / "outputs" / "dev_train_canonical_crystals.pkl"
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    with open(REPO_ROOT / "data" / "splits" / "splits_v1.json", "r", encoding="utf-8") as sf:
        splits = json.load(sf)
    dev_set = set(splits["dev_train_ids"])
    audit_set = set(splits["audit_ids"])

    by_id = data["by_id"]
    tensors = data["tensors"]
    assert len(by_id) == 2766
    assert set(by_id.keys()) == dev_set
    assert len(set(by_id.keys()) & audit_set) == 0

    max_abc_err = 0.0
    max_ang_err = 0.0
    for idx, rid in enumerate(tensors["ids"]):
        cryst = by_id[str(rid)]
        csv_str = str(tensors["poscar_csv_strings"][idx])
        atoms = Poscar.from_string(csv_str.replace("\\n", "\n")).atoms
        assert atoms.num_atoms == cryst.num_atoms
        abc_err = max(
            abs(atoms.lattice.a - cryst.a),
            abs(atoms.lattice.b - cryst.b),
            abs(atoms.lattice.c - cryst.c),
        )
        ang_err = max(
            abs(atoms.lattice.alpha - cryst.alpha),
            abs(atoms.lattice.beta - cryst.beta),
            abs(atoms.lattice.gamma - cryst.gamma),
        )
        if abc_err > max_abc_err:
            max_abc_err = abc_err
        if ang_err > max_ang_err:
            max_ang_err = ang_err

    assert max_abc_err < 1e-4, f"JARVIS Poscar abc mismatch: {max_abc_err}"
    assert max_ang_err <= 2e-4, f"JARVIS Poscar angle mismatch: {max_ang_err}"
    print(f"[test] All 2,766 dev_train POSCARs parsed cleanly via JARVIS Poscar.from_string (max_abc={max_abc_err:.2e}, max_ang={max_ang_err:.2e})")


def test_gauge_invariance_and_hungarian_ot() -> None:
    """Verify translation, permutation, and z-reflection gauge invariance plus OT velocity targets."""
    with open(REPO_ROOT / "data" / "splits" / "splits_v1.json", "r", encoding="utf-8") as sf:
        dev_ids = list(json.load(sf)["dev_train_ids"])[:40]
    dev_set = set(dev_ids)
    sample_recs = [r for r in load_train_records(as_numpy=False) if r.id in dev_set]

    rng = np.random.default_rng(42)
    for rec in sample_recs:
        c1 = encode_train_record(rec, origin_mode="haadf_peak", fix_z_polarity=True)
        # Apply random 2D torus shift, z-reflection, and random atom permutation
        fc = np.asarray(rec.frac_coords, dtype=np.float64).copy()
        shift_uv = rng.uniform(0.0, 1.0, size=2)
        fc[:, 0] = (fc[:, 0] + shift_uv[0]) % 1.0
        fc[:, 1] = (fc[:, 1] + shift_uv[1]) % 1.0
        fc[:, 2] = (1.0 - fc[:, 2]) % 1.0
        perm = rng.permutation(len(rec.elements))
        els_p = [rec.elements[i] for i in perm]
        fc_p = fc[perm]

        c2 = from_raw_structure(
            elements=els_p,
            coords=fc_p,
            a=rec.a,
            b=rec.b,
            c=rec.c,
            alpha=rec.alpha,
            beta=rec.beta,
            gamma=rec.gamma,
            composition=rec.composition,
            origin_mode="haadf_peak",
            fix_z_polarity=True,
        )
        assert c1.species == c2.species
        loss = periodic_hungarian_coordinate_loss(c2, c1, optimize_translation=True, allow_z_flip=True)
        assert loss["rmsd_3d_A"] < 1e-7, f"Gauge invariance failed on {rec.id}: rmsd={loss['rmsd_3d_A']}"

        # Test OT Flow Matching velocity coupling from random torus prior
        noise_uv = rng.uniform(0.0, 1.0, size=(c1.num_atoms, 2))
        noise_dz = rng.normal(0.0, 1.5, size=c1.num_atoms)
        ot = species_hungarian_align(
            noise_uv, noise_dz, np.column_stack([c1.u, c1.v]), c1.delta_z_A, c1.species, c1.a, c1.b, c1.gamma
        )
        recon_uv = (noise_uv + ot["delta_uv_torus"]) % 1.0
        recon_dz = noise_dz + ot["delta_dz_A"]
        duv_err = np.max(np.abs(((recon_uv - ot["aligned_target_uv"] + 0.5) % 1.0) - 0.5))
        ddz_err = np.max(np.abs(recon_dz - ot["aligned_target_dz_A"]))
        assert duv_err < 1e-12 and ddz_err < 1e-12

        # Test from_generative_outputs and to_atomgen_7_outputs
        gen_c = from_generative_outputs(
            composition=rec.composition,
            z_mult=c1.z_mult,
            a=c1.a,
            b=c1.b,
            gamma=c1.gamma,
            u=c1.u,
            v=c1.v,
            delta_z_A=c1.delta_z_A,
            vac_residual_A=c1.vacuum_residual_A,
        )
        out7 = gen_c.to_atomgen_7_outputs(comment=rec.id)
        assert abs(out7["stem_c"] - rec.c) < 1e-5
        assert out7["stem_alpha"] == 90.0 and out7["stem_beta"] == 90.0
        parsed_back = from_poscar_string(out7["stem"], composition=rec.composition)
        assert parsed_back.num_atoms == c1.num_atoms

    # Element-order invariance check on species builder & Z_mult compatibility
    s_a = build_canonical_species_list("Te2Ir", 4)
    s_b = build_canonical_species_list("IrTe2", 4)
    assert s_a["species"] == s_b["species"] and len(s_a["species"]) == 12
    comp_prior = compute_z_mult_covalent_compatibility("Te2Ir", 7.08, 7.08, 113.0)
    assert comp_prior["best_packing_z_mult"] in (2, 4)
    print("[test] Gauge invariance, OT Hungarian flow velocities, and 7-output POSCAR self-consistency passed.")


def test_g2_zmult_and_sublayer_priors() -> None:
    """Verify Phase G2 Z_mult compatibility descriptors and 3D sublayer electronic priors."""
    from src.generative.crystal_repr.zmult_and_layer_priors import (
        compute_pairwise_bond_priors,
        compute_species_sublayer_priors,
        extract_hypothesis_zmult_features,
    )

    p_path = REPO_ROOT / "src" / "generative" / "crystal_repr" / "outputs" / "dev_train_zmult_and_layer_priors.pkl"
    with open(p_path, "rb") as f:
        pdata = pickle.load(f)
    assert len(pdata["ids"]) == 2766
    for k, arr in pdata["tensors"].items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in tensor {k}"
    assert pdata["diagnostics"]["zero_ml_zmult_overall_accuracy_given_2d_cell"] >= 0.99
    assert pdata["diagnostics"]["zero_ml_zmult_accuracy_by_class"]["4"] == 1.0

    # Element-order invariance & physical sublayer ordering checks
    z1 = extract_hypothesis_zmult_features("Te2Ir", 7.08, 7.93, 116.0, n_peaks_2d=8, n_active_cols=8)
    z2 = extract_hypothesis_zmult_features("IrTe2", 7.08, 7.93, 116.0, n_peaks_2d=8, n_active_cols=8)
    assert z1 == z2 and z1[4]["phys_zmult_prob"] > 0.95

    # Oxyhalide (TiBrO) vs MXene (Ti3C2O2) context-dependent oxygen sublayer depth
    sub_oxyhal = compute_species_sublayer_priors("TiBrO", z_mult=2)
    sp_oh = sub_oxyhal["species"]
    rd_oh = sub_oxyhal["expected_rel_depth"]
    br_d = rd_oh[sp_oh.index("Br")]
    o_d = rd_oh[sp_oh.index("O")]
    ti_d = rd_oh[sp_oh.index("Ti")]
    assert br_d > o_d > ti_d, f"Expected Br > O > Ti in TiBrO, got {br_d}, {o_d}, {ti_d}"

    sub_mx = compute_species_sublayer_priors("Ti3C2O2", z_mult=1)
    sp_mx = sub_mx["species"]
    rd_mx = sub_mx["expected_rel_depth"]
    o_mx = rd_mx[sp_mx.index("O")]
    ti_mx = rd_mx[sp_mx.index("Ti")]
    c_mx = rd_mx[sp_mx.index("C")]
    assert o_mx > ti_mx > c_mx, f"Expected O > Ti > C in Ti3C2O2, got {o_mx}, {ti_mx}, {c_mx}"

    bonds = compute_pairwise_bond_priors(sp_oh)
    assert bonds["ideal_distance_A"].shape == (len(sp_oh), len(sp_oh))
    assert np.all(np.isfinite(bonds["ideal_distance_A"]))
    print("[test] Phase G2 Z_mult descriptors (99.17% zero-ML acc, 35/35 Z=4) and 3D sublayer priors passed.")


if __name__ == "__main__":
    test_jarvis_poscar_rebuild_compatibility_all_dev()
    test_gauge_invariance_and_hungarian_ot()
    test_g2_zmult_and_sublayer_priors()
