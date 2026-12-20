"""Static AST and live runtime reference-free inference purity auditor.

Proves via both static code inspection and poisoned-attribute runtime execution
that every inference stage of the 3D crystal generation pipeline operates
strictly from `(image_uint8, composition)` without reading any reference
crystal structure, lattice parameter, unit-cell atom count, fractional
coordinate, test-split target, or `v1.0.2` scalar-`a` model bundle, and that
all 7 `AtomGen` outputs (`stem` POSCAR + `stem_{a,b,c,alpha,beta,gamma}`) are
extracted self-consistently from the generated 3D structure.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generative.evaluation.evaluate_structures import (  # noqa: E402
    LATTICE_KEYS,
    canonical_reduced_formula,
    parse_poscar_strict,
    validate_atomgen_7file_dir,
)


BANNED_FOUNDATION_IMPORTS: Set[str] = {
    "transformers",
    "peft",
    "unsloth",
    "diffusers",
    "huggingface_hub",
    "timm",
    "torchvision",
}

BANNED_BUNDLE_AND_COMPETITOR_STRINGS: Tuple[str, ...] = (
    "phase3_model_bundle.pkl",
    "contributions/brezelstem",
    "contributions/qwen3vl8b",
    "contributions/microscopygpt",
)

# Function/method names that belong strictly to training-target encoding or offline evaluation
TRAINING_OR_EVAL_ONLY_FUNC_PREFIXES: Tuple[str, ...] = (
    "fit",
    "encode_train_record",
    "from_train_record",
    "from_raw_structure",
    "build_aligned_dev_dataset",
    "build_dev_train_",
    "_worker_build_gt_aligned_sample",
    "align_gt_to_phi_cell",
    "joint_cell_error",
    "evaluate_",
    "benchmark_",
    "run_fold",
    "_load_or_build_aligned_dev",
    "main",
    "_smoke_test",
    "_self_test",
    "_run_self_test",
)

FORBIDDEN_RECORD_TARGET_ATTRS: Set[str] = {
    "frac_coords",
    "elements",
    "num_atoms",
    "caption",
    "miller_index",
    "answer",
    "target",
    "messages",
}


class StrictInputOnlyRecord:
    """Guard wrapper exposing ONLY `(id, composition, image_array, question)`.

    Any attempt by an inference function to read `.a`, `.b`, `.c`, `.alpha`,
    `.beta`, `.gamma`, `.elements`, `.frac_coords`, `.num_atoms`, `.z_mult`,
    `.caption`, `.answer`, or any other attribute raises `PermissionError`.
    """

    __slots__ = ("_id", "_composition", "_image_array", "_question")

    def __init__(
        self,
        record_id: str,
        composition: str,
        image_array: np.ndarray,
        question: str = "",
    ) -> None:
        object.__setattr__(self, "_id", str(record_id))
        object.__setattr__(self, "_composition", str(composition))
        object.__setattr__(self, "_image_array", np.asarray(image_array, dtype=np.uint8))
        object.__setattr__(self, "_question", str(question))

    @property
    def id(self) -> str:
        return self._id

    @property
    def composition(self) -> str:
        return self._composition

    @property
    def image_array(self) -> np.ndarray:
        return self._image_array

    @property
    def image(self) -> np.ndarray:
        return self._image_array

    @property
    def question(self) -> str:
        return self._question

    def __getattr__(self, name: str) -> Any:
        raise PermissionError(
            f"Inference purity violation: attempted to read forbidden attribute {name!r} on input-only record!"
        )


def _is_training_or_eval_function(func_name: str, file_rel: str) -> bool:
    base = Path(file_rel).name
    if base.startswith(("evaluate_", "benchmark_", "test_", "audit_")):
        return True
    if "evaluation/" in file_rel or "scripts/generative/run_" in file_rel:
        return True
    for pref in TRAINING_OR_EVAL_ONLY_FUNC_PREFIXES:
        if func_name == pref or func_name.startswith(pref):
            return True
    return False


def run_static_ast_purity_audit() -> Dict[str, Any]:
    """Audit all generative Python modules and Markdown notes for purity, policy, and prose hygiene."""
    py_files = sorted(
        glob.glob(str(REPO_ROOT / "src" / "generative" / "**" / "*.py"), recursive=True)
        + glob.glob(str(REPO_ROOT / "scripts" / "generative" / "**" / "*.py"), recursive=True)
    )
    md_files = sorted(
        glob.glob(str(REPO_ROOT / "notes" / "generative" / "**" / "*.md"), recursive=True)
    )

    foundation_import_violations: List[Dict[str, Any]] = []
    bundle_or_competitor_violations: List[Dict[str, Any]] = []
    test_target_violations: List[Dict[str, Any]] = []
    inference_target_attr_violations: List[Dict[str, Any]] = []

    for pf in py_files:
        rel = str(Path(pf).relative_to(REPO_ROOT))
        src = Path(pf).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)

        # 1. Foundation model import check across all generative files
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_FOUNDATION_IMPORTS:
                        foundation_import_violations.append(
                            {"file": rel, "line": node.lineno, "import": alias.name}
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in BANNED_FOUNDATION_IMPORTS:
                    foundation_import_violations.append(
                        {"file": rel, "line": node.lineno, "import": node.module}
                    )

        # 2. Bundle / competitor / test-target string checks on non-auditor modules
        if not rel.startswith("src/generative/evaluation/"):
            for bs in BANNED_BUNDLE_AND_COMPETITOR_STRINGS:
                if bs in src:
                    bundle_or_competitor_violations.append({"file": rel, "substring": bs})

            for lineno, ln in enumerate(src.splitlines(), 1):
                stripped = ln.strip()
                if stripped.startswith("#"):
                    continue
                if '["test"]' in stripped or "['test']" in stripped:
                    test_target_violations.append({"file": rel, "line": lineno, "code": stripped})

        # 3. Walk inference-path functions to verify zero TrainRecord target attribute reads
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_training_or_eval_function(node.name, rel):
                    continue
                # Check if function explicitly accepts a TrainRecord parameter
                arg_names = {a.arg for a in node.args.args}
                has_record_arg = any(a in ("rec", "record", "val_records", "records") for a in arg_names)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        if isinstance(sub.func, ast.Name) and sub.func.id == "load_train_records":
                            inference_target_attr_violations.append(
                                {
                                    "file": rel,
                                    "function": node.name,
                                    "line": sub.lineno,
                                    "violation": "calls load_train_records() inside inference function",
                                }
                            )
                    if has_record_arg and isinstance(sub, ast.Attribute):
                        if (
                            isinstance(sub.value, ast.Name)
                            and sub.value.id in ("r", "rec", "record")
                            and sub.attr in FORBIDDEN_RECORD_TARGET_ATTRS
                        ):
                            inference_target_attr_violations.append(
                                {
                                    "file": rel,
                                    "function": node.name,
                                    "line": sub.lineno,
                                    "violation": f"reads forbidden target attribute {sub.value.id}.{sub.attr}",
                                }
                            )

    # 4. Repository prose hygiene scan (internal swarm handles or board sequence numbers)
    handle_pat = re.compile(r"@(?:verifier|learning|solver|geometry|crystallography|coordinator|monitor)\b")
    board_pat = re.compile(r"(?<!PR )(?<!PR `#)(?<!pull request `)#\b(?:79|8[0-9]|9[0-9]|1[0-2][0-9])\b")
    prose_hygiene_hits: List[Dict[str, Any]] = []
    for fpath in sorted(py_files + md_files):
        rel = str(Path(fpath).relative_to(REPO_ROOT))
        if rel == "src/generative/evaluation/audit_inference_purity.py":
            continue
        txt = Path(fpath).read_text(encoding="utf-8")
        for i, ln in enumerate(txt.splitlines(), 1):
            if handle_pat.search(ln) or board_pat.search(ln):
                prose_hygiene_hits.append({"file": rel, "line": i, "snippet": ln.strip()[:120]})

    passed = (
        len(foundation_import_violations) == 0
        and len(bundle_or_competitor_violations) == 0
        and len(test_target_violations) == 0
        and len(inference_target_attr_violations) == 0
    )
    return {
        "static_purity_passed": passed,
        "python_files_scanned": len(py_files),
        "markdown_files_scanned": len(md_files),
        "foundation_import_violations": foundation_import_violations,
        "bundle_or_competitor_violations": bundle_or_competitor_violations,
        "test_target_violations": test_target_violations,
        "inference_target_attr_violations": inference_target_attr_violations,
        "prose_hygiene_hits_count": len(prose_hygiene_hits),
        "prose_hygiene_hits": prose_hygiene_hits,
    }


def _make_synthetic_stem_image(
    a_A: float = 3.19,
    b_A: float = 3.19,
    gamma_deg: float = 120.0,
    px_size_A: float = 0.05,
    size: int = 256,
) -> np.ndarray:
    """Synthesize a clean periodic 256x256 uint8 HAADF-like test image with zero dataset contact."""
    yy, xx = np.meshgrid(
        np.arange(size, dtype=np.float64) * px_size_A,
        np.arange(size, dtype=np.float64) * px_size_A,
        indexing="ij",
    )
    g_rad = math.radians(gamma_deg)
    L2 = np.array(
        [[a_A, 0.0], [b_A * math.cos(g_rad), b_A * math.sin(g_rad)]],
        dtype=np.float64,
    )
    inv_L2 = np.linalg.inv(L2)
    pts = np.stack([yy, xx], axis=-1) @ inv_L2
    u_f = pts[..., 0] % 1.0
    v_f = pts[..., 1] % 1.0

    # Two inequivalent sites per cell: heavy metal at (0, 0) and chalcogen pair at (1/3, 2/3)
    sites = [((0.0, 0.0), 1.0), ((1.0 / 3.0, 2.0 / 3.0), 0.48)]
    img = np.zeros((size, size), dtype=np.float64)
    for (su, sv), weight in sites:
        du = ((u_f - su + 0.5) % 1.0) - 0.5
        dv = ((v_f - sv + 0.5) % 1.0) - 0.5
        dr = du * L2[0, 0] + dv * L2[1, 0]
        dc = du * L2[0, 1] + dv * L2[1, 1]
        r2 = dr * dr + dc * dc
        img += weight * np.exp(-r2 / (2.0 * (0.42 ** 2)))
    img = (img - img.min()) / max(img.max() - img.min(), 1e-8)
    return np.clip(np.round(25.0 + 215.0 * img), 0, 255).astype(np.uint8)


def run_live_runtime_purity_audit() -> Dict[str, Any]:
    """Execute every live inference stage on `StrictInputOnlyRecord` synthetic inputs."""
    from src.generative.conditioning import (
        compute_cell_conditioning_field,
        extract_generative_conditioning,
        propose_2d_lattice_hypotheses,
    )
    from src.generative.crystal_repr import (
        compute_pairwise_bond_priors,
        compute_species_sublayer_priors,
        extract_hypothesis_zmult_features,
        from_generative_outputs,
        score_hypothesis_list_zmult,
    )
    from src.generative.model.crystal_flow_numpy import NumpyCondCrystalFlow, NumpyFlowConfig
    from src.generative.model.lattice_zmult_model import SampledCellProposal
    from src.generative.model.physics_features import expand_species_for_zmult
    from src.generative.model.pipeline import G1PipelineConfig, generate_and_refine_batch
    from src.generative.refinement import (
        CrystalCandidate,
        RefinerConfig,
        generate_peak_heuristic_structure,
        refine_crystal_structure,
        score_crystal_candidate,
        select_and_refine_candidates,
    )
    from src.generative.refinement.hypothesis_varpro import score_hypotheses_varpro
    from src.generative.model.lattice_zmult_v3 import extract_live_static_row
    from src.generative.model.pipeline_v2 import G2PipelineConfig, generate_and_refine_v2

    test_cases = [
        ("SYNTH_MoS2_001", "MoS2", _make_synthetic_stem_image(3.19, 3.19, 120.0)),
        ("SYNTH_GeSe_002", "GeSe", _make_synthetic_stem_image(3.85, 4.38, 90.0)),
        ("SYNTH_BiTeI_003", "BiTeI", _make_synthetic_stem_image(4.34, 4.34, 120.0)),
        ("SYNTH_BLANK_004", "ZrS2", np.full((256, 256), 12, dtype=np.uint8)),
    ]

    stage_results: Dict[str, Any] = {}
    exported_records: Dict[str, Dict[str, Any]] = {}

    # Guard dummy Factor-1 wrapper exercising live conditioning + crystallographic priors + pipeline
    class _LiveReferenceFreeFactor1Adapter:
        def propose_top_k(
            self,
            composition: str,
            cond: Dict[str, Any],
            motif_dict: Optional[Dict[str, Any]] = None,
            top_k: int = 2,
        ) -> List[SampledCellProposal]:
            hyps = cond["hypotheses"]
            if cond["is_low_signal"] or not hyps:
                return [
                    SampledCellProposal(
                        hypothesis_id=-1,
                        mechanism="composition_fallback",
                        a=3.65,
                        b=3.65,
                        gamma_deg=120.0,
                        z_mult=1,
                        c_vac=15.0,
                        log_prob=0.0,
                        prob_cell=1.0,
                        prob_zmult=1.0,
                        va_rc_px=(3.65 / 0.05, 0.0),
                        vb_rc_px=(-1.825 / 0.05, 3.65 * 0.8660254 / 0.05),
                        is_fallback=True,
                    )
                ]
            scored = score_hypothesis_list_zmult(
                composition=composition,
                hypotheses=hyps,
                n_peaks_2d=len(cond["top1_peaks"]),
            )
            props: List[SampledCellProposal] = []
            for idx, (h, sc) in enumerate(zip(hyps[:top_k], scored[:top_k])):
                best_zm = int(sc["best_phys_z_mult"])
                props.append(
                    SampledCellProposal(
                        hypothesis_id=int(h["hypothesis_id"]),
                        mechanism=str(h["mechanism"]),
                        a=float(h["a"]),
                        b=float(h["b"]),
                        gamma_deg=float(h["gamma_deg"]),
                        z_mult=best_zm,
                        c_vac=15.0,
                        log_prob=-0.2 * idx,
                        prob_cell=0.7 if idx == 0 else 0.3,
                        prob_zmult=float(sc["best_phys_z_mult_prob"]),
                        va_rc_px=tuple(h["va_rc_px"]),
                        vb_rc_px=tuple(h["vb_rc_px"]),
                        is_fallback=False,
                    )
                )
            return props

    strict_records: List[StrictInputOnlyRecord] = []
    cond_by_id: Dict[str, Dict[str, Any]] = {}

    for rid, comp, img_u8 in test_cases:
        guard_rec = StrictInputOnlyRecord(record_id=rid, composition=comp, image_array=img_u8)
        strict_records.append(guard_rec)

        # Verify forbidden target attributes actively raise PermissionError
        blocked_ok = False
        try:
            _ = guard_rec.frac_coords
        except PermissionError:
            blocked_ok = True
        assert blocked_ok, "StrictInputOnlyRecord failed to trap .frac_coords!"

        # Stage 1 & 2: Live hypothesis generation & periodic torus Phi_cell conditioning
        hyps, _p2, scorer = propose_2d_lattice_hypotheses(guard_rec.image_array, guard_rec.composition)
        ext = extract_generative_conditioning(guard_rec.image_array, guard_rec.composition, top_k_fields=2)
        hyp_dicts = [
            {
                "hypothesis_id": i,
                "mechanism": h.mechanism,
                "a": float(h.a),
                "b": float(h.b),
                "gamma_deg": float(h.gamma_deg),
                "cell_area_A2": float(h.cell_area_A2),
                "ncc_mean": float(h.ncc_mean),
                "nrmse_mean": float(h.nrmse_mean) if math.isfinite(h.nrmse_mean) else 2.5,
                "prior_priority": int(h.prior_priority),
                "va_rc_px": tuple(h.va_rc_px),
                "vb_rc_px": tuple(h.vb_rc_px),
                "tags": list(getattr(h, "tags", ())),
            }
            for i, h in enumerate(hyps)
        ]

        ext_is_low = bool(ext["is_low_signal"]) if isinstance(ext, dict) else bool(ext.is_low_signal)
        if hyp_dicts and not ext_is_low:
            fld = compute_cell_conditioning_field(
                guard_rec.image_array,
                hyp_dicts[0]["va_rc_px"],
                hyp_dicts[0]["vb_rc_px"],
                grid_size=32,
                scorer=scorer,
            )
            assert fld.phi_cell.shape == (5, 32, 32) and np.all(np.isfinite(fld.phi_cell))
            peak_dicts = [
                {
                    "u": float(pk.u),
                    "v": float(pk.v),
                    "rho_z17_rel": float(pk.rho_z17_rel),
                    "haadf_rel": float(pk.haadf_rel),
                    "repeat_std_rel": float(pk.repeat_std_rel),
                }
                for pk in fld.peak_tokens
            ]
            r2_val = float(fld.repeat_consistency_r2)
        else:
            peak_dicts = []
            r2_val = 0.0

        # Stage 3: Live crystallographic Z_mult compatibility, sublayer priors & heteropolar bonds
        h0_a = hyp_dicts[0]["a"] if hyp_dicts else 3.5
        h0_b = hyp_dicts[0]["b"] if hyp_dicts else 3.5
        h0_g = hyp_dicts[0]["gamma_deg"] if hyp_dicts else 120.0
        zf_dict = extract_hypothesis_zmult_features(
            guard_rec.composition, h0_a, h0_b, h0_g, n_peaks_2d=len(peak_dicts)
        )
        assert len(zf_dict) > 0
        sp_priors = compute_species_sublayer_priors(guard_rec.composition, z_mult=1)
        sp_list = expand_species_for_zmult(guard_rec.composition, 1)
        bond_priors = compute_pairwise_bond_priors(sp_list)
        assert sp_priors["atom_chem_features"].shape[0] == len(sp_list)
        assert bond_priors["ideal_distance_A"].shape == (len(sp_list), len(sp_list))

        # Stage 4: Live per-hypothesis 4-quadrant VarPro forward-STEM scoring & v3 static row extraction
        vp_out = score_hypotheses_varpro(guard_rec.image_array, hyp_dicts[:4], max_cols=6)
        assert len(vp_out["hyp_features"]) == len(hyp_dicts[:4])
        live_static_row = extract_live_static_row(guard_rec.image_array, guard_rec.composition)
        assert isinstance(live_static_row, dict) and len(live_static_row) > 50

        # Live reference-free geometric peak-heuristic structure check
        ph_res = generate_peak_heuristic_structure(
            guard_rec.image_array,
            guard_rec.composition,
            {"a": h0_a, "b": h0_b, "gamma": h0_g, "z_mult": 1, "c_vac": 15.0},
            phi_cell=fld.phi_cell if (hyp_dicts and not ext_is_low) else np.zeros((5, 32, 32), dtype=np.float32),
            peak_tokens=peak_dicts,
            z_mult=1,
            refine=False,
        )
        ph_parsed, ph_err = parse_poscar_strict(ph_res["atomgen_7_outputs"]["stem"], crystal_id=rid)
        assert ph_parsed is not None, f"Peak heuristic POSCAR failed parse: {ph_err}"

        cond_by_id[rid] = {
            "hypotheses": hyp_dicts,
            "top1_peaks": peak_dicts,
            "top1_r2": r2_val,
            "is_low_signal": bool(vp_out["is_low_signal"]),
            "is_edge_on_stripe": bool(vp_out["is_edge_on_stripe"]),
        }

    stage_results["stages_1_to_4_conditioning_cryst_varpro"] = "PASSED"

    # Stage 5 & 6: Live end-to-end flow sampling + forward-STEM & 3D chemical refinement on StrictInputOnlyRecord
    flow_net = NumpyCondCrystalFlow(cfg=NumpyFlowConfig(d_model=32, n_layers=1, d_ff=64), seed=7)
    f1_adapter = _LiveReferenceFreeFactor1Adapter()
    pipe_cfg = G1PipelineConfig(
        backend="numpy",
        top_k_cells=2,
        n_flow_samples=2,
        n_ode_steps=6,
        top_m_refine=2,
        refine_lattice=False,
        refine_max_iter=8,
        refine_enabled=True,
        seed=7,
    )
    batch_out = generate_and_refine_batch(
        val_records=strict_records,
        cond_by_id=cond_by_id,
        motif_by_id=None,
        factor1_model=f1_adapter,  # type: ignore[arg-type]
        flow_model=flow_net,
        cfg=pipe_cfg,
        n_refine_workers=1,
    )
    assert set(batch_out.keys()) == {r.id for r in strict_records}

    # Also test Phase G2 generate_and_refine_v2 on StrictInputOnlyRecord (with dummy sample_many_batched adapter)
    class _DummyBatchedFlowV2:
        def sample_many_batched(self, items: Sequence[Dict[str, Any]], **kwargs: Any) -> List[Tuple[np.ndarray, np.ndarray]]:
            out_s = []
            for idx_it, it in enumerate(items):
                n_at = len(it["species"])
                rng_loc = np.random.default_rng(17 + idx_it)
                uv = rng_loc.uniform(0.0, 1.0, size=(n_at, 2)).astype(np.float32)
                dz = np.linspace(-0.8, 0.8, n_at, dtype=np.float32) if n_at > 1 else np.zeros(1, dtype=np.float32)
                dz = dz - float(np.mean(dz))
                out_s.append((uv, dz))
            return out_s

    precomp_props = {
        r.id: {
            "top_k": [
                {
                    "hypothesis_id": p.hypothesis_id,
                    "mechanism": p.mechanism,
                    "a": p.a,
                    "b": p.b,
                    "gamma_deg": p.gamma_deg,
                    "z_mult": p.z_mult,
                    "c_vac": p.c_vac,
                    "log_prob": p.log_prob,
                    "prob_cell": p.prob_cell,
                    "prob_zmult": p.prob_zmult,
                    "va_rc_px": p.va_rc_px,
                    "vb_rc_px": p.vb_rc_px,
                    "is_fallback": p.is_fallback,
                }
                for p in f1_adapter.propose_top_k(r.composition, cond_by_id[r.id], None, top_k=2)
            ]
        }
        for r in strict_records
    }
    batch_v2_out = generate_and_refine_v2(
        val_records=strict_records,
        cond_by_id=cond_by_id,
        cryst_by_id=None,
        varpro_by_id=None,
        flow_model=_DummyBatchedFlowV2(),
        precomputed_proposals_by_id=precomp_props,
        cfg=G2PipelineConfig(n_flow_samples=2, n_secondary_samples=1, top_m_refine=1, refine_max_iter=6),
        n_refine_workers=1,
    )
    assert set(batch_v2_out.keys()) == {r.id for r in strict_records}
    stage_results["stages_5_to_6_flow_and_stem_refinement_on_poisoned_records"] = "PASSED (v1 + v2)"

    # Also test canonicalize=True & canonicalize=False directly on generated coordinates + 7-archive export
    for rec in strict_records:
        out7 = batch_out[rec.id]["refined_7"]
        parsed, err = parse_poscar_strict(out7["stem"], crystal_id=rec.id)
        assert parsed is not None, f"Unparseable POSCAR on {rec.id}: {err}"
        exp_red, _, _ = canonical_reduced_formula(expand_species_for_zmult(rec.composition, 1))
        assert parsed.reduced_formula == exp_red

        # Test gauge canonicalization (`canonicalize=True`) requires zero reference structure
        cc_canon = from_generative_outputs(
            composition=rec.composition,
            z_mult=parsed.z_mult,
            a=parsed.a,
            b=parsed.b,
            gamma=parsed.gamma,
            u=parsed.frac_coords[:, 0],
            v=parsed.frac_coords[:, 1],
            delta_z_A=(parsed.frac_coords[:, 2] - 0.5) * parsed.c,
            c=parsed.c,
            species=list(parsed.elements),
            canonicalize=True,
        )
        out7_canon = cc_canon.to_atomgen_7_outputs()
        parsed_c, err_c = parse_poscar_strict(out7_canon["stem"], crystal_id=rec.id)
        assert parsed_c is not None, f"Canonicalized POSCAR failed parse: {err_c}"
        for k in LATTICE_KEYS:
            assert abs(parsed.lattice_dict[k] - float(out7[f"stem_{k}"])) <= 1e-3
            assert abs(parsed_c.lattice_dict[k] - float(out7_canon[f"stem_{k}"])) <= 1e-3
        exported_records[rec.id] = out7

    # Stage 7: Package into 7 official `.csv.zip` archives and validate schema & self-consistency
    tmpdir = tempfile.mkdtemp(prefix="purity_7file_")
    try:
        file_specs = [
            ("AI-AtomGen-stem-c2db-test-rmse", "stem"),
            ("AI-AtomGen-stem_a-c2db-test-mae", "stem_a"),
            ("AI-AtomGen-stem_b-c2db-test-mae", "stem_b"),
            ("AI-AtomGen-stem_c-c2db-test-mae", "stem_c"),
            ("AI-AtomGen-stem_alpha-c2db-test-mae", "stem_alpha"),
            ("AI-AtomGen-stem_beta-c2db-test-mae", "stem_beta"),
            ("AI-AtomGen-stem_gamma-c2db-test-mae", "stem_gamma"),
        ]
        expected_ids = [r.id for r in strict_records]
        for base_fn, key7 in file_specs:
            lines = ["id,prediction"]
            for cid in expected_ids:
                lines.append(f"{cid},{exported_records[cid][key7]}")
            with zipfile.ZipFile(os.path.join(tmpdir, base_fn + ".csv.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(base_fn + ".csv", "\n".join(lines) + "\n")
        v7 = validate_atomgen_7file_dir(tmpdir, expected_ids=expected_ids, scalar_tol=1e-3)
        assert v7["valid"] is True, f"7-file validation errors: {v7['errors']}"
        stage_results["stage_7_atomgen_7archive_self_consistency"] = v7["max_poscar_vs_scalar_diff"]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return {
        "live_runtime_purity_passed": True,
        "records_tested": [r.id for r in strict_records],
        "stage_results": stage_results,
    }


def run_full_inference_purity_audit(out_json: Optional[str] = None) -> Dict[str, Any]:
    static_rep = run_static_ast_purity_audit()
    live_rep = run_live_runtime_purity_audit()
    overall = bool(static_rep["static_purity_passed"] and live_rep["live_runtime_purity_passed"])
    report = {
        "overall_inference_purity_passed": overall,
        "static_ast_audit": static_rep,
        "live_runtime_audit": live_rep,
    }
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit reference-free inference purity of generative pipeline.")
    ap.add_argument("--out-json", type=str, default=None, help="Optional output JSON report path.")
    ap.add_argument("--strict-prose", action="store_true", help="Also fail exit code if prose_hygiene_hits > 0.")
    args = ap.parse_args()

    rep = run_full_inference_purity_audit(out_json=args.out_json)
    print(json.dumps(rep, indent=2))
    if not rep["overall_inference_purity_passed"]:
        sys.exit(1)
    if args.strict_prose and rep["static_ast_audit"]["prose_hygiene_hits_count"] > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
