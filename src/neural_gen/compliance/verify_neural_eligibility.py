#!/usr/bin/env python3
"""Automated Pure-Neural Eligibility & Organizer-Compliance Gate.

Enforces the MicroscopyGPT / C2DB STEM generative eligibility requirements
(`"Template retrieval and GBDT-based pipelines are not eligible"`):

1. Static AST + Package-Aware Transitive Import Scanner:
   - Scans `src/neural_gen/**` and `scripts/neural_gen/**` plus every transitively
     imported local repository module and intermediate package `__init__.py`.
   - Fails on any reference to tree/GBDT/forest/k-NN/tabular libraries or symbols
     (`sklearn.ensemble`, `sklearn.tree`, `sklearn.neighbors`, `sklearn.linear_model`,
     `sklearn._loss`, `_loss`, `xgboost`, `lightgbm`, `catboost`, `HistGradientBoosting*`,
     `GradientBoosting*`, `ExtraTrees*`, `RandomForest*`, `DecisionTree*`, `KNeighbors*`,
     `NearestNeighbors`, exported NumPy tree arrays `children_left`, `children_right`,
     `left_mat`, `right_mat`, `thr_mat`),
   - Fails on any template-retrieval bank, empirical formula/stoichiometry target
     lookup table, legacy `v1`–`v4` GBDT pipeline symbol, or `v1`–`v4` OOF/teacher
     distillation artifact (`WyckoffPrototypeBank*`, `WyckoffDimerOrbitBank*`,
     `OutOfFoldCompositionPriors`, `PolymorphPriorLookup`, `Phase2Selector`,
     `Phase3Selector`, `ConditionalLatticeZMult*`, `BaggedFactor1*`,
     `SurgicalCellArbiters*`, `DirectSlabCRegressor*`, `PostStage3SlabCRegressor*`,
     `PureNumpyL1VacuumReconstructor`, `SpecialRegimePhysicsModel`),
   - Fails on forbidden external foundation-model imports (`transformers`, `peft`,
     `unsloth`, `diffusers`, `huggingface_hub`, `timm`, `torchvision`),
   - Fails on test-target access (`["test"]` on benchmark files, `.answer`, `.target`),
     training-data loading inside inference functions, or dataset `id` usage inside
     `src/neural_gen/**` prediction functions.

2. Recursive Serialized Checkpoint Object-Graph Scanner (`.pt`, `.pth`, `.pkl`, `.pkl.gz`):
   - Inspects raw pickles, gzip-compressed pickles, and PyTorch `torch.save` ZIP
     archives (`archive/data.pkl`) across Python versions using both `pickletools`
     opcode scanning and a version-independent safe stub unpickler.
   - Fails if any saved checkpoint references any `sklearn` / `_loss` / GBDT / tree /
     k-NN / template-bank global, contains exported decision-tree arrays, or stores
     training crystal coordinate templates, medoids, or formula/stoichiometry lookup
     tables.
   - Verifies that model checkpoints carry floating-point neural parameter tensors.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import io
import json
import math
import os
import pickle
import pickletools
import re
import shutil
import struct
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COMPLIANCE_REL_PREFIX = "src/neural_gen/compliance"

# -----------------------------------------------------------------------------
# 1. Banned Module Prefixes, Identifiers, Tree Arrays, and Distillation Paths
# -----------------------------------------------------------------------------

BANNED_TREE_AND_TABULAR_MODULE_PREFIXES: Tuple[str, ...] = (
    "sklearn.ensemble",
    "sklearn.tree",
    "sklearn.neighbors",
    "sklearn.linear_model",
    "sklearn.svm",
    "sklearn.kernel_ridge",
    "sklearn._loss",
    "_loss",
    "xgboost",
    "lightgbm",
    "catboost",
)

BANNED_FOUNDATION_IMPORT_ROOTS: Set[str] = {
    "transformers",
    "peft",
    "unsloth",
    "diffusers",
    "huggingface_hub",
    "timm",
    "torchvision",
    "open_clip",
    "ultralytics",
}

BANNED_IDENTIFIER_PREFIXES: Tuple[str, ...] = (
    "HistGradientBoosting",
    "GradientBoosting",
    "ExtraTrees",
    "ExtraTreeClassifier",
    "ExtraTreeRegressor",
    "RandomForest",
    "DecisionTree",
    "TreePredictor",
    "KNeighbors",
    "NearestNeighbors",
    "RadiusNeighbors",
    "WyckoffPrototypeBank",
    "WyckoffDimerOrbitBank",
    "OutOfFoldCompositionPriors",
    "PolymorphPriorLookup",
    "Phase2Selector",
    "Phase3Selector",
    "ConditionalLatticeZMult",
    "BaggedFactor1",
    "SurgicalCellArbiters",
    "DirectSlabCRegressor",
    "PostStage3SlabCRegressor",
    "PostStage3ZMultRescuer",
    "PureNumpyL1VacuumReconstructor",
    "SpecialRegimePhysicsModel",
    "_BinaryPairEnsemble",
)

BANNED_EXACT_IDENTIFIERS_AND_KEYS: Set[str] = {
    # Exported tree arrays (sklearn Tree_ and PureNumpyL1VacuumReconstructor)
    "children_left",
    "children_right",
    "left_mat",
    "right_mat",
    "thr_mat",
    "_export_gbr_to_numpy_trees",
    "_predict_numpy_trees_one",
    "vac_ensemble",
    "direct_c_ensemble",
    # Template bank & empirical target lookup attributes/keys
    "fit_wyckoff_prototype_bank",
    "_analytical_wyckoff_templates",
    "propose_structural_modes",
    "modes_by_bucket",
    "modes_by_stoich_z",
    "uv_role",
    "zeta_role",
    "bucket_l1_resid",
    "group_stats_",
    "heldout_formulas",
    "train_a_",
    "train_aniso_",
    "factor1_folds",
    "arbiter_folds",
    "wyckoff_folds",
    "direct_c_folds",
    "wyckoff_modes_meta",
}

BANNED_LOCAL_MODULE_SUBSTRINGS: Tuple[str, ...] = (
    "wyckoff_and_prototypes_v3",
    "unmatched_and_dimers_v4",
    "lattice_zmult_model",
    "lattice_zmult_v2",
    "lattice_zmult_v3",
    "lattice_zmult_v4",
    "cell_arbiters_v4",
    "slab_and_selector_v4",
    "rect_and_tail_v4",
    "pipeline_v3",
    "phase2_selector",
    "phase3_selector",
    "src.learning.composition_features",
    "src.learning.special_regimes",
    "src.learning.hybrid_selector",
    "src.learning.infer_pipeline",
)

BANNED_BUNDLE_AND_DISTILLATION_SUBSTRINGS: Tuple[str, ...] = (
    "phase1_oof_",
    "phase2_model_bundle",
    "phase2_oof_",
    "phase3_model_bundle",
    "phase3_oof_",
    "condcrystalflow_v2_bundle",
    "condcrystalflow_v3_bundle",
    "factor1_v3_",
    "factor1_v4_",
    "g2_rep_folds_",
    "g2_group_folds_",
    "g3_rep_folds_",
    "g3_group_folds_",
    "dev_train_v4_tail_oof",
    "jarvis_leaderboard/contributions/",
    "contributions/iitr_physics_crystvarpro",
    "contributions/iitr_physics_condcrystalflow",
)

TRAINING_OR_EVAL_FUNC_PREFIXES: Tuple[str, ...] = (
    "fit",
    "train",
    "loss",
    "compute_loss",
    "encode_train_record",
    "encode_raw_gt_",
    "from_train_record",
    "from_raw_structure",
    "build_aligned_dev_",
    "build_dev_train_",
    "build_phase",
    "build_and_save_",
    "_worker_build_gt_",
    "_worker_process_dev_record",
    "_pack_dataset_arrays",
    "align_gt_",
    "joint_cell_error",
    "evaluate_",
    "verify_",
    "audit_",
    "benchmark_",
    "run_fold",
    "run_cv",
    "run_10fold",
    "run_dev_train_",
    "_load_or_build_",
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

RECORD_ID_REGEX = re.compile(r"^[A-Za-z0-9]+-[0-9a-f]{12}_\d+x\d+x\d+_\d+$")
STOICH_OR_FORMULA_KEY_REGEX = re.compile(
    r"^(?:[A-Z][a-z]?\d*){1,6}$|^(?:\d+_){1,5}\d+$|^[A-Z]\d*(?:[A-Z]\d*){0,4}\|z\d+\|"
)


def _matches_banned_identifier(name: str) -> Optional[str]:
    if name in BANNED_EXACT_IDENTIFIERS_AND_KEYS:
        return f"exact banned symbol {name!r}"
    for pref in BANNED_IDENTIFIER_PREFIXES:
        if name == pref or name.startswith(pref):
            return f"banned symbol prefix {pref!r} ({name!r})"
    return None


def _matches_banned_module(mod_name: str, is_core_neural_pkg: bool) -> Optional[str]:
    for pref in BANNED_TREE_AND_TABULAR_MODULE_PREFIXES:
        if mod_name == pref or mod_name.startswith(pref + "."):
            return f"banned tree/tabular module {mod_name!r}"
    root = mod_name.split(".")[0]
    if root in BANNED_FOUNDATION_IMPORT_ROOTS:
        return f"banned external foundation-model package {mod_name!r}"
    if is_core_neural_pkg and (mod_name == "sklearn" or mod_name.startswith("sklearn.")):
        return f"sklearn import forbidden inside src/neural_gen ({mod_name!r})"
    for sub in BANNED_LOCAL_MODULE_SUBSTRINGS:
        if sub in mod_name:
            return f"banned legacy GBDT/template module {mod_name!r}"
    return None


# -----------------------------------------------------------------------------
# 2. AST Docstring Stripper & Package-Aware Local Import Resolver
# -----------------------------------------------------------------------------

def _collect_docstring_constant_ids(tree: ast.AST) -> Set[int]:
    """Return `id(node)` for module/class/function docstring Constant/Str nodes."""
    doc_ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
                elif hasattr(ast, "Str") and isinstance(val, getattr(ast, "Str")):
                    doc_ids.add(id(val))
    return doc_ids


def _extract_constant_str(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if hasattr(ast, "Str") and isinstance(node, getattr(ast, "Str")):
        return str(getattr(node, "s"))
    return None


def _module_parts_to_local_files(parts: Sequence[str], repo_root: Path) -> List[Path]:
    """Resolve `parts` (e.g. `['src', 'geometry', 'periodicity']`) including package `__init__.py`."""
    if not parts or parts[0] not in ("src", "scripts"):
        return []
    found: List[Path] = []
    cur = repo_root
    for idx, part in enumerate(parts):
        cur = cur / part
        init_py = cur / "__init__.py"
        if init_py.is_file():
            found.append(init_py.resolve())
        if idx == len(parts) - 1:
            mod_py = cur.with_suffix(".py")
            if mod_py.is_file():
                found.append(mod_py.resolve())
    return found


def _resolve_import_targets_in_file(
    file_path: Path,
    tree: ast.AST,
    repo_root: Path,
) -> List[Tuple[int, str, List[Path]]]:
    """Return `[(lineno, imported_module_str, resolved_local_paths), ...]` for an AST."""
    try:
        rel = file_path.resolve().relative_to(repo_root.resolve())
        rel_parts = list(rel.parts)
    except ValueError:
        rel_parts = [file_path.name]
    if rel_parts[-1] == "__init__.py":
        pkg_parts = rel_parts[:-1]
    else:
        pkg_parts = rel_parts[:-1]
        if rel_parts[-1].endswith(".py"):
            rel_parts[-1] = rel_parts[-1][:-3]

    results: List[Tuple[int, str, List[Path]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                loc_files = _module_parts_to_local_files(parts, repo_root)
                results.append((node.lineno, alias.name, loc_files))
        elif isinstance(node, ast.ImportFrom):
            level = int(node.level or 0)
            if level > 0:
                if level - 1 <= len(pkg_parts):
                    base_parts = pkg_parts[: len(pkg_parts) - (level - 1)]
                else:
                    base_parts = []
                mod_parts = node.module.split(".") if node.module else []
                full_parts = base_parts + mod_parts
            else:
                full_parts = node.module.split(".") if node.module else []

            full_mod_str = ".".join(full_parts) if full_parts else (node.module or "")
            loc_files = list(_module_parts_to_local_files(full_parts, repo_root))
            for alias in node.names:
                if alias.name != "*" and full_parts:
                    sub_files = _module_parts_to_local_files(full_parts + [alias.name], repo_root)
                    for sf in sub_files:
                        if sf not in loc_files:
                            loc_files.append(sf)
            results.append((node.lineno, full_mod_str, loc_files))
    return results


def _is_training_or_eval_context(func_name: str, file_rel: str) -> bool:
    base = Path(file_rel).name
    if base.startswith(("evaluate_", "benchmark_", "test_", "audit_", "verify_", "train_", "run_")):
        return True
    if "/evaluation/" in file_rel or "/compliance/" in file_rel:
        return True
    if func_name.endswith(("_audit", "_selftest", "_self_test")):
        return True
    for pref in TRAINING_OR_EVAL_FUNC_PREFIXES:
        if func_name == pref or func_name.startswith(pref):
            return True
    return False


# -----------------------------------------------------------------------------
# 3. Static AST + Transitive Import Scanner
# -----------------------------------------------------------------------------

def _collect_seed_python_files(code_paths: Sequence[Path]) -> List[Path]:
    out: Set[Path] = set()
    for p in code_paths:
        rp = p.resolve()
        if not rp.exists():
            continue
        if rp.is_file() and rp.suffix == ".py":
            out.add(rp)
        elif rp.is_dir():
            for sub in sorted(rp.rglob("*.py")):
                if "__pycache__" not in sub.parts:
                    out.add(sub.resolve())
    return sorted(out)


def scan_code_and_transitive_imports(
    code_paths: Optional[Sequence[Path]] = None,
    repo_root: Path = REPO_ROOT,
    notes_paths: Optional[Sequence[Path]] = None,
    check_prose_hygiene: bool = True,
) -> Dict[str, Any]:
    """Scan target Python modules and their full transitive local import closure."""
    repo_root = repo_root.resolve()
    if code_paths is None:
        code_paths = [repo_root / "src" / "neural_gen", repo_root / "scripts" / "neural_gen"]
    if notes_paths is None:
        notes_paths = [repo_root / "notes" / "neural_gen", repo_root / "README.md"]

    seed_files = _collect_seed_python_files(code_paths)
    seed_set = set(seed_files)

    # BFS over local transitive imports
    visited: Set[Path] = set()
    queue: List[Path] = list(seed_files)
    imported_by: Dict[str, List[str]] = {}
    parsed_trees: Dict[Path, ast.AST] = {}
    source_texts: Dict[Path, str] = {}
    syntax_errors: List[Dict[str, Any]] = []
    import_violations: List[Dict[str, Any]] = []

    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        try:
            rel = str(cur.relative_to(repo_root))
        except ValueError:
            rel = str(cur)

        try:
            src_txt = cur.read_text(encoding="utf-8")
            tree = ast.parse(src_txt, filename=rel)
        except Exception as exc:
            syntax_errors.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue

        source_texts[cur] = src_txt
        parsed_trees[cur] = tree

        is_core_neural = rel.startswith("src/neural_gen/")
        imp_targets = _resolve_import_targets_in_file(cur, tree, repo_root)
        for lineno, mod_str, loc_targets in imp_targets:
            if mod_str:
                reason = _matches_banned_module(mod_str, is_core_neural_pkg=is_core_neural)
                if reason is not None:
                    import_violations.append(
                        {
                            "file": rel,
                            "line": lineno,
                            "module": mod_str,
                            "reason": reason,
                            "is_transitive": cur not in seed_set,
                        }
                    )
            # Also check individual imported alias names
            for nxt in loc_targets:
                nxt_rel = str(nxt.relative_to(repo_root))
                imported_by.setdefault(nxt_rel, [])
                if rel not in imported_by[nxt_rel]:
                    imported_by[nxt_rel].append(rel)
                if nxt not in visited:
                    queue.append(nxt)

    symbol_violations: List[Dict[str, Any]] = []
    distillation_or_bundle_violations: List[Dict[str, Any]] = []
    test_target_violations: List[Dict[str, Any]] = []
    inference_purity_violations: List[Dict[str, Any]] = []

    for fpath in sorted(parsed_trees.keys()):
        try:
            rel = str(fpath.relative_to(repo_root))
        except ValueError:
            rel = str(fpath)

        # Compliance scanner defines the banned string tables itself; still checked for imports above
        if rel.startswith(COMPLIANCE_REL_PREFIX):
            continue

        tree = parsed_trees[fpath]
        src_txt = source_texts[fpath]
        doc_ids = _collect_docstring_constant_ids(tree)
        is_transitive = fpath not in seed_set
        is_core_neural = rel.startswith("src/neural_gen/")

        # Track constant nodes living inside uncalled offline diagnostic functions of frozen transitive helpers
        transitive_offline_const_ids: Set[int] = set()
        if is_transitive:
            for top_node in tree.body:
                if isinstance(top_node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_training_or_eval_context(
                    top_node.name, rel
                ):
                    for sub_n in ast.walk(top_node):
                        if _extract_constant_str(sub_n) is not None:
                            transitive_offline_const_ids.add(id(sub_n))

        # 1. AST walk for banned classes, functions, names, attributes, and string literals
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    hit = _matches_banned_identifier(alias.name)
                    if hit:
                        symbol_violations.append(
                            {"file": rel, "line": node.lineno, "reason": hit, "is_transitive": is_transitive}
                        )
                    elif not is_transitive and alias.name == "evaluate_dev_train_error_decomposition":
                        distillation_or_bundle_violations.append(
                            {
                                "file": rel,
                                "line": node.lineno,
                                "literal": alias.name,
                                "matched": "offline_v3_oof_diagnostic",
                                "is_transitive": False,
                            }
                        )
            elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                hit = _matches_banned_identifier(node.name)
                if hit:
                    symbol_violations.append(
                        {"file": rel, "line": node.lineno, "reason": hit, "is_transitive": is_transitive}
                    )
            elif isinstance(node, ast.Name):
                hit = _matches_banned_identifier(node.id)
                if hit:
                    symbol_violations.append(
                        {"file": rel, "line": node.lineno, "reason": hit, "is_transitive": is_transitive}
                    )
            elif isinstance(node, ast.Attribute):
                hit = _matches_banned_identifier(node.attr)
                if hit:
                    symbol_violations.append(
                        {"file": rel, "line": node.lineno, "reason": hit, "is_transitive": is_transitive}
                    )
            else:
                s_val = _extract_constant_str(node)
                if s_val is not None and id(node) not in doc_ids:
                    if s_val in BANNED_EXACT_IDENTIFIERS_AND_KEYS:
                        symbol_violations.append(
                            {
                                "file": rel,
                                "line": getattr(node, "lineno", 0),
                                "reason": f"banned key/literal {s_val!r}",
                                "is_transitive": is_transitive,
                            }
                        )
                    if (
                        not rel.startswith("src/generative/evaluation/")
                        and id(node) not in transitive_offline_const_ids
                    ):
                        for bsub in BANNED_BUNDLE_AND_DISTILLATION_SUBSTRINGS:
                            if bsub in s_val:
                                distillation_or_bundle_violations.append(
                                    {
                                        "file": rel,
                                        "line": getattr(node, "lineno", 0),
                                        "literal": s_val[:120],
                                        "matched": bsub,
                                        "is_transitive": is_transitive,
                                    }
                                )

        # 2. Test-target indexing check on non-comment source lines
        if not rel.startswith("src/generative/evaluation/"):
            for lineno, ln in enumerate(src_txt.splitlines(), 1):
                stripped = ln.strip()
                if stripped.startswith("#"):
                    continue
                if '["test"]' in stripped or "['test']" in stripped:
                    test_target_violations.append(
                        {"file": rel, "line": lineno, "code": stripped[:120], "is_transitive": is_transitive}
                    )

        # 3. Inference-function target isolation & dataset `id` blindness
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if _is_training_or_eval_context(node.name, rel):
                continue

            arg_names = [a.arg for a in node.args.args]
            if hasattr(node.args, "kwonlyargs"):
                arg_names.extend(a.arg for a in node.args.kwonlyargs)

            # In core src/neural_gen predictive modules, functions must never take dataset `id` / `record_id`
            if is_core_neural:
                for bad_arg in ("id", "record_id", "sample_id"):
                    if bad_arg in arg_names:
                        inference_purity_violations.append(
                            {
                                "file": rel,
                                "function": node.name,
                                "line": node.lineno,
                                "violation": f"core neural inference function accepts forbidden identifier argument {bad_arg!r}",
                            }
                        )

            has_rec_arg = any(a in ("r", "rec", "record", "records", "val_records", "item") for a in arg_names)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name) and sub.func.id == "load_train_records":
                        inference_purity_violations.append(
                            {
                                "file": rel,
                                "function": node.name,
                                "line": sub.lineno,
                                "violation": "calls load_train_records() inside inference function",
                            }
                        )
                elif isinstance(sub, ast.Attribute):
                    if isinstance(sub.value, ast.Name) and sub.value.id in ("r", "rec", "record"):
                        if sub.attr in FORBIDDEN_RECORD_TARGET_ATTRS:
                            inference_purity_violations.append(
                                {
                                    "file": rel,
                                    "function": node.name,
                                    "line": sub.lineno,
                                    "violation": f"reads forbidden target attribute {sub.value.id}.{sub.attr}",
                                }
                            )
                        elif is_core_neural and sub.attr == "id":
                            inference_purity_violations.append(
                                {
                                    "file": rel,
                                    "function": node.name,
                                    "line": sub.lineno,
                                    "violation": f"reads dataset identifier {sub.value.id}.id inside core neural function",
                                }
                            )
                elif is_core_neural and has_rec_arg and isinstance(sub, ast.Subscript):
                    # Check `rec["id"]` / `item["id"]` / `rec["answer"]` / `rec["target"]`
                    if isinstance(sub.value, ast.Name) and sub.value.id in ("r", "rec", "record", "item"):
                        sl = sub.slice
                        if hasattr(ast, "Index") and isinstance(sl, getattr(ast, "Index")):
                            sl = getattr(sl, "value")
                        key_s = _extract_constant_str(sl)
                        if key_s in ("id", "record_id", "answer", "target", "frac_coords", "caption"):
                            inference_purity_violations.append(
                                {
                                    "file": rel,
                                    "function": node.name,
                                    "line": sub.lineno,
                                    "violation": f"indexes forbidden key {sub.value.id}[{key_s!r}] inside core neural function",
                                }
                            )
                else:
                    s_lit = _extract_constant_str(sub)
                    if is_core_neural and s_lit is not None and id(sub) not in doc_ids:
                        if "dev_train_aligned_phi" in s_lit or "dev_train_canonical_crystals" in s_lit:
                            inference_purity_violations.append(
                                {
                                    "file": rel,
                                    "function": node.name,
                                    "line": getattr(sub, "lineno", node.lineno),
                                    "violation": f"references ground-truth training cache {s_lit!r} inside inference function",
                                }
                            )

    # 4. Prose hygiene check across seed Python files + notes_paths
    prose_hygiene_hits: List[Dict[str, Any]] = []
    if check_prose_hygiene:
        handle_pat = re.compile(
            r"@(?:verifier|learning|solver|geometry|crystallography|coordinator|monitor)(?:-\d+)?\b"
        )
        board_pat = re.compile(
            r"(?<!PR )(?<!PR `#)(?<!pull request )(?<!pull request `#)#\b(?:79|8\d|9\d|1\d\d|2\d\d|3\d\d)\b"
        )
        md_files: List[Path] = []
        for np_dir in notes_paths:
            rp = np_dir.resolve()
            if rp.is_file() and rp.suffix == ".md":
                md_files.append(rp)
            elif rp.is_dir():
                md_files.extend(sorted(rp.rglob("*.md")))
        for fpath in sorted(list(seed_set) + md_files):
            try:
                rel = str(fpath.relative_to(repo_root))
            except ValueError:
                rel = str(fpath)
            if rel.startswith(COMPLIANCE_REL_PREFIX):
                continue
            txt = fpath.read_text(encoding="utf-8")
            for lineno, ln in enumerate(txt.splitlines(), 1):
                if handle_pat.search(ln) or board_pat.search(ln):
                    prose_hygiene_hits.append({"file": rel, "line": lineno, "snippet": ln.strip()[:120]})

    passed = (
        len(syntax_errors) == 0
        and len(import_violations) == 0
        and len(symbol_violations) == 0
        and len(distillation_or_bundle_violations) == 0
        and len(test_target_violations) == 0
        and len(inference_purity_violations) == 0
    )

    return {
        "code_scan_passed": passed,
        "seed_python_files_count": len(seed_files),
        "total_transitive_python_files_scanned": len(visited),
        "transitive_external_files": sorted(
            str(p.relative_to(repo_root)) if p.is_relative_to(repo_root) else str(p)
            for p in (visited - seed_set)
        )
        if hasattr(Path, "is_relative_to")
        else sorted(
            str(p.relative_to(repo_root)) if str(p).startswith(str(repo_root)) else str(p)
            for p in (visited - seed_set)
        ),
        "syntax_errors": syntax_errors,
        "import_violations": import_violations,
        "symbol_violations": symbol_violations,
        "distillation_or_bundle_violations": distillation_or_bundle_violations,
        "test_target_violations": test_target_violations,
        "inference_purity_violations": inference_purity_violations,
        "prose_hygiene_hits_count": len(prose_hygiene_hits),
        "prose_hygiene_hits": prose_hygiene_hits,
    }


# -----------------------------------------------------------------------------
# 4. Version-Agnostic Checkpoint Unpacker & Recursive Object-Graph Scanner
# -----------------------------------------------------------------------------

class _TensorStub:
    """Lightweight representation of a serialized PyTorch tensor reconstructed without `torch`."""

    __slots__ = ("storage_type", "shape", "numel", "requires_grad")

    def __init__(self, storage_type: str, shape: Tuple[int, ...], requires_grad: bool = False) -> None:
        self.storage_type = str(storage_type)
        self.shape = tuple(int(x) for x in shape)
        n = 1
        for d in self.shape:
            n *= max(int(d), 0)
        self.numel = int(n)
        self.requires_grad = bool(requires_grad)

    @property
    def is_floating_point(self) -> bool:
        return any(t in self.storage_type for t in ("Float", "Double", "Half", "BFloat16"))


class _ObjectStub:
    """Placeholder for arbitrary pickled Python objects across versions/environments."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._stub_args = args
        self._stub_kwargs = kwargs
        self._stub_state: Any = None

    def __setstate__(self, state: Any) -> None:
        self._stub_state = state


def _rebuild_tensor_v2_stub(
    storage: Any,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    *extra: Any,
) -> _TensorStub:
    st_name = storage[1] if (isinstance(storage, tuple) and len(storage) >= 2) else str(type(storage).__name__)
    return _TensorStub(storage_type=str(st_name), shape=tuple(size), requires_grad=bool(requires_grad))


def _rebuild_parameter_stub(data: Any, requires_grad: bool = True, backward_hooks: Any = None) -> Any:
    if isinstance(data, _TensorStub):
        data.requires_grad = bool(requires_grad)
    return data


def _make_stub_class(module: str, name: str) -> type:
    class _Stub(_ObjectStub):
        _stub_module = module
        _stub_qualname = name

    _Stub.__name__ = name
    _Stub.__qualname__ = name
    return _Stub


class _SafeGraphUnpickler(pickle.Unpickler):
    """Unpickles `.pkl` and PyTorch `data.pkl` streams safely without importing sklearn/torch C-extensions."""

    def __init__(self, file_obj: io.BufferedIOBase) -> None:
        super().__init__(file_obj)
        self.globals_seen: Counter = Counter()
        self._stub_cache: Dict[Tuple[str, str], Any] = {}

    def find_class(self, module: str, name: str) -> Any:
        self.globals_seen[f"{module}.{name}"] += 1

        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
            return _rebuild_tensor_v2_stub
        if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
            return _rebuild_parameter_stub
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict

            return OrderedDict

        if module in ("_codecs", "codecs") and name == "encode":
            import _codecs

            return _codecs.encode
        if module == "numpy.dtypes" and name.endswith("DType"):
            dt_map = {
                "Float32DType": "float32",
                "Float64DType": "float64",
                "Float16DType": "float16",
                "Int64DType": "int64",
                "Int32DType": "int32",
                "Int16DType": "int16",
                "Int8DType": "int8",
                "UInt8DType": "uint8",
                "BoolDType": "bool",
            }
            if name in dt_map and np is not None:
                return lambda *a, _dt=dt_map[name]: np.dtype(_dt)

        norm_mod = ("numpy.core" + module[len("numpy._core") :]) if module.startswith("numpy._core") else module
        if norm_mod in (
            "builtins",
            "collections",
            "copyreg",
            "_codecs",
            "numpy",
            "numpy.core.multiarray",
            "numpy.core.numeric",
        ):
            try:
                return super().find_class(norm_mod, name)
            except Exception:
                pass

        key = (module, name)
        if key not in self._stub_cache:
            self._stub_cache[key] = _make_stub_class(module, name)
        return self._stub_cache[key]

    def persistent_load(self, pid: Any) -> Any:
        if isinstance(pid, tuple) and len(pid) >= 2:
            tag = pid[0]
            st_cls = pid[1]
            st_name = getattr(st_cls, "_stub_qualname", getattr(st_cls, "__name__", str(st_cls)))
            return ("TORCH_STORAGE", st_name, pid[2:])
        return ("PERSISTENT_ID", pid)


def _open_pickle_streams_from_path(ckpt_path: Path) -> Tuple[List[str], List[Tuple[str, Any]], List[Any]]:
    """Open pickle stream(s) from `.pkl`, `.pkl.gz`, `.pt`, or `.pth` without buffering huge `.pkl.gz` in RAM."""
    closables: List[Any] = []
    with open(ckpt_path, "rb") as f:
        head = f.read(4)

    if head[:2] == b"\x1f\x8b":
        with gzip.open(ckpt_path, "rb") as gf_peek:
            inner_head = gf_peek.read(4)
        if inner_head == b"PK\x03\x04":
            with gzip.open(ckpt_path, "rb") as gf_all:
                data = gf_all.read()
            zf = zipfile.ZipFile(io.BytesIO(data), "r")
            streams = [(m, io.BytesIO(zf.read(m))) for m in sorted(zf.namelist()) if m.endswith(".pkl")]
            zf.close()
            return [m for m, _ in streams], streams, closables
        gf_stream = gzip.open(ckpt_path, "rb")
        closables.append(gf_stream)
        return [ckpt_path.name], [(ckpt_path.name, gf_stream)], closables

    if head == b"PK\x03\x04":
        with zipfile.ZipFile(ckpt_path, "r") as zf:
            pkl_members = [m for m in sorted(zf.namelist()) if m.endswith(".pkl")]
            streams = [(m, io.BytesIO(zf.read(m))) for m in pkl_members]
            return pkl_members, streams, closables

    raw_f = open(ckpt_path, "rb")
    closables.append(raw_f)
    return [ckpt_path.name], [(ckpt_path.name, raw_f)], closables


def _scan_pickle_opcodes(raw_bytes: bytes) -> Counter:
    """Extract `(module.name)` globals directly from pickle opcodes via `pickletools.genops`."""
    globals_found: Counter = Counter()
    stack_strs: List[str] = []
    buf = io.BytesIO(raw_bytes)
    try:
        for opcode, arg, _pos in pickletools.genops(buf):
            opname = opcode.name
            if opname == "GLOBAL" and isinstance(arg, str):
                parts = arg.split(" ", 1)
                if len(parts) == 2:
                    globals_found[f"{parts[0]}.{parts[1]}"] += 1
                else:
                    globals_found[arg] += 1
                stack_strs.clear()
            elif opname in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "SHORT_BINSTRING", "BINSTRING") and isinstance(arg, str):
                stack_strs.append(arg)
                if len(stack_strs) > 4:
                    stack_strs = stack_strs[-4:]
            elif opname == "STACK_GLOBAL":
                if len(stack_strs) >= 2:
                    globals_found[f"{stack_strs[-2]}.{stack_strs[-1]}"] += 1
                stack_strs.clear()
            elif opname not in ("MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"):
                stack_strs.clear()
    except Exception:
        pass
    return globals_found


def _is_crystal_coord_shape(obj: Any) -> bool:
    shape = getattr(obj, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 2:
        r, c = int(shape[0]), int(shape[1])
        return 1 <= r <= 32 and c in (2, 3)
    if isinstance(obj, list) and 1 <= len(obj) <= 32 and isinstance(obj[0], (list, tuple)):
        return len(obj[0]) in (2, 3) and all(isinstance(x, (int, float)) for x in obj[0])
    return False


def _looks_like_stored_crystal_record_dict(d: Dict[Any, Any]) -> bool:
    keys = {str(k) for k in d.keys() if isinstance(k, str)}
    has_sp = bool(keys & {"species", "elements", "role_ids"})
    has_coords = bool(keys & {"frac_coords", "uv_role", "zeta_role", "uv_aligned", "dz_aligned"}) or (
        "uv" in keys and "dz" in keys
    )
    if has_sp and has_coords:
        for ck in ("frac_coords", "uv_role", "uv_aligned", "uv"):
            if ck in d and _is_crystal_coord_shape(d[ck]):
                return True
    return False


def _looks_like_target_prior_stats_dict(d: Dict[Any, Any]) -> bool:
    keys = {str(k) for k in d.keys() if isinstance(k, str)}
    return {"count", "median", "mean"}.issubset(keys) and bool(keys & {"q10", "q90", "p_eq", "p_gt", "p_lt", "std"})


def audit_object_graph(
    root_obj: Any,
    globals_seen: Optional[Counter] = None,
    source_name: str = "<memory>",
) -> Dict[str, Any]:
    """Recursively audit an unpickled or live Python/PyTorch checkpoint object graph."""
    global_violations: List[Dict[str, Any]] = []
    tree_array_violations: List[Dict[str, Any]] = []
    template_or_lookup_violations: List[Dict[str, Any]] = []

    if globals_seen:
        for g_full, cnt in sorted(globals_seen.items()):
            parts = g_full.rsplit(".", 1)
            mod_part = parts[0] if len(parts) == 2 else ""
            cls_part = parts[-1]
            mod_hit = _matches_banned_module(mod_part, is_core_neural_pkg=True) if mod_part else None
            cls_hit = _matches_banned_identifier(cls_part)
            if mod_hit or cls_hit:
                global_violations.append(
                    {
                        "global": g_full,
                        "count": int(cnt),
                        "reason": mod_hit or cls_hit,
                    }
                )

    visited_ids: Set[int] = set()
    floating_param_tensors = 0
    total_floating_params = 0

    def _walk(obj: Any, path: str, depth: int) -> None:
        nonlocal floating_param_tensors, total_floating_params
        if obj is None or isinstance(obj, (bool, int, float, bytes)):
            return
        if isinstance(obj, str):
            return

        oid = id(obj)
        if oid in visited_ids or depth > 18:
            return
        visited_ids.add(oid)

        # Check live or stub class identity
        cls = type(obj)
        mod_name = getattr(obj, "_stub_module", cls.__module__)
        qual_name = getattr(obj, "_stub_qualname", cls.__qualname__)
        mod_hit = _matches_banned_module(str(mod_name), is_core_neural_pkg=True)
        cls_hit = _matches_banned_identifier(str(qual_name).split(".")[-1])
        if (mod_hit or cls_hit) and len(global_violations) < 100:
            entry = {"path": path, "type": f"{mod_name}.{qual_name}", "reason": mod_hit or cls_hit}
            if entry not in global_violations:
                global_violations.append(entry)

        # Count floating-point neural parameter tensors (PyTorch Tensor, _TensorStub, or float ndarray)
        if isinstance(obj, _TensorStub):
            if obj.is_floating_point and obj.numel > 0:
                floating_param_tensors += 1
                total_floating_params += obj.numel
            return

        if np is not None and isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.floating) and obj.size > 0:
                floating_param_tensors += 1
                total_floating_params += int(obj.size)
            return

        # Live torch.Tensor / torch.nn.Module support when torch is imported
        if str(cls.__module__).startswith("torch"):
            if hasattr(obj, "dtype") and hasattr(obj, "numel") and callable(getattr(obj, "is_floating_point", None)):
                if bool(obj.is_floating_point()) and int(obj.numel()) > 0:
                    floating_param_tensors += 1
                    total_floating_params += int(obj.numel())
                return
            if hasattr(obj, "state_dict") and callable(obj.state_dict):
                _walk(obj.state_dict(), f"{path}.state_dict()", depth + 1)
                return

        if isinstance(obj, dict):
            # 1. Check exact banned keys (tree arrays, template buckets, OOF lookups)
            for k in obj.keys():
                if isinstance(k, str):
                    if k in ("children_left", "children_right", "left_mat", "right_mat", "thr_mat"):
                        if len(tree_array_violations) < 50:
                            tree_array_violations.append(
                                {"path": f"{path}[{k!r}]", "reason": f"exported decision-tree array key {k!r}"}
                            )
                    elif k in BANNED_EXACT_IDENTIFIERS_AND_KEYS:
                        if len(template_or_lookup_violations) < 50:
                            template_or_lookup_violations.append(
                                {"path": f"{path}[{k!r}]", "reason": f"banned template/lookup dictionary key {k!r}"}
                            )

            # 2. Check if this dict itself is a stored crystal structure template or empirical target stats table
            if _looks_like_stored_crystal_record_dict(obj):
                if len(template_or_lookup_violations) < 50:
                    template_or_lookup_violations.append(
                        {"path": path, "reason": "stored crystal coordinate/species template dictionary"}
                    )

            # 3. Heuristic memorization bank check: >= 10 keys matching dataset record IDs,
            #    or stoichiometry/formula keys mapping to coordinate templates or target stats
            if len(obj) >= 10:
                rec_id_keys = 0
                formula_or_stoich_template_entries = 0
                tuple_bucket_template_entries = 0
                for k, v in obj.items():
                    if isinstance(k, str) and RECORD_ID_REGEX.match(k):
                        rec_id_keys += 1
                    elif isinstance(k, str) and STOICH_OR_FORMULA_KEY_REGEX.match(k):
                        if isinstance(v, dict) and (
                            _looks_like_target_prior_stats_dict(v) or _looks_like_stored_crystal_record_dict(v)
                        ):
                            formula_or_stoich_template_entries += 1
                        elif _is_crystal_coord_shape(v):
                            formula_or_stoich_template_entries += 1
                        elif isinstance(v, list) and v and isinstance(v[0], dict) and _looks_like_stored_crystal_record_dict(v[0]):
                            formula_or_stoich_template_entries += 1
                    elif isinstance(k, tuple) and 2 <= len(k) <= 4 and isinstance(k[0], str):
                        if isinstance(v, list) and v and isinstance(v[0], dict) and _looks_like_stored_crystal_record_dict(v[0]):
                            tuple_bucket_template_entries += 1

                if rec_id_keys >= 10 and len(template_or_lookup_violations) < 50:
                    template_or_lookup_violations.append(
                        {
                            "path": path,
                            "reason": f"checkpoint stores {rec_id_keys} dataset record-ID entries",
                        }
                    )
                if formula_or_stoich_template_entries >= 10 and len(template_or_lookup_violations) < 50:
                    template_or_lookup_violations.append(
                        {
                            "path": path,
                            "reason": f"checkpoint stores {formula_or_stoich_template_entries} formula/stoichiometry medoid or coordinate lookup entries",
                        }
                    )
                if tuple_bucket_template_entries >= 3 and len(template_or_lookup_violations) < 50:
                    template_or_lookup_violations.append(
                        {
                            "path": path,
                            "reason": f"checkpoint stores {tuple_bucket_template_entries} stoichiometry-bucketed template lists",
                        }
                    )

            for k, v in obj.items():
                if v is None or isinstance(v, (bool, int, float, bytes, str)):
                    continue
                k_repr = repr(k) if isinstance(k, (str, int, tuple)) and len(str(k)) <= 36 else "..."
                _walk(v, f"{path}[{k_repr}]", depth + 1)
            return

        if isinstance(obj, (list, tuple, set, frozenset)):
            seq = list(obj) if isinstance(obj, (set, frozenset)) else obj
            if len(seq) >= 10:
                cryst_cnt = sum(1 for item in seq[:40] if isinstance(item, dict) and _looks_like_stored_crystal_record_dict(item))
                if cryst_cnt >= 10 and len(template_or_lookup_violations) < 50:
                    template_or_lookup_violations.append(
                        {"path": path, "reason": f"checkpoint stores list of >= {cryst_cnt} crystal coordinate templates"}
                    )
            for idx, item in enumerate(seq):
                if item is None or isinstance(item, (bool, int, float, bytes, str)):
                    continue
                _walk(item, f"{path}[{idx}]", depth + 1)
            return

        if isinstance(obj, _ObjectStub):
            if str(mod_name).startswith(("sklearn.", "_loss")):
                # Also check if it holds sklearn Tree_ children_left/children_right in state
                st = getattr(obj, "_stub_state", None)
                if isinstance(st, dict) and ("nodes" in st or "children_left" in st):
                    if len(tree_array_violations) < 50:
                        tree_array_violations.append(
                            {"path": path, "reason": f"sklearn tree internal node structure in {mod_name}.{qual_name}"}
                        )
                return
            s_args = getattr(obj, "_stub_args", None)
            s_kwargs = getattr(obj, "_stub_kwargs", None)
            s_state = getattr(obj, "_stub_state", None)
            if s_args:
                _walk(s_args, f"{path}._args", depth + 1)
            if s_kwargs:
                _walk(s_kwargs, f"{path}._kwargs", depth + 1)
            if s_state is not None:
                _walk(s_state, f"{path}._state", depth + 1)
            obj_vars = {
                k: v
                for k, v in getattr(obj, "__dict__", {}).items()
                if k not in ("_stub_args", "_stub_kwargs", "_stub_state")
            }
            if obj_vars:
                _walk(obj_vars, f"{path}.__dict__", depth + 1)
            return

        if hasattr(obj, "__dict__") and not isinstance(obj, type):
            _walk(vars(obj), f"{path}.__dict__", depth + 1)

    _walk(root_obj, source_name, 0)

    has_neural_weights = floating_param_tensors > 0 and total_floating_params > 0
    passed = (
        len(global_violations) == 0
        and len(tree_array_violations) == 0
        and len(template_or_lookup_violations) == 0
        and has_neural_weights
    )
    return {
        "checkpoint": source_name,
        "checkpoint_passed": passed,
        "has_neural_weights": has_neural_weights,
        "floating_param_tensors": floating_param_tensors,
        "total_floating_params": total_floating_params,
        "global_violations": global_violations,
        "tree_array_violations": tree_array_violations,
        "template_or_lookup_violations": template_or_lookup_violations,
    }


def scan_checkpoint_file(ckpt_path: Path) -> Dict[str, Any]:
    """Inspect a `.pt`, `.pth`, `.pkl`, or `.pkl.gz` serialized model checkpoint."""
    p = Path(ckpt_path).resolve()
    if not p.is_file():
        return {
            "checkpoint": str(ckpt_path),
            "checkpoint_passed": False,
            "error": f"Checkpoint file does not exist: {ckpt_path}",
        }

    closables: List[Any] = []
    try:
        stream_names, streams, closables = _open_pickle_streams_from_path(p)
    except Exception as exc:
        return {
            "checkpoint": str(p),
            "checkpoint_passed": False,
            "error": f"Failed to unpack checkpoint container: {type(exc).__name__}: {exc}",
        }

    if not streams:
        for cl in closables:
            cl.close()
        return {
            "checkpoint": str(p),
            "checkpoint_passed": False,
            "error": "No pickle stream found inside checkpoint file.",
        }

    combined_globals: Counter = Counter()
    unpickled_roots: List[Any] = []
    parse_errors: List[str] = []

    try:
        for member_name, stream_f in streams:
            try:
                unp = _SafeGraphUnpickler(stream_f)
                obj = unp.load()
                combined_globals.update(unp.globals_seen)
                unpickled_roots.append((member_name, obj))
            except Exception as exc:
                try:
                    stream_f.seek(0)
                    combined_globals.update(_scan_pickle_opcodes(stream_f.read()))
                except Exception:
                    pass
                parse_errors.append(f"{member_name}: {type(exc).__name__}: {exc}")
    finally:
        for cl in closables:
            try:
                cl.close()
            except Exception:
                pass

    if not unpickled_roots and parse_errors:
        return {
            "checkpoint": str(p),
            "checkpoint_passed": False,
            "error": "; ".join(parse_errors),
        }

    root_payload = unpickled_roots[0][1] if len(unpickled_roots) == 1 else dict(unpickled_roots)
    rep = audit_object_graph(root_payload, globals_seen=combined_globals, source_name=str(p))
    rep["size_bytes"] = int(p.stat().st_size)
    rep["pickle_streams_scanned"] = stream_names
    if parse_errors:
        rep["stream_warnings"] = parse_errors
    return rep


def _discover_checkpoint_files(
    checkpoint_args: Optional[Sequence[Path]],
    auto_discover_roots: Sequence[Path],
    enable_auto_discover: bool = True,
) -> List[Path]:
    found: Set[Path] = set()
    ckpt_exts = (".pt", ".pth", ".pt.gz", ".pth.gz", ".pkl", ".pkl.gz")

    def _is_ckpt_name(path: Path, explicit: bool) -> bool:
        name = path.name.lower()
        if not any(name.endswith(ext) for ext in ckpt_exts):
            return False
        if explicit:
            return True
        # Skip offline dev_train analytical feature caches during auto-discovery of model weights
        if name.startswith("dev_train_"):
            return False
        return (
            name.endswith((".pt", ".pth", ".pt.gz", ".pth.gz"))
            or "ckpt" in name
            or "bundle" in name
            or "model" in name
            or "fold" in name
            or "weights" in name
        )

    if checkpoint_args:
        for arg in checkpoint_args:
            rp = Path(arg).resolve()
            if rp.is_file():
                found.add(rp)
            elif rp.is_dir():
                for sub in sorted(rp.rglob("*")):
                    if sub.is_file() and _is_ckpt_name(sub, explicit=False):
                        found.add(sub.resolve())
            else:
                # Preserve missing explicit path so scan_checkpoint_file reports error cleanly
                found.add(rp)

    if enable_auto_discover and not checkpoint_args:
        for root in auto_discover_roots:
            rp = Path(root).resolve()
            if rp.is_dir():
                for sub in sorted(rp.rglob("*")):
                    if sub.is_file() and _is_ckpt_name(sub, explicit=False):
                        found.add(sub.resolve())

    return sorted(found)


# -----------------------------------------------------------------------------
# 5. End-to-End Verification Gate & Built-In Self-Test (`v3` FAIL / Neural PASS)
# -----------------------------------------------------------------------------

def run_eligibility_verification(
    code_paths: Optional[Sequence[Path]] = None,
    checkpoint_paths: Optional[Sequence[Path]] = None,
    repo_root: Path = REPO_ROOT,
    auto_discover_checkpoints: bool = True,
    require_checkpoints: bool = False,
    strict_prose: bool = False,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full pure-neural eligibility gate across code, transitive imports, and checkpoints."""
    repo_root = Path(repo_root).resolve()
    eff_code_paths = (
        [Path(p) for p in code_paths]
        if code_paths is not None
        else [repo_root / "src" / "neural_gen", repo_root / "scripts" / "neural_gen"]
    )
    code_report = scan_code_and_transitive_imports(
        code_paths=eff_code_paths,
        repo_root=repo_root,
        check_prose_hygiene=True,
    )

    ckpts = _discover_checkpoint_files(
        checkpoint_args=checkpoint_paths,
        auto_discover_roots=eff_code_paths,
        enable_auto_discover=auto_discover_checkpoints,
    )
    ckpt_reports = [scan_checkpoint_file(cp) for cp in ckpts]

    ckpts_ok = all(bool(r.get("checkpoint_passed", False)) for r in ckpt_reports)
    if require_checkpoints and len(ckpt_reports) == 0:
        ckpts_ok = False
    prose_ok = (code_report["prose_hygiene_hits_count"] == 0) if strict_prose else True

    overall_passed = bool(code_report["code_scan_passed"] and ckpts_ok and prose_ok)
    report: Dict[str, Any] = {
        "overall_neural_eligibility_passed": overall_passed,
        "require_checkpoints": bool(require_checkpoints),
        "checkpoints_scanned_count": len(ckpt_reports),
        "code_audit": code_report,
        "checkpoint_audits": ckpt_reports,
    }

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def _create_synthetic_torch_zip_checkpoint(path: Path, state_dict_arrays: Dict[str, np.ndarray], extra_meta: Optional[Dict[str, Any]] = None) -> None:
    """Create a genuine `torch.save`-compatible ZIP `.pt` archive (`archive/data.pkl` + binary storage)
    or use `torch.save` directly when `torch` is installed in the active interpreter.
    """
    try:
        import torch
        import torch.nn as nn

        payload: Dict[str, Any] = {
            "state_dict": {k: torch.as_tensor(v) for k, v in state_dict_arrays.items()},
        }
        if extra_meta:
            payload.update(extra_meta)
        torch.save(payload, str(path))
        return
    except ImportError:
        pass

    # Fallback pure-stdlib writer producing the exact PyTorch ZIP-pickle layout (`archive/data.pkl`)
    payload_std: Dict[str, Any] = {
        "state_dict": {k: np.ascontiguousarray(arr, dtype=np.float32) for k, arr in state_dict_arrays.items()}
    }
    raw_blobs: Dict[str, bytes] = {
        str(idx): np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        for idx, arr in enumerate(state_dict_arrays.values())
    }
    if extra_meta:
        payload_std.update(extra_meta)

    pkl_buf = io.BytesIO()
    pickle.dump(payload_std, pkl_buf, protocol=4)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/byteorder", sys.byteorder)
        zf.writestr("archive/data.pkl", pkl_buf.getvalue())
        for k_blob, b_data in raw_blobs.items():
            zf.writestr(f"archive/data/{k_blob}", b_data)


def run_builtin_self_test(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Verify the eligibility gate FAILS on `v3` and disguised violations, and PASSES on clean neural modules."""
    results: Dict[str, Any] = {}

    # Test 1: Must FAIL on existing `v3` code (`src/generative` + `scripts/generative`)
    v3_code_rep = scan_code_and_transitive_imports(
        code_paths=[repo_root / "src" / "generative", repo_root / "scripts" / "generative"],
        repo_root=repo_root,
        check_prose_hygiene=False,
    )
    assert v3_code_rep["code_scan_passed"] is False, "Self-test error: scanner failed to reject v3 code!"
    assert len(v3_code_rep["import_violations"]) > 0, "Expected sklearn/tree import violations on v3!"
    assert len(v3_code_rep["symbol_violations"]) > 0, "Expected banned GBDT/Wyckoff symbol violations on v3!"
    results["test1_v3_code_rejected"] = {
        "passed_expectation": True,
        "import_violations_count": len(v3_code_rep["import_violations"]),
        "symbol_violations_count": len(v3_code_rep["symbol_violations"]),
    }

    # Test 2: Must FAIL on `condcrystalflow_v3_bundle.pkl.gz` if present on disk
    v3_bundle_path = repo_root / "src" / "generative" / "model" / "outputs" / "condcrystalflow_v3_bundle.pkl.gz"
    if v3_bundle_path.is_file():
        v3_ckpt_rep = scan_checkpoint_file(v3_bundle_path)
        assert v3_ckpt_rep["checkpoint_passed"] is False, "Self-test error: scanner failed to reject v3 bundle!"
        assert len(v3_ckpt_rep["global_violations"]) > 0, "Expected banned globals in v3 bundle!"
        assert len(v3_ckpt_rep["tree_array_violations"]) > 0, "Expected exported tree array violations in v3 bundle!"
        assert len(v3_ckpt_rep["template_or_lookup_violations"]) > 0, "Expected Wyckoff/OOF lookup violations in v3 bundle!"
        results["test2_v3_bundle_rejected"] = {
            "passed_expectation": True,
            "global_violations_count": len(v3_ckpt_rep["global_violations"]),
            "tree_array_violations_count": len(v3_ckpt_rep["tree_array_violations"]),
            "template_or_lookup_violations_count": len(v3_ckpt_rep["template_or_lookup_violations"]),
        }

    tmpdir = Path(tempfile.mkdtemp(prefix="verify_neural_gate_test_"))
    try:
        # Test 3: Must FAIL on disguised exported NumPy trees & disguised formula-coordinate template bank
        disguised_tree_ckpt = tmpdir / "disguised_numpy_tree_ckpt.pkl"
        with open(disguised_tree_ckpt, "wb") as f:
            pickle.dump(
                {
                    "weights": {"fc.weight": np.ones((16, 8), dtype=np.float32)},
                    "c_head": {
                        "left_mat": np.zeros((10, 15), dtype=np.int32),
                        "right_mat": np.zeros((10, 15), dtype=np.int32),
                        "thr_mat": np.zeros((10, 15), dtype=np.float64),
                    },
                },
                f,
            )
        rep_tree = scan_checkpoint_file(disguised_tree_ckpt)
        assert rep_tree["checkpoint_passed"] is False and len(rep_tree["tree_array_violations"]) >= 3

        disguised_bank_ckpt = tmpdir / "disguised_medoid_bank_ckpt.pkl"
        fake_bank = {
            f"A{i}B2": {
                "species": ["Mo", "S", "S"],
                "uv": np.array([[0.0, 0.0], [0.33, 0.67], [0.33, 0.67]], dtype=np.float32),
                "dz": np.array([0.0, 1.5, -1.5], dtype=np.float32),
            }
            for i in range(1, 15)
        }
        with open(disguised_bank_ckpt, "wb") as f:
            pickle.dump({"weights": {"w": np.ones((8, 8), dtype=np.float32)}, "hidden_bank": fake_bank}, f)
        rep_bank = scan_checkpoint_file(disguised_bank_ckpt)
        assert rep_bank["checkpoint_passed"] is False and len(rep_bank["template_or_lookup_violations"]) >= 1
        results["test3_disguised_trees_and_template_banks_rejected"] = {"passed_expectation": True}

        # Test 4: Must PASS on a clean PyTorch `nn.Module` module + `.pt` checkpoint
        clean_dir = tmpdir / "clean_pkg"
        clean_dir.mkdir(parents=True, exist_ok=True)
        clean_py = clean_dir / "pure_neural_net.py"
        clean_py.write_text(
            '"""Clean pure-neural PyTorch module with zero WyckoffPrototypeBank or HistGradientBoosting."""\n'
            "from __future__ import annotations\n"
            "import numpy as np\n"
            "import torch\n"
            "import torch.nn as nn\n\n"
            "class CleanCrystalNet(nn.Module):\n"
            "    def __init__(self, d_in: int = 16, d_hid: int = 64) -> None:\n"
            "        super().__init__()\n"
            "        self.net = nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Linear(d_hid, 3))\n\n"
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
            "        return self.net(x)\n\n"
            "def predict_structure(image_uint8: np.ndarray, composition: str, model: CleanCrystalNet) -> dict:\n"
            "    x = torch.zeros((1, 16), dtype=torch.float32)\n"
            "    out = model(x).detach().cpu().numpy()\n"
            "    return {'composition': composition, 'coords': out}\n",
            encoding="utf-8",
        )
        clean_pt = clean_dir / "clean_fold0.pt"
        _create_synthetic_torch_zip_checkpoint(
            clean_pt,
            {
                "net.0.weight": np.random.default_rng(0).standard_normal((64, 16)).astype(np.float32),
                "net.0.bias": np.zeros((64,), dtype=np.float32),
                "net.2.weight": np.random.default_rng(1).standard_normal((3, 64)).astype(np.float32),
                "net.2.bias": np.zeros((3,), dtype=np.float32),
            },
            extra_meta={"scheme": "rep_folds", "fold": 0, "epoch": 120, "val_a_mae": 0.0123},
        )
        clean_gate = run_eligibility_verification(
            code_paths=[clean_dir],
            checkpoint_paths=[clean_pt],
            repo_root=repo_root,
            require_checkpoints=True,
        )
        assert clean_gate["overall_neural_eligibility_passed"] is True, (
            f"Self-test error: clean neural module/ckpt failed: {json.dumps(clean_gate, indent=2)}"
        )
        results["test4_clean_nn_module_and_pt_ckpt_passed"] = {
            "passed_expectation": True,
            "total_floating_params": clean_gate["checkpoint_audits"][0]["total_floating_params"],
        }

        # Test 5: Also verify current live `src/neural_gen/**` workspace modules
        live_rep = run_eligibility_verification(
            code_paths=[repo_root / "src" / "neural_gen", repo_root / "scripts" / "neural_gen"],
            repo_root=repo_root,
            auto_discover_checkpoints=True,
            require_checkpoints=False,
        )
        results["test5_live_neural_gen_workspace"] = {
            "overall_passed": live_rep["overall_neural_eligibility_passed"],
            "seed_python_files_count": live_rep["code_audit"]["seed_python_files_count"],
            "total_transitive_python_files_scanned": live_rep["code_audit"]["total_transitive_python_files_scanned"],
            "checkpoints_scanned_count": live_rep["checkpoints_scanned_count"],
            "code_scan_passed": live_rep["code_audit"]["code_scan_passed"],
            "prose_hygiene_hits_count": live_rep["code_audit"]["prose_hygiene_hits_count"],
        }
        if not live_rep["overall_neural_eligibility_passed"]:
            results["test5_live_neural_gen_details"] = live_rep
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Verify pure-neural eligibility (zero GBDT/trees, zero template retrieval, zero test/id leakage)."
    )
    ap.add_argument(
        "--code-paths",
        nargs="*",
        default=None,
        help="Python files or directories to scan (default: src/neural_gen scripts/neural_gen).",
    )
    ap.add_argument(
        "--checkpoints",
        nargs="*",
        default=None,
        help="Serialized checkpoint files (.pt/.pth/.pkl/.pkl.gz) or directories to scan.",
    )
    ap.add_argument(
        "--no-auto-checkpoints",
        action="store_true",
        help="Disable automatic checkpoint discovery under --code-paths when --checkpoints is omitted.",
    )
    ap.add_argument(
        "--require-checkpoints",
        action="store_true",
        help="Fail verification if zero checkpoint files are found/scanned.",
    )
    ap.add_argument(
        "--strict-prose",
        action="store_true",
        help="Also fail exit code if internal agent handles or board markers appear in source/notes.",
    )
    ap.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional path to write full JSON compliance report.",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in verification confirming FAIL on v3 and PASS on clean PyTorch nn.Module + live workspace.",
    )
    args = ap.parse_args()

    if args.self_test:
        st_rep = run_builtin_self_test(repo_root=REPO_ROOT)
        print(json.dumps(st_rep, indent=2))
        if not st_rep.get("test5_live_neural_gen_workspace", {}).get("overall_passed", True):
            sys.exit(1)
        return

    c_paths = [Path(p) for p in args.code_paths] if args.code_paths is not None else None
    k_paths = [Path(p) for p in args.checkpoints] if args.checkpoints is not None else None
    out_p = Path(args.out_json) if args.out_json else None

    rep = run_eligibility_verification(
        code_paths=c_paths,
        checkpoint_paths=k_paths,
        repo_root=REPO_ROOT,
        auto_discover_checkpoints=not args.no_auto_checkpoints,
        require_checkpoints=bool(args.require_checkpoints),
        strict_prose=bool(args.strict_prose),
        out_json=out_p,
    )
    print(json.dumps(rep, indent=2))
    if not rep["overall_neural_eligibility_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
