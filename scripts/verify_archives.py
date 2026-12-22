#!/usr/bin/env python3
"""Structural and parity checker for the seven AtomGen C2DB STEM `.csv.zip` submission archives.

Validates archive format and internal consistency without reading test ground-truth targets:
  1. All seven `AI-AtomGen-stem*-c2db-test-*.csv.zip` files exist and contain the expected
     single CSV member (`AI-AtomGen-stem*-c2db-test-*.csv`).
  2. Each CSV has header `id,prediction`, `expected_rows` (default 352) unique IDs, and
     identical ID ordering across all seven archives.
  3. Every POSCAR entry in `AI-AtomGen-stem-c2db-test-rmse.csv.zip` parses via
     `jarvis.io.vasp.inputs.Poscar.from_string(pred.replace("\\\\n", "\\n")).atoms` with
     positive cell volume, finite fractional coordinates, and no commas.
  4. POSCAR-derived lattice parameters (`a, b, c, alpha, beta, gamma`) match the six scalar
     archives within `scalar_consistency_tol` (default `1e-12`).
  5. When `--reference-dir` is provided, compares ID order, scalar differences (default
     `--scalar-tol 0.0`), exact POSCAR string equality (unless `--allow-nonexact-poscar`),
     and CSV/ZIP SHA-256 digests (unless `--allow-nonexact-sha`).

CLI usage:
  python scripts/verify_archives.py --candidate-dir <dir> [--reference-dir <ref_dir>] [--scalar-tol 0.0] [--allow-nonexact-poscar] [--allow-nonexact-sha] [--out-json <report.json>]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRIB_DIR = REPO_ROOT / "contributions" / "iitr_physics_condcrystalflow"
EXPECTED_TEST_ROWS = 352

ARCHIVE_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("stem", "AI-AtomGen-stem-c2db-test-rmse.csv.zip", "AI-AtomGen-stem-c2db-test-rmse.csv"),
    ("stem_a", "AI-AtomGen-stem_a-c2db-test-mae.csv.zip", "AI-AtomGen-stem_a-c2db-test-mae.csv"),
    ("stem_b", "AI-AtomGen-stem_b-c2db-test-mae.csv.zip", "AI-AtomGen-stem_b-c2db-test-mae.csv"),
    ("stem_c", "AI-AtomGen-stem_c-c2db-test-mae.csv.zip", "AI-AtomGen-stem_c-c2db-test-mae.csv"),
    ("stem_alpha", "AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip", "AI-AtomGen-stem_alpha-c2db-test-mae.csv"),
    ("stem_beta", "AI-AtomGen-stem_beta-c2db-test-mae.csv.zip", "AI-AtomGen-stem_beta-c2db-test-mae.csv"),
    ("stem_gamma", "AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip", "AI-AtomGen-stem_gamma-c2db-test-mae.csv"),
)

SCALAR_ATTRS: Tuple[Tuple[str, str], ...] = (
    ("stem_a", "a"),
    ("stem_b", "b"),
    ("stem_c", "c"),
    ("stem_alpha", "alpha"),
    ("stem_beta", "beta"),
    ("stem_gamma", "gamma"),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_archive(zip_path: Path, expected_csv: str, is_scalar: bool, expected_rows: int) -> Dict[str, Any]:
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    outer_sha = sha256_file(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if names != [expected_csv]:
            raise ValueError(f"{zip_path}: expected sole member {[expected_csv]}, got {names}")
        raw_csv = zf.read(expected_csv)
    inner_sha = sha256_bytes(raw_csv)

    reader = csv.reader(io.StringIO(raw_csv.decode("utf-8")))
    header = next(reader, None)
    if header != ["id", "prediction"]:
        raise ValueError(f"{zip_path}: expected header ['id', 'prediction'], got {header}")

    ids: List[str] = []
    vals: List[Any] = []
    for ridx, row in enumerate(reader, start=1):
        if len(row) != 2:
            raise ValueError(f"{zip_path}: malformed row {ridx} (len={len(row)})")
        rid = row[0].strip()
        raw_p = row[1]
        if is_scalar:
            fv = float(raw_p.strip())
            if not math.isfinite(fv):
                raise ValueError(f"{zip_path}: non-finite scalar at {rid}: {raw_p!r}")
            vals.append(fv)
        else:
            if "," in raw_p:
                raise ValueError(f"{zip_path}: comma found inside POSCAR string at {rid}")
            vals.append(raw_p)
        ids.append(rid)

    if len(ids) != expected_rows or len(set(ids)) != expected_rows:
        raise ValueError(
            f"{zip_path}: expected {expected_rows} unique rows, got {len(ids)} ({len(set(ids))} unique)"
        )
    return {
        "zip_path": str(zip_path),
        "zip_sha256": outer_sha,
        "csv_sha256": inner_sha,
        "zip_bytes": zip_path.stat().st_size,
        "ids": ids,
        "vals": vals,
    }


def verify_archive_dir(
    archive_dir: Path,
    expected_rows: int = EXPECTED_TEST_ROWS,
    scalar_consistency_tol: float = 1e-12,
) -> Dict[str, Any]:
    from jarvis.io.vasp.inputs import Poscar

    archive_dir = Path(archive_dir)
    loaded: Dict[str, Dict[str, Any]] = {}
    for key, zname, cname in ARCHIVE_SPECS:
        loaded[key] = _read_archive(archive_dir / zname, cname, is_scalar=(key != "stem"), expected_rows=expected_rows)

    ref_ids = loaded["stem"]["ids"]
    for key, _, _ in ARCHIVE_SPECS[1:]:
        if loaded[key]["ids"] != ref_ids:
            raise ValueError(f"ID ordering mismatch between 'stem' and {key!r} in {archive_dir}")

    max_poscar_scalar_diff: Dict[str, float] = {k: 0.0 for k, _ in SCALAR_ATTRS}
    n_parse_ok = 0
    min_volume = float("inf")
    atom_counts: List[int] = []

    for i, (rid, poscar_escaped) in enumerate(zip(ref_ids, loaded["stem"]["vals"])):
        atoms = Poscar.from_string(poscar_escaped.replace("\\n", "\n")).atoms
        lat = atoms.lattice
        vol = float(lat.volume)
        if not math.isfinite(vol) or vol <= 0.0:
            raise ValueError(f"Non-positive POSCAR volume at {rid}: {vol}")
        if atoms.num_atoms < 1:
            raise ValueError(f"Empty POSCAR at {rid}")
        for coord in atoms.frac_coords:
            if not all(math.isfinite(float(x)) for x in coord):
                raise ValueError(f"Non-finite coordinate at {rid}: {coord}")
        min_volume = min(min_volume, vol)
        atom_counts.append(int(atoms.num_atoms))
        n_parse_ok += 1

        for skey, attr in SCALAR_ATTRS:
            lat_val = float(getattr(lat, attr))
            csv_val = float(loaded[skey]["vals"][i])
            diff = abs(lat_val - csv_val)
            if diff > max_poscar_scalar_diff[skey]:
                max_poscar_scalar_diff[skey] = diff

    consistency_passed = all(d <= scalar_consistency_tol for d in max_poscar_scalar_diff.values())
    summary = {
        "archive_dir": str(archive_dir),
        "n_rows": len(ref_ids),
        "poscar_parseable_count": n_parse_ok,
        "min_cell_volume_A3": round(min_volume, 4),
        "min_atom_count": min(atom_counts),
        "max_atom_count": max(atom_counts),
        "max_poscar_to_scalar_diff": max_poscar_scalar_diff,
        "poscar_to_scalar_consistent": consistency_passed,
        "archives": {
            zname: {
                "zip_sha256": loaded[key]["zip_sha256"],
                "csv_sha256": loaded[key]["csv_sha256"],
                "zip_bytes": loaded[key]["zip_bytes"],
            }
            for key, zname, _ in ARCHIVE_SPECS
        },
        "_loaded": loaded,
    }
    return summary


def compare_archive_dirs(
    candidate_dir: Path,
    reference_dir: Path,
    expected_rows: int = EXPECTED_TEST_ROWS,
    scalar_tol: float = 0.0,
    require_exact_poscar: bool = True,
    require_exact_sha: bool = True,
) -> Dict[str, Any]:
    cand = verify_archive_dir(candidate_dir, expected_rows=expected_rows)
    ref = verify_archive_dir(reference_dir, expected_rows=expected_rows)

    cand_l = cand.pop("_loaded")
    ref_l = ref.pop("_loaded")

    exact_id_order = cand_l["stem"]["ids"] == ref_l["stem"]["ids"]
    if not exact_id_order:
        raise ValueError("Candidate and reference ID ordering do not match.")

    n_exact_poscar = sum(int(a == b) for a, b in zip(cand_l["stem"]["vals"], ref_l["stem"]["vals"]))
    max_scalar_diffs: Dict[str, float] = {}
    mean_scalar_diffs: Dict[str, float] = {}
    for skey, _ in SCALAR_ATTRS:
        diffs = [abs(a - b) for a, b in zip(cand_l[skey]["vals"], ref_l[skey]["vals"])]
        max_scalar_diffs[skey] = max(diffs) if diffs else 0.0
        mean_scalar_diffs[skey] = (sum(diffs) / len(diffs)) if diffs else 0.0

    sha_matches = {
        zname: (
            cand["archives"][zname]["csv_sha256"] == ref["archives"][zname]["csv_sha256"]
            and cand["archives"][zname]["zip_sha256"] == ref["archives"][zname]["zip_sha256"]
        )
        for _, zname, _ in ARCHIVE_SPECS
    }

    passed = (
        cand["poscar_to_scalar_consistent"]
        and ref["poscar_to_scalar_consistent"]
        and exact_id_order
        and all(d <= scalar_tol for d in max_scalar_diffs.values())
        and (n_exact_poscar == expected_rows if require_exact_poscar else True)
        and (all(sha_matches.values()) if require_exact_sha else True)
    )
    return {
        "passed": passed,
        "n_rows": expected_rows,
        "exact_id_order_match": exact_id_order,
        "exact_poscar_match_count": n_exact_poscar,
        "max_scalar_diffs": max_scalar_diffs,
        "mean_scalar_diffs": mean_scalar_diffs,
        "exact_sha_matches": sha_matches,
        "candidate": cand,
        "reference": ref,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Target-free verifier for 7 AtomGen C2DB STEM archives.")
    ap.add_argument("--candidate-dir", type=str, required=True)
    ap.add_argument("--reference-dir", type=str, default="")
    ap.add_argument("--expected-rows", type=int, default=EXPECTED_TEST_ROWS)
    ap.add_argument("--scalar-tol", type=float, default=0.0)
    ap.add_argument("--allow-nonexact-poscar", action="store_true")
    ap.add_argument("--allow-nonexact-sha", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if args.reference_dir:
        report = compare_archive_dirs(
            candidate_dir=Path(args.candidate_dir),
            reference_dir=Path(args.reference_dir),
            expected_rows=int(args.expected_rows),
            scalar_tol=float(args.scalar_tol),
            require_exact_poscar=(not args.allow_nonexact_poscar),
            require_exact_sha=(not args.allow_nonexact_sha),
        )
        passed = bool(report["passed"])
    else:
        report = verify_archive_dir(Path(args.candidate_dir), expected_rows=int(args.expected_rows))
        report.pop("_loaded", None)
        passed = bool(report["poscar_to_scalar_consistent"])
        report["passed"] = passed

    if args.out_json:
        op = Path(args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
