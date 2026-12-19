#!/usr/bin/env python3
"""Target-free verifier comparing a regenerated submission `.csv.zip` against the frozen archive.

Verifies:
  1. Both archives contain sole member `AI-AtomGen-stem_a-c2db-test-mae.csv`.
  2. Exact 2-column header `id,prediction` and 352 finite rows.
  3. Exact 1-to-1 ordered `id` match.
  4. `max_abs_diff == 0.0` across all 352 predictions.
  5. Inner CSV SHA256 and outer `.csv.zip` SHA256 match against the frozen archive
     (`a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446`).

Scope:
  - Compares archive structure, test ID ordering, numeric prediction values, and SHA256 digests only.
  - Does not read test ground-truth targets, benchmark archives, or test caption/message fields.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_ZIP = (
    REPO_ROOT / "contributions" / "iitr_physics_crystvarpro" / "AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
)
EXPECTED_INNER_CSV = "AI-AtomGen-stem_a-c2db-test-mae.csv"
EXPECTED_FROZEN_ZIP_SHA256 = "a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446"
EXPECTED_TEST_ROWS = 352


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_submission_zip(zip_path: Path) -> Tuple[str, str, List[str], List[float]]:
    if not zip_path.exists():
        raise FileNotFoundError(f"Submission zip not found: {zip_path}")
    outer_sha = sha256_file(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if names != [EXPECTED_INNER_CSV]:
            raise ValueError(f"{zip_path}: expected sole zip member {[EXPECTED_INNER_CSV]}, got {names}")
        raw_csv = zf.read(EXPECTED_INNER_CSV)
    inner_sha = sha256_bytes(raw_csv)

    reader = csv.reader(io.StringIO(raw_csv.decode("utf-8")))
    header = next(reader, None)
    if header != ["id", "prediction"]:
        raise ValueError(f"{zip_path}: expected header ['id', 'prediction'], got {header}")

    ids: List[str] = []
    preds: List[float] = []
    for row_idx, row in enumerate(reader, start=1):
        if len(row) != 2:
            raise ValueError(f"{zip_path}: malformed row {row_idx}: {row}")
        rid, p_str = row[0].strip(), row[1].strip()
        val = float(p_str)
        if not math.isfinite(val):
            raise ValueError(f"{zip_path}: non-finite prediction at {rid}: {p_str}")
        ids.append(rid)
        preds.append(val)

    if len(ids) != EXPECTED_TEST_ROWS or len(set(ids)) != EXPECTED_TEST_ROWS:
        raise ValueError(f"{zip_path}: expected {EXPECTED_TEST_ROWS} unique IDs, got {len(ids)} ({len(set(ids))} unique)")
    return outer_sha, inner_sha, ids, preds


def verify_frozen_predictions(
    candidate_zip: Path,
    reference_zip: Path = DEFAULT_REFERENCE_ZIP,
    tol: float = 0.0,
    require_exact_zip_sha: bool = True,
) -> Dict[str, Any]:
    cand_zip_sha, cand_csv_sha, cand_ids, cand_preds = _read_submission_zip(Path(candidate_zip))
    ref_zip_sha, ref_csv_sha, ref_ids, ref_preds = _read_submission_zip(Path(reference_zip))

    exact_id_order = cand_ids == ref_ids
    exact_id_set = set(cand_ids) == set(ref_ids)
    if exact_id_order:
        diffs = [abs(a - b) for a, b in zip(cand_preds, ref_preds)]
    elif exact_id_set:
        ref_map = dict(zip(ref_ids, ref_preds))
        diffs = [abs(p - ref_map[i]) for i, p in zip(cand_ids, cand_preds)]
    else:
        raise ValueError("Candidate and reference test ID sets do not match!")

    max_abs_diff = max(diffs) if diffs else 0.0
    mean_abs_diff = (sum(diffs) / len(diffs)) if diffs else 0.0
    csv_sha_match = cand_csv_sha == ref_csv_sha
    zip_sha_match = cand_zip_sha == ref_zip_sha
    matches_frozen_const = ref_zip_sha == EXPECTED_FROZEN_ZIP_SHA256

    passed = (
        exact_id_order
        and (max_abs_diff <= tol)
        and matches_frozen_const
        and (zip_sha_match if require_exact_zip_sha else True)
    )
    return {
        "passed": passed,
        "n_rows": len(cand_ids),
        "exact_id_order_match": exact_id_order,
        "max_abs_diff_A": max_abs_diff,
        "mean_abs_diff_A": mean_abs_diff,
        "candidate_zip_sha256": cand_zip_sha,
        "reference_zip_sha256": ref_zip_sha,
        "expected_frozen_zip_sha256": EXPECTED_FROZEN_ZIP_SHA256,
        "exact_zip_sha256_match": zip_sha_match,
        "exact_inner_csv_sha256_match": csv_sha_match,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify regenerated submission zip against frozen predictions (target-free).")
    ap.add_argument("--candidate", type=str, required=True, help="Path to regenerated .csv.zip to verify.")
    ap.add_argument("--reference", type=str, default=str(DEFAULT_REFERENCE_ZIP), help="Path to frozen reference .csv.zip.")
    ap.add_argument("--tol", type=float, default=0.0, help="Maximum allowed absolute prediction difference (default: 0.0).")
    ap.add_argument("--allow-rezipped", action="store_true", help="Allow outer zip metadata difference if inner predictions match.")
    ap.add_argument("--out-json", type=str, default="", help="Optional path to save verification JSON report.")
    args = ap.parse_args()

    res = verify_frozen_predictions(
        candidate_zip=Path(args.candidate),
        reference_zip=Path(args.reference),
        tol=args.tol,
        require_exact_zip_sha=not args.allow_rezipped,
    )
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    if not res["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
