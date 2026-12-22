#!/usr/bin/env python3
"""Download and extract pinned HuggingFace dataset `knc6/microscopygpt-c2db-stem`.

Pinned HuggingFace Dataset Revision:
  Repository: knc6/microscopygpt-c2db-stem
  Commit SHA: 0db756fb10712364f3f870e17dea2ae18442ee37

Pinned Split Parquets and SHA-256 Digests:
  - test (`data/test-00000-of-00001.parquet`, 352 rows):
      SHA256 = 201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d
  - train (`data/train-00000-of-00001.parquet`, 3,155 rows):
      SHA256 = f42c8853b99fac8c1d114baa1621f220171a6e4ee7967cf0b0ce5538df2cdddd

Split Extraction Behavior:
  - `--split train` downloads and verifies `train-00000-of-00001.parquet` (`3,155` rows)
    and writes `data/raw/extracted/train_records.jsonl` plus `train_images/*.png`.
  - `--split test` downloads and verifies `test-00000-of-00001.parquet` (`352` rows),
    projects only columns `["id", "image", "question"]` via `pyarrow.parquet.read_table(...)`
    (omitting `answer` and `messages`), and writes `data/raw/extracted/test_inputs.jsonl`
    plus `test_images/*.png` for `load_test_inputs()`.

CLI usage:
  python scripts/prepare_dataset.py --split {test,train,all} [--raw-dir data/raw] [--force]
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HF_DATASET_ID = "knc6/microscopygpt-c2db-stem"
HF_COMMIT_SHA = "0db756fb10712364f3f870e17dea2ae18442ee37"

TEST_PARQUET_URL = (
    f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/{HF_COMMIT_SHA}/data/test-00000-of-00001.parquet"
)
TRAIN_PARQUET_URL = (
    f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/{HF_COMMIT_SHA}/data/train-00000-of-00001.parquet"
)

EXPECTED_TEST_PARQUET_SHA256 = "201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d"
EXPECTED_TRAIN_PARQUET_SHA256 = "f42c8853b99fac8c1d114baa1621f220171a6e4ee7967cf0b0ce5538df2cdddd"
EXPECTED_TEST_COUNT = 352
EXPECTED_TRAIN_COUNT = 3155

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, expected_sha256: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_sha256 = expected_sha256.lower().strip()

    if dest.exists():
        cur = sha256_file(dest)
        if cur == expected_sha256:
            print(f"[prepare_dataset] Verified cached parquet {dest.name} (SHA256={cur[:16]}... OK).", flush=True)
            return dest
        dest.unlink()

    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()

    print(f"[prepare_dataset] Downloading pinned parquet:\n  {url}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MicroscopyGPT-DatasetPrep/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out_f.write(chunk)
    except (urllib.error.URLError, OSError) as err:
        curl_bin = shutil.which("curl")
        if not curl_bin:
            raise RuntimeError(f"Download failed and curl unavailable: {err}") from err
        if tmp.exists():
            tmp.unlink()
        subprocess.run([curl_bin, "-fL", "--retry", "3", "-o", str(tmp), url], check=True)

    actual = sha256_file(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Parquet SHA256 mismatch for {dest.name}.\n"
            f"  Expected: {expected_sha256}\n"
            f"  Actual:   {actual}"
        )
    os.replace(tmp, dest)
    print(f"[prepare_dataset] Downloaded & verified {dest.name} (SHA256={actual}).", flush=True)
    return dest


def _check_extracted_split_ready(extracted_dir: Path, split: str) -> bool:
    if split == "test":
        jsonl_p = extracted_dir / "test_inputs.jsonl"
        expected_n = EXPECTED_TEST_COUNT
        forbidden = {"answer", "caption", "target", "messages", "a", "b", "c", "gamma"}
    else:
        jsonl_p = extracted_dir / "train_records.jsonl"
        expected_n = EXPECTED_TRAIN_COUNT
        forbidden = set()

    if not jsonl_p.exists():
        return False
    try:
        lines = jsonl_p.read_text(encoding="utf-8").splitlines()
        if len(lines) != expected_n:
            return False
        for ln in lines:
            row = json.loads(ln)
            if forbidden.intersection(row.keys()):
                raise RuntimeError(f"Unexpected target keys in existing {jsonl_p}: {forbidden.intersection(row.keys())}")
            img_p = extracted_dir / row["image_relpath"]
            if not img_p.exists() or img_p.stat().st_size < 64:
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def _find_python_with_pyarrow() -> Optional[str]:
    candidates: List[str] = []
    env_py = os.environ.get("PARQUET_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    candidates.extend([
        sys.executable,
                shutil.which("python3") or "",
        "/usr/local/bin/python3",
        "/usr/bin/python3",
    ])
    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        p = Path(cand)
        if not (p.exists() and os.access(str(p), os.X_OK)):
            continue
        res = subprocess.run(
            [str(p), "-c", "import pyarrow.parquet, PIL"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            return str(p)
    # Fallback: pyarrow alone suffices because HuggingFace parquet image bytes retain PNG headers
    seen.clear()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        p = Path(cand)
        if not (p.exists() and os.access(str(p), os.X_OK)):
            continue
        res = subprocess.run(
            [str(p), "-c", "import pyarrow.parquet"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            return str(p)
    return None


def _write_png_bytes(img_struct: Any, out_png: Path) -> Optional[str]:
    if isinstance(img_struct, dict):
        raw_bytes = img_struct.get("bytes")
        orig_path = img_struct.get("path")
    else:
        raw_bytes = bytes(img_struct)
        orig_path = None

    if not raw_bytes:
        raise ValueError(f"Empty image bytes for {out_png}")

    if raw_bytes[:8] == PNG_MAGIC:
        out_png.write_bytes(raw_bytes)
    else:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.convert("L").save(out_png, format="PNG")
    return orig_path


def _extract_parquet_in_process(split: str, parquet_path: Path, extracted_dir: Path) -> None:
    import pyarrow.parquet as pq
    from src.crystalflownet.data.loader import parse_composition_from_question, parse_structure_caption

    if split == "test":
        # Project only input columns ["id", "image", "question"] for the test split (omitting answer/messages)
        table = pq.read_table(parquet_path, columns=["id", "image", "question"])
        assert table.column_names == ["id", "image", "question"]
        rows_py = table.to_pylist()
        if len(rows_py) != EXPECTED_TEST_COUNT:
            raise RuntimeError(f"Expected {EXPECTED_TEST_COUNT} test rows, got {len(rows_py)}")

        img_dir = extracted_dir / "test_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        jsonl_out = extracted_dir / "test_inputs.jsonl"
        tmp_jsonl = jsonl_out.with_suffix(".jsonl.part")
        with open(tmp_jsonl, "w", encoding="utf-8") as f:
            for item in rows_py:
                rid = str(item["id"])
                question = str(item["question"])
                comp = parse_composition_from_question(question)
                rel_img = f"test_images/{rid}.png"
                _write_png_bytes(item["image"], extracted_dir / rel_img)
                rec = {
                    "id": rid,
                    "image_relpath": rel_img,
                    "question": question,
                    "composition": comp,
                }
                f.write(json.dumps(rec) + "\n")
        os.replace(tmp_jsonl, jsonl_out)
        print(f"[prepare_dataset] Extracted {len(rows_py)} target-stripped test inputs -> {jsonl_out}", flush=True)

    elif split == "train":
        table = pq.read_table(parquet_path, columns=["id", "image", "question", "answer"])
        rows_py = table.to_pylist()
        if len(rows_py) != EXPECTED_TRAIN_COUNT:
            raise RuntimeError(f"Expected {EXPECTED_TRAIN_COUNT} train rows, got {len(rows_py)}")

        img_dir = extracted_dir / "train_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        jsonl_out = extracted_dir / "train_records.jsonl"
        tmp_jsonl = jsonl_out.with_suffix(".jsonl.part")
        with open(tmp_jsonl, "w", encoding="utf-8") as f:
            for item in rows_py:
                rid = str(item["id"])
                question = str(item["question"])
                caption = str(item["answer"])
                comp = parse_composition_from_question(question)
                parsed = parse_structure_caption(caption)
                rel_img = f"train_images/{rid}.png"
                orig_name = _write_png_bytes(item["image"], extracted_dir / rel_img)
                rec: Dict[str, Any] = {
                    "id": rid,
                    "image_relpath": rel_img,
                    "orig_image_name": orig_name,
                    "question": question,
                    "composition": comp,
                    "a": parsed["a"],
                    "b": parsed["b"],
                    "c": parsed["c"],
                    "alpha": parsed["alpha"],
                    "beta": parsed["beta"],
                    "gamma": parsed["gamma"],
                    "num_atoms": parsed["num_atoms"],
                    "caption": caption,
                    "elements": parsed["elements"],
                    "frac_coords": parsed["frac_coords"],
                    "miller_index": parsed["miller_index"],
                }
                f.write(json.dumps(rec) + "\n")
        os.replace(tmp_jsonl, jsonl_out)
        print(f"[prepare_dataset] Extracted {len(rows_py)} train records -> {jsonl_out}", flush=True)
    else:
        raise ValueError(f"Unknown split: {split!r}")


def prepare_split(split: str, raw_dir: Path, force: bool = False) -> None:
    extracted_dir = raw_dir / "extracted"
    if not force and _check_extracted_split_ready(extracted_dir, split):
        print(f"[prepare_dataset] Split '{split}' already extracted and verified at {extracted_dir}.", flush=True)
        return

    if split == "test":
        pq_dest = raw_dir / "huggingface" / "test-00000-of-00001.parquet"
        _download_file(TEST_PARQUET_URL, pq_dest, EXPECTED_TEST_PARQUET_SHA256)
    elif split == "train":
        pq_dest = raw_dir / "hf_snapshot" / "data" / "train-00000-of-00001.parquet"
        _download_file(TRAIN_PARQUET_URL, pq_dest, EXPECTED_TRAIN_PARQUET_SHA256)
    else:
        raise ValueError(f"Unsupported split: {split!r}")

    try:
        import pyarrow.parquet as _pq  # noqa: F401
        has_native_pyarrow = True
    except ImportError:
        has_native_pyarrow = False

    if has_native_pyarrow:
        _extract_parquet_in_process(split, pq_dest, extracted_dir)
    else:
        helper_py = _find_python_with_pyarrow()
        if not helper_py:
            raise RuntimeError(
                "pyarrow is required to unpack the HuggingFace Parquet file, and no Python interpreter "
                "with `pyarrow` was found. Install dependencies via `pip install -r requirements.txt`."
            )
        print(f"[prepare_dataset] Delegating Parquet column projection to {helper_py}...", flush=True)
        subprocess.run(
            [
                helper_py,
                str(Path(__file__).resolve()),
                "--_internal-extract-worker",
                "--split",
                split,
                "--parquet-path",
                str(pq_dest),
                "--extracted-dir",
                str(extracted_dir),
            ],
            check=True,
        )

    if not _check_extracted_split_ready(extracted_dir, split):
        raise RuntimeError(f"Post-extraction verification failed for split '{split}' in {extracted_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and extract pinned MicroscopyGPT C2DB STEM dataset splits.")
    ap.add_argument("--split", choices=["test", "train", "all"], default="test", help="Dataset split(s) to prepare.")
    ap.add_argument("--raw-dir", type=str, default=str(REPO_ROOT / "data" / "raw"), help="Target data/raw directory.")
    ap.add_argument("--force", action="store_true", help="Force re-extraction even if already present.")
    ap.add_argument("--_internal-extract-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--parquet-path", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--extracted-dir", type=str, default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._internal_extract_worker:
        _extract_parquet_in_process(args.split, Path(args.parquet_path), Path(args.extracted_dir))
        return

    raw_dir = Path(args.raw_dir)
    splits = ["test", "train"] if args.split == "all" else [args.split]
    for sp in splits:
        prepare_split(sp, raw_dir=raw_dir, force=args.force)


if __name__ == "__main__":
    main()
