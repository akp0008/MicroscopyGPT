#!/usr/bin/env python3
"""Download and SHA256-verify the frozen CondCrystalFlowV3 10-fold bundle.

Default release asset URL:
  https://github.com/akp0008/MicroscopyGPT/releases/download/v3.0.0-atomgen/condcrystalflow_v3_bundle.pkl.gz

Override for local clean-checkout verification prior to GitHub Release upload:
  CONDCRYSTALFLOW_BUNDLE_URL="file:///path/to/condcrystalflow_v3_bundle.pkl.gz"
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_PATH = REPO_ROOT / "src" / "generative" / "model" / "outputs" / "condcrystalflow_v3_bundle.pkl.gz"
DEFAULT_BUNDLE_URL = (
    "https://github.com/akp0008/MicroscopyGPT/releases/download/v3.0.0-atomgen/condcrystalflow_v3_bundle.pkl.gz"
)
EXPECTED_BUNDLE_SHA256 = "da35ef980bdf4707216bb52dc393c2cb6efd592408df63b379b8dc9be3c1ddd4"
EXPECTED_BUNDLE_BYTES = 619079391


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_urllib(url: str, tmp_path: Path) -> None:
    if url.startswith("file://"):
        src = Path(urllib.request.url2pathname(url[len("file://") :]))
        if not src.exists():
            raise FileNotFoundError(f"Local bundle file not found: {src}")
        shutil.copyfile(src, tmp_path)
        return

    req = urllib.request.Request(url, headers={"User-Agent": "MicroscopyGPT-GenBundleFetcher/3.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_f:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        next_report = 32 * (1 << 20)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_report:
                if total > 0:
                    pct = 100.0 * downloaded / total
                    print(
                        f"[download_generative_bundle] {downloaded / (1 << 20):.1f} / "
                        f"{total / (1 << 20):.1f} MiB ({pct:.1f}%)",
                        flush=True,
                    )
                else:
                    print(
                        f"[download_generative_bundle] {downloaded / (1 << 20):.1f} MiB downloaded",
                        flush=True,
                    )
                next_report += 32 * (1 << 20)


def _download_with_curl(url: str, tmp_path: Path) -> None:
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("Neither urllib download nor curl succeeded.")
    subprocess.run([curl_bin, "-fL", "--retry", "3", "-o", str(tmp_path), url], check=True)


def ensure_frozen_generative_bundle(
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    url: str = "",
    expected_sha256: str = EXPECTED_BUNDLE_SHA256,
    force_download: bool = False,
) -> Path:
    bundle_path = Path(bundle_path)
    resolved_url = (url or os.environ.get("CONDCRYSTALFLOW_BUNDLE_URL", "") or DEFAULT_BUNDLE_URL).strip()
    expected_sha256 = expected_sha256.lower().strip()

    if bundle_path.exists() and not force_download:
        actual = sha256_file(bundle_path)
        if actual != expected_sha256:
            raise RuntimeError(
                f"Existing bundle SHA256 mismatch at {bundle_path}\n"
                f"  Expected: {expected_sha256}\n"
                f"  Actual:   {actual}\n"
                f"Refusing to proceed with non-frozen model weights."
            )
        print(
            f"[download_generative_bundle] Verified existing frozen bundle "
            f"({bundle_path.stat().st_size / (1 << 20):.2f} MiB, SHA256={actual[:16]}... OK).",
            flush=True,
        )
        return bundle_path

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_suffix(bundle_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    print(f"[download_generative_bundle] Fetching frozen bundle from:\n  {resolved_url}", flush=True)
    try:
        try:
            _download_with_urllib(resolved_url, tmp_path)
        except (urllib.error.URLError, OSError) as err:
            if resolved_url.startswith("file://"):
                raise
            print(f"[download_generative_bundle] urllib fallback to curl ({err})...", flush=True)
            if tmp_path.exists():
                tmp_path.unlink()
            _download_with_curl(resolved_url, tmp_path)

        actual = sha256_file(tmp_path)
        if actual != expected_sha256:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded bundle SHA256 mismatch\n"
                f"  Expected: {expected_sha256}\n"
                f"  Actual:   {actual}"
            )
        os.replace(tmp_path, bundle_path)
        print(
            f"[download_generative_bundle] Verified bundle ({bundle_path.stat().st_size} bytes, SHA256={actual}).",
            flush=True,
        )
        return bundle_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and SHA256-verify frozen CondCrystalFlowV3 bundle.")
    ap.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    ap.add_argument("--url", type=str, default="")
    ap.add_argument("--expected-sha256", type=str, default=EXPECTED_BUNDLE_SHA256)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ensure_frozen_generative_bundle(
        bundle_path=Path(args.bundle),
        url=args.url,
        expected_sha256=args.expected_sha256,
        force_download=bool(args.force),
    )


if __name__ == "__main__":
    main()
