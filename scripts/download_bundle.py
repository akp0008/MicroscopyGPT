#!/usr/bin/env python3
"""Download and SHA256-verify the frozen Phase 3 model bundle (`phase3_model_bundle.pkl`).

Default release asset URL:
  https://github.com/akp0008/MicroscopyGPT/releases/download/v1.0.0/phase3_model_bundle.pkl

Expected immutable SHA256 (frozen at scientific commit 988c9e465b0d51157e9288a56e36e93ddd26b5f7):
  968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_PATH = REPO_ROOT / "src" / "learning" / "outputs" / "phase3_model_bundle.pkl"
DEFAULT_BUNDLE_URL = (
    "https://github.com/akp0008/MicroscopyGPT/releases/download/v1.0.0/phase3_model_bundle.pkl"
)
EXPECTED_BUNDLE_SHA256 = "968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900"
EXPECTED_BUNDLE_BYTES = 332128023


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_urllib(url: str, tmp_path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "MicroscopyGPT-BundleFetcher/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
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
                        f"[download_bundle] {downloaded / (1 << 20):.1f} / {total / (1 << 20):.1f} MiB ({pct:.1f}%)",
                        flush=True,
                    )
                else:
                    print(f"[download_bundle] {downloaded / (1 << 20):.1f} MiB downloaded", flush=True)
                next_report += 32 * (1 << 20)


def _download_with_curl(url: str, tmp_path: Path) -> None:
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("Neither urllib HTTPS download nor `curl` succeeded.")
    subprocess.run([curl_bin, "-fL", "--retry", "3", "-o", str(tmp_path), url], check=True)


def ensure_frozen_bundle(
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    url: str = DEFAULT_BUNDLE_URL,
    expected_sha256: str = EXPECTED_BUNDLE_SHA256,
    force_download: bool = False,
) -> Path:
    bundle_path = Path(bundle_path)
    expected_sha256 = expected_sha256.lower().strip()

    if bundle_path.exists() and not force_download:
        actual = sha256_file(bundle_path)
        if actual != expected_sha256:
            raise RuntimeError(
                f"Existing bundle SHA256 mismatch at {bundle_path}!\n"
                f"  Expected: {expected_sha256}\n"
                f"  Actual:   {actual}\n"
                f"Refusing to proceed with non-frozen model weights."
            )
        print(
            f"[download_bundle] Verified existing frozen bundle ({bundle_path.stat().st_size / (1 << 20):.2f} MiB, "
            f"SHA256={actual[:16]}... OK).",
            flush=True,
        )
        return bundle_path

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_suffix(bundle_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    print(f"[download_bundle] Downloading frozen Phase 3 bundle from:\n  {url}", flush=True)
    try:
        try:
            _download_with_urllib(url, tmp_path)
        except (urllib.error.URLError, OSError) as err:
            print(f"[download_bundle] urllib fallback to curl ({err})...", flush=True)
            if tmp_path.exists():
                tmp_path.unlink()
            _download_with_curl(url, tmp_path)

        actual = sha256_file(tmp_path)
        if actual != expected_sha256:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded bundle SHA256 mismatch!\n"
                f"  Expected: {expected_sha256}\n"
                f"  Actual:   {actual}"
            )
        os.replace(tmp_path, bundle_path)
        print(
            f"[download_bundle] Download complete & SHA256 verified ({bundle_path.stat().st_size} bytes, "
            f"SHA256={actual}).",
            flush=True,
        )
        return bundle_path
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and verify frozen Phase 3 model bundle.")
    ap.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH), help="Target path for phase3_model_bundle.pkl.")
    ap.add_argument(
        "--url",
        type=str,
        default=os.environ.get("MICROSCOPYGPT_BUNDLE_URL", DEFAULT_BUNDLE_URL),
        help="Release asset URL.",
    )
    ap.add_argument("--sha256", type=str, default=EXPECTED_BUNDLE_SHA256, help="Expected SHA256 digest.")
    ap.add_argument("--verify-only", action="store_true", help="Only verify existing local bundle without downloading.")
    ap.add_argument("--force", action="store_true", help="Force re-download even if local bundle exists.")
    args = ap.parse_args()

    bp = Path(args.bundle)
    if args.verify_only:
        if not bp.exists():
            print(f"ERROR: Bundle does not exist at {bp}", file=sys.stderr)
            sys.exit(1)
        actual = sha256_file(bp)
        if actual != args.sha256.lower().strip():
            print(f"ERROR: SHA256 mismatch: expected {args.sha256}, got {actual}", file=sys.stderr)
            sys.exit(1)
        print(f"[download_bundle] Verified OK: {bp} (SHA256={actual})")
        return

    ensure_frozen_bundle(
        bundle_path=bp,
        url=args.url,
        expected_sha256=args.sha256,
        force_download=args.force,
    )


if __name__ == "__main__":
    main()
