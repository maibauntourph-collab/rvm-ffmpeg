#!/usr/bin/env python3
"""Download a Robust Video Matting TorchScript checkpoint into ./models.

Usage::

    python scripts/download_rvm_model.py            # mobilenetv3 fp32
    python scripts/download_rvm_model.py --variant resnet50
    python scripts/download_rvm_model.py --variant mobilenetv3 --precision fp16

URLs come from the RVM v1.0.0 release on GitHub. If the upstream layout
changes you can override with ``--url``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

DEFAULT_URLS = {
    ("mobilenetv3", "fp32"): "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.torchscript",
    ("mobilenetv3", "fp16"): "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp16.torchscript",
    ("resnet50", "fp32"): "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.torchscript",
    ("resnet50", "fp16"): "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp16.torchscript",
}


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download an RVM TorchScript checkpoint.")
    p.add_argument("--variant", choices=["mobilenetv3", "resnet50"], default="mobilenetv3")
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--url", default="", help="override download URL")
    p.add_argument("--force", action="store_true", help="re-download even if file exists")
    return p.parse_args(argv)


def _progress(block_num, block_size, total_size):
    if total_size <= 0:
        return
    fetched = min(block_num * block_size, total_size)
    pct = fetched * 100 / total_size
    sys.stderr.write(f"\r  {fetched / 1e6:6.1f} / {total_size / 1e6:6.1f} MB  ({pct:5.1f}%)")
    sys.stderr.flush()


def main(argv=None) -> int:
    args = _parse_args(argv)
    url = args.url or DEFAULT_URLS.get((args.variant, args.precision))
    if not url:
        print(f"No default URL for ({args.variant}, {args.precision}); pass --url.", file=sys.stderr)
        return 2

    os.makedirs(args.out_dir, exist_ok=True)
    filename = url.rsplit("/", 1)[-1]
    target = os.path.join(args.out_dir, filename)

    if os.path.exists(target) and not args.force:
        print(f"Already present: {target}")
        return 0

    print(f"Downloading {url}\n  → {target}")
    try:
        urllib.request.urlretrieve(url, target, reporthook=_progress)
    except Exception as e:
        print(f"\nDownload failed: {e}", file=sys.stderr)
        if os.path.exists(target):
            os.remove(target)
        return 1
    sys.stderr.write("\n")

    digest = hashlib.sha256()
    with open(target, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    print(f"sha256: {digest.hexdigest()}")
    print(f"size:   {os.path.getsize(target) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
