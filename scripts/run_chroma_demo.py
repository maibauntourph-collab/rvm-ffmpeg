#!/usr/bin/env python3
"""Chroma-key demo: remove a solid background colour and composite over a new one.

Designed for studio shots against a saturated red / green / blue wall where
RVM's human-only segmentation would miss large props (gold wings, ropes,
swing seats). A simple HSV threshold + feathering produces a clean alpha
matte over solid backdrops in seconds.

Hue ranges for red wrap around 0/180; this helper accepts either a single
range or a paired wrap-around range via ``--lower2``/``--upper2``.

Usage::

    # Red background, composite onto a portrait studio loop
    python scripts/run_chroma_demo.py \
        --input "samples/RVM SOURCE.mp4" \
        --background backgrounds/portrait_loop.mp4 \
        --lower 0,120,60 --upper 12,255,255 \
        --lower2 168,120,60 --upper2 180,255,255

    # Same, but pure green for chroma-key delivery (downstream keys it out)
    python scripts/run_chroma_demo.py --input ... --background green
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.compositor.ffmpeg_writer import CompositorConfig, FFmpegCompositor  # noqa: E402
from rvm_pipeline.utils.report import RunReport, write_report  # noqa: E402


def _parse_triplet(s: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 ints separated by commas, got {s!r}")
    return tuple(parts)  # type: ignore[return-value]


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chroma-key composite demo.")
    p.add_argument("--input", required=True)
    p.add_argument("--background", default="green",
                   help="solid colour (#rrggbb / name) or video path")
    p.add_argument("--lower", default="0,120,60", help="primary HSV lower bound")
    p.add_argument("--upper", default="12,255,255", help="primary HSV upper bound")
    p.add_argument("--lower2", default="", help="optional second HSV lower (for hue wrap, e.g. red)")
    p.add_argument("--upper2", default="", help="optional second HSV upper")
    p.add_argument("--feather", type=int, default=5, help="kill-mask blur radius")
    p.add_argument("--spill", type=float, default=0.0,
                   help="spill desaturation strength on near-key pixels (0..1)")
    p.add_argument("--encoder", default="libx264", choices=["libx264", "nvenc"])
    p.add_argument("--output-name", default="")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


def _kill_mask(frame_bgr: np.ndarray, lo1, up1, lo2, up2, feather: int) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo1, np.uint8), np.array(up1, np.uint8))
    if lo2 is not None and up2 is not None:
        m = cv2.bitwise_or(m, cv2.inRange(hsv, np.array(lo2, np.uint8), np.array(up2, np.uint8)))
    if feather > 0:
        k = feather * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), 0)
    return m.astype(np.float32) / 255.0


def _despill(frame_bgr: np.ndarray, kill: np.ndarray, strength: float) -> np.ndarray:
    """Reduce red-channel contamination near the matte edge.

    For red keys, where ``kill`` is non-zero but the pixel survived, pull the
    red channel down toward the average of green and blue.
    """
    if strength <= 0:
        return frame_bgr
    bgr = frame_bgr.astype(np.float32)
    edge = (kill > 0.05) & (kill < 0.95)
    target = (bgr[..., 0] + bgr[..., 1]) / 2.0
    new_red = bgr[..., 2] * (1.0 - strength) + target * strength
    bgr[..., 2] = np.where(edge, new_red, bgr[..., 2])
    return np.clip(bgr, 0, 255).astype(np.uint8)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if not os.path.isfile(args.input):
        print(f"Input clip not found: {args.input}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Could not open input: {args.input}", file=sys.stderr)
        return 2
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    lo1 = _parse_triplet(args.lower)
    up1 = _parse_triplet(args.upper)
    lo2 = _parse_triplet(args.lower2) if args.lower2 else None
    up2 = _parse_triplet(args.upper2) if args.upper2 else None

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_name = args.output_name or f"Chroma_{stamp}.mp4"
    if not out_name.endswith(".mp4"):
        out_name += ".mp4"
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, out_name)
    report_path = os.path.join(args.report_dir, out_name.replace(".mp4", ".md"))

    comp_cfg = CompositorConfig(
        width=width, height=height, fps=fps,
        output_path=output_path, background=args.background, encoder=args.encoder,
    )

    started = datetime.now()
    t0 = time.monotonic()
    frames = 0

    print(f"[chroma] {width}x{height} @ {fps:g}fps  bg={args.background}")
    print(f"[chroma] writing → {output_path}")

    cap = cv2.VideoCapture(args.input)
    try:
        with FFmpegCompositor(comp_cfg) as comp:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                kill = _kill_mask(frame, lo1, up1, lo2, up2, args.feather)
                alpha = np.clip(1.0 - kill, 0.0, 1.0)
                fgr = _despill(frame, kill, args.spill)
                comp.write(fgr, alpha)
                frames += 1
                if args.max_frames and frames >= args.max_frames:
                    break
    finally:
        cap.release()

    elapsed = time.monotonic() - t0
    finished = datetime.now()

    notes = (f"Chroma-key range: lower={args.lower} upper={args.upper}"
             + (f"; lower2={args.lower2} upper2={args.upper2}" if lo2 else "")
             + f"; feather={args.feather}; spill={args.spill}")
    report = RunReport(
        output_video=output_path,
        source_kind="file",
        source_target=args.input,
        width=width,
        height=height,
        fps=fps,
        matting_backend="chroma-key",
        encoder=args.encoder,
        frames=frames,
        elapsed_seconds=elapsed,
        color_guard=False,
        roi_protect=False,
        background=args.background,
        started_at=started,
        finished_at=finished,
        notes=notes,
    )
    write_report(report_path, report)
    print(f"[chroma] frames={frames} avg_fps={report.average_fps:.2f}")
    print(f"[chroma] report → {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
