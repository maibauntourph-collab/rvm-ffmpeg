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


def _auto_detect_key(input_path: str, sample_frames: int = 8, border_pct: float = 0.10):
    """Sample border pixels and infer the dominant chroma range.

    Returns ``(lo1, up1, lo2, up2_or_none)``. Border-strip sampling assumes the
    studio backdrop fills the frame edges — true for typical chroma shoots.
    Hue wrap-around (red) is detected when the histogram has mass at both ends
    of the 0..180 range.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open: {input_path}")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or sample_frames
    step = max(1, n_total // sample_frames)
    pixels: list[np.ndarray] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if i % step == 0:
            h, w = frame.shape[:2]
            bw = max(2, int(w * border_pct))
            bh = max(2, int(h * border_pct))
            strips = [
                frame[:bh, :, :].reshape(-1, 3),
                frame[-bh:, :, :].reshape(-1, 3),
                frame[:, :bw, :].reshape(-1, 3),
                frame[:, -bw:, :].reshape(-1, 3),
            ]
            pixels.append(np.concatenate(strips, axis=0))
        i += 1
        if len(pixels) >= sample_frames:
            break
    cap.release()
    if not pixels:
        raise RuntimeError(f"No frames sampled from {input_path}")

    bgr = np.concatenate(pixels, axis=0)
    hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)

    # Drop dark / unsaturated pixels — backdrops are saturated, props/shadows aren't.
    keep = (hsv[:, 1] > 80) & (hsv[:, 2] > 50)
    if keep.sum() < 64:
        keep = (hsv[:, 1] > 40) & (hsv[:, 2] > 30)
    sel = hsv[keep]
    if len(sel) == 0:
        raise RuntimeError("No saturated border pixels — cannot auto-detect key.")

    # Circular hue histogram → find the dominant hue (mode) on a smoothed curve.
    h_hist = np.bincount(sel[:, 0], minlength=180).astype(np.float32)
    kernel = np.ones(7, dtype=np.float32) / 7.0
    h_smooth = np.convolve(np.concatenate([h_hist[-3:], h_hist, h_hist[:3]]), kernel, mode="valid")
    mode_h = int(np.argmax(h_smooth))

    # Restrict to pixels close (circular distance) to the mode, then derive bounds.
    circ_dist = np.minimum(np.abs(sel[:, 0].astype(int) - mode_h), 180 - np.abs(sel[:, 0].astype(int) - mode_h))
    near = sel[circ_dist <= 12]
    if len(near) < 64:
        near = sel
    s_lo = max(60, int(np.percentile(near[:, 1], 5)) - 15)
    v_lo = max(20, int(np.percentile(near[:, 2], 2)) - 15)
    v_hi = 255
    h_pad = 10

    h_lo = mode_h - h_pad
    h_hi = mode_h + h_pad
    if h_lo < 0:
        return ((0, s_lo, v_lo), (h_hi, 255, v_hi),
                (180 + h_lo, s_lo, v_lo), (180, 255, v_hi))
    if h_hi > 180:
        return ((h_lo, s_lo, v_lo), (180, 255, v_hi),
                (0, s_lo, v_lo), (h_hi - 180, 255, v_hi))
    return (h_lo, s_lo, v_lo), (h_hi, 255, v_hi), None, None


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chroma-key composite demo.")
    p.add_argument("--input", required=True)
    p.add_argument("--background", default="green",
                   help="solid colour (#rrggbb / name) or video path")
    p.add_argument("--lower", default="0,120,60", help="primary HSV lower bound")
    p.add_argument("--upper", default="12,255,255", help="primary HSV upper bound")
    p.add_argument("--lower2", default="", help="optional second HSV lower (for hue wrap, e.g. red)")
    p.add_argument("--upper2", default="", help="optional second HSV upper")
    p.add_argument("--auto", action="store_true",
                   help="auto-detect chroma range from border pixel sampling")
    p.add_argument("--auto-samples", type=int, default=8,
                   help="frames to sample for --auto")
    p.add_argument("--auto-border", type=float, default=0.10,
                   help="fraction of width/height treated as border for --auto")
    p.add_argument("--feather", type=int, default=5, help="kill-mask blur radius")
    p.add_argument("--erode-kill", type=int, default=0,
                   help="erode the kill mask by N px before feathering (saves small reddish features like polka dots)")
    p.add_argument("--protect-lower", default="",
                   help="optional HSV lower for foreground colour to force-keep (e.g. gold)")
    p.add_argument("--protect-upper", default="",
                   help="optional HSV upper for foreground colour to force-keep")
    p.add_argument("--protect-feather", type=int, default=4,
                   help="blur radius for the protect mask")
    p.add_argument("--spill", type=float, default=0.0,
                   help="spill desaturation strength on near-key pixels (0..1)")
    p.add_argument("--encoder", default="libx264", choices=["libx264", "nvenc"])
    p.add_argument("--output-name", default="")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


def _kill_mask(frame_bgr: np.ndarray, lo1, up1, lo2, up2,
               feather: int, erode_px: int = 0) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo1, np.uint8), np.array(up1, np.uint8))
    if lo2 is not None and up2 is not None:
        m = cv2.bitwise_or(m, cv2.inRange(hsv, np.array(lo2, np.uint8), np.array(up2, np.uint8)))
    if erode_px > 0:
        # Morphological open spares small isolated red islands (polka dots, lips, etc.)
        k = max(1, erode_px) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    if feather > 0:
        kf = feather * 2 + 1
        m = cv2.GaussianBlur(m, (kf, kf), 0)
    return m.astype(np.float32) / 255.0


def _protect_mask(frame_bgr: np.ndarray, lo, up, feather: int) -> np.ndarray:
    if lo is None or up is None:
        return None
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(up, np.uint8))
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

    if args.auto:
        lo1, up1, lo2, up2 = _auto_detect_key(
            args.input, sample_frames=args.auto_samples, border_pct=args.auto_border,
        )
        print(f"[chroma] auto-detected key: lower={lo1} upper={up1}"
              + (f"  lower2={lo2} upper2={up2}" if lo2 is not None else ""))
    else:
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

    protect_lo = _parse_triplet(args.protect_lower) if args.protect_lower else None
    protect_up = _parse_triplet(args.protect_upper) if args.protect_upper else None

    cap = cv2.VideoCapture(args.input)
    try:
        with FFmpegCompositor(comp_cfg) as comp:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                kill = _kill_mask(frame, lo1, up1, lo2, up2,
                                  args.feather, erode_px=args.erode_kill)
                if protect_lo is not None:
                    keep = _protect_mask(frame, protect_lo, protect_up, args.protect_feather)
                    kill = np.clip(kill - keep, 0.0, 1.0)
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
