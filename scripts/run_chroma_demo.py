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
from rvm_pipeline.matting.rvm_engine import MattingConfig, MattingEngine  # noqa: E402
from rvm_pipeline.preset import load_preset  # noqa: E402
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
    p.add_argument("--preset", default="",
                   help="JSON preset (presets/*.json). Sets chroma + objects + ROI in one go; "
                        "individual flags below still override.")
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
    p.add_argument("--lab-red-a", type=int, default=0,
                   help="if >0, also mark pixels with Lab a-channel above this "
                        "threshold as background (catches dark-red shadows on "
                        "the wall that HSV misses; try 150 for red walls)")
    p.add_argument("--r-dominance", type=float, default=0.0,
                   help="if >0, also kill pixels where R >= ratio * max(G,B); "
                        "1.6 catches saturated wall red anywhere in the frame "
                        "regardless of connectivity (skin/polka-dot/gold all "
                        "have R closer to G/B and survive)")
    p.add_argument("--r-dominance-floor", type=int, default=90,
                   help="minimum R value for the dominance check")
    p.add_argument("--object-aware", action="store_true",
                   help="restrict the kill mask to the largest background component "
                        "reachable from the frame corners — preserves any object "
                        "that happens to share colours with the backdrop")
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
    p.add_argument("--interior-spill", type=float, default=0.0,
                   help="spill suppression inside protect-mask interiors (0..1) — "
                        "removes red bounce-light from gold/teal object surfaces")
    p.add_argument("--encoder", default="auto", choices=["auto", "libx264", "nvenc"])
    p.add_argument("--fg-scale", type=float, default=1.0,
                   help="shrink the matted subject to this fraction of the "
                        "canvas before composite (0.6 = 60%%)")
    p.add_argument("--fg-anchor", default="center",
                   choices=["center", "top", "bottom", "left", "right",
                            "top-left", "top-right", "bottom-left", "bottom-right"],
                   help="where to place the scaled subject inside the canvas")
    p.add_argument("--fg-offset-x", type=int, default=0)
    p.add_argument("--fg-offset-y", type=int, default=0)
    p.add_argument("--rvm-model", default="",
                   help="path to RVM .torchscript — when set, the chroma kill is "
                        "OR-combined with the RVM person matte so non-human props "
                        "AND the person's hair/edges are preserved (hybrid mode)")
    p.add_argument("--rvm-device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--output-name", default="")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


def _largest_corner_component(binary_mask: np.ndarray,
                              min_trapped_size: int = 0) -> np.ndarray:
    """Keep components reachable from a frame edge, plus any non-edge
    components larger than ``min_trapped_size`` pixels.

    Studio backdrops always touch all four edges — restricting the kill
    mask to edge-reachable components preserves every foreground feature
    that shares the backdrop's hue (e.g. small red polka dots).

    But that leaves wall pixels TRAPPED in gaps between objects (between
    a gold balloon and a swing rope, inside the swing seat, etc.) alive
    in the keep set — they read as red contamination in the final
    composite. Adding ``min_trapped_size`` lets us also kill any non-edge
    component whose pixel count exceeds the threshold: gaps are usually
    hundreds-to-thousands of pixels, polka dots are dozens. A threshold
    of ~0.04% of the frame area is a good default.
    """
    if binary_mask.dtype != np.uint8:
        binary_mask = (binary_mask > 0).astype(np.uint8) * 255
    h, w = binary_mask.shape
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if n_labels <= 1:
        return binary_mask

    edge_labels: set[int] = set()
    edge_labels.update(int(v) for v in np.unique(labels[0]) if v > 0)
    edge_labels.update(int(v) for v in np.unique(labels[-1]) if v > 0)
    edge_labels.update(int(v) for v in np.unique(labels[:, 0]) if v > 0)
    edge_labels.update(int(v) for v in np.unique(labels[:, -1]) if v > 0)

    keep_labels = set(edge_labels)
    if min_trapped_size > 0:
        for label_id in range(1, n_labels):
            if label_id in keep_labels:
                continue
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area >= min_trapped_size:
                keep_labels.add(label_id)

    if not keep_labels:
        return np.zeros_like(binary_mask)
    keep = np.isin(labels, list(keep_labels))
    return (keep.astype(np.uint8) * 255)


def _kill_mask(frame_bgr: np.ndarray, lo1, up1, lo2, up2,
               feather: int, erode_px: int = 0,
               object_aware: bool = False,
               lab_red_a: int = 0,
               min_trapped_size: int = 0,
               r_dominance: float = 0.0,
               r_dominance_floor: int = 90,
               return_definite: bool = False):
    """Build the chroma kill mask. Returns either ``kill`` or ``(kill, definite)``.

    When ``return_definite`` is True, the R-dominance "definite wall" mask
    is returned SEPARATELY so the caller can apply it AFTER protect-mask
    subtraction — so pure red wall pixels at object edges are always
    killed even if the protect dilate radius reaches them.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo1, np.uint8), np.array(up1, np.uint8))
    if lo2 is not None and up2 is not None:
        m = cv2.bitwise_or(m, cv2.inRange(hsv, np.array(lo2, np.uint8), np.array(up2, np.uint8)))
    if lab_red_a > 0:
        m = cv2.bitwise_or(m, _lab_red_mask(frame_bgr, a_thresh=lab_red_a))
    definite_mask = None
    if r_dominance > 0:
        definite_mask = _definite_wall_mask(frame_bgr, r_dominance, r_dominance_floor)
    if object_aware:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        m = _largest_corner_component(closed, min_trapped_size=min_trapped_size)
    if not return_definite and definite_mask is not None:
        m = cv2.bitwise_or(m, definite_mask)
    if erode_px > 0:
        k = max(1, erode_px) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    if feather > 0:
        kf = feather * 2 + 1
        m = cv2.GaussianBlur(m, (kf, kf), 0)
    kill_f = m.astype(np.float32) / 255.0
    if return_definite:
        defin_f = (definite_mask.astype(np.float32) / 255.0
                   if definite_mask is not None else
                   np.zeros_like(kill_f))
        return kill_f, defin_f
    return kill_f


def _protect_mask(frame_bgr: np.ndarray, lo, up, feather: int,
                  close_px: int = 9, dilate_px: int = 3) -> np.ndarray:
    """Build a soft "force-keep" mask for an object colour range.

    Robust to shadows and reflections:
      * morphological closing fills shadow-induced holes inside the object
      * dilation expands the mask outward to reach blown-out highlight rims
      * gaussian feather softens the boundary so edits blend
    """
    if lo is None or up is None:
        return None
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(up, np.uint8))
    if close_px > 0:
        ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (close_px * 2 + 1, close_px * 2 + 1))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ck)
    if dilate_px > 0:
        dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (dilate_px * 2 + 1, dilate_px * 2 + 1))
        m = cv2.dilate(m, dk, iterations=1)
    if feather > 0:
        k = feather * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), 0)
    return m.astype(np.float32) / 255.0


def _lab_red_mask(frame_bgr: np.ndarray, a_thresh: int = 150) -> np.ndarray:
    """Lab a-channel based red mask.

    The a-channel is much more stable for "red-ness" than HSV across lighting:
    a high value means red regardless of brightness, so dark-red shadows on
    the wall are still flagged as background. Returns a uint8 0/255 mask.
    """
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    a = lab[..., 1]
    return ((a > a_thresh)).astype(np.uint8) * 255


def _definite_wall_mask(frame_bgr: np.ndarray,
                        r_dominance: float = 1.6,
                        r_floor: int = 90) -> np.ndarray:
    """Pixels that are unmistakably the red backdrop, killed regardless of
    connectivity or size.

    A pixel passes only if its red channel both exceeds ``r_floor`` AND
    is at least ``r_dominance`` times the maximum of green and blue:

        R >= r_floor   AND   R >= r_dominance * max(G, B)

    Skin tones never satisfy this (R rarely exceeds 1.4× G); polka dots
    on the dress fail because they are pink (R close to G+B); even gold
    has G close to R so the ratio doesn't trip. But the saturated red
    wall — even in shadow — stays well above 1.6× the other channels.

    This catches the small wall slivers trapped between rope columns
    that escape both corner-floodfill and the trapped-size threshold.
    """
    bgr = frame_bgr.astype(np.float32)
    b = bgr[..., 0]; g = bgr[..., 1]; r = bgr[..., 2]
    other = np.maximum(g, b) + 1.0          # avoid divide-by-zero
    mask = (r >= r_floor) & (r >= r_dominance * other)
    return mask.astype(np.uint8) * 255


def _despill(frame_bgr: np.ndarray, kill: np.ndarray, strength: float,
             interior_mask: np.ndarray = None,
             interior_strength: float = 0.0) -> np.ndarray:
    """Reduce red-channel contamination from spill light.

    Two passes:
      * **Edge pass** — partial kill zone (between 5% and 95%) — these
        are anti-aliased boundary pixels that pick up backdrop tint.
      * **Interior pass** *(optional)* — inside ``interior_mask`` (union
        of object protect masks), to flush red bounce-light from solid
        surfaces (gold balloon folds, teal fur seat).

    Red-key formula::

        target = max(G, B)
        spill  = max(0, R - target)        # excess red beyond what's
                                            # natural for this pixel
        new_R  = R - strength * spill

    Unlike a "pull R toward average(G,B)" formula, this leaves true
    warm tones (gold, skin) intact: gold keeps its warm dominance, but
    the red wall's bounce light is removed.
    """
    if strength <= 0 and interior_strength <= 0:
        return frame_bgr
    bgr = frame_bgr.astype(np.float32)
    target = np.maximum(bgr[..., 0], bgr[..., 1])
    spill_amount = np.clip(bgr[..., 2] - target, 0.0, None)

    if strength > 0:
        edge = (kill > 0.05) & (kill < 0.95) & (spill_amount > 0)
        new_red = bgr[..., 2] - strength * spill_amount
        bgr[..., 2] = np.where(edge, new_red, bgr[..., 2])

    if interior_mask is not None and interior_strength > 0:
        m = interior_mask
        if m.dtype != np.float32:
            m = m.astype(np.float32)
        s = interior_strength * np.clip(m, 0.0, 1.0)
        s = np.where(spill_amount > 0, s, 0.0)
        bgr[..., 2] = bgr[..., 2] - s * spill_amount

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

    preset = None
    if args.preset:
        preset = load_preset(args.preset)
        print(f"[chroma] preset: {preset.name}")
        if preset.chroma.auto:
            lo1, up1, lo2, up2 = _auto_detect_key(
                args.input, sample_frames=args.auto_samples, border_pct=args.auto_border,
            )
        else:
            lo1 = preset.chroma.lower
            up1 = preset.chroma.upper
            lo2 = preset.chroma.lower2
            up2 = preset.chroma.upper2
        if not args.feather and preset.feather:
            args.feather = preset.feather
        else:
            args.feather = preset.feather if not args.lower else args.feather
        args.feather = preset.feather
        args.erode_kill = preset.erode_kill if not args.erode_kill else args.erode_kill
        args.spill = preset.spill if args.spill == 0.0 else args.spill
        # Corner-floodfill is preserved across runs as a hard default — it is
        # what guarantees that costume patterns sharing the backdrop's hue
        # are not removed. Disable only via explicit `object_aware: false`
        # in the preset JSON.
        args.object_aware = bool(preset.object_aware) or args.object_aware
        if not args.lab_red_a and preset.lab_red_a:
            args.lab_red_a = preset.lab_red_a
        protect_ranges = [(o.hsv_lower, o.hsv_upper, o.name) for o in preset.objects]
    elif args.auto:
        lo1, up1, lo2, up2 = _auto_detect_key(
            args.input, sample_frames=args.auto_samples, border_pct=args.auto_border,
        )
        protect_ranges = []
    else:
        lo1 = _parse_triplet(args.lower)
        up1 = _parse_triplet(args.upper)
        lo2 = _parse_triplet(args.lower2) if args.lower2 else None
        up2 = _parse_triplet(args.upper2) if args.upper2 else None
        protect_ranges = []
    print(f"[chroma] key: lower={lo1} upper={up1}"
          + (f"  lower2={lo2} upper2={up2}" if lo2 is not None else ""))
    if protect_ranges:
        for lo, up, name in protect_ranges:
            print(f"[chroma] protect: {name}  lower={lo} upper={up}")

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
        fg_scale=args.fg_scale, fg_anchor=args.fg_anchor,
        fg_offset_x=args.fg_offset_x, fg_offset_y=args.fg_offset_y,
    )

    started = datetime.now()
    t0 = time.monotonic()
    frames = 0

    print(f"[chroma] {width}x{height} @ {fps:g}fps  bg={args.background}")
    print(f"[chroma] writing → {output_path}")

    if args.protect_lower:
        protect_ranges.append((_parse_triplet(args.protect_lower),
                               _parse_triplet(args.protect_upper),
                               "cli-protect"))

    rvm_engine: MattingEngine | None = None
    if args.rvm_model:
        rvm_engine = MattingEngine(MattingConfig(
            model_path=args.rvm_model, device=args.rvm_device,
            downsample_ratio="auto",
        ))
        print(f"[chroma] hybrid matting on  backend={rvm_engine.backend_name}")

    cap = cv2.VideoCapture(args.input)
    try:
        with FFmpegCompositor(comp_cfg) as comp:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                kill, definite_kill = _kill_mask(
                    frame, lo1, up1, lo2, up2,
                    args.feather, erode_px=args.erode_kill,
                    object_aware=args.object_aware,
                    lab_red_a=args.lab_red_a,
                    min_trapped_size=(preset.min_trapped_size if preset else 0),
                    r_dominance=(preset.r_dominance if preset and not args.r_dominance
                                  else args.r_dominance),
                    r_dominance_floor=args.r_dominance_floor,
                    return_definite=True,
                )
                interior = None
                if protect_ranges:
                    keep = np.zeros(frame.shape[:2], dtype=np.float32)
                    close_px = preset.protect_close if preset else 9
                    dilate_px = preset.protect_dilate if preset else 3
                    obj_overrides = (
                        {o.name: (o.close_px, o.dilate_px, o.feather_px) for o in preset.objects}
                        if preset else {}
                    )
                    for lo, up, name in protect_ranges:
                        c, d, f = obj_overrides.get(name, (None, None, None))
                        m = _protect_mask(
                            frame, lo, up,
                            f if f is not None else args.protect_feather,
                            close_px=c if c is not None else close_px,
                            dilate_px=d if d is not None else dilate_px,
                        )
                        keep = np.maximum(keep, m)
                    kill = np.clip(kill - keep, 0.0, 1.0)
                    interior = keep
                interior_strength = (
                    preset.interior_spill if (preset and not args.interior_spill)
                    else args.interior_spill
                )
                # R-dominance "definite wall" pixels override protect masks —
                # pure-red wall at object edges is always removed.
                if definite_kill is not None and definite_kill.any():
                    kill = np.maximum(kill, definite_kill)
                edge_feather = preset.edge_feather if preset else 0
                alpha = np.clip(1.0 - kill, 0.0, 1.0)
                if edge_feather > 0:
                    k = edge_feather * 2 + 1
                    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
                if rvm_engine is not None:
                    # Hybrid: union the RVM person alpha with the chroma keep
                    # mask. Non-human props survive via chroma corner-floodfill;
                    # the person's fine edges (hair, fabric) gain RVM precision.
                    _, rvm_alpha = rvm_engine.process(frame)
                    if rvm_alpha.shape != alpha.shape:
                        rvm_alpha = cv2.resize(rvm_alpha, (alpha.shape[1], alpha.shape[0]))
                    alpha = np.maximum(alpha, rvm_alpha)
                fgr = _despill(frame, kill, args.spill,
                               interior_mask=interior,
                               interior_strength=interior_strength)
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
