#!/usr/bin/env python3
"""Generate a stylised "walking figure" clip plus a textured background loop.

This is a synthetic stand-in for a real person video so the matting
pipeline can be demoed end-to-end without third-party assets. The figure
is intentionally simple — head, torso, swinging limbs — over a textured
moving backdrop. Real human footage will produce a much better matte;
the script also accepts ``--copy-from <path>`` to pass through any user
supplied clip.

Outputs (relative to repo root)::

    samples/walking_silhouette.mp4   # the foreground subject clip
    backgrounds/studio_loop.mp4      # a separate background clip

Usage::

    python scripts/make_sample_clip.py
    python scripts/make_sample_clip.py --width 1280 --height 720 --seconds 4
    python scripts/make_sample_clip.py --copy-from /path/to/myclip.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess

import cv2
import numpy as np


def _draw_figure(canvas: np.ndarray, t: float, w: int, h: int) -> None:
    """Draw a humanoid silhouette in skin / clothing tones at time ``t``."""
    skin = (170, 190, 210)        # BGR
    shirt = (60, 90, 200)
    pants = (40, 40, 60)

    # Horizontal traversal across the frame, with slight bob.
    cx = int(w * (0.15 + 0.7 * t))
    cy = int(h * 0.55 + math.sin(t * math.pi * 6) * h * 0.01)

    head_r = int(min(w, h) * 0.045)
    torso_w = int(head_r * 1.6)
    torso_h = int(head_r * 3.2)

    # Head
    cv2.circle(canvas, (cx, cy - torso_h - head_r), head_r, skin, thickness=-1, lineType=cv2.LINE_AA)
    # Torso
    torso_tl = (cx - torso_w // 2, cy - torso_h)
    torso_br = (cx + torso_w // 2, cy)
    cv2.rectangle(canvas, torso_tl, torso_br, shirt, thickness=-1)
    # Arms — swinging
    swing = math.sin(t * math.pi * 6) * 0.6
    arm_len = int(torso_h * 0.9)
    for sign in (-1, 1):
        sx = cx + sign * (torso_w // 2)
        sy = cy - torso_h + 4
        ex = int(sx + sign * arm_len * math.cos(math.pi / 2 - swing * sign))
        ey = int(sy + arm_len * math.sin(math.pi / 2 - swing * sign))
        cv2.line(canvas, (sx, sy), (ex, ey), skin, thickness=max(2, head_r // 2), lineType=cv2.LINE_AA)
    # Legs — opposite swing
    leg_len = int(torso_h * 1.1)
    for sign in (-1, 1):
        hx = cx + sign * (torso_w // 4)
        hy = cy
        kx = int(hx + sign * leg_len * 0.4 * math.cos(math.pi / 2 + swing * sign))
        ky = int(hy + leg_len * math.sin(math.pi / 2 + swing * sign))
        cv2.line(canvas, (hx, hy), (kx, ky), pants, thickness=max(3, head_r // 2 + 1), lineType=cv2.LINE_AA)


def _foreground_frame(i: int, n: int, w: int, h: int) -> np.ndarray:
    """A subject frame: figure on a near-uniform muted backdrop."""
    canvas = np.full((h, w, 3), (180, 175, 170), dtype=np.uint8)
    # subtle vignette so the matte isn't fooled by uniform luminance
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2, w / 2
    radius = math.hypot(cx, cy)
    vignette = 1.0 - 0.25 * (np.hypot(ys - cy, xs - cx) / radius)
    canvas = np.clip(canvas.astype(np.float32) * vignette[..., None], 0, 255).astype(np.uint8)

    t = i / max(n - 1, 1)
    _draw_figure(canvas, t, w, h)
    return canvas


def _background_frame(i: int, n: int, w: int, h: int) -> np.ndarray:
    """A moving gradient + drifting bokeh circles for the studio background."""
    t = i / max(n - 1, 1)
    grad = np.linspace(0, 255, w, dtype=np.uint8)
    canvas = np.empty((h, w, 3), dtype=np.uint8)
    canvas[..., 0] = grad[None, :]
    canvas[..., 1] = np.uint8((t * 200) % 256)
    canvas[..., 2] = np.linspace(40, 200, h, dtype=np.uint8)[:, None]

    rng = np.random.default_rng(7)
    for k in range(8):
        ox = (rng.uniform(0, w) + t * w * 0.4 * (k - 4)) % w
        oy = (rng.uniform(0, h) + t * h * 0.2 * (k % 3)) % h
        cv2.circle(canvas, (int(ox), int(oy)), int(min(w, h) * 0.07),
                   (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (31, 31), 0)
    return canvas


def _write_mp4(path: str, frames_iter, fps: float, w: int, h: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_iter:
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        proc.wait(timeout=60)


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a synthetic foreground + background clip.")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--foreground-out", default="samples/walking_silhouette.mp4")
    p.add_argument("--background-out", default="backgrounds/studio_loop.mp4")
    p.add_argument("--copy-from", default="", help="if set, copy this real clip into samples/")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    if args.copy_from:
        if not os.path.isfile(args.copy_from):
            print(f"Source clip not found: {args.copy_from}")
            return 1
        os.makedirs(os.path.dirname(os.path.abspath(args.foreground_out)) or ".", exist_ok=True)
        shutil.copyfile(args.copy_from, args.foreground_out)
        print(f"Copied {args.copy_from} → {args.foreground_out}")
    else:
        n = max(1, int(args.seconds * args.fps))
        fg_iter = (_foreground_frame(i, n, args.width, args.height) for i in range(n))
        _write_mp4(args.foreground_out, fg_iter, args.fps, args.width, args.height)
        print(f"Wrote {args.foreground_out}  ({n} frames @ {args.fps}fps)")

    n_bg = max(1, int(args.seconds * args.fps))
    bg_iter = (_background_frame(i, n_bg, args.width, args.height) for i in range(n_bg))
    _write_mp4(args.background_out, bg_iter, args.fps, args.width, args.height)
    print(f"Wrote {args.background_out}  ({n_bg} frames @ {args.fps}fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
