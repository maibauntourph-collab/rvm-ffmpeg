#!/usr/bin/env python3
"""Procedural Hogwarts-style castle-at-night background generator.

Produces a portrait-format mp4 to use as a chroma-key fill. The scene is
fully synthesized (no third-party assets, copyright-clean):

  * deep-blue gradient sky with twinkling stars
  * drifting cloud band near the top
  * full moon with soft halo
  * silhouetted multi-tower castle in the lower half (towers, spires,
    arched gate, crenellations)
  * mist layer hugging the ground for depth
  * gentle parallax: stars drift slowly, clouds drift faster, castle
    micro-pans for life
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess

import cv2
import numpy as np


def _gradient_sky(w: int, h: int) -> np.ndarray:
    top = np.array((40, 12, 8), dtype=np.float32)         # deep navy (BGR)
    bottom = np.array((90, 35, 28), dtype=np.float32)     # midnight purple
    grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    sky = top * (1.0 - grad) + bottom * grad
    return np.broadcast_to(sky, (h, w, 3)).copy()


def _stars(w: int, h: int, seed: int = 7, count_factor: float = 6e-4):
    rng = np.random.default_rng(seed)
    n = max(80, int(w * h * count_factor))
    xs = rng.uniform(0, w, size=n)
    ys = rng.uniform(0, int(h * 0.65), size=n)
    sizes = rng.choice([1, 1, 1, 1, 2, 2, 3], size=n).astype(np.int32)
    brights = rng.uniform(140, 255, size=n)
    twinkle_phase = rng.uniform(0, math.tau, size=n)
    twinkle_freq = rng.uniform(0.4, 1.6, size=n)
    return xs, ys, sizes, brights, twinkle_phase, twinkle_freq


def _draw_stars(canvas, t, stars, w):
    xs, ys, sizes, brights, ph, fr = stars
    drift = (t * 6.0) % w
    for x, y, s, b, p, f in zip(xs, ys, sizes, brights, ph, fr):
        x_ = (x + drift) % w
        flick = 0.5 + 0.5 * math.sin(t * f * math.tau + p)
        c = int(b * (0.55 + 0.45 * flick))
        cv2.circle(canvas, (int(x_), int(y)), int(s), (c, c, c), thickness=-1, lineType=cv2.LINE_AA)


def _draw_moon(canvas, w, h, t):
    cx = int(w * 0.78 + math.sin(t * 0.05) * 4)
    cy = int(h * 0.18 + math.cos(t * 0.05) * 2)
    radius = int(min(w, h) * 0.07)
    halo = canvas.copy()
    cv2.circle(halo, (cx, cy), radius * 4, (210, 215, 230), thickness=-1, lineType=cv2.LINE_AA)
    halo = cv2.GaussianBlur(halo, (151, 151), 0)
    cv2.addWeighted(halo, 0.35, canvas, 1.0, 0, canvas)
    cv2.circle(canvas, (cx, cy), radius, (245, 248, 252), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx - radius // 4, cy - radius // 4), radius - 4, (235, 240, 248), thickness=-1, lineType=cv2.LINE_AA)


def _draw_clouds(canvas, w, h, t):
    overlay = np.zeros_like(canvas)
    band_y = int(h * 0.30)
    rng = np.random.default_rng(11)
    for i in range(14):
        cx = int((rng.uniform(0, w) + t * 18) % (w + 200) - 100)
        cy = band_y + int(rng.uniform(-h * 0.06, h * 0.06))
        rx = int(w * rng.uniform(0.10, 0.22))
        ry = int(h * rng.uniform(0.012, 0.030))
        cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (60, 35, 25), thickness=-1, lineType=cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (61, 61), 0)
    cv2.addWeighted(overlay, 0.55, canvas, 1.0, 0, canvas)


def _castle_silhouette(w: int, h: int) -> np.ndarray:
    """Render a flat dark silhouette of a Hogwarts-style castle once."""
    mask = np.zeros((h, w), dtype=np.uint8)
    base_y = int(h * 0.78)
    ground = h - 1

    # main body — wide trapezoid base spanning most of the width
    body = np.array([
        [int(w * 0.05), ground],
        [int(w * 0.08), int(h * 0.66)],
        [int(w * 0.20), int(h * 0.62)],
        [int(w * 0.32), int(h * 0.58)],
        [int(w * 0.40), int(h * 0.66)],
        [int(w * 0.55), int(h * 0.60)],
        [int(w * 0.72), int(h * 0.65)],
        [int(w * 0.82), int(h * 0.58)],
        [int(w * 0.95), int(h * 0.66)],
        [int(w * 0.95), ground],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [body], 255)

    # towers (cylinders + conical roofs) — irregular heights & widths
    towers = [
        (0.13, 0.50, 0.030, 0.46),
        (0.27, 0.42, 0.040, 0.36),
        (0.46, 0.34, 0.050, 0.26),
        (0.66, 0.40, 0.045, 0.34),
        (0.86, 0.46, 0.035, 0.40),
    ]
    for cx_f, top_f, half_w_f, base_f in towers:
        cx = int(w * cx_f)
        top_y = int(h * top_f)
        base_y_t = int(h * base_f * 0 + h * (top_f + 0.20))
        half_w = int(w * half_w_f)
        cv2.rectangle(mask, (cx - half_w, top_y), (cx + half_w, ground), 255, thickness=-1)
        # conical roof
        spire = np.array([
            [cx - half_w, top_y],
            [cx + half_w, top_y],
            [cx, top_y - int(h * 0.06)],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [spire], 255)
        # window slit (cut a hole)
        cv2.rectangle(mask, (cx - 2, top_y + int(h * 0.04)), (cx + 2, top_y + int(h * 0.06)), 0, thickness=-1)

    # central tallest spire
    cx = int(w * 0.46)
    half_w = int(w * 0.022)
    cv2.rectangle(mask, (cx - half_w, int(h * 0.30)), (cx + half_w, int(h * 0.34)), 255, thickness=-1)
    cv2.fillPoly(mask, [np.array([
        [cx - half_w, int(h * 0.30)],
        [cx + half_w, int(h * 0.30)],
        [cx, int(h * 0.22)],
    ], dtype=np.int32)], 255)

    # arched gate at the centre — cut a black arch into the body
    gate_cx = int(w * 0.50)
    gate_half = int(w * 0.06)
    gate_top = int(h * 0.78)
    gate_bot = ground - 2
    cv2.rectangle(mask, (gate_cx - gate_half, gate_top + 30), (gate_cx + gate_half, gate_bot), 0, thickness=-1)
    cv2.ellipse(mask, (gate_cx, gate_top + 30), (gate_half, 30), 0, 180, 360, 0, thickness=-1)

    # crenellations atop the body — small notches every ~3% of width
    notch_h = int(h * 0.012)
    notch_top = int(h * 0.66)
    for i in range(int(w / (w * 0.03))):
        x0 = int(i * w * 0.03)
        if i % 2 == 0:
            cv2.rectangle(mask, (x0, notch_top - notch_h), (x0 + int(w * 0.015), notch_top), 0, thickness=-1)

    return mask


def _draw_castle(canvas, silhouette, t, w, h):
    pan = int(math.sin(t * 0.10) * 4)
    fill_color = np.array((28, 14, 10), dtype=np.float32)  # near-black with warm tint
    rim_color = np.array((90, 70, 55), dtype=np.float32)   # moonlit rim
    # rim edge: dilate then subtract
    dil = cv2.dilate(silhouette, np.ones((3, 3), np.uint8), iterations=1)
    rim = cv2.subtract(dil, silhouette)
    # main fill
    body = silhouette.astype(np.float32) / 255.0
    rim_n = rim.astype(np.float32) / 255.0
    canvas_f = canvas.astype(np.float32)
    canvas_f = canvas_f * (1.0 - body[..., None]) + fill_color * body[..., None]
    canvas_f = canvas_f * (1.0 - rim_n[..., None]) + rim_color * rim_n[..., None]
    if pan != 0:
        M = np.float32([[1, 0, pan], [0, 1, 0]])
        canvas_f = cv2.warpAffine(canvas_f, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    np.clip(canvas_f, 0, 255, out=canvas_f)
    canvas[:] = canvas_f.astype(np.uint8)


def _draw_mist(canvas, w, h, t):
    overlay = np.zeros_like(canvas)
    rng = np.random.default_rng(31)
    for i in range(8):
        cx = int((rng.uniform(0, w) + t * 24) % (w + 300) - 150)
        cy = int(h * rng.uniform(0.86, 0.98))
        rx = int(w * rng.uniform(0.18, 0.32))
        ry = int(h * rng.uniform(0.020, 0.040))
        cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (140, 130, 120), thickness=-1, lineType=cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (81, 41), 0)
    cv2.addWeighted(overlay, 0.45, canvas, 1.0, 0, canvas)


def _frame(i: int, n: int, w: int, h: int, silhouette, stars):
    t = i / max(n - 1, 1) * 6.0
    canvas = _gradient_sky(w, h).astype(np.uint8)
    _draw_stars(canvas, t, stars, w)
    _draw_moon(canvas, w, h, t)
    _draw_clouds(canvas, w, h, t)
    _draw_castle(canvas, silhouette, t, w, h)
    _draw_mist(canvas, w, h, t)
    return canvas


def _write_mp4(path: str, frames_iter, fps: float, w: int, h: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg binary not found on PATH.")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames_iter:
            proc.stdin.write(fr.tobytes())
    finally:
        proc.stdin.close()
        proc.wait(timeout=120)


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a Hogwarts-style castle-at-night background.")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--seconds", type=float, default=13.0)
    p.add_argument("--out", default="backgrounds/castle_night.mp4")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    w, h = args.width, args.height
    n = max(1, int(args.seconds * args.fps))
    silhouette = _castle_silhouette(w, h)
    stars = _stars(w, h)
    frames = (_frame(i, n, w, h, silhouette, stars) for i in range(n))
    _write_mp4(args.out, frames, args.fps, w, h)
    print(f"Wrote {args.out}  ({n} frames @ {args.fps}fps, {w}x{h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
