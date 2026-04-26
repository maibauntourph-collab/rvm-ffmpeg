#!/usr/bin/env python3
"""Procedural "flight to the castle" background.

A three-act portrait mp4 designed to sit behind a matted subject so the
final composite reads as the subject flying out of the clouds toward a
Hogwarts-style castle and entering the gate:

  Act I   (0%-30%)  : drifting clouds, distant moon, no castle visible
  Act II  (30%-70%) : castle appears tiny on the horizon, grows as the
                      camera dollies forward; clouds part
  Act III (70%-100%): castle fills the frame, the central arched gate
                      enlarges into darkness — read as "entering the
                      castle"

Camera motion:
  * forward dolly (uniform scale of the castle layer)
  * subtle horizontal sway
  * star/cloud parallax: stars drift slowly, clouds faster, ground mist
    fastest — gives a depth cue

Use the resulting mp4 as ``--background`` in run_chroma_demo.py /
scripts/mvp_ui.py.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess

import cv2
import numpy as np


def _gradient_sky(w: int, h: int, t_norm: float) -> np.ndarray:
    """Sky deepens as we approach the castle (Act III gets darker)."""
    top = np.array((40 - 10 * t_norm, 12 - 4 * t_norm, 8 - 4 * t_norm), dtype=np.float32)
    bottom = np.array((90 - 30 * t_norm, 35 - 12 * t_norm, 28 - 10 * t_norm), dtype=np.float32)
    grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    sky = top * (1.0 - grad) + bottom * grad
    return np.clip(np.broadcast_to(sky, (h, w, 3)).copy(), 0, 255)


def _star_field(w: int, h: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = max(120, int(w * h * 8e-4))
    return (
        rng.uniform(0, w * 1.2, size=n),
        rng.uniform(0, h * 0.8, size=n),
        rng.choice([1, 1, 1, 2, 2, 3], size=n).astype(np.int32),
        rng.uniform(140, 255, size=n),
        rng.uniform(0, math.tau, size=n),
        rng.uniform(0.4, 1.6, size=n),
    )


def _draw_stars(canvas, t, stars, w):
    xs, ys, sizes, brights, ph, fr = stars
    drift = (t * 8.0) % w
    for x, y, s, b, p, f in zip(xs, ys, sizes, brights, ph, fr):
        x_ = (x + drift) % w
        flick = 0.5 + 0.5 * math.sin(t * f * math.tau + p)
        c = int(b * (0.55 + 0.45 * flick))
        cv2.circle(canvas, (int(x_), int(y)), int(s), (c, c, c), -1, lineType=cv2.LINE_AA)


def _draw_moon(canvas, w, h, t, brightness: float):
    """Moon is visible in Act I-II, occluded by castle in Act III."""
    if brightness <= 0.05:
        return
    cx = int(w * 0.78 + math.sin(t * 0.05) * 4)
    cy = int(h * 0.18 + math.cos(t * 0.05) * 2)
    radius = int(min(w, h) * 0.07)
    halo = canvas.copy()
    cv2.circle(halo, (cx, cy), radius * 4, (210, 215, 230), -1, lineType=cv2.LINE_AA)
    halo = cv2.GaussianBlur(halo, (151, 151), 0)
    cv2.addWeighted(halo, 0.35 * brightness, canvas, 1.0, 0, canvas)
    moon_color = tuple(int(c * brightness + (1 - brightness) * 30) for c in (245, 248, 252))
    cv2.circle(canvas, (cx, cy), radius, moon_color, -1, lineType=cv2.LINE_AA)


def _draw_clouds(canvas, w, h, t, density: float, dolly: float):
    """Clouds drift faster than stars (parallax). ``density`` ramps up
    in Act I, fades in Act III as we go above the cloud line."""
    if density <= 0.05:
        return
    overlay = np.zeros_like(canvas)
    band_y = int(h * (0.32 - 0.08 * dolly))
    rng = np.random.default_rng(11)
    for i in range(20):
        cx_base = rng.uniform(0, w)
        cx = int((cx_base + t * 24) % (w + 240) - 120)
        cy = band_y + int(rng.uniform(-h * 0.08, h * 0.08))
        rx = int(w * rng.uniform(0.10, 0.24) * (1.0 + 0.5 * dolly))
        ry = int(h * rng.uniform(0.012, 0.030) * (1.0 + 0.4 * dolly))
        col_v = int(60 + 30 * (1.0 - density))
        cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360,
                    (col_v + 10, col_v - 10, col_v - 20), -1, lineType=cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (61, 61), 0)
    cv2.addWeighted(overlay, 0.55 * density, canvas, 1.0, 0, canvas)


def _castle_silhouette(w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    ground = h - 1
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
    towers = [
        (0.13, 0.50, 0.030),
        (0.27, 0.42, 0.040),
        (0.46, 0.34, 0.050),
        (0.66, 0.40, 0.045),
        (0.86, 0.46, 0.035),
    ]
    for cx_f, top_f, half_w_f in towers:
        cx = int(w * cx_f)
        top_y = int(h * top_f)
        half_w = int(w * half_w_f)
        cv2.rectangle(mask, (cx - half_w, top_y), (cx + half_w, ground), 255, -1)
        spire = np.array([
            [cx - half_w, top_y],
            [cx + half_w, top_y],
            [cx, top_y - int(h * 0.06)],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [spire], 255)
        cv2.rectangle(mask, (cx - 2, top_y + int(h * 0.04)),
                      (cx + 2, top_y + int(h * 0.06)), 0, -1)
    cx = int(w * 0.46)
    half_w = int(w * 0.022)
    cv2.rectangle(mask, (cx - half_w, int(h * 0.30)),
                  (cx + half_w, int(h * 0.34)), 255, -1)
    cv2.fillPoly(mask, [np.array([
        [cx - half_w, int(h * 0.30)],
        [cx + half_w, int(h * 0.30)],
        [cx, int(h * 0.22)],
    ], dtype=np.int32)], 255)
    notch_h = int(h * 0.012)
    notch_top = int(h * 0.66)
    for i in range(int(w / (w * 0.03))):
        x0 = int(i * w * 0.03)
        if i % 2 == 0:
            cv2.rectangle(mask, (x0, notch_top - notch_h),
                          (x0 + int(w * 0.015), notch_top), 0, -1)
    return mask


def _draw_castle_dolly(canvas, silhouette, t, w, h, dolly: float, sway: float):
    """``dolly`` 0..1 maps the camera approach: castle starts ~0.05 of
    its rendered size, grows to full size, then over-zooms past the gate."""
    if dolly <= 0.0:
        return
    scale = 0.05 + dolly * 1.95             # 0.05 -> 2.0 (over-zoom Act III)
    new_w = max(2, int(w * scale))
    new_h = max(2, int(h * scale))
    sil = cv2.resize(silhouette, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas_pad = np.zeros((h, w), dtype=np.uint8)
    cx_off = (w - new_w) // 2 + int(sway * 12)
    cy_off = h - new_h - int(h * 0.02)
    if new_w <= w and new_h <= h:
        x0 = max(0, cx_off); y0 = max(0, cy_off)
        x1 = min(w, x0 + new_w); y1 = min(h, y0 + new_h)
        canvas_pad[y0:y1, x0:x1] = sil[: y1 - y0, : x1 - x0]
    else:
        # Castle bigger than canvas → centre crop
        x0_src = max(0, (new_w - w) // 2)
        y0_src = max(0, (new_h - h))
        canvas_pad[:] = sil[y0_src:y0_src + h, x0_src:x0_src + w]
    fill = np.array((28, 14, 10), dtype=np.float32)
    rim = np.array((90, 70, 55), dtype=np.float32)
    body = canvas_pad.astype(np.float32) / 255.0
    rim_only = cv2.subtract(
        cv2.dilate(canvas_pad, np.ones((3, 3), np.uint8), iterations=1),
        canvas_pad,
    ).astype(np.float32) / 255.0
    cv = canvas.astype(np.float32)
    cv = cv * (1.0 - body[..., None]) + fill * body[..., None]
    cv = cv * (1.0 - rim_only[..., None]) + rim * rim_only[..., None]
    np.clip(cv, 0, 255, out=cv)
    canvas[:] = cv.astype(np.uint8)


def _gate_glow(canvas, w, h, dolly: float):
    """Act III: draw a warm rectangular glow at the centre to suggest
    the gate's lit interior we are diving toward."""
    if dolly < 0.6:
        return
    intensity = (dolly - 0.6) / 0.4
    overlay = np.zeros_like(canvas)
    cx = w // 2
    cy = int(h * (0.55 - 0.10 * intensity))
    rad = int(min(w, h) * (0.05 + 0.12 * intensity))
    color = (40, 80, 200)               # warm BGR (orange torch glow)
    cv2.circle(overlay, (cx, cy), rad, color, -1, lineType=cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (151, 151), 0)
    cv2.addWeighted(overlay, 0.55 * intensity, canvas, 1.0, 0, canvas)


def _frame(i: int, n: int, w: int, h: int, silhouette, stars):
    t_norm = i / max(n - 1, 1)            # 0..1 across the clip
    t_anim = t_norm * 6.0                  # animation seconds
    sway = math.sin(t_anim * 0.7) * 0.5

    # Smooth dolly curve: ease-in-out over Act II, accelerate in Act III.
    if t_norm < 0.30:
        dolly = 0.0
    elif t_norm < 0.70:
        u = (t_norm - 0.30) / 0.40
        dolly = 0.5 - 0.5 * math.cos(u * math.pi)        # 0..1 ease
        dolly *= 0.7
    else:
        u = (t_norm - 0.70) / 0.30
        dolly = 0.7 + u * 1.3                             # 0.7..2.0 over-zoom

    cloud_density = 1.0 if t_norm < 0.30 else max(0.0, 1.0 - (t_norm - 0.30) / 0.50)
    moon_brightness = max(0.0, 1.0 - dolly * 0.8)

    canvas = _gradient_sky(w, h, t_norm).astype(np.uint8)
    _draw_stars(canvas, t_anim, stars, w)
    _draw_moon(canvas, w, h, t_anim, moon_brightness)
    _draw_clouds(canvas, w, h, t_anim, cloud_density, dolly)
    _draw_castle_dolly(canvas, silhouette, t_anim, w, h, dolly, sway)
    _gate_glow(canvas, w, h, dolly)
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
        proc.wait(timeout=180)


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a flight-to-castle background mp4.")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--seconds", type=float, default=13.0)
    p.add_argument("--out", default="backgrounds/castle_approach.mp4")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    w, h = args.width, args.height
    n = max(1, int(args.seconds * args.fps))
    sil = _castle_silhouette(w, h)
    stars = _star_field(w, h)
    frames = (_frame(i, n, w, h, sil, stars) for i in range(n))
    _write_mp4(args.out, frames, args.fps, w, h)
    print(f"Wrote {args.out}  ({n} frames @ {args.fps}fps, {w}x{h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
