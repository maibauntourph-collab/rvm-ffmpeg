"""FFmpeg-backed compositor.

The pipeline pre-composites the foreground over a background frame in
NumPy (cheap, deterministic) and pipes the result as raw BGR24 frames
into a single FFmpeg encoder. This avoids juggling a multi-input
``filter_complex`` and is robust on machines without NVENC.

Encoder selection:
  * ``auto``    — probes for h264_nvenc, falls back to libx264
  * ``nvenc``   — h264_nvenc (NVIDIA GPU)
  * ``libx264`` — software (CPU)

Why ``nvenc`` is safe to run alongside CUDA RVM:
  * ``h264_nvenc`` uses the dedicated NVENC silicon, not SM cores
  * RVM/CUDA inference uses SM cores
  * They share VRAM but not compute units
  * What causes contention is *capture/scene compositing* (e.g. OBS) on
    the same GPU. For that case, pipe the matted output via NDI and
    have OBS pick it up — no GPU contention with the encode unit.

Background source:
  * a video file path (loops via ffmpeg pre-decoded frames if shorter)
  * an RGB tuple, e.g. ``"#00aaff"`` or ``"green"``
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class CompositorConfig:
    width: int
    height: int
    fps: float
    output_path: str
    background: str = "#202020"     # color literal or video path
    encoder: str = "libx264"         # "auto" | "libx264" | "nvenc"
    crf: int = 20
    preset: str = "veryfast"


@functools.lru_cache(maxsize=1)
def has_nvenc() -> bool:
    """True iff the local ffmpeg can actually encode via h264_nvenc.

    Checks both compile-time (encoder listed in ``ffmpeg -encoders``) and
    runtime (a 1-frame test encode succeeds — guards against the case
    where the binary advertises NVENC but the NVIDIA driver / libcuda is
    missing on the host).
    """
    if shutil.which("ffmpeg") is None:
        return False
    try:
        listed = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    if "h264_nvenc" not in listed.stdout:
        return False
    try:
        smoke = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=0.1",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, text=True, timeout=8, check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return smoke.returncode == 0


def resolve_encoder(name: str) -> str:
    """Resolve ``"auto"`` to a concrete encoder name."""
    if name == "auto":
        return "nvenc" if has_nvenc() else "libx264"
    return name


class BackgroundProvider:
    def __init__(self, spec: str, width: int, height: int):
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._solid: Optional[np.ndarray] = None
        if os.path.isfile(spec):
            self._cap = cv2.VideoCapture(spec)
            if not self._cap.isOpened():
                raise RuntimeError(f"Could not open background video: {spec}")
        else:
            self._solid = self._make_solid(spec, width, height)

    @staticmethod
    def _make_solid(spec: str, w: int, h: int) -> np.ndarray:
        named = {
            "black": (0, 0, 0),
            "white": (255, 255, 255),
            "green": (0, 200, 0),
            "blue": (200, 100, 0),
            "gray": (32, 32, 32),
        }
        if spec.startswith("#") and len(spec) == 7:
            r = int(spec[1:3], 16)
            g = int(spec[3:5], 16)
            b = int(spec[5:7], 16)
            bgr = (b, g, r)
        elif spec.lower() in named:
            bgr = named[spec.lower()]
        else:
            raise ValueError(f"Unrecognized background spec: {spec!r}")
        canvas = np.empty((h, w, 3), dtype=np.uint8)
        canvas[:] = bgr
        return canvas

    def next(self) -> np.ndarray:
        if self._solid is not None:
            return self._solid
        ok, frame = self._cap.read()
        if not ok:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok:
                raise RuntimeError("Background video read failed after rewind.")
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class FFmpegCompositor:
    def __init__(self, cfg: CompositorConfig):
        self.cfg = cfg
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg binary not found on PATH.")
        os.makedirs(os.path.dirname(os.path.abspath(cfg.output_path)) or ".", exist_ok=True)
        self.background = BackgroundProvider(cfg.background, cfg.width, cfg.height)
        self.resolved_encoder = resolve_encoder(cfg.encoder)
        if cfg.encoder == "nvenc" and self.resolved_encoder != "nvenc":
            raise RuntimeError("ffmpeg has no h264_nvenc encoder available.")
        self._proc = subprocess.Popen(
            self._build_cmd(),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.frames_written = 0

    def _build_cmd(self) -> list[str]:
        c = self.cfg
        if self.resolved_encoder == "nvenc":
            video_codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(c.crf)]
        else:
            video_codec = ["-c:v", "libx264", "-preset", c.preset, "-crf", str(c.crf)]
        return [
            "ffmpeg", "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{c.width}x{c.height}",
            "-r", f"{c.fps}",
            "-i", "-",
            *video_codec,
            "-pix_fmt", "yuv420p",
            c.output_path,
        ]

    @staticmethod
    def composite(fgr_bgr: np.ndarray, alpha: np.ndarray, bg_bgr: np.ndarray) -> np.ndarray:
        a = alpha[..., None].astype(np.float32)
        out = fgr_bgr.astype(np.float32) * a + bg_bgr.astype(np.float32) * (1.0 - a)
        return np.clip(out, 0, 255).astype(np.uint8)

    def write(self, fgr_bgr: np.ndarray, alpha: np.ndarray) -> None:
        h, w = alpha.shape
        if (w, h) != (self.cfg.width, self.cfg.height):
            fgr_bgr = cv2.resize(fgr_bgr, (self.cfg.width, self.cfg.height), interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha, (self.cfg.width, self.cfg.height), interpolation=cv2.INTER_LINEAR)
        bg = self.background.next()
        composed = self.composite(fgr_bgr, alpha, bg)
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(composed.tobytes())
        except BrokenPipeError as e:
            err = self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else ""
            raise RuntimeError(f"ffmpeg died: {err.strip() or 'no stderr'}") from e
        self.frames_written += 1

    def close(self) -> None:
        if self._proc.stdin:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        self._proc.wait(timeout=30)
        self.background.close()

    def __enter__(self) -> "FFmpegCompositor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
