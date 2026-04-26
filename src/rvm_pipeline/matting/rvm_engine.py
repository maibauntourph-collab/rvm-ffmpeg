"""Robust Video Matting (RVM) inference wrapper.

Two backends are supported:

1. **TorchScript** — drop a JIT-saved model into ``models/`` (recommended).
   Files released by the RVM authors:
     * ``rvm_mobilenetv3_fp32.torchscript`` (faster, smaller)
     * ``rvm_resnet50_fp32.torchscript``    (higher quality)

2. **Stub** — when ``torch`` is unavailable or no checkpoint is found, a
   luminance-threshold pseudo-matte is returned. This keeps the pipeline
   runnable on CI / smoke tests without GPU dependencies.

The wrapper hides RVM's recurrent state. Callers just feed BGR uint8 frames
and receive ``(foreground_bgr, alpha)`` arrays in the same shape.

Production notes
----------------
* **GPU/encoder separation.** The CUDA backend uses RVM's recurrent decoder
  on the SM cores; encoding via ``h264_nvenc`` uses the dedicated NVENC
  silicon. They share VRAM but not compute units, so running them on the
  same physical GPU is fine — what causes contention is *capture* (e.g.
  OBS scene compositing) on the same GPU at the same time. Recommended
  topology: **RVM inference + NVENC encode here, capture/streaming on a
  separate GPU or pipe the matted output out via NDI** so OBS picks up a
  ready-made stream rather than re-rendering.
* **Downsample ratio.** RVM downsamples internally for the recurrent
  decoder; the practical sweet spots are 0.25 for 1080p, 0.125 for 4K,
  0.4 for sub-HD. ``MattingConfig.downsample_ratio = "auto"`` enables
  automatic resolution-aware selection.
* **Recurrent state on cuts.** Temporal coherence comes from the four
  recurrent tensors. On scene cuts they must be reset, otherwise the
  decoder's hidden state from the prior shot bleeds into the new one
  for several frames. This wrapper detects cuts via mean L1 frame
  distance and calls ``reset()`` automatically.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np


@dataclass
class MattingConfig:
    model_path: Optional[str] = None
    device: str = "auto"                       # "auto" | "cuda" | "cpu"
    downsample_ratio: Union[float, str] = "auto"  # float, or "auto" → resolution-based
    fp16: bool = False
    # Scene-cut auto-reset:
    auto_reset_on_cut: bool = True
    cut_threshold: float = 0.35                # mean L1 (0..1) above this = cut


def auto_downsample_ratio(width: int, height: int) -> float:
    """Pick a sensible ``downsample_ratio`` for the input resolution.

    Reflects the RVM authors' guidance: 0.25 at 1080p, 0.125 at 4K, with
    a smoother slide for SD inputs so the recurrent state still gets
    enough spatial context.
    """
    longer = max(width, height)
    if longer >= 3000:
        return 0.125
    if longer >= 1500:
        return 0.25
    if longer >= 800:
        return 0.4
    return 0.5


class _StubBackend:
    """Pure-numpy fallback. Not a real matte — just enough to run the pipeline."""

    name = "stub"

    def __call__(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = h / 2.0, w / 2.0
        radius = min(h, w) * 0.4
        dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        alpha = np.clip(1.0 - dist / radius, 0.0, 1.0).astype(np.float32)
        return frame_bgr, alpha

    def reset(self) -> None:
        return None


class _TorchScriptBackend:
    name = "torchscript"

    def __init__(self, cfg: MattingConfig):
        import torch  # noqa: F401  imported lazily so stub works without torch

        self._torch = torch
        device = cfg.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        self._dtype = torch.float16 if (cfg.fp16 and self._device.type == "cuda") else torch.float32
        # Resolution-aware ratio is resolved per-frame the first time we see a frame.
        self._cfg_ratio = cfg.downsample_ratio
        self._downsample: Optional[float] = None

        model = torch.jit.load(cfg.model_path, map_location=self._device)
        model.eval()
        if self._dtype == torch.float16:
            model = model.half()
        self._model = model
        self._rec: List[Optional["torch.Tensor"]] = [None, None, None, None]

    def reset(self) -> None:
        self._rec = [None, None, None, None]

    @property
    def downsample_ratio(self) -> Optional[float]:
        return self._downsample

    def _resolve_ratio(self, frame_bgr: np.ndarray) -> float:
        if isinstance(self._cfg_ratio, (int, float)):
            return float(self._cfg_ratio)
        h, w = frame_bgr.shape[:2]
        return auto_downsample_ratio(w, h)

    @staticmethod
    def _to_tensor(frame_bgr: np.ndarray, torch_mod, device, dtype):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        t = torch_mod.from_numpy(rgb).to(device=device, dtype=dtype) / 255.0
        return t.permute(2, 0, 1).unsqueeze(0)

    def __call__(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        if self._downsample is None:
            self._downsample = self._resolve_ratio(frame_bgr)
        with torch.inference_mode():
            src = self._to_tensor(frame_bgr, torch, self._device, self._dtype)
            outputs = self._model(src, *self._rec, self._downsample)
            fgr_t, pha_t = outputs[0], outputs[1]
            self._rec = list(outputs[2:6])
            fgr = (fgr_t.squeeze(0).clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)
            fgr_bgr = cv2.cvtColor(fgr, cv2.COLOR_RGB2BGR)
            alpha = pha_t.squeeze(0).squeeze(0).clamp(0, 1).float().cpu().numpy().astype(np.float32)
        return fgr_bgr, alpha


def _scene_cut_distance(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> float:
    """Mean L1 distance on a tiny thumbnail — robust + cheap."""
    a = cv2.resize(prev_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    b = cv2.resize(curr_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(a, b).mean()) / 255.0


class MattingEngine:
    """Public matting facade. Resolves backend at construction time."""

    def __init__(self, cfg: MattingConfig):
        self.cfg = cfg
        self.backend = self._build_backend(cfg)
        self._prev_frame: Optional[np.ndarray] = None
        self.cuts_detected: int = 0

    @staticmethod
    def _build_backend(cfg: MattingConfig):
        path = cfg.model_path
        if path and os.path.isfile(path):
            try:
                return _TorchScriptBackend(cfg)
            except Exception as e:
                print(f"[matting] TorchScript backend failed ({e}); falling back to stub.")
        return _StubBackend()

    @property
    def backend_name(self) -> str:
        return self.backend.name

    @property
    def downsample_ratio(self) -> Optional[float]:
        return getattr(self.backend, "downsample_ratio", None)

    def reset(self) -> None:
        if hasattr(self.backend, "reset"):
            self.backend.reset()
        self._prev_frame = None

    def process(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.cfg.auto_reset_on_cut and self._prev_frame is not None:
            d = _scene_cut_distance(self._prev_frame, frame_bgr)
            if d > self.cfg.cut_threshold:
                self.reset()
                self.cuts_detected += 1
        result = self.backend(frame_bgr)
        self._prev_frame = frame_bgr
        return result
