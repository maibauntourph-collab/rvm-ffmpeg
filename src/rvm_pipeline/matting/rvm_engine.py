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
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MattingConfig:
    model_path: Optional[str] = None
    device: str = "auto"          # "auto" | "cuda" | "cpu"
    downsample_ratio: float = 0.25
    fp16: bool = False


class _StubBackend:
    """Pure-numpy fallback. Not a real matte — just enough to run the pipeline."""

    name = "stub"

    def __call__(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # Center-weighted soft mask so output is recognizable in smoke tests.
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
        self._downsample = float(cfg.downsample_ratio)

        model = torch.jit.load(cfg.model_path, map_location=self._device)
        model.eval()
        if self._dtype == torch.float16:
            model = model.half()
        self._model = model
        self._rec: List[Optional["torch.Tensor"]] = [None, None, None, None]

    def reset(self) -> None:
        self._rec = [None, None, None, None]

    @staticmethod
    def _to_tensor(frame_bgr: np.ndarray, torch_mod, device, dtype):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        t = torch_mod.from_numpy(rgb).to(device=device, dtype=dtype) / 255.0
        return t.permute(2, 0, 1).unsqueeze(0)

    def __call__(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        with torch.inference_mode():
            src = self._to_tensor(frame_bgr, torch, self._device, self._dtype)
            outputs = self._model(src, *self._rec, self._downsample)
            fgr_t, pha_t = outputs[0], outputs[1]
            self._rec = list(outputs[2:6])
            fgr = (fgr_t.squeeze(0).clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)
            fgr_bgr = cv2.cvtColor(fgr, cv2.COLOR_RGB2BGR)
            alpha = pha_t.squeeze(0).squeeze(0).clamp(0, 1).float().cpu().numpy().astype(np.float32)
        return fgr_bgr, alpha


class MattingEngine:
    """Public matting facade. Resolves backend at construction time."""

    def __init__(self, cfg: MattingConfig):
        self.cfg = cfg
        self.backend = self._build_backend(cfg)

    @staticmethod
    def _build_backend(cfg: MattingConfig):
        path = cfg.model_path
        if path and os.path.isfile(path):
            try:
                return _TorchScriptBackend(cfg)
            except Exception as e:  # pragma: no cover — surfaced in logs
                print(f"[matting] TorchScript backend failed ({e}); falling back to stub.")
        return _StubBackend()

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def reset(self) -> None:
        self.backend.reset() if hasattr(self.backend, "reset") else None

    def process(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.backend(frame_bgr)
