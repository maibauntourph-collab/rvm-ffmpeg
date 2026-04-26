"""Region-of-interest protection mask.

Stores rectangular ROIs (and an optional feather radius) in a JSON sidecar so
operators can reuse the same protection between sessions. Use the interactive
helper to drag boxes over a still frame; persisted ROIs are then merged into
the alpha matte at runtime — pixels inside the ROI are forced to alpha=1.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int


@dataclass
class ROIConfig:
    enabled: bool = False
    rects: List[Rect] = field(default_factory=list)
    feather_px: int = 12


def save_rois(path: str, cfg: ROIConfig) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"rects": [asdict(r) for r in cfg.rects], "feather_px": cfg.feather_px}, f, indent=2)


def load_rois(path: str) -> ROIConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rects = [Rect(**r) for r in data.get("rects", [])]
    return ROIConfig(enabled=bool(rects), rects=rects, feather_px=int(data.get("feather_px", 12)))


def select_rois_interactive(frame_bgr: np.ndarray, window: str = "Select ROIs") -> List[Rect]:
    """Lets the operator drag multiple rectangles. SPACE/ENTER confirms one,
    ESC ends selection. Returns the collected list (possibly empty)."""
    boxes = cv2.selectROIs(window, frame_bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window)
    return [Rect(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes if w > 0 and h > 0]


class ROIGuard:
    def __init__(self, cfg: ROIConfig, frame_size: Optional[Tuple[int, int]] = None):
        self.cfg = cfg
        self._cached: Optional[Tuple[Tuple[int, int], np.ndarray]] = None
        if frame_size is not None:
            self._build(frame_size)

    def _build(self, frame_size: Tuple[int, int]) -> np.ndarray:
        h, w = frame_size
        mask = np.zeros((h, w), dtype=np.float32)
        for r in self.cfg.rects:
            x0 = max(0, r.x); y0 = max(0, r.y)
            x1 = min(w, r.x + r.w); y1 = min(h, r.y + r.h)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 1.0
        if self.cfg.feather_px > 0:
            k = self.cfg.feather_px * 2 + 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)
        self._cached = (frame_size, mask)
        return mask

    def apply(self, alpha: np.ndarray) -> np.ndarray:
        if not self.cfg.enabled or not self.cfg.rects:
            return alpha
        size = alpha.shape[:2]
        if self._cached is None or self._cached[0] != size:
            self._build(size)
        assert self._cached is not None
        return np.maximum(alpha, self._cached[1])
