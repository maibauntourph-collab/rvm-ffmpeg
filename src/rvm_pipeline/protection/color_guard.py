"""HSV color-range guard.

Pixels falling inside the configured HSV band are *forced* to be kept by the
matte (alpha=1). Useful when the staging area uses a known blue/green wall
that sometimes confuses the model — or, conversely, can be inverted via
``invert=True`` to *force* removal of a specific chroma key region.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class ColorGuardConfig:
    enabled: bool = False
    lower_hsv: Tuple[int, int, int] = (95, 80, 60)     # default: cyan-blue
    upper_hsv: Tuple[int, int, int] = (130, 255, 255)
    invert: bool = False
    feather_px: int = 5


class ColorGuard:
    def __init__(self, cfg: ColorGuardConfig):
        self.cfg = cfg

    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, np.array(cfg.lower_hsv), np.array(cfg.upper_hsv))
        if cfg.feather_px > 0:
            k = cfg.feather_px * 2 + 1
            m = cv2.GaussianBlur(m, (k, k), 0)
        out = m.astype(np.float32) / 255.0
        return 1.0 - out if cfg.invert else out

    def apply(self, alpha: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.cfg.enabled:
            return alpha
        guard = self.mask(frame_bgr)
        if guard.shape != alpha.shape:
            guard = cv2.resize(guard, (alpha.shape[1], alpha.shape[0]))
        # Force keep: take pixel-wise max with the guard.
        return np.maximum(alpha, guard)
