"""Unit tests for the HSV color guard."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.protection.color_guard import ColorGuard, ColorGuardConfig  # noqa: E402


def _solid_bgr(h, w, bgr):
    canvas = np.empty((h, w, 3), dtype=np.uint8)
    canvas[:] = bgr
    return canvas


class ColorGuardTest(unittest.TestCase):
    def test_disabled_passes_through(self):
        guard = ColorGuard(ColorGuardConfig(enabled=False))
        alpha = np.zeros((40, 60), dtype=np.float32)
        out = guard.apply(alpha, _solid_bgr(40, 60, (200, 100, 0)))
        self.assertTrue(np.array_equal(out, alpha))

    def test_blue_pixels_are_protected(self):
        guard = ColorGuard(ColorGuardConfig(enabled=True, feather_px=0))
        frame = _solid_bgr(40, 60, (200, 100, 0))  # cyan-blue in BGR
        alpha = np.zeros((40, 60), dtype=np.float32)
        out = guard.apply(alpha, frame)
        self.assertGreater(out.mean(), 0.9)

    def test_non_matching_pixels_left_alone(self):
        guard = ColorGuard(ColorGuardConfig(enabled=True, feather_px=0))
        frame = _solid_bgr(40, 60, (10, 200, 10))  # green
        alpha = np.full((40, 60), 0.3, dtype=np.float32)
        out = guard.apply(alpha, frame)
        self.assertAlmostEqual(out.mean(), 0.3, places=2)

    def test_invert_clears_matching_pixels(self):
        guard = ColorGuard(ColorGuardConfig(enabled=True, invert=True, feather_px=0))
        frame = _solid_bgr(40, 60, (200, 100, 0))
        alpha = np.full((40, 60), 0.6, dtype=np.float32)
        out = guard.apply(alpha, frame)
        self.assertAlmostEqual(out.mean(), 0.6, places=2)


if __name__ == "__main__":
    unittest.main()
