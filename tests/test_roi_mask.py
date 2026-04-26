"""Unit tests for ROI mask persistence and application."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.protection.roi_mask import (  # noqa: E402
    ROIConfig,
    ROIGuard,
    Rect,
    load_rois,
    save_rois,
)


class ROIPersistenceTest(unittest.TestCase):
    def test_round_trip(self):
        cfg = ROIConfig(enabled=True, rects=[Rect(1, 2, 3, 4), Rect(10, 20, 30, 40)], feather_px=7)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "store.roi.json")
            save_rois(path, cfg)
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(payload["feather_px"], 7)
            self.assertEqual(len(payload["rects"]), 2)
            loaded = load_rois(path)
            self.assertEqual(len(loaded.rects), 2)
            self.assertEqual(loaded.rects[1], Rect(10, 20, 30, 40))


class ROIGuardTest(unittest.TestCase):
    def test_disabled_passes_through(self):
        guard = ROIGuard(ROIConfig(enabled=False, rects=[Rect(0, 0, 5, 5)]))
        alpha = np.zeros((20, 20), dtype=np.float32)
        out = guard.apply(alpha)
        self.assertTrue(np.array_equal(out, alpha))

    def test_rect_is_protected(self):
        cfg = ROIConfig(enabled=True, rects=[Rect(2, 3, 6, 4)], feather_px=0)
        guard = ROIGuard(cfg, frame_size=(20, 20))
        alpha = np.zeros((20, 20), dtype=np.float32)
        out = guard.apply(alpha)
        self.assertEqual(out[5, 5], 1.0)
        self.assertEqual(out[0, 0], 0.0)

    def test_clipped_to_frame(self):
        cfg = ROIConfig(enabled=True, rects=[Rect(-5, -5, 100, 100)], feather_px=0)
        guard = ROIGuard(cfg, frame_size=(10, 10))
        alpha = np.zeros((10, 10), dtype=np.float32)
        out = guard.apply(alpha)
        self.assertTrue(np.all(out == 1.0))


if __name__ == "__main__":
    unittest.main()
