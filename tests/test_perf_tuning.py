"""Tests for resolution-aware downsample ratio, scene-cut auto-reset,
and the NVENC encoder probe."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.compositor.ffmpeg_writer import has_nvenc, resolve_encoder  # noqa: E402
from rvm_pipeline.matting.rvm_engine import (  # noqa: E402
    MattingConfig,
    MattingEngine,
    auto_downsample_ratio,
)


class AutoDownsampleRatioTest(unittest.TestCase):
    def test_4k_returns_eighth(self):
        self.assertAlmostEqual(auto_downsample_ratio(3840, 2160), 0.125)

    def test_1080p_returns_quarter(self):
        self.assertAlmostEqual(auto_downsample_ratio(1920, 1080), 0.25)

    def test_720p_returns_quarter(self):
        # 1280 long edge → still 1080p bracket
        self.assertAlmostEqual(auto_downsample_ratio(1280, 720), 0.4)

    def test_sd_returns_two_fifths(self):
        self.assertAlmostEqual(auto_downsample_ratio(854, 480), 0.4)

    def test_thumbnail_returns_half(self):
        self.assertAlmostEqual(auto_downsample_ratio(640, 360), 0.5)


class SceneCutAutoResetTest(unittest.TestCase):
    """Stub backend ignores the recurrent state, but the engine still
    counts cuts and clears its prev-frame cache. That counter is what
    the report exposes."""

    def _frame(self, value: int, h: int = 90, w: int = 160) -> np.ndarray:
        return np.full((h, w, 3), value, dtype=np.uint8)

    def test_no_cut_for_similar_frames(self):
        engine = MattingEngine(MattingConfig(model_path=None, cut_threshold=0.35))
        for _ in range(5):
            engine.process(self._frame(120))
        self.assertEqual(engine.cuts_detected, 0)

    def test_hard_cut_triggers_reset(self):
        engine = MattingEngine(MattingConfig(model_path=None, cut_threshold=0.20))
        engine.process(self._frame(20))
        engine.process(self._frame(20))
        engine.process(self._frame(240))   # huge jump → cut
        self.assertEqual(engine.cuts_detected, 1)

    def test_reset_disabled_when_flag_off(self):
        engine = MattingEngine(MattingConfig(
            model_path=None, auto_reset_on_cut=False, cut_threshold=0.05,
        ))
        engine.process(self._frame(0))
        engine.process(self._frame(255))   # would be a cut, but disabled
        self.assertEqual(engine.cuts_detected, 0)


class EncoderResolveTest(unittest.TestCase):
    def test_explicit_libx264_unchanged(self):
        self.assertEqual(resolve_encoder("libx264"), "libx264")

    def test_auto_falls_back_when_no_nvenc(self):
        # On CI / typical desktops without NVIDIA drivers, h264_nvenc is
        # absent and ``auto`` must resolve to libx264.
        if has_nvenc():
            self.assertEqual(resolve_encoder("auto"), "nvenc")
        else:
            self.assertEqual(resolve_encoder("auto"), "libx264")


if __name__ == "__main__":
    unittest.main()
