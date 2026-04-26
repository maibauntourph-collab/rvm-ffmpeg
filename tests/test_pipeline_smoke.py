"""Smoke test for the pipeline end-to-end with synthetic frames.

Runs without torch / NDI / GPU. Requires only numpy + opencv + ffmpeg binary.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.compositor.ffmpeg_writer import CompositorConfig, FFmpegCompositor  # noqa: E402
from rvm_pipeline.matting.rvm_engine import MattingConfig, MattingEngine  # noqa: E402
from rvm_pipeline.protection.color_guard import ColorGuard, ColorGuardConfig  # noqa: E402
from rvm_pipeline.protection.roi_mask import ROIConfig, ROIGuard, Rect  # noqa: E402


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg binary not available")
class PipelineSmokeTest(unittest.TestCase):
    def test_stub_pipeline_writes_video(self):
        out = os.path.join(ROOT, "outputs", "_smoke_test.mp4")
        if os.path.exists(out):
            os.remove(out)

        engine = MattingEngine(MattingConfig(model_path=None))
        guard = ColorGuard(ColorGuardConfig(enabled=True))
        roi = ROIGuard(ROIConfig(enabled=True, rects=[Rect(10, 10, 100, 100)]),
                       frame_size=(180, 320))

        cfg = CompositorConfig(width=320, height=180, fps=30.0, output_path=out,
                               background="#101020", encoder="libx264", crf=28)

        with FFmpegCompositor(cfg) as comp:
            for i in range(15):
                frame = np.full((180, 320, 3), (i * 8 % 256, 80, 200), dtype=np.uint8)
                fgr, alpha = engine.process(frame)
                alpha = guard.apply(alpha, frame)
                alpha = roi.apply(alpha)
                comp.write(fgr, alpha)

        self.assertTrue(os.path.exists(out))
        self.assertGreater(os.path.getsize(out), 1000)

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,nb_frames",
             "-of", "default=nw=1", out],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("width=320", probe.stdout)
        self.assertIn("height=180", probe.stdout)
        os.remove(out)


if __name__ == "__main__":
    unittest.main()
