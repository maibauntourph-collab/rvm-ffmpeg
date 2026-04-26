"""Unit tests for the run report generator."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.utils.report import RunReport, write_report  # noqa: E402


def _sample_report(**overrides):
    base = dict(
        output_video="outputs/Reels_20260427_0255.mp4",
        source_kind="ndi",
        source_target="iPhone (Camera)",
        width=1920,
        height=1080,
        fps=30.0,
        matting_backend="torchscript",
        encoder="nvenc",
        frames=300,
        elapsed_seconds=10.0,
        color_guard=True,
        roi_protect=True,
        background="backgrounds/studio.mp4",
        started_at=datetime(2026, 4, 27, 2, 55, 0),
        finished_at=datetime(2026, 4, 27, 2, 55, 10),
    )
    base.update(overrides)
    return RunReport(**base)


class ReportTest(unittest.TestCase):
    def test_average_fps(self):
        r = _sample_report(frames=150, elapsed_seconds=5.0)
        self.assertEqual(r.average_fps, 30.0)

    def test_average_fps_zero_elapsed(self):
        r = _sample_report(frames=10, elapsed_seconds=0.0)
        self.assertEqual(r.average_fps, 0.0)

    def test_markdown_includes_key_fields(self):
        r = _sample_report(notes="Operator interrupted preview.")
        md = r.to_markdown()
        self.assertIn("Reels_20260427_0255.mp4", md)
        self.assertIn("1920 × 1080", md)
        self.assertIn("Backend**: torchscript", md)
        self.assertIn("Color guard**: on", md)
        self.assertIn("ROI protect**: on", md)
        self.assertIn("Operator interrupted preview.", md)

    def test_writes_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.md")
            write_report(path, _sample_report())
            with open(path, encoding="utf-8") as f:
                contents = f.read()
            self.assertTrue(contents.startswith("# Run report"))


if __name__ == "__main__":
    unittest.main()
