"""End-to-end test: arbitrary mp4 file flows through the pipeline.

Generates a tiny mp4 with ffmpeg's ``testsrc``, opens it via the file
source abstraction, runs it through the matting engine (stub backend
so this stays fast and dependency-light), composites against a solid
background, and verifies a valid mp4 came out the other side.

Demonstrates that the pipeline accepts any video file as input.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.compositor.ffmpeg_writer import CompositorConfig, FFmpegCompositor  # noqa: E402
from rvm_pipeline.inputs.video_source import SourceConfig, open_source  # noqa: E402
from rvm_pipeline.matting.rvm_engine import MattingConfig, MattingEngine  # noqa: E402


def _ffmpeg_make_clip(path: str, w: int, h: int, fps: int, seconds: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi",
        "-i", f"testsrc=duration={seconds}:size={w}x{h}:rate={fps}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        path,
    ]
    subprocess.run(cmd, check=True)


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg binary not available")
class FileInputPipelineTest(unittest.TestCase):
    def test_pipeline_consumes_arbitrary_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "input.mp4")
            out_path = os.path.join(tmp, "output.mp4")
            _ffmpeg_make_clip(in_path, w=160, h=120, fps=15, seconds=2)

            cfg = SourceConfig(kind="file", target=in_path)
            engine = MattingEngine(MattingConfig(model_path=None))
            comp_cfg = CompositorConfig(
                width=160, height=120, fps=15.0,
                output_path=out_path, background="#101020",
                encoder="libx264", crf=28,
            )

            frames = 0
            with open_source(cfg) as src, FFmpegCompositor(comp_cfg) as comp:
                for _, frame in src.frames():
                    fgr, alpha = engine.process(frame)
                    comp.write(fgr, alpha)
                    frames += 1

            self.assertGreater(frames, 0)
            self.assertTrue(os.path.exists(out_path))
            self.assertGreater(os.path.getsize(out_path), 1000)

            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,nb_frames,codec_name",
                 "-of", "default=nw=1", out_path],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("codec_name=h264", probe.stdout)
            self.assertIn("width=160", probe.stdout)
            self.assertIn("height=120", probe.stdout)
            self.assertIn(f"nb_frames={frames}", probe.stdout)


if __name__ == "__main__":
    unittest.main()
