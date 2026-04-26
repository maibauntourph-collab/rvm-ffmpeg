#!/usr/bin/env python3
"""End-to-end quality demo: sample clip → RVM matting → composite mp4.

Resolves the model from ``--model`` or the first ``*.torchscript`` file
in ``./models``. If no model or torch is available, falls back to the
stub matter so the script still produces *something* runnable.

Usage::

    # 1. Generate a synthetic input (or use --input to point at your own clip)
    python scripts/make_sample_clip.py

    # 2. Run the demo
    python scripts/run_quality_demo.py
    python scripts/run_quality_demo.py --input samples/my_real_video.mp4 \
        --background backgrounds/studio_loop.mp4
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from datetime import datetime

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rvm_pipeline.compositor.ffmpeg_writer import CompositorConfig, FFmpegCompositor  # noqa: E402
from rvm_pipeline.inputs.video_source import OpenCVSource  # noqa: E402
from rvm_pipeline.matting.rvm_engine import MattingConfig, MattingEngine  # noqa: E402
from rvm_pipeline.utils.report import RunReport, write_report  # noqa: E402


def _resolve_model(arg: str) -> str | None:
    if arg:
        return arg if os.path.isfile(arg) else None
    candidates = sorted(glob.glob(os.path.join(ROOT, "models", "*.torchscript")))
    return candidates[0] if candidates else None


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the matting pipeline on a sample clip.")
    p.add_argument("--input", default="samples/walking_silhouette.mp4")
    p.add_argument("--background", default="backgrounds/studio_loop.mp4")
    p.add_argument("--model", default="")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--downsample-ratio", type=float, default=0.25)
    p.add_argument("--encoder", default="libx264", choices=["libx264", "nvenc"])
    p.add_argument("--output-name", default="")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    if not os.path.isfile(args.input):
        print(f"Input clip not found: {args.input}\n"
              f"Run: python scripts/make_sample_clip.py", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Could not open input: {args.input}", file=sys.stderr)
        return 2
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    model_path = _resolve_model(args.model)
    if model_path is None:
        print("[demo] no .torchscript checkpoint found — falling back to stub matter.")
    else:
        print(f"[demo] using model: {model_path}")

    background = args.background if os.path.isfile(args.background) else "#102030"
    if background != args.background:
        print(f"[demo] background not found, using solid color {background}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_name = args.output_name or f"Demo_{stamp}.mp4"
    if not out_name.endswith(".mp4"):
        out_name += ".mp4"
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, out_name)
    report_path = os.path.join(args.report_dir, out_name.replace(".mp4", ".md"))

    engine = MattingEngine(MattingConfig(
        model_path=model_path,
        device=args.device,
        downsample_ratio=args.downsample_ratio,
    ))
    comp_cfg = CompositorConfig(
        width=width, height=height, fps=fps,
        output_path=output_path, background=background, encoder=args.encoder,
    )

    started = datetime.now()
    t0 = time.monotonic()
    frames = 0

    print(f"[demo] {width}x{height} @ {fps:g}fps  backend={engine.backend_name}")
    print(f"[demo] writing → {output_path}")

    with OpenCVSource(args.input) as src, FFmpegCompositor(comp_cfg) as comp:
        for _, frame in src.frames():
            fgr, alpha = engine.process(frame)
            comp.write(fgr, alpha)
            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break

    elapsed = time.monotonic() - t0
    finished = datetime.now()

    report = RunReport(
        output_video=output_path,
        source_kind="file",
        source_target=args.input,
        width=width,
        height=height,
        fps=fps,
        matting_backend=engine.backend_name,
        encoder=args.encoder,
        frames=frames,
        elapsed_seconds=elapsed,
        color_guard=False,
        roi_protect=False,
        background=background,
        started_at=started,
        finished_at=finished,
        notes="Quality demo run via scripts/run_quality_demo.py.",
    )
    write_report(report_path, report)
    print(f"[demo] frames={frames} avg_fps={report.average_fps:.2f}")
    print(f"[demo] report → {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
