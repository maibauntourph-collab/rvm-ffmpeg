"""Pipeline entry point.

Example invocations
-------------------
Smoke run with synthetic frames (no camera, no torch needed)::

    python -m rvm_pipeline.app --source synthetic --max-frames 60 \
        --background "#102030" --no-preview

Webcam → MP4, with a downloaded RVM model::

    python -m rvm_pipeline.app --source webcam \
        --model models/rvm_mobilenetv3_fp32.torchscript \
        --background backgrounds/studio.mp4 --encoder nvenc

NDI from a phone, using a saved ROI preset::

    python -m rvm_pipeline.app --source ndi --source-target "iPhone (Camera)" \
        --model models/rvm_mobilenetv3_fp32.torchscript \
        --roi-file presets/store.roi.json --color-guard
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from .compositor.ffmpeg_writer import CompositorConfig, FFmpegCompositor
from .inputs.video_source import SourceConfig, open_source
from .matting.rvm_engine import MattingConfig, MattingEngine
from .protection.color_guard import ColorGuard, ColorGuardConfig
from .protection.roi_mask import ROIConfig, ROIGuard, load_rois, save_rois, select_rois_interactive
from .utils.report import RunReport, write_report


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RVM + FFmpeg real-time matting pipeline")

    p.add_argument("--source", choices=["webcam", "file", "ndi", "synthetic"], default="synthetic")
    p.add_argument("--source-target", default="",
                   help="webcam index, file path or http(s)/rtsp URL, or NDI stream name")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--max-frames", type=int, default=0, help="0 = unlimited")

    p.add_argument("--model", default="", help="path to RVM TorchScript model (.torchscript)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--downsample-ratio", default="auto",
                   help="float in (0,1] or 'auto' (resolution-aware: 0.25 @1080p, 0.125 @4K)")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--no-auto-cut-reset", dest="auto_cut_reset", action="store_false", default=True,
                   help="disable scene-cut detection (RVM recurrent state will persist across cuts)")
    p.add_argument("--cut-threshold", type=float, default=0.35,
                   help="mean L1 (0..1) above this triggers a state reset")

    p.add_argument("--background", default="#202020", help="solid color (#rrggbb / name) or video path")
    p.add_argument("--encoder", default="auto", choices=["auto", "libx264", "nvenc"],
                   help="auto picks h264_nvenc when ffmpeg supports it, else libx264")
    p.add_argument("--crf", type=int, default=20)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--output-name", default="", help="overrides auto-generated Reels_YYYYMMDD_HHMM.mp4")

    p.add_argument("--color-guard", action="store_true")
    p.add_argument("--guard-lower", default="95,80,60", help="HSV lower bound 'h,s,v'")
    p.add_argument("--guard-upper", default="130,255,255", help="HSV upper bound 'h,s,v'")
    p.add_argument("--guard-invert", action="store_true")

    p.add_argument("--roi-file", default="", help="JSON with persisted ROIs")
    p.add_argument("--roi-pick", action="store_true", help="interactively select ROIs from first frame")
    p.add_argument("--roi-save", default="", help="save picked ROIs to this path")

    p.add_argument("--preview", dest="preview", action="store_true", default=True)
    p.add_argument("--no-preview", dest="preview", action="store_false")
    p.add_argument("--report-dir", default="reports")
    return p.parse_args(argv)


def _hsv_tuple(spec: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated ints, got {spec!r}")
    return tuple(parts)  # type: ignore[return-value]


def _output_paths(args: argparse.Namespace) -> tuple[str, str]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    base = args.output_name or f"Reels_{stamp}.mp4"
    if not base.endswith(".mp4"):
        base += ".mp4"
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    video_path = os.path.join(args.output_dir, base)
    report_path = os.path.join(args.report_dir, base.replace(".mp4", ".md"))
    return video_path, report_path


def run(argv=None) -> int:
    args = _parse_args(argv)

    src_cfg = SourceConfig(
        kind=args.source,
        target=args.source_target,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    try:
        downsample = float(args.downsample_ratio)
    except (TypeError, ValueError):
        downsample = "auto"
    matt_cfg = MattingConfig(
        model_path=args.model or None,
        device=args.device,
        downsample_ratio=downsample,
        fp16=args.fp16,
        auto_reset_on_cut=args.auto_cut_reset,
        cut_threshold=args.cut_threshold,
    )
    guard_cfg = ColorGuardConfig(
        enabled=args.color_guard,
        lower_hsv=_hsv_tuple(args.guard_lower),
        upper_hsv=_hsv_tuple(args.guard_upper),
        invert=args.guard_invert,
    )

    roi_cfg = ROIConfig()
    if args.roi_file and os.path.isfile(args.roi_file):
        roi_cfg = load_rois(args.roi_file)
        roi_cfg.enabled = True

    video_path, report_path = _output_paths(args)
    comp_cfg = CompositorConfig(
        width=args.width,
        height=args.height,
        fps=args.fps,
        output_path=video_path,
        background=args.background,
        encoder=args.encoder,
        crf=args.crf,
    )

    engine = MattingEngine(matt_cfg)
    color_guard = ColorGuard(guard_cfg)
    started_at = datetime.now()
    t0 = time.monotonic()
    frames = 0
    notes_parts: list[str] = []

    try:
        with open_source(src_cfg) as source, FFmpegCompositor(comp_cfg) as compositor:
            resolved_encoder = compositor.resolved_encoder
            print(f"[pipeline] source={args.source} target={args.source_target!r} "
                  f"backend={engine.backend_name} encoder={resolved_encoder} "
                  f"auto_cut_reset={args.auto_cut_reset}")
            print(f"[pipeline] writing → {video_path}")
            roi_guard: ROIGuard | None = None

            for ts, frame_bgr in source.frames():
                if frame_bgr.shape[1] != args.width or frame_bgr.shape[0] != args.height:
                    frame_bgr = cv2.resize(frame_bgr, (args.width, args.height), interpolation=cv2.INTER_AREA)

                if frames == 0 and args.roi_pick:
                    rects = select_rois_interactive(frame_bgr)
                    roi_cfg = ROIConfig(enabled=bool(rects), rects=rects, feather_px=12)
                    if args.roi_save and rects:
                        save_rois(args.roi_save, roi_cfg)
                        notes_parts.append(f"ROIs saved to `{args.roi_save}`.")

                if roi_guard is None and roi_cfg.enabled and roi_cfg.rects:
                    roi_guard = ROIGuard(roi_cfg, frame_size=(args.height, args.width))

                fgr, alpha = engine.process(frame_bgr)
                alpha = color_guard.apply(alpha, frame_bgr)
                if roi_guard is not None:
                    alpha = roi_guard.apply(alpha)

                compositor.write(fgr, alpha)
                frames += 1

                if args.preview:
                    preview = compositor.composite(fgr, alpha, compositor.background.next())
                    cv2.imshow("RVM pipeline (q to quit)", preview)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        notes_parts.append("Preview-aborted by operator.")
                        break

                if args.max_frames and frames >= args.max_frames:
                    break
    finally:
        if args.preview:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - t0
    finished_at = datetime.now()

    auto_notes = [
        f"downsample_ratio={engine.downsample_ratio}",
        f"scene cuts detected (state reset count): {engine.cuts_detected}",
        f"encoder resolved → {resolved_encoder}",
    ]
    notes_parts = (notes_parts or []) + auto_notes
    report = RunReport(
        output_video=video_path,
        source_kind=args.source,
        source_target=args.source_target,
        width=args.width,
        height=args.height,
        fps=args.fps,
        matting_backend=engine.backend_name,
        encoder=resolved_encoder,
        frames=frames,
        elapsed_seconds=elapsed,
        color_guard=guard_cfg.enabled,
        roi_protect=bool(roi_cfg.enabled and roi_cfg.rects),
        background=args.background,
        started_at=started_at,
        finished_at=finished_at,
        notes="\n".join(notes_parts),
    )
    write_report(report_path, report)
    print(f"[pipeline] frames={frames} avg_fps={report.average_fps:.2f}")
    print(f"[pipeline] report → {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
