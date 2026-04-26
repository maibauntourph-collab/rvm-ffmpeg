#!/usr/bin/env python3
"""Gradio MVP UI for the matting/chroma pipeline.

Lets an operator:
  1. Pick (or upload) an input clip and a background.
  2. Pick a preset that declares the protected objects/sets so they
     are not keyed out (red wall + gold balloon + teal swing, etc.).
  3. Run the pipeline with the auto-detected matting offsets shown
     live in the UI for transparency.
  4. Download the resulting mp4.

Run::

    pip install gradio
    PYTHONPATH=src python scripts/mvp_ui.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import gradio as gr  # noqa: E402

from rvm_pipeline.compositor.ffmpeg_writer import CompositorConfig, FFmpegCompositor  # noqa: E402
from rvm_pipeline.matting.rvm_engine import MattingConfig, MattingEngine  # noqa: E402
from rvm_pipeline.nl_prompt import parse_prompt  # noqa: E402
from rvm_pipeline.preset import (  # noqa: E402
    ChromaConfig,
    Preset,
    ProtectedObject,
    RoiRect,
    list_presets,
    load_preset,
    save_preset,
)
from rvm_pipeline.utils.report import RunReport, write_report  # noqa: E402

# Reuse the tested chroma helpers from the CLI script.
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_chroma_demo import (  # noqa: E402
    _auto_detect_key,
    _despill,
    _kill_mask,
    _protect_mask,
)

PRESETS_DIR = os.path.join(ROOT, "presets")
BACKGROUNDS_DIR = os.path.join(ROOT, "backgrounds")
MODELS_DIR = os.path.join(ROOT, "models")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
REPORTS_DIR = os.path.join(ROOT, "reports")

MATTING_MODES = [
    "chroma-key (HSV + corner floodfill)",
    "rvm (local TorchScript)",
    "hybrid (RVM person + chroma object preserve)",
    "replicate (cloud RVM)",
]


def _local_models() -> list[str]:
    if not os.path.isdir(MODELS_DIR):
        return []
    return sorted(os.path.join(MODELS_DIR, n) for n in os.listdir(MODELS_DIR)
                  if n.endswith(".torchscript"))


# --- helpers --------------------------------------------------------------

def _list_named(directory: str, exts=(".mp4", ".mov", ".mkv")) -> list[str]:
    if not os.path.isdir(directory):
        return []
    return sorted(
        os.path.join(directory, n)
        for n in os.listdir(directory)
        if n.lower().endswith(exts)
    )


def _preset_choices() -> list[str]:
    return [os.path.basename(p) for p in list_presets(PRESETS_DIR)]


def _bg_choices() -> list[str]:
    files = [os.path.basename(p) for p in _list_named(BACKGROUNDS_DIR)]
    return ["(solid green)", "(solid blue)", "(solid black)", *files]


def _resolve_background(choice: str, uploaded: Optional[str]) -> str:
    if uploaded:
        return uploaded
    if choice == "(solid green)":
        return "green"
    if choice == "(solid blue)":
        return "#102030"
    if choice == "(solid black)":
        return "black"
    return os.path.join(BACKGROUNDS_DIR, choice)


def _pretty_hsv(t) -> str:
    if t is None:
        return "—"
    return f"({t[0]:>3}, {t[1]:>3}, {t[2]:>3})"


# --- preset round-trip view -----------------------------------------------

def load_preset_view(preset_name: str):
    if not preset_name:
        return "", "", "", ""
    p = load_preset(os.path.join(PRESETS_DIR, preset_name))
    desc = p.description
    chroma = (
        f"auto: {p.chroma.auto}\n"
        f"lower:  {_pretty_hsv(p.chroma.lower)}\n"
        f"upper:  {_pretty_hsv(p.chroma.upper)}\n"
        f"lower2: {_pretty_hsv(p.chroma.lower2)}\n"
        f"upper2: {_pretty_hsv(p.chroma.upper2)}\n"
        f"object_aware: {p.object_aware}   feather: {p.feather}   "
        f"erode_kill: {p.erode_kill}   spill: {p.spill}"
    )
    objects = "\n".join(
        f"- {o.name}: {_pretty_hsv(o.hsv_lower)} → {_pretty_hsv(o.hsv_upper)}"
        for o in p.objects
    ) or "(none)"
    rois = "\n".join(
        f"- x={r.x} y={r.y} w={r.w} h={r.h}"
        for r in p.roi_rects
    ) or "(none)"
    return desc, chroma, objects, rois


def save_new_preset(name: str, description: str,
                    chroma_auto: bool,
                    h_lo, s_lo, v_lo, h_hi, s_hi, v_hi,
                    object_aware: bool, feather: int, erode_kill: int, spill: float,
                    objects_text: str):
    if not name.strip():
        return "Preset name required."
    objects: list[ProtectedObject] = []
    for line in objects_text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj_name, hsv_part = line.split(":", 1)
            lo_part, up_part = hsv_part.split("->")
            lo = tuple(int(v.strip()) for v in lo_part.replace("(", "").replace(")", "").split(","))
            up = tuple(int(v.strip()) for v in up_part.replace("(", "").replace(")", "").split(","))
            objects.append(ProtectedObject(name=obj_name.strip(), hsv_lower=lo, hsv_upper=up))
        except Exception as e:
            return f"Cannot parse object line: {line!r} ({e})"

    preset = Preset(
        name=name.strip(),
        description=description.strip(),
        chroma=ChromaConfig(
            auto=bool(chroma_auto),
            lower=(int(h_lo), int(s_lo), int(v_lo)),
            upper=(int(h_hi), int(s_hi), int(v_hi)),
        ),
        object_aware=bool(object_aware),
        feather=int(feather),
        erode_kill=int(erode_kill),
        spill=float(spill),
        objects=objects,
    )
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in preset.name) + ".json"
    path = os.path.join(PRESETS_DIR, safe_name)
    save_preset(path, preset)
    return f"Saved → {path}"


# --- pipeline run --------------------------------------------------------

def run_pipeline(input_video, preset_name, bg_choice, bg_upload,
                 matting_mode, rvm_model_path, replicate_token, replicate_model,
                 fg_scale, fg_anchor, fg_offset_x, fg_offset_y,
                 obs_stream_url, nl_prompt, ffmpeg_extra,
                 progress=gr.Progress(track_tqdm=False)):
    if not input_video:
        return None, "No input video provided.", "", "", ""
    preset_path = os.path.join(PRESETS_DIR, preset_name) if preset_name else None
    preset = load_preset(preset_path) if preset_path else None

    if nl_prompt and preset_path:
        new_preset, nl_actions = parse_prompt(nl_prompt, load_preset(preset_path))
        preset = new_preset
    else:
        nl_actions = []

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        return None, f"Cannot open input: {input_video}", "", "", ""
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Resolve key range
    auto_log = ""
    if preset and not preset.chroma.auto:
        lo1, up1 = preset.chroma.lower, preset.chroma.upper
        lo2, up2 = preset.chroma.lower2, preset.chroma.upper2
        auto_log = "preset (manual key)"
    else:
        lo1, up1, lo2, up2 = _auto_detect_key(input_video, sample_frames=8, border_pct=0.10)
        auto_log = "auto-detected"

    feather = preset.feather if preset else 3
    erode_kill = preset.erode_kill if preset else 0
    spill = preset.spill if preset else 0.4
    interior_spill = preset.interior_spill if preset else 0.0
    # Corner-floodfill is forced ON unless the preset explicitly disables it.
    # This guarantees costume patterns sharing the backdrop's colour are
    # always preserved — they are not connected to any frame corner so the
    # floodfill cannot reach them.
    object_aware = bool(preset.object_aware) if preset else True
    protect_feather = preset.protect_feather if preset else 4
    protect_close = preset.protect_close if preset else 9
    protect_dilate = preset.protect_dilate if preset else 3
    lab_red_a = preset.lab_red_a if preset else 0
    min_trapped_size = preset.min_trapped_size if preset else 0
    r_dominance = preset.r_dominance if preset else 0.0
    objects = preset.objects if preset else []

    background = _resolve_background(bg_choice, bg_upload)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUTS_DIR, f"UI_{stamp}.mp4")
    report_path = os.path.join(REPORTS_DIR, f"UI_{stamp}.md")

    comp_cfg = CompositorConfig(
        width=width, height=height, fps=fps,
        output_path=out_path, background=background, encoder="libx264",
        fg_scale=float(fg_scale or 1.0),
        fg_anchor=fg_anchor or "center",
        fg_offset_x=int(fg_offset_x or 0),
        fg_offset_y=int(fg_offset_y or 0),
        stream_url=(obs_stream_url or "").strip(),
    )

    started = datetime.now()
    t0 = time.monotonic()
    frames = 0

    rvm_engine = None
    use_rvm = matting_mode in (MATTING_MODES[1], MATTING_MODES[2])
    if use_rvm and rvm_model_path and os.path.isfile(rvm_model_path):
        rvm_engine = MattingEngine(MattingConfig(
            model_path=rvm_model_path, downsample_ratio="auto",
        ))
    use_chroma = matting_mode in (MATTING_MODES[0], MATTING_MODES[2])
    rvm_only = matting_mode == MATTING_MODES[1]
    replicate_path = None
    if matting_mode == MATTING_MODES[3]:
        try:
            from rvm_pipeline.matting.replicate_engine import (
                ReplicateMatter, ReplicateMattingConfig,
            )
            matter = ReplicateMatter(ReplicateMattingConfig(
                api_token=replicate_token or None,
                model=replicate_model or "cjwbw/rvm",
            ))
            replicate_path = matter.run(input_video)
            input_video = replicate_path  # downstream reads the matted clip
            use_chroma = False
            rvm_engine = None
        except Exception as e:
            return None, f"Replicate failed: {e}", "", "", ""

    cap = cv2.VideoCapture(input_video)
    try:
        with FFmpegCompositor(comp_cfg) as comp:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if use_chroma:
                    kill, definite_kill = _kill_mask(
                        frame, lo1, up1, lo2, up2,
                        feather, erode_px=erode_kill,
                        object_aware=object_aware,
                        lab_red_a=lab_red_a,
                        min_trapped_size=min_trapped_size,
                        r_dominance=r_dominance,
                        return_definite=True,
                    )
                else:
                    kill = np.zeros(frame.shape[:2], dtype=np.float32)
                    definite_kill = None
                interior = None
                if objects and use_chroma:
                    keep = np.zeros(frame.shape[:2], dtype=np.float32)
                    for o in objects:
                        m = _protect_mask(
                            frame, o.hsv_lower, o.hsv_upper,
                            o.feather_px if o.feather_px is not None else protect_feather,
                            close_px=o.close_px if o.close_px is not None else protect_close,
                            dilate_px=o.dilate_px if o.dilate_px is not None else protect_dilate,
                        )
                        keep = np.maximum(keep, m)
                    kill = np.clip(kill - keep, 0.0, 1.0)
                    interior = keep
                if definite_kill is not None and definite_kill.any():
                    kill = np.maximum(kill, definite_kill)
                edge_feather = preset.edge_feather if preset else 0
                alpha = np.clip(1.0 - kill, 0.0, 1.0)
                if edge_feather > 0:
                    k = edge_feather * 2 + 1
                    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
                if rvm_engine is not None:
                    _, rvm_alpha = rvm_engine.process(frame)
                    if rvm_alpha.shape != alpha.shape:
                        rvm_alpha = cv2.resize(rvm_alpha,
                                               (alpha.shape[1], alpha.shape[0]))
                    if rvm_only:
                        alpha = rvm_alpha
                    else:
                        alpha = np.maximum(alpha, rvm_alpha)
                fgr = _despill(frame, kill, spill,
                               interior_mask=interior,
                               interior_strength=interior_spill)
                comp.write(fgr, alpha)
                frames += 1
                if n_total > 0 and frames % 5 == 0:
                    progress(frames / n_total, desc=f"frame {frames}/{n_total}")
    finally:
        cap.release()

    elapsed = time.monotonic() - t0
    finished = datetime.now()
    write_report(report_path, RunReport(
        output_video=out_path,
        source_kind="file",
        source_target=input_video,
        width=width, height=height, fps=fps,
        matting_backend=("preset:" + preset.name) if preset else "chroma-key",
        encoder="libx264",
        frames=frames,
        elapsed_seconds=elapsed,
        color_guard=False,
        roi_protect=bool(preset and preset.roi_rects),
        background=background,
        started_at=started,
        finished_at=finished,
        notes=f"UI run ({auto_log}); key={lo1}->{up1}"
              + (f", {lo2}->{up2}" if lo2 else ""),
    ))

    ffmpeg_cmd_preview = (
        f"ffmpeg -f rawvideo -pix_fmt bgr24 -s {width}x{height} "
        f"-r {fps:g} -i - -c:v libx264 -preset veryfast -crf 20 "
        f"-pix_fmt yuv420p {out_path}"
        + (f"   (+stream tee → {comp_cfg.stream_url})" if comp_cfg.stream_url else "")
    )
    modules = [
        ("FFmpeg encoder",       comp_cfg.encoder, True),
        ("Background source",    f"{os.path.basename(background) if os.path.isfile(background) else background}", True),
        ("Chroma key (HSV)",     f"{lo1}->{up1}" + (f", {lo2}->{up2}" if lo2 else ""), use_chroma),
        ("Lab a-channel kill",   f"a > {lab_red_a}", use_chroma and lab_red_a > 0),
        ("R-dominance kill",     f"≥ {r_dominance}× max(G,B)", use_chroma and r_dominance > 0),
        ("Object-aware floodfill", "corners + connected-components", use_chroma and object_aware),
        ("Min trapped size",     f"{min_trapped_size}px", use_chroma and min_trapped_size > 0),
        ("Erode kill mask",      f"{erode_kill}px", use_chroma and erode_kill > 0),
        ("Edge feather",         f"{(preset.edge_feather if preset else 0)}px",
                                  bool(preset and preset.edge_feather > 0)),
        ("Despill",              f"edge={spill:.2f} interior={interior_spill:.2f}",
                                  use_chroma and (spill > 0 or interior_spill > 0)),
        ("Object protect (HSV)", f"{len(objects)} declared", use_chroma and bool(objects)),
        ("RVM matter (TorchScript)",
         (rvm_engine.backend_name + f" / ratio={rvm_engine.downsample_ratio}") if rvm_engine else "off",
         rvm_engine is not None),
        ("Foreground placement", f"scale={fg_scale}, anchor={fg_anchor}", float(fg_scale or 1.0) < 0.999),
        ("NL prompt actions",    "; ".join(nl_actions) if nl_actions else "—", bool(nl_actions)),
        ("FFmpeg command",       ffmpeg_cmd_preview, True),
        ("Mode",                 matting_mode, True),
    ]
    modules_md = "### Pipeline modules\n" + "\n".join(
        f"- {'✅' if active else '⬜'} **{name}** — {detail}" for name, detail, active in modules
    )

    summary = (
        f"### Auto-detected matting offsets ({auto_log})\n"
        f"**Primary range**: lower {_pretty_hsv(lo1)} → upper {_pretty_hsv(up1)}\n\n"
        f"**Secondary range** (hue wrap): lower {_pretty_hsv(lo2)} → upper {_pretty_hsv(up2)}\n\n"
        f"**Object-aware**: {object_aware}   **Feather**: {feather}   "
        f"**Erode**: {erode_kill}   **Spill**: {spill}\n\n"
        f"**Protected objects**: " + ("none" if not objects else
            "\n - " + "\n - ".join(
                f"{o.name}: {_pretty_hsv(o.hsv_lower)}→{_pretty_hsv(o.hsv_upper)}"
                + (f"  [close={o.close_px}, dilate={o.dilate_px}]"
                   if (o.close_px is not None or o.dilate_px is not None) else "")
                for o in objects))
        + "\n\n" + modules_md
    )
    perf = (
        f"frames: {frames}    elapsed: {elapsed:.2f} s    "
        f"avg fps: {frames / elapsed:.2f}\n"
        f"output: {out_path}\nreport: {report_path}"
    )
    return out_path, "Done.", summary, perf, json.dumps({
        "lower": list(lo1), "upper": list(up1),
        "lower2": list(lo2) if lo2 else None,
        "upper2": list(up2) if up2 else None,
        "object_aware": object_aware,
        "feather": feather, "erode_kill": erode_kill, "spill": spill,
        "objects": [
            {"name": o.name,
             "hsv_lower": list(o.hsv_lower),
             "hsv_upper": list(o.hsv_upper)} for o in objects
        ],
    }, indent=2, ensure_ascii=False)


# --- UI -------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="RVM + Chroma MVP") as app:
        gr.Markdown("# RVM + Chroma MVP\n"
                    "Pick or build a preset that declares the protected objects, "
                    "then run on any clip. Auto-detected matting offsets are shown "
                    "every run for full transparency.")

        with gr.Tab("Run"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Video(label="Input clip")
                    matting_dd = gr.Dropdown(
                        label="Matting mode",
                        choices=MATTING_MODES,
                        value=MATTING_MODES[2],   # default to hybrid
                        info="chroma = solid backdrop only · rvm = AI human "
                             "matting only · hybrid = RVM person + chroma "
                             "object preserve · replicate = run on cloud",
                    )
                    rvm_model_dd = gr.Dropdown(
                        label="Local RVM model (TorchScript)",
                        choices=_local_models() or ["(none)"],
                        value=(_local_models() or ["(none)"])[0],
                        info="needed for rvm / hybrid modes",
                    )
                    with gr.Row():
                        repl_token = gr.Textbox(
                            label="Replicate API token",
                            type="password",
                            placeholder="r8_...   (only for replicate mode)",
                        )
                        repl_model = gr.Textbox(
                            label="Replicate model",
                            value="cjwbw/rvm",
                            info="e.g. cjwbw/rvm, lucataco/modnet",
                        )
                    preset_dd = gr.Dropdown(
                        label="Preset", choices=_preset_choices(),
                        value=(_preset_choices() or [None])[0],
                    )
                    bg_dd = gr.Dropdown(
                        label="Background", choices=_bg_choices(),
                        value=_bg_choices()[0],
                    )
                    bg_upload = gr.Video(label="Or upload background")
                    with gr.Accordion("Foreground placement", open=False):
                        fg_scale_in = gr.Slider(
                            label="Subject size", minimum=0.10, maximum=1.00,
                            step=0.05, value=1.00,
                            info="1.0 = full canvas; 0.6 makes the matted "
                                 "subject 60% of canvas size",
                        )
                        fg_anchor_in = gr.Dropdown(
                            label="Anchor",
                            choices=["center", "top", "bottom", "left", "right",
                                     "top-left", "top-right",
                                     "bottom-left", "bottom-right"],
                            value="center",
                        )
                        with gr.Row():
                            fg_off_x_in = gr.Slider(
                                label="Offset X (px)", minimum=-500, maximum=500,
                                step=5, value=0,
                            )
                            fg_off_y_in = gr.Slider(
                                label="Offset Y (px)", minimum=-500, maximum=500,
                                step=5, value=0,
                            )
                    with gr.Accordion("OBS streaming output (optional)", open=False):
                        obs_url_in = gr.Textbox(
                            label="Stream URL",
                            placeholder="udp://127.0.0.1:9999  "
                                        "or  rtmp://localhost/live/stream",
                            info="Leave empty to write only the mp4. "
                                 "OBS Media Source: udp://@:9999 (UDP) "
                                 "or the same RTMP URL (RTMP).",
                        )
                    with gr.Accordion("Natural-language tweaks", open=False):
                        nl_prompt_in = gr.Textbox(
                            label="Describe what to fix (Korean / English)",
                            placeholder="예: 가장자리 부드럽게, 황금 풍선 안쪽까지 보호, "
                                        "줄 사이 빨강 더 강하게 빼",
                            info="Rule-based parser nudges the loaded preset "
                                 "before the run. The applied actions are "
                                 "shown in the offsets card after the render.",
                        )
                    with gr.Accordion("FFmpeg encoder options", open=False):
                        ffmpeg_extra_in = gr.Textbox(
                            label="Extra ffmpeg flags (between input and output)",
                            placeholder="-b:v 6M -tune film  (raw pass-through, "
                                        "advanced)",
                            info="Currently exposed for inspection. The base "
                                 "command is shown in the modules panel after "
                                 "each run.",
                        )
                    run_btn = gr.Button("Run", variant="primary")
                with gr.Column():
                    out_video = gr.Video(label="Result")
                    status = gr.Textbox(label="Status", interactive=False)
                    offsets_md = gr.Markdown(label="Auto-detected matting offsets")
                    perf = gr.Textbox(label="Performance", interactive=False, lines=3)
                    json_view = gr.Code(label="Raw values (JSON)", language="json")
            run_btn.click(
                run_pipeline,
                inputs=[inp, preset_dd, bg_dd, bg_upload,
                        matting_dd, rvm_model_dd, repl_token, repl_model,
                        fg_scale_in, fg_anchor_in, fg_off_x_in, fg_off_y_in,
                        obs_url_in, nl_prompt_in, ffmpeg_extra_in],
                outputs=[out_video, status, offsets_md, perf, json_view],
            )

        with gr.Tab("Inspect preset"):
            with gr.Row():
                preset_dd2 = gr.Dropdown(
                    label="Preset", choices=_preset_choices(),
                    value=(_preset_choices() or [None])[0],
                )
            desc = gr.Textbox(label="Description", lines=2, interactive=False)
            chroma_block = gr.Code(label="Chroma key + flags", language="markdown")
            objs_block = gr.Code(label="Protected objects", language="markdown")
            roi_block = gr.Code(label="ROI rectangles", language="markdown")
            preset_dd2.change(load_preset_view, [preset_dd2],
                              [desc, chroma_block, objs_block, roi_block])

        with gr.Tab("Create preset"):
            gr.Markdown("Save a new preset to `presets/<name>.json`. Manual values "
                        "below are used when **chroma_auto** is off.")
            with gr.Row():
                name_in = gr.Textbox(label="Name", placeholder="my-studio-set")
                desc_in = gr.Textbox(label="Description", placeholder="Studio shot description")
            with gr.Row():
                auto_in = gr.Checkbox(label="chroma_auto", value=True)
                obj_aware_in = gr.Checkbox(label="object_aware", value=True)
            with gr.Row():
                h_lo = gr.Number(label="H lower", value=0)
                s_lo = gr.Number(label="S lower", value=120)
                v_lo = gr.Number(label="V lower", value=60)
                h_hi = gr.Number(label="H upper", value=12)
                s_hi = gr.Number(label="S upper", value=255)
                v_hi = gr.Number(label="V upper", value=255)
            with gr.Row():
                feather_in = gr.Number(label="feather (px)", value=3)
                erode_in = gr.Number(label="erode_kill (px)", value=0)
                spill_in = gr.Number(label="spill (0..1)", value=0.4)
            objs_in = gr.Textbox(
                label="Protected objects (one per line: 'name: (H,S,V) -> (H,S,V)')",
                lines=4,
                placeholder="gold balloon: (18, 90, 80) -> (35, 255, 255)",
            )
            save_btn = gr.Button("Save preset", variant="primary")
            save_msg = gr.Textbox(label="Result", interactive=False)
            save_btn.click(
                save_new_preset,
                inputs=[name_in, desc_in, auto_in, h_lo, s_lo, v_lo, h_hi, s_hi, v_hi,
                        obj_aware_in, feather_in, erode_in, spill_in, objs_in],
                outputs=[save_msg],
            )

    return app


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    args = p.parse_args(argv)
    app = build_ui()
    app.launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
