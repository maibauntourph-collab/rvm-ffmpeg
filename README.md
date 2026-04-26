---
title: RVM + Chroma Studio MVP
emoji: 🎬
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: "4.0.0"
app_file: app.py
pinned: false
---

# RVM + Chroma Studio MVP

Studio matting pipeline (Robust Video Matting + ffmpeg + chroma-key) with a
Gradio UI. Pick a *preset* that declares the protected objects in your set
(red wall + gold balloon + teal fur swing + dark hair + skin tone), upload a
clip, and the pipeline returns a composite plus the auto-detected matting
offsets.

## Quick start

```bash
pip install -r requirements.txt
python app.py            # opens http://localhost:7860
```

## CLI

```bash
# RVM (human matting) path
python -m rvm_pipeline.app --source file --source-target clip.mp4 \
    --model models/rvm_mobilenetv3_fp32.torchscript

# Chroma-key path (studio backdrops)
python scripts/run_chroma_demo.py --input clip.mp4 \
    --preset presets/swing_red_wall.json \
    --background backgrounds/castle_night.mp4
```

Presets live in `presets/*.json`; example backgrounds and presets are
included.
