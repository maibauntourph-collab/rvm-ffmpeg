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

## Deployment

### Hugging Face Spaces (one-click) — recommended public URL
Click below to create a Space pre-filled from this repo. HF builds
``requirements.txt`` and runs ``app.py`` automatically. Free tier gives
a public ``*.hf.space`` URL.

  https://huggingface.co/new-space?sdk=gradio&repository=https://github.com/maibauntourph-collab/rvm-ffmpeg

After the build the live demo lives at:
  https://huggingface.co/spaces/<your-username>/rvm-ffmpeg

### npm-style deploy commands

**Cloudflare Pages** (wrangler):
```bash
npm install                  # installs wrangler + vercel dev deps
npx wrangler login           # one-time browser auth with Cloudflare
npm run deploy               # → rvm-ffmpeg.pages.dev
npm run deploy:preview       # preview branch URL
```

**Vercel** (fallback when Cloudflare access is restricted):
```bash
npm install
npx vercel login             # one-time email auth with Vercel
npm run deploy:vercel        # → rvm-ffmpeg.vercel.app
npm run deploy:vercel:preview
```

**Common**:
```bash
npm run dev                  # local Gradio UI
npm run dev:reload           # hot-reload
npm run tunnel               # localhost via Cloudflare Tunnel
npm test                     # python unittests
```

### Cloudflare Pages (Connect-from-Git, no CLI)
For a vanity URL like ``rvm-ffmpeg.pages.dev``, deploy a static landing
page that links to the live HF Space:

  1. https://dash.cloudflare.com/?to=/:account/pages
  2. **Connect to Git** → pick this repository
  3. Build command: *(leave blank)*  Output dir: ``cloudflare-pages/``
  4. Project name: ``rvm-ffmpeg`` → URL becomes ``rvm-ffmpeg.pages.dev``

### Vercel (Connect-from-Git fallback)
Same idea, different host. ``vercel.json`` already pins the output
directory so Vercel auto-detects everything:

  1. https://vercel.com/new
  2. **Import Git Repository** → pick this repository
  3. Project name: ``rvm-ffmpeg``
  4. Framework Preset: **Other** (auto-set from `vercel.json`)
  5. **Deploy** → URL becomes ``rvm-ffmpeg.vercel.app``

### Cloudflare Tunnel (your server, public URL)
```bash
chmod +x scripts/deploy_cloudflare.sh
./scripts/deploy_cloudflare.sh        # quick tunnel (https://*.trycloudflare.com)
TUNNEL_NAME=my-tunnel ./scripts/deploy_cloudflare.sh   # named tunnel
```
Requires the `cloudflared` binary; install once on the host (see top of
the script for install commands).

### Offline / fully local (Docker)
```bash
docker build -t rvm-studio .                    # one-time build (needs internet)
docker run --rm -p 7860:7860 \
    -v "$PWD/models:/app/models" \
    -v "$PWD/outputs:/app/outputs" \
    rvm-studio                                  # offline at runtime
```
The image bakes ffmpeg + headless OpenCV + Gradio + CPU torch and runs
without any outbound calls (`GRADIO_ANALYTICS_ENABLED=False`,
`HF_HUB_OFFLINE=1`).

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
