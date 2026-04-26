"""Hugging Face Spaces / generic Gradio entry point.

Hugging Face Spaces auto-detects ``app.py`` at the repository root and
launches it. This shim makes ``scripts/mvp_ui.py`` importable without
relying on PYTHONPATH and starts the Gradio app.

Local::

    pip install -r requirements.txt
    python app.py

HF Spaces:
    just push this repo to a Spaces repository — Spaces will install
    ``requirements.txt``, expect ``app.py`` here, and serve the UI.
"""

from __future__ import annotations

import os
import sys

# Default to a fully offline-friendly stance — no analytics, no share tunnels,
# no version-check phone-home. Override via env vars when intentional.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
SCRIPTS = os.path.join(ROOT, "scripts")
for path in (SRC, SCRIPTS):
    if path not in sys.path:
        sys.path.insert(0, path)

from mvp_ui import build_ui  # noqa: E402


if __name__ == "__main__":
    app = build_ui()
    # Hugging Face Spaces sets PORT; honour it. Otherwise default to 7860.
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    host = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    share = os.environ.get("GRADIO_SHARE", "false").lower() in ("1", "true", "yes")
    app.launch(server_name=host, server_port=port, share=share)
