# Offline-friendly container for the RVM + Chroma Studio MVP UI.
#
# Build once with internet:
#   docker build -t rvm-studio .
#
# Run anywhere, no internet required at runtime:
#   docker run --rm -p 7860:7860 -v "$PWD/models:/app/models" rvm-studio
#
# The image bakes ffmpeg, OpenCV (headless), Gradio and Torch (CPU) so
# it runs entirely without external pulls. Mount your RVM .torchscript
# weights into /app/models if you intend to use the matting path; for
# pure chroma-key + presets no model is needed.

FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

# System deps: ffmpeg + the few libs OpenCV needs at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg ca-certificates curl \
        libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU torch first to keep layer cache stable.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.0" "torchvision>=0.15" \
    && pip install -r requirements.txt

COPY . .

EXPOSE 7860
CMD ["python", "app.py"]
