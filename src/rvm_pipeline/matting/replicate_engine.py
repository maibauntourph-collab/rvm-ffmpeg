"""Optional cloud matting via the Replicate API.

Requires:
    pip install replicate
    export REPLICATE_API_TOKEN=...   # or pass token at construction

Replicate hosts ready-to-call versions of several matting models. The
default ``cjwbw/rvm`` mirrors the local TorchScript backend so the cloud
path produces compatible output with no code changes downstream.

Usage::

    from rvm_pipeline.matting.replicate_engine import ReplicateMatter
    matter = ReplicateMatter(api_token="...")
    matted_path = matter.run("input.mp4", model="cjwbw/rvm")

The runner returns a path to the matted output (downloaded). Compose
against your own background frame-by-frame as usual — see
``scripts/mvp_ui.py`` for the integration.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from typing import Optional


@dataclass
class ReplicateMattingConfig:
    api_token: Optional[str] = None
    model: str = "cjwbw/rvm"        # Robust Video Matting on Replicate
    cache_dir: str = ".cache/replicate"


class ReplicateMatter:
    """Calls a Replicate-hosted matting model end-to-end (whole clip)."""

    def __init__(self, cfg: ReplicateMattingConfig):
        self.cfg = cfg
        try:
            import replicate  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "Replicate backend requires the 'replicate' package: "
                "pip install replicate"
            ) from e
        if cfg.api_token:
            os.environ["REPLICATE_API_TOKEN"] = cfg.api_token
        if not os.environ.get("REPLICATE_API_TOKEN"):
            raise RuntimeError(
                "REPLICATE_API_TOKEN is not set. Pass api_token=... or "
                "set the env var. Get a token at https://replicate.com/account."
            )
        os.makedirs(cfg.cache_dir, exist_ok=True)

    def run(self, input_video_path: str) -> str:
        """Submit a video to Replicate and return a local mp4 path with
        the alpha-composited result. Synchronous — blocks until the
        prediction completes."""
        import replicate
        if not os.path.isfile(input_video_path):
            raise FileNotFoundError(input_video_path)

        with open(input_video_path, "rb") as f:
            output = replicate.run(self.cfg.model, input={"input_video": f})

        url = output[0] if isinstance(output, list) else str(output)
        target = os.path.join(self.cfg.cache_dir,
                              "replicate_" + os.path.basename(input_video_path))
        with urllib.request.urlopen(url) as resp, open(target, "wb") as out:
            shutil.copyfileobj(resp, out)
        return target

    @property
    def name(self) -> str:
        return f"replicate:{self.cfg.model}"
