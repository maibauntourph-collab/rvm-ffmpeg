"""Unified video source abstraction.

Supported sources:
  * ``webcam``  — local camera index via OpenCV
  * ``file``    — video file via OpenCV
  * ``ndi``     — NDI stream via the optional ``ndi-python`` package
  * ``synthetic`` — generated frames (used by tests / smoke runs)

Every source yields ``(timestamp_seconds, frame_bgr_uint8)`` tuples.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


Frame = Tuple[float, np.ndarray]


@dataclass
class SourceConfig:
    kind: str
    target: str = ""
    width: int = 1920
    height: int = 1080
    fps: float = 30.0


class VideoSource(ABC):
    @abstractmethod
    def frames(self) -> Iterator[Frame]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class OpenCVSource(VideoSource):
    def __init__(self, target, width=None, height=None):
        self._cap = cv2.VideoCapture(target)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {target!r}")
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def frames(self) -> Iterator[Frame]:
        start = time.monotonic()
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return
            yield time.monotonic() - start, frame

    def close(self) -> None:
        self._cap.release()


class SyntheticSource(VideoSource):
    """Generates a moving gradient + circle. Used for smoke tests without a camera."""

    def __init__(self, width=640, height=360, fps=30.0, num_frames=60):
        self.width = width
        self.height = height
        self.fps = fps
        self.num_frames = num_frames

    def frames(self) -> Iterator[Frame]:
        for i in range(self.num_frames):
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            xs = np.linspace(0, 255, self.width, dtype=np.uint8)
            frame[..., 0] = xs[None, :]
            frame[..., 1] = (i * 4) % 256
            cx = int((i / max(self.num_frames - 1, 1)) * (self.width - 1))
            cy = self.height // 2
            cv2.circle(frame, (cx, cy), 40, (240, 240, 240), thickness=-1)
            yield i / self.fps, frame

    def close(self) -> None:
        return None


class NDISource(VideoSource):
    """Wraps ``ndi-python`` if installed. Lazy import keeps the dep optional."""

    def __init__(self, stream_name: str):
        try:
            import NDIlib as ndi  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "NDI input requires the optional 'ndi-python' package and the "
                "NDI SDK installed on the system."
            ) from e
        self._ndi = ndi
        if not ndi.initialize():
            raise RuntimeError("NDIlib.initialize() failed")
        find_settings = ndi.FindCreate()
        self._finder = ndi.find_create_v2(find_settings)
        self._receiver = self._open_receiver(stream_name)

    def _open_receiver(self, stream_name: str):
        ndi = self._ndi
        deadline = time.time() + 8.0
        target = None
        while time.time() < deadline:
            ndi.find_wait_for_sources(self._finder, 1000)
            sources = ndi.find_get_current_sources(self._finder)
            for s in sources:
                if stream_name.lower() in s.ndi_name.lower():
                    target = s
                    break
            if target is not None:
                break
        if target is None:
            raise RuntimeError(f"NDI stream not found: {stream_name!r}")
        recv_settings = ndi.RecvCreateV3()
        recv_settings.color_format = ndi.RECV_COLOR_FORMAT_BGRX_BGRA
        receiver = ndi.recv_create_v3(recv_settings)
        ndi.recv_connect(receiver, target)
        return receiver

    def frames(self) -> Iterator[Frame]:
        ndi = self._ndi
        start = time.monotonic()
        while True:
            t, v, _, _ = ndi.recv_capture_v2(self._receiver, 1000)
            if t == ndi.FRAME_TYPE_VIDEO:
                arr = np.copy(v.data)
                if arr.shape[-1] == 4:
                    arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                ndi.recv_free_video_v2(self._receiver, v)
                yield time.monotonic() - start, arr
            elif t == ndi.FRAME_TYPE_NONE:
                continue

    def close(self) -> None:
        ndi = self._ndi
        ndi.recv_destroy(self._receiver)
        ndi.find_destroy(self._finder)
        ndi.destroy()


def open_source(cfg: SourceConfig) -> VideoSource:
    kind = cfg.kind.lower()
    if kind == "webcam":
        index = int(cfg.target) if cfg.target else 0
        return OpenCVSource(index, width=cfg.width, height=cfg.height)
    if kind == "file":
        if not cfg.target:
            raise ValueError("file source requires --source-target=<path-or-url>")
        # OpenCV/ffmpeg natively handle local paths and http(s)/rtsp/rtmp URLs.
        return OpenCVSource(cfg.target)
    if kind == "ndi":
        if not cfg.target:
            raise ValueError("ndi source requires --source-target=<stream-name>")
        return NDISource(cfg.target)
    if kind == "synthetic":
        return SyntheticSource(width=cfg.width, height=cfg.height, fps=cfg.fps)
    raise ValueError(f"Unknown source kind: {cfg.kind!r}")
