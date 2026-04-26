"""Preset schema + helpers for chroma-key + matting jobs.

A preset captures everything needed to process a class of clips (e.g.,
the studio rig with the red wall and gold wing prop) so the operator
just picks the preset, points at the input video, and presses go.

Schema (JSON)::

    {
      "name": "swing-red-wall",
      "description": "Red studio wall, gold wing prop, teal swing seat, polka-dot dress",
      "chroma": {
        "auto": true,
        "lower":  [0, 120, 60],
        "upper":  [12, 255, 255],
        "lower2": [168, 120, 60],
        "upper2": [180, 255, 255]
      },
      "object_aware": true,
      "feather": 3,
      "erode_kill": 0,
      "spill": 0.4,
      "objects": [
        {"name": "gold balloon",  "hsv_lower": [18, 90, 80],  "hsv_upper": [35, 255, 255]},
        {"name": "teal swing",    "hsv_lower": [80, 80, 60],  "hsv_upper": [110, 255, 255]}
      ],
      "roi_rects": []
    }
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple


HSV = Tuple[int, int, int]


@dataclass
class ChromaConfig:
    auto: bool = True
    lower: HSV = (0, 120, 60)
    upper: HSV = (12, 255, 255)
    lower2: Optional[HSV] = None
    upper2: Optional[HSV] = None


@dataclass
class ProtectedObject:
    name: str
    hsv_lower: HSV
    hsv_upper: HSV
    # Optional per-object overrides for thin/fluffy features:
    #   - hair / chair legs / antennae:   small close, no dilate
    #   - fur / feathers:                 large close, large dilate
    #   - solid props:                    medium close, small dilate
    close_px: Optional[int] = None
    dilate_px: Optional[int] = None
    feather_px: Optional[int] = None


@dataclass
class RoiRect:
    x: int
    y: int
    w: int
    h: int


@dataclass
class Preset:
    name: str
    description: str = ""
    chroma: ChromaConfig = field(default_factory=ChromaConfig)
    object_aware: bool = True
    feather: int = 3
    erode_kill: int = 0
    spill: float = 0.4
    interior_spill: float = 0.0
    protect_feather: int = 4
    protect_close: int = 9
    protect_dilate: int = 3
    lab_red_a: int = 0
    # Final alpha softening to blend the matted subject into the
    # background — both the person silhouette and the props gain a
    # gradient edge. Set to 0 for sharp cut-out.
    edge_feather: int = 0
    # Pixel size threshold: non-edge red components above this are also
    # killed (catches wall pixels trapped in object gaps). Set to 0 to
    # preserve all non-edge components (legacy behaviour).
    min_trapped_size: int = 0
    # Definite-wall R-channel dominance: kill pixels where R >= ratio * max(G,B)
    # regardless of connectivity. 1.6 catches pure red wall everywhere
    # (between rope columns, hidden trapped slivers) without touching skin,
    # polka dots, or gold. 0 disables.
    r_dominance: float = 0.0
    objects: List[ProtectedObject] = field(default_factory=list)
    roi_rects: List[RoiRect] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Drop optional ChromaConfig fields when None to keep the file tidy.
        ch = d.get("chroma", {})
        for k in ("lower2", "upper2"):
            if ch.get(k) is None:
                ch.pop(k, None)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Preset":
        ch_raw = data.get("chroma", {}) or {}
        ch = ChromaConfig(
            auto=bool(ch_raw.get("auto", True)),
            lower=tuple(ch_raw.get("lower", (0, 120, 60))),
            upper=tuple(ch_raw.get("upper", (12, 255, 255))),
            lower2=tuple(ch_raw["lower2"]) if ch_raw.get("lower2") else None,
            upper2=tuple(ch_raw["upper2"]) if ch_raw.get("upper2") else None,
        )
        objects: List[ProtectedObject] = []
        for raw in data.get("objects", []):
            objects.append(ProtectedObject(
                name=raw["name"],
                hsv_lower=tuple(raw["hsv_lower"]),
                hsv_upper=tuple(raw["hsv_upper"]),
                close_px=raw.get("close_px"),
                dilate_px=raw.get("dilate_px"),
                feather_px=raw.get("feather_px"),
            ))
        roi = [RoiRect(**r) for r in data.get("roi_rects", [])]
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            chroma=ch,
            object_aware=bool(data.get("object_aware", True)),
            feather=int(data.get("feather", 3)),
            erode_kill=int(data.get("erode_kill", 0)),
            spill=float(data.get("spill", 0.4)),
            interior_spill=float(data.get("interior_spill", 0.0)),
            protect_feather=int(data.get("protect_feather", 4)),
            protect_close=int(data.get("protect_close", 9)),
            protect_dilate=int(data.get("protect_dilate", 3)),
            lab_red_a=int(data.get("lab_red_a", 0)),
            min_trapped_size=int(data.get("min_trapped_size", 0)),
            r_dominance=float(data.get("r_dominance", 0.0)),
            edge_feather=int(data.get("edge_feather", 0)),
            objects=objects,
            roi_rects=roi,
        )


def load_preset(path: str) -> Preset:
    with open(path, "r", encoding="utf-8") as f:
        return Preset.from_dict(json.load(f))


def save_preset(path: str, preset: Preset) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(preset.to_dict(), f, indent=2, ensure_ascii=False)


def list_presets(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if name.endswith(".json")
    )
