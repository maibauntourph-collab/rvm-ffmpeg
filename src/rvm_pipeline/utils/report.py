"""Run report generator.

Produces a Markdown sidecar describing the session: source, model, encoder,
frame count, average FPS, protection layers used, and the path to the
rendered MP4.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class RunReport:
    output_video: str
    source_kind: str
    source_target: str
    width: int
    height: int
    fps: float
    matting_backend: str
    encoder: str
    frames: int
    elapsed_seconds: float
    color_guard: bool
    roi_protect: bool
    background: str
    started_at: datetime
    finished_at: datetime
    notes: Optional[str] = None

    @property
    def average_fps(self) -> float:
        return self.frames / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0

    def to_markdown(self) -> str:
        lines = [
            f"# Run report — {self.started_at.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Output",
            f"- **Video**: `{self.output_video}`",
            f"- **Resolution**: {self.width} × {self.height} @ {self.fps:g} fps",
            f"- **Encoder**: {self.encoder}",
            f"- **Background**: {self.background}",
            "",
            "## Input",
            f"- **Source**: `{self.source_kind}` → `{self.source_target or '(default)'}`",
            "",
            "## Matting",
            f"- **Backend**: {self.matting_backend}",
            f"- **Color guard**: {'on' if self.color_guard else 'off'}",
            f"- **ROI protect**: {'on' if self.roi_protect else 'off'}",
            "",
            "## Performance",
            f"- **Frames**: {self.frames}",
            f"- **Elapsed**: {self.elapsed_seconds:.2f} s",
            f"- **Average FPS**: {self.average_fps:.2f}",
            f"- **Started**: {self.started_at.isoformat(timespec='seconds')}",
            f"- **Finished**: {self.finished_at.isoformat(timespec='seconds')}",
        ]
        if self.notes:
            lines += ["", "## Notes", self.notes]
        return "\n".join(lines) + "\n"


def write_report(path: str, report: RunReport) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(report.to_markdown())
