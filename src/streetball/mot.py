"""MOTChallenge-style track I/O.

MOT15/16/17/20 all share one line layout: the seven comma-separated fields we
care about (frame, track id, box x/y/w/h, confidence) plus dataset-specific
trailing columns. Those trailers are written verbatim as ``-1,-1,-1`` and
ignored on read, so the same reader handles ground truth and tracker output.

This module only knows about rows. Turning a dataset's own directory layout into
rows is `fixtures.py`'s job; scoring them is `track_metrics.py`'s.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

MIN_COLUMNS = 7  # frame, id, x, y, w, h, conf
TRAILER = "-1,-1,-1"  # MOTChallenge's world x/y/z coordinates, unused by us


@dataclass(frozen=True)
class MotRow:
    """One MOT line: a box in x/y/w/h form with the id it belongs to."""

    frame: int
    track_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float

    def xyxy(self) -> Box:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass(frozen=True)
class FrameDets:
    """Detections for a single frame, in the box form trackers consume."""

    frame: int
    boxes: list[Box]  # x1, y1, x2, y2
    scores: list[float]


def read_mot(path: Path) -> list[MotRow]:
    """Read a MOT file. Blank lines are skipped; columns past the seventh are ignored."""
    rows: list[MotRow] = []
    with path.open() as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            tok = line.split(",")
            if len(tok) < MIN_COLUMNS:
                raise ValueError(
                    f"{path}:{lineno}: expected at least {MIN_COLUMNS} columns, got {len(tok)}"
                )
            try:
                rows.append(
                    MotRow(
                        frame=int(float(tok[0])),
                        track_id=int(float(tok[1])),
                        x=float(tok[2]),
                        y=float(tok[3]),
                        w=float(tok[4]),
                        h=float(tok[5]),
                        conf=float(tok[6]),
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: malformed MOT row {line!r}") from exc
    return rows


def write_mot(path: Path, rows: Iterable[MotRow]) -> None:
    """Write MOT rows sorted by (frame, id), creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in sorted(rows, key=lambda r: (r.frame, r.track_id)):
            f.write(
                f"{r.frame},{r.track_id},{r.x:.2f},{r.y:.2f},{r.w:.2f},{r.h:.2f},"
                f"{r.conf:.2f},{TRAILER}\n"
            )


def by_frame(rows: Iterable[MotRow]) -> dict[int, list[MotRow]]:
    """Group rows by frame, preserving the order they were read in."""
    out: dict[int, list[MotRow]] = {}
    for r in rows:
        out.setdefault(r.frame, []).append(r)
    return out
