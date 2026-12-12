"""MOTChallenge-style track I/O.

MOT15/16/17/20 all share one line layout: the seven comma-separated fields we
care about (frame, track id, box x/y/w/h, confidence) plus dataset-specific
trailing columns. Those trailers are written verbatim as ``-1,-1,-1`` and
ignored on read, so the same reader handles ground truth and tracker output.

This module only knows about rows. Turning a dataset's own directory layout into
rows is `fixtures.py`'s job; scoring them is `track_metrics.py`'s.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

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


def sanitize_mot(rows: Iterable[MotRow]) -> list[MotRow]:
    """Drop the rows that would corrupt a metric, keeping the input's order.

    Upstream MOT ground truth is not always well-formed. TrackID3x3 in
    particular ships duplicate ``(frame, track_id)`` rows and boxes with a
    negative width or height. Both break the identity metrics: a duplicated row
    lets one (gt id, pred id) cell of the global agreement matrix collect more
    matches than the sequence has detections, so IDTP can exceed the row count
    and IDFP/IDFN go negative; a negative-area box makes IoU meaningless.

    Three filters, applied in one pass:

    * every field must be finite (drops NaN and +/-inf in any column),
    * ``w > 0`` and ``h > 0`` (drops negative and zero-area boxes),
    * the first row wins for a repeated ``(frame, track_id)`` pair.

    The first occurrence is kept rather than the last so a clean prefix of a
    file is never rewritten by a later duplicate, and order is preserved so
    ``by_frame`` grouping stays in read order. Clean input comes back as an
    equal list. Nothing is dropped silently: a count is logged when it happens.
    """
    kept: list[MotRow] = []
    seen: set[tuple[int, int]] = set()
    n_dropped = 0
    for row in rows:
        if not all(
            math.isfinite(v)
            for v in (row.frame, row.track_id, row.x, row.y, row.w, row.h, row.conf)
        ):
            n_dropped += 1
            continue
        if row.w <= 0.0 or row.h <= 0.0:
            n_dropped += 1
            continue
        key = (row.frame, row.track_id)
        if key in seen:
            n_dropped += 1
            continue
        seen.add(key)
        kept.append(row)
    if n_dropped:
        logger.warning(
            "sanitize_mot: dropped %d of %d row(s) as unusable", n_dropped, len(kept) + n_dropped
        )
    return kept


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
