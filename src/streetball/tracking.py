"""A reference tracker and the glue that runs one over a sequence.

WAY-51 will build the real player tracker (ByteTrack/DeepSORT per docs/PRD.md).
Until it exists, the fixture harness in `fixtures.py` needs *something* that
takes detections and emits tracks, so that the MOT I/O and metric plumbing can be
exercised end to end and the numbers have a known floor to compare against.
`IouTracker` is that placeholder: it is deliberately simple and its scores are
not a statement about the final system.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from streetball.metrics import Box, iou
from streetball.mot import FrameDets, MotRow, by_frame


class Tracker(Protocol):
    """Anything that turns per-frame detections into tracks.

    Implementations are stateful: `update` is called once per frame, in order.
    """

    def update(self, dets: FrameDets) -> list[MotRow]: ...


@dataclass
class _Track:
    track_id: int
    box: Box
    score: float
    last_frame: int


class IouTracker:
    """Greedy IoU association. A reference used to exercise the harness.

    This is NOT the WAY-51 tracker (ByteTrack/DeepSORT per docs/PRD.md) — it
    ignores appearance and motion entirely, so it exists only to give the
    fixture pipeline a working, dependency-free baseline.

    Candidate (track, detection) pairs are sorted by IoU descending and taken
    greedily while IoU >= iou_thr; unmatched detections start new tracks. A track
    that goes unmatched is kept for max_age frames (so a brief occlusion does not
    force a new id) and then dropped.
    """

    def __init__(self, iou_thr: float = 0.3, max_age: int = 30) -> None:
        self.iou_thr = iou_thr
        self.max_age = max_age
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def update(self, dets: FrameDets) -> list[MotRow]:
        candidates = sorted(
            (
                (iou(t.box, box), tid, i)
                for tid, t in self._tracks.items()
                for i, box in enumerate(dets.boxes)
            ),
            key=lambda c: -c[0],
        )

        taken_tracks: set[int] = set()
        taken_dets: set[int] = set()
        for score, tid, i in candidates:
            if score < self.iou_thr:
                break
            if tid in taken_tracks or i in taken_dets:
                continue
            taken_tracks.add(tid)
            taken_dets.add(i)
            t = self._tracks[tid]
            t.box = dets.boxes[i]
            t.score = dets.scores[i]
            t.last_frame = dets.frame

        for i, box in enumerate(dets.boxes):
            if i in taken_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(tid, box, dets.scores[i], dets.frame)
            taken_tracks.add(tid)

        stale = [tid for tid, t in self._tracks.items() if dets.frame - t.last_frame > self.max_age]
        for tid in stale:
            del self._tracks[tid]

        # Only tracks touched this frame are reported; aged-out ones stay hidden
        # but keep their id until they expire.
        return [
            MotRow(
                frame=dets.frame,
                track_id=t.track_id,
                x=t.box[0],
                y=t.box[1],
                w=t.box[2] - t.box[0],
                h=t.box[3] - t.box[1],
                conf=t.score,
            )
            for tid, t in sorted(self._tracks.items())
            if t.last_frame == dets.frame
        ]


def dets_from_gt(gt: list[MotRow]) -> list[FrameDets]:
    """Turn ground-truth rows into detections, one FrameDets per frame.

    Every frame between the first and last is emitted — frames with no rows get
    an empty detection list rather than being skipped, so a tracker sees an
    uninterrupted timeline. Scores are the row confidences.
    """
    if not gt:
        return []
    grouped = by_frame(gt)
    return [
        FrameDets(
            frame=frame,
            boxes=[r.xyxy() for r in grouped.get(frame, [])],
            scores=[r.conf for r in grouped.get(frame, [])],
        )
        for frame in range(min(grouped), max(grouped) + 1)
    ]


def run_tracker(tracker: Tracker, frames: Iterable[FrameDets]) -> tuple[list[MotRow], float]:
    """Run a tracker over frames, returning (rows, fps).

    Only the `update` loop is timed, so the reported fps reflects tracker cost
    rather than data loading. fps is 0.0 when there are no frames.
    """
    rows: list[MotRow] = []
    n_frames = 0
    start = time.perf_counter()
    for frame in frames:
        rows.extend(tracker.update(frame))
        n_frames += 1
    elapsed = time.perf_counter() - start
    return rows, (n_frames / elapsed if n_frames and elapsed > 0 else 0.0)
