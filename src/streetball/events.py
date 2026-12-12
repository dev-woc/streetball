"""Rule-based basketball event engine (M3 v0) over tracker output.

Consumes MOT rows for players and the ball plus one fixed hoop box, and emits
possession changes, shot attempts, makes, misses and rebounds. Everything is a
hand-written rule with explicit state; there is no model and no team split yet,
so a steal and a pass are both reported as ``possession_change(cause="transfer")``.

This module only produces counts of events. It makes no claim about how often the
rules are right: that needs labelled event data tied to tracks, which does not
exist yet, so v0 is exercised on hand-built synthetic sequences only.

Event types and their fields are documented in docs/EVENTS.md.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

from streetball.mot import Box, MotRow, by_frame

SHOT_ATTEMPT = "shot_attempt"
MAKE = "make"
MISS = "miss"
REBOUND = "rebound"
POSSESSION_CHANGE = "possession_change"

# Within one frame: attempt, then outcome, then miss -> rebound -> possession_change.
_ORDER = {SHOT_ATTEMPT: 0, MAKE: 1, MISS: 1, REBOUND: 2, POSSESSION_CHANGE: 3}


@dataclass(frozen=True)
class EventConfig:
    """Thresholds for `detect_events`. All distances are pixels, all spans frames."""

    fps: float = 30.0
    ball_min_conf: float = 0.3
    possession_margin_px: float = 10.0
    possession_min_frames: int = 3
    hoop_approach_margin_px: float = 60.0
    max_release_to_rim_frames: int = 30
    max_occlusion_gap_frames: int = 5
    make_below_px: float = 60.0
    make_x_margin_px: float = 10.0
    shot_resolve_timeout_frames: int = 90
    rebound_window_frames: int = 60


@dataclass(frozen=True)
class Event:
    """One detected event.

    ``player_track_id`` is the actor (shooter, rebounder, new possessor).
    ``from_track_id`` and ``cause`` are set on ``possession_change`` only;
    ``shot_id`` is set on every shot-related event. ``t`` is ``frame / fps``.
    """

    frame: int
    t: float
    type: str
    player_track_id: int
    shot_id: int | None = None
    from_track_id: int | None = None
    cause: str | None = None


class BoxScoreRow(NamedTuple):
    fga: int
    fgm: int
    reb: int


def _grow(box: Box, m: float) -> Box:
    return (box[0] - m, box[1] - m, box[2] + m, box[3] + m)


def _inside(box: Box, x: float, y: float) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


@dataclass
class _Shot:
    shot_id: int
    shooter: int
    frame: int


@dataclass
class _After:
    """What the next confirmed holder means, after a shot resolved."""

    kind: str  # "miss" | "make" | "unresolved"
    shooter: int
    shot_id: int
    frame: int  # miss frame (used for the rebound window)


class _Engine:
    def __init__(self, players: dict[int, list[MotRow]], hoop: Box, cfg: EventConfig) -> None:
        self.players = players
        self.hoop = hoop
        self.zone = _grow(hoop, cfg.hoop_approach_margin_px)
        self.cfg = cfg
        self.events: list[Event] = []
        self.next_shot_id = 1
        # holder tracking
        self.streak_cand: int | None = None
        self.streak_start = 0
        self.streak_count = 0
        self.streak_done = False
        self.possessor: int | None = None
        # release tracking
        self.prev_cand: int | None = None
        self.prev_cand_frame = 0
        self.release: tuple[int, int] | None = None  # (player, release frame)
        # shot tracking
        self.pending: _Shot | None = None
        self.after: _After | None = None
        # last observation
        self.last_seen: int | None = None
        self.prev_xy: tuple[float, float] | None = None

    def emit(
        self,
        frame: int,
        type_: str,
        player: int,
        shot_id: int | None = None,
        from_track_id: int | None = None,
        cause: str | None = None,
    ) -> None:
        self.events.append(
            Event(frame, frame / self.cfg.fps, type_, player, shot_id, from_track_id, cause)
        )

    def candidate(self, frame: int, x: float, y: float) -> int | None:
        if _inside(self.hoop, x, y):
            return None
        best: tuple[float, int] | None = None
        for r in self.players.get(frame, []):
            box = r.xyxy()
            if not _inside(_grow(box, self.cfg.possession_margin_px), x, y):
                continue
            cx, cy = _centre(box)
            key = (math.hypot(x - cx, y - cy), r.track_id)
            if best is None or key < best:
                best = key
        return None if best is None else best[1]

    def unresolved(self) -> None:
        assert self.pending is not None
        s = self.pending
        self.after = _After("unresolved", s.shooter, s.shot_id, s.frame)
        self.pending = None

    def miss(self, frame: int) -> None:
        assert self.pending is not None
        s = self.pending
        self.emit(frame, MISS, s.shooter, shot_id=s.shot_id)
        self.after = _After("miss", s.shooter, s.shot_id, frame)
        self.pending = None

    def resolve_pending(self, frame: int, x: float, y: float) -> None:
        assert self.pending is not None and self.last_seen is not None
        cfg, hoop = self.cfg, self.hoop
        if frame - self.last_seen - 1 > cfg.max_occlusion_gap_frames:
            self.unresolved()
            return
        prev = self.prev_xy
        if prev is not None:
            px, py = prev
            came_through = _inside(hoop, px, py) or (py < hoop[1] and hoop[0] <= px <= hoop[2])
            if (
                came_through
                and hoop[3] < y <= hoop[3] + cfg.make_below_px
                and hoop[0] - cfg.make_x_margin_px <= x <= hoop[2] + cfg.make_x_margin_px
            ):
                s = self.pending
                self.emit(frame, MAKE, s.shooter, shot_id=s.shot_id)
                self.after = _After("make", s.shooter, s.shot_id, frame)
                self.pending = None
                return
        if not _inside(self.zone, x, y):
            self.miss(frame)

    def confirmed(self, holder: int, start: int) -> None:
        if self.pending is not None:
            self.miss(start)  # rule 6c, then rule 7 below
        self.release = None
        a, self.after = self.after, None
        if a is not None:
            if a.kind == "miss" and start - a.frame <= self.cfg.rebound_window_frames:
                self.emit(start, REBOUND, holder, shot_id=a.shot_id)
                if holder != a.shooter:
                    self.emit(
                        start,
                        POSSESSION_CHANGE,
                        holder,
                        from_track_id=a.shooter,
                        cause="rebound",
                    )
                self.possessor = holder
                return
            if a.kind in ("make", "unresolved"):
                if holder != a.shooter:
                    cause = "made_basket" if a.kind == "make" else "unresolved_shot"
                    self.emit(
                        start, POSSESSION_CHANGE, holder, from_track_id=a.shooter, cause=cause
                    )
                self.possessor = holder
                return
        if self.possessor is not None and holder != self.possessor:
            self.emit(
                start, POSSESSION_CHANGE, holder, from_track_id=self.possessor, cause="transfer"
            )
        self.possessor = holder

    def step_observed(self, frame: int, x: float, y: float) -> None:
        cfg = self.cfg
        cand = self.candidate(frame, x, y)

        if self.pending is not None:
            self.resolve_pending(frame, x, y)

        # Release and shot attempt (rules 4-5).
        if cand is None:
            if (
                self.possessor is not None
                and self.prev_cand == self.possessor
                and self.pending is None
            ):
                self.release = (self.possessor, self.prev_cand_frame)
            if self.release is not None and self.pending is None:
                p, rel = self.release
                if frame - rel > cfg.max_release_to_rim_frames:
                    self.release = None
                elif _inside(self.zone, x, y):
                    self.emit(rel, SHOT_ATTEMPT, p, shot_id=self.next_shot_id)
                    self.pending = _Shot(self.next_shot_id, p, rel)
                    self.next_shot_id += 1
                    self.after = None
                    self.release = None

        # Holder tracking (rules 1-2).
        if cand is None:
            self.streak_cand = None
            self.streak_count = 0
            self.streak_done = False
        elif cand == self.streak_cand:
            self.streak_count += 1
        else:
            self.streak_cand, self.streak_start = cand, frame
            self.streak_count, self.streak_done = 1, False
        if (
            cand is not None
            and not self.streak_done
            and self.streak_count >= cfg.possession_min_frames
        ):
            self.streak_done = True
            self.confirmed(cand, self.streak_start)

        if cand is not None and cand == self.possessor:
            self.prev_cand_frame = frame
        self.prev_cand = cand
        self.last_seen = frame
        self.prev_xy = (x, y)

    def timeout(self, frame: int) -> None:
        if (
            self.pending is not None
            and frame - self.pending.frame >= self.cfg.shot_resolve_timeout_frames
        ):
            self.unresolved()


def _best_ball(rows: Iterable[MotRow], min_conf: float) -> dict[int, MotRow]:
    out: dict[int, MotRow] = {}
    for frame, rs in by_frame(rows).items():
        ok = [r for r in rs if r.conf >= min_conf]
        if ok:
            out[frame] = min(ok, key=lambda r: (-r.conf, r.track_id))
    return out


def detect_events(
    players: Iterable[MotRow],
    ball: Iterable[MotRow],
    hoop: Box,
    config: EventConfig | None = None,
) -> list[Event]:
    """Run the v0 rules over a sequence and return events sorted by frame.

    ``hoop`` is the fixed rim-and-net box (x1, y1, x2, y2). Frames run from the
    minimum to the maximum frame present in either input; a frame with no usable
    ball row is an occlusion. A shot with no make or miss outcome (occluded,
    timed out, or cut off by the end of the video) emits nothing beyond its
    ``shot_attempt``.
    """
    cfg = config or EventConfig()
    prow = list(players)
    balls = _best_ball(ball, cfg.ball_min_conf)
    pf = by_frame(prow)
    frames = [*pf, *by_frame(ball)]
    if not frames:
        return []
    eng = _Engine(pf, hoop, cfg)
    for frame in range(min(frames), max(frames) + 1):
        b = balls.get(frame)
        if b is not None:
            cx, cy = _centre(b.xyxy())
            eng.step_observed(frame, cx, cy)
        eng.timeout(frame)
    # Any shot still pending at the end of the video is unresolved: nothing to emit.
    return sorted(eng.events, key=lambda e: (e.frame, _ORDER[e.type]))


def box_score(events: Iterable[Event]) -> dict[int, BoxScoreRow]:
    """Per-player FGA/FGM/REB from events alone. Players with all-zero counts are omitted.

    There are no points: splitting 2PT from 3PT needs a court model.
    """
    counts: dict[int, list[int]] = {}
    for e in events:
        idx = {SHOT_ATTEMPT: 0, MAKE: 1, REBOUND: 2}.get(e.type)
        if idx is None:
            continue
        counts.setdefault(e.player_track_id, [0, 0, 0])[idx] += 1
    return {p: BoxScoreRow(*c) for p, c in sorted(counts.items())}


def write_events_jsonl(path: Path, events: Iterable[Event]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for e in events:
            f.write(json.dumps(asdict(e)) + "\n")


def read_events_jsonl(path: Path) -> list[Event]:
    with path.open() as f:
        return [Event(**json.loads(line)) for line in f if line.strip()]


def write_box_score_csv(path: Path, score: dict[int, BoxScoreRow]) -> None:
    """Write ``player_track_id,fga,fgm,reb`` rows sorted by track id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["player_track_id", "fga", "fgm", "reb"])
        for p in sorted(score):
            w.writerow([p, *score[p]])
