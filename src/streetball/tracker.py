"""Player tracker (ByteTrack-style) and ball tracker (constant-velocity Kalman filter).

The player tracker is a pure-numpy port of ByteTrack by Yifu Zhang et al.
(MIT License, Copyright (c) 2021 Yifu Zhang):

- License: https://raw.githubusercontent.com/ifzhang/ByteTrack/main/LICENSE
- Tracker: https://raw.githubusercontent.com/ifzhang/ByteTrack/main/yolox/tracker/byte_tracker.py
- Matching: https://raw.githubusercontent.com/ifzhang/ByteTrack/main/yolox/tracker/matching.py
- Kalman filter: https://raw.githubusercontent.com/ifzhang/ByteTrack/main/yolox/tracker/kalman_filter.py

Deviations from upstream, all deliberate:

- Score bounds are inclusive. ByteTrack uses ``> 0.1`` and ``> track_thresh``, which drops a
  detection scoring exactly 0.10 (or exactly the high threshold); TrackID3x3 ground truth has
  rows with conf exactly 0.10. Here high is ``score >= high_thresh`` and low is
  ``low_thresh <= score < high_thresh``.
- Lost-track ageing uses the frame numbers in ``FrameDets.frame``, not a call counter, and
  "first frame" means the first ``update()`` call, not literally frame 1.
- Unconfirmed tracks are Kalman-predicted too, and ``min_hits`` is configurable.
- Matching uses the repo's pure-numpy Hungarian solver instead of ``lap``.
- Output rows carry the matched detection box and score (as ByteTrack's ``tlwh`` after update).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from streetball.metrics import Box, iou
from streetball.mot import FrameDets, MotRow
from streetball.track_metrics import linear_sum_assignment

F64 = NDArray[np.float64]

# --------------------------------------------------------------------------- player Kalman


class _BoxKalman:
    """ByteTrack's 8-dim constant-velocity filter on ``[cx, cy, a, h, vx, vy, va, vh]``."""

    wp = 1.0 / 20
    wv = 1.0 / 160

    def __init__(self) -> None:
        self._F: F64 = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, 4 + i] = 1.0
        self._H: F64 = np.eye(4, 8, dtype=np.float64)

    def initiate(self, z: F64) -> tuple[F64, F64]:
        mean: F64 = np.concatenate([z, np.zeros(4)])
        h = z[3]
        wp, wv = self.wp, self.wv
        std = np.array(
            [2 * wp * h, 2 * wp * h, 1e-2, 2 * wp * h, 10 * wv * h, 10 * wv * h, 1e-5, 10 * wv * h]
        )
        return mean, np.diag(np.square(std))

    def predict(self, mean: F64, cov: F64) -> tuple[F64, F64]:
        h = mean[3]
        wp, wv = self.wp, self.wv
        std = np.array([wp * h, wp * h, 1e-2, wp * h, wv * h, wv * h, 1e-5, wv * h])
        q = np.diag(np.square(std))
        return self._F @ mean, self._F @ cov @ self._F.T + q

    def project(self, mean: F64, cov: F64) -> tuple[F64, F64]:
        h = mean[3]
        std = np.array([self.wp * h, self.wp * h, 1e-1, self.wp * h])
        return self._H @ mean, self._H @ cov @ self._H.T + np.diag(np.square(std))

    def update(self, mean: F64, cov: F64, z: F64) -> tuple[F64, F64]:
        pm, ps = self.project(mean, cov)
        gain = np.linalg.solve(ps, self._H @ cov.T).T  # P H^T S^-1 (cov symmetric)
        new_mean = mean + gain @ (z - pm)
        new_cov = cov - gain @ ps @ gain.T
        return new_mean, new_cov


def _box_to_z(box: Box) -> F64:
    w = box[2] - box[0]
    h = max(box[3] - box[1], 1e-3)
    return np.array([box[0] + w / 2, box[1] + (box[3] - box[1]) / 2, w / h, h], dtype=np.float64)


def _mean_to_box(mean: F64) -> Box:
    cx, cy, a, h = (float(v) for v in mean[:4])
    w = a * h
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


# --------------------------------------------------------------------------- player tracker


@dataclass(frozen=True)
class ByteTrackConfig:
    """Player-tracker settings. Defaults follow ByteTrack, with inclusive score bounds."""

    high_thresh: float = 0.5
    low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    match_thresh: float = 0.8
    second_match_thresh: float = 0.5
    unconfirmed_match_thresh: float = 0.7
    fuse_score: bool = True
    min_hits: int = 2
    frame_rate: float = 30.0
    track_buffer: int = 30
    duplicate_iou: float = 0.85

    @property
    def max_time_lost(self) -> int:
        return int(self.frame_rate / 30.0 * self.track_buffer)


_TRACKED, _LOST = "tracked", "lost"


class _Track:
    def __init__(self, track_id: int, mean: F64, cov: F64, frame: int, confirmed: bool) -> None:
        self.track_id = track_id
        self.mean = mean
        self.cov = cov
        self.start_frame = frame
        self.last_frame = frame  # last frame this track was matched to a detection
        self.hits = 1
        self.confirmed = confirmed
        self.state = _TRACKED
        self.det_box: Box = (0.0, 0.0, 0.0, 0.0)
        self.det_score = 0.0

    def box(self) -> Box:
        return _mean_to_box(self.mean)


def _gated_assign(cost: F64, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian on ``cost``; pairs with original cost above ``thresh`` are dropped."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    gated = np.where(cost > thresh, thresh + 1e3, cost)
    rows, cols = linear_sum_assignment(gated)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if cost[r, c] <= thresh]
    mr = {r for r, _ in matches}
    mc = {c for _, c in matches}
    return matches, [i for i in range(n) if i not in mr], [j for j in range(m) if j not in mc]


def _iou_cost(tracks: list[_Track], boxes: list[Box], scores: list[float] | None) -> F64:
    cost = np.ones((len(tracks), len(boxes)), dtype=np.float64)
    for i, t in enumerate(tracks):
        tb = t.box()
        for j, b in enumerate(boxes):
            v = iou(tb, b)
            cost[i, j] = 1.0 - (v * scores[j] if scores is not None else v)
    return cost


class ByteTracker:
    """ByteTrack-style multi-object tracker. Stateful; call `update` once per frame in order."""

    def __init__(self, config: ByteTrackConfig | None = None) -> None:
        self.config = config or ByteTrackConfig()
        self._kf = _BoxKalman()
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._first_call = True

    def _apply(self, t: _Track, box: Box, score: float, frame: int) -> None:
        t.mean, t.cov = self._kf.update(t.mean, t.cov, _box_to_z(box))
        t.state = _TRACKED
        t.last_frame = frame
        t.hits += 1
        t.det_box = box
        t.det_score = score

    def update(self, dets: FrameDets) -> list[MotRow]:
        cfg = self.config
        frame = dets.frame
        boxes, scores = dets.boxes, dets.scores
        high = [i for i, s in enumerate(scores) if s >= cfg.high_thresh]
        low = [i for i, s in enumerate(scores) if cfg.low_thresh <= s < cfg.high_thresh]

        # Drop lost tracks already past the buffer so a jump in frame numbers cannot
        # resurrect them (upstream only removes after matching).
        self._tracks = [
            t
            for t in self._tracks
            if not (t.state == _LOST and frame - t.last_frame > cfg.max_time_lost)
        ]
        unconfirmed = [t for t in self._tracks if not t.confirmed]
        pool = [t for t in self._tracks if t.confirmed]

        for t in self._tracks:
            if t.state != _TRACKED:
                t.mean[7] = 0.0
            t.mean, t.cov = self._kf.predict(t.mean, t.cov)

        matched_now: list[_Track] = []

        # Stage 1: tracked + lost vs high-score detections.
        hb = [boxes[i] for i in high]
        hs = [scores[i] for i in high]
        cost = _iou_cost(pool, hb, hs if cfg.fuse_score else None)
        m1, u_tracks, u_high = _gated_assign(cost, cfg.match_thresh)
        for ti, di in m1:
            self._apply(pool[ti], hb[di], hs[di], frame)
            matched_now.append(pool[ti])

        # Stage 2: still-tracked leftovers vs low-score detections.
        rem = [pool[i] for i in u_tracks if pool[i].state == _TRACKED]
        lb = [boxes[i] for i in low]
        ls = [scores[i] for i in low]
        m2, u2, _ = _gated_assign(_iou_cost(rem, lb, None), cfg.second_match_thresh)
        for ti, di in m2:
            self._apply(rem[ti], lb[di], ls[di], frame)
            matched_now.append(rem[ti])
        for ti in u2:
            rem[ti].state = _LOST

        # Unconfirmed tracks vs leftover high-score detections.
        left_b = [hb[j] for j in u_high]
        left_s = [hs[j] for j in u_high]
        cost_u = _iou_cost(unconfirmed, left_b, left_s if cfg.fuse_score else None)
        m3, u_unc, u_new = _gated_assign(cost_u, cfg.unconfirmed_match_thresh)
        removed: set[int] = {id(unconfirmed[i]) for i in u_unc}
        for ti, di in m3:
            t = unconfirmed[ti]
            self._apply(t, left_b[di], left_s[di], frame)
            if t.hits >= cfg.min_hits:
                t.confirmed = True
            matched_now.append(t)

        # New tracks.
        first = self._first_call
        self._first_call = False
        for j in u_new:
            if left_s[j] < cfg.new_track_thresh:
                continue
            t = _Track(self._next_id, *self._kf.initiate(_box_to_z(left_b[j])), frame, first)
            self._next_id += 1
            t.det_box, t.det_score = left_b[j], left_s[j]
            self._tracks.append(t)
            if first:
                matched_now.append(t)

        # Expire.
        self._tracks = [
            t
            for t in self._tracks
            if id(t) not in removed
            and not (t.state == _LOST and frame - t.last_frame > cfg.max_time_lost)
        ]
        self._remove_duplicates()

        alive = {id(t) for t in self._tracks}
        out = [t for t in matched_now if t.confirmed and id(t) in alive]
        out.sort(key=lambda t: t.track_id)
        return [
            MotRow(
                frame=frame,
                track_id=t.track_id,
                x=t.det_box[0],
                y=t.det_box[1],
                w=t.det_box[2] - t.det_box[0],
                h=t.det_box[3] - t.det_box[1],
                conf=t.det_score,
            )
            for t in out
        ]

    def _remove_duplicates(self) -> None:
        tracked = [t for t in self._tracks if t.state == _TRACKED]
        lost = [t for t in self._tracks if t.state == _LOST]
        drop: set[int] = set()
        for tt in tracked:
            for lt in lost:
                if id(lt) in drop or iou(tt.box(), lt.box()) <= self.config.duplicate_iou:
                    continue
                if tt.last_frame - tt.start_frame > lt.last_frame - lt.start_frame:
                    drop.add(id(lt))
                else:
                    drop.add(id(tt))
                    break
        self._tracks = [t for t in self._tracks if id(t) not in drop]


# --------------------------------------------------------------------------- ball tracker


@dataclass(frozen=True)
class BallKalmanConfig:
    """Ball-tracker settings. Distances are in pixels, `gate_chi2` is chi2inv95 for 2 dof."""

    accel_std: float = 2.0
    meas_std: float = 3.0
    init_vel_std: float = 15.0
    gate_chi2: float = 5.9915
    max_gap: int = 10
    min_score: float = 0.1
    ball_id: int = 0


class BallKalmanTracker:
    """Single-ball constant-velocity Kalman tracker with Mahalanobis gating.

    Emits one row per frame while a track is alive: the measurement (conf = det score) or, up
    to `max_gap` consecutive misses, the prediction (conf 0.0, last measured w/h).
    """

    def __init__(self, config: BallKalmanConfig | None = None) -> None:
        self.config = config or BallKalmanConfig()
        c = self.config
        self._F: F64 = np.eye(4, dtype=np.float64)
        self._F[0, 2] = self._F[1, 3] = 1.0
        eye2 = np.eye(2)
        self._Q: F64 = c.accel_std**2 * np.block([[0.25 * eye2, 0.5 * eye2], [0.5 * eye2, eye2]])
        self._R: F64 = c.meas_std**2 * np.eye(2)
        self._H: F64 = np.eye(2, 4, dtype=np.float64)
        self._mean: F64 | None = None
        self._cov: F64 = np.eye(4, dtype=np.float64)
        self._wh = (0.0, 0.0)
        self._gap = 0

    def _row(self, frame: int, conf: float) -> MotRow:
        assert self._mean is not None
        w, h = self._wh
        return MotRow(
            frame=frame,
            track_id=self.config.ball_id,
            x=float(self._mean[0]) - w / 2,
            y=float(self._mean[1]) - h / 2,
            w=w,
            h=h,
            conf=conf,
        )

    def update(self, dets: FrameDets) -> list[MotRow]:
        c = self.config
        cand = [i for i, s in enumerate(dets.scores) if s >= c.min_score]

        if self._mean is None:
            if not cand:
                return []
            i = max(cand, key=lambda k: dets.scores[k])
            self._start(dets.boxes[i])
            return [self._row(dets.frame, dets.scores[i])]

        self._mean = self._F @ self._mean
        self._cov = self._F @ self._cov @ self._F.T + self._Q
        s = self._H @ self._cov @ self._H.T + self._R
        s_inv = np.linalg.inv(s)
        best: int | None = None
        best_d = np.inf
        for i in cand:
            b = dets.boxes[i]
            r = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - self._H @ self._mean
            d = float(r @ s_inv @ r)
            if d <= c.gate_chi2 and d < best_d:
                best, best_d = i, d

        if best is not None:
            b = dets.boxes[best]
            z = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            gain = self._cov @ self._H.T @ s_inv
            self._mean = self._mean + gain @ (z - self._H @ self._mean)
            self._cov = (np.eye(4) - gain @ self._H) @ self._cov
            self._wh = (b[2] - b[0], b[3] - b[1])
            self._gap = 0
            return [self._row(dets.frame, dets.scores[best])]

        self._gap += 1
        if self._gap > c.max_gap:
            self._mean = None
            self._gap = 0
            return []
        return [self._row(dets.frame, 0.0)]

    def _start(self, box: Box) -> None:
        c = self.config
        self._mean = np.array(
            [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 0.0, 0.0], dtype=np.float64
        )
        self._cov = np.diag([c.meas_std**2, c.meas_std**2, c.init_vel_std**2, c.init_vel_std**2])
        self._wh = (box[2] - box[0], box[3] - box[1])
        self._gap = 0
