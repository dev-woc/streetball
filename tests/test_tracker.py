"""Synthetic tests for the ByteTrack-style player tracker and the ball Kalman tracker."""

from __future__ import annotations

from streetball.metrics import Box
from streetball.mot import FrameDets, MotRow
from streetball.tracker import (
    BallKalmanConfig,
    BallKalmanTracker,
    ByteTrackConfig,
    ByteTracker,
)
from streetball.tracking import run_tracker


def box(cx: float, cy: float, w: float = 100, h: float = 250) -> Box:
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def fd(frame: int, items: list[tuple[Box, float]]) -> FrameDets:
    return FrameDets(frame, [b for b, _ in items], [s for _, s in items])


def cx(r: MotRow) -> float:
    return r.x + r.w / 2


def test_crossing_players_no_id_swap() -> None:
    tr = ByteTracker()
    traj: dict[int, list[float]] = {}
    for f in range(80):
        a = box(200 + 8 * f, 500)
        b = box(601 - 8 * f, 500)  # odd offset: boxes never coincide exactly
        for r in tr.update(fd(f + 1, [(a, 0.9), (b, 0.9)])):
            traj.setdefault(r.track_id, []).append(cx(r))
    assert len(traj) == 2
    dirs = []
    for xs in traj.values():
        diffs = [q - p for p, q in zip(xs, xs[1:], strict=False)]
        assert all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        dirs.append(diffs[0] > 0)
    assert sorted(dirs) == [False, True]


def test_short_occlusion_same_id() -> None:
    tr = ByteTracker()
    ids_before: set[int] = set()
    ids_after: set[int] = set()
    for f in range(40):
        if 20 <= f < 30:
            assert tr.update(FrameDets(f + 1, [], [])) == []
            continue
        dets = [(box(300 + 6 * f, 400), 0.9), (box(1500, 800), 0.9)]
        rows = tr.update(fd(f + 1, dets))
        assert len(rows) == 2
        (ids_before if f < 20 else ids_after).update(r.track_id for r in rows)
    assert ids_before == ids_after
    assert len(ids_before) == 2


def test_low_score_continues_track() -> None:
    tr = ByteTracker()
    ids = set()
    for f in range(10):
        rows = tr.update(fd(f + 1, [(box(300 + 5 * f, 400), 0.9)]))
        ids.update(r.track_id for r in rows)
    rows = tr.update(fd(11, [(box(350, 400), 0.3)]))
    assert [r.track_id for r in rows] == list(ids) and rows[0].conf == 0.3
    # Exactly-0.10 detection is a valid low det (inclusive bound).
    rows = tr.update(fd(12, [(box(355, 400), 0.10)]))
    assert [r.track_id for r in rows] == list(ids)
    assert len(ids) == 1


def test_lone_low_score_does_not_start_track() -> None:
    tr = ByteTracker()
    for f in range(5):
        assert tr.update(fd(f + 1, [(box(300, 400), 0.3)])) == []


def test_min_hits() -> None:
    tr = ByteTracker()
    first = tr.update(fd(1, [(box(300, 400), 0.9)]))
    assert len(first) == 1
    tr.update(fd(2, [(box(302, 400), 0.9)]))
    born = tr.update(fd(3, [(box(302, 400), 0.9), (box(1500, 800), 0.9)]))
    assert [r.track_id for r in born] == [first[0].track_id]
    nxt = tr.update(fd(4, [(box(304, 400), 0.9), (box(1502, 800), 0.9)]))
    assert len(nxt) == 2


def test_first_call_births_confirmed_even_if_not_frame_one() -> None:
    tr = ByteTracker()
    assert len(tr.update(fd(57, [(box(300, 400), 0.9)]))) == 1


def test_ids_not_reused_after_expiry() -> None:
    cfg = ByteTrackConfig()
    tr = ByteTracker(cfg)
    f = 1
    first = tr.update(fd(f, [(box(300, 400), 0.9)]))[0].track_id
    for _ in range(cfg.max_time_lost + 5):
        f += 1
        tr.update(FrameDets(f, [], []))
    f += 1
    tr.update(fd(f, [(box(300, 400), 0.9)]))
    f += 1
    rows = tr.update(fd(f, [(box(300, 400), 0.9)]))
    assert len(rows) == 1 and rows[0].track_id != first


def test_frame_number_gap_ages_tracks() -> None:
    tr = ByteTracker()
    first = tr.update(fd(1, [(box(300, 400), 0.9)]))[0].track_id
    tr.update(FrameDets(2, [], []))
    tr.update(fd(200, [(box(300, 400), 0.9)]))
    rows = tr.update(fd(201, [(box(300, 400), 0.9)]))
    assert rows[0].track_id != first


def _ball_true(f: int) -> tuple[float, float]:
    return 100 + 12.0 * f, 600 - 5.0 * f


def _ball_det(f: int) -> FrameDets:
    x, y = _ball_true(f)
    return fd(f, [(box(x, y, 20, 20), 0.8)])


def test_ball_predicted_through_gap() -> None:
    tr = BallKalmanTracker()
    ball_id = tr.config.ball_id
    for f in range(20):
        rows = tr.update(_ball_det(f))
        assert rows[0].track_id == ball_id
    for f in range(20, 25):
        rows = tr.update(FrameDets(f, [], []))
        assert len(rows) == 1
        r = rows[0]
        tx, ty = _ball_true(f)
        assert r.conf == 0.0 and r.track_id == ball_id
        assert abs(cx(r) - tx) < 5 and abs(r.y + r.h / 2 - ty) < 5
    rows = tr.update(_ball_det(25))
    assert rows[0].track_id == ball_id and rows[0].conf == 0.8


def test_ball_drops_after_max_gap() -> None:
    tr = BallKalmanTracker(BallKalmanConfig(max_gap=3))
    for f in range(10):
        tr.update(_ball_det(f))
    out = [tr.update(FrameDets(f, [], [])) for f in range(10, 16)]
    assert [len(o) for o in out] == [1, 1, 1, 0, 0, 0]


def test_ball_gating_rejects_far_det() -> None:
    tr = BallKalmanTracker()
    for f in range(10):
        tr.update(_ball_det(f))
    x, y = _ball_true(10)
    far = box(x + 400, y + 300, 20, 20)
    rows = tr.update(fd(10, [(far, 0.99)]))
    assert rows[0].conf == 0.0 and abs(cx(rows[0]) - x) < 5
    # A near det beside a high-score far one is the one adopted.
    rows = tr.update(fd(11, [(box(*_ball_true(11), 20, 20), 0.5), (far, 0.99)]))
    assert rows[0].conf == 0.5


def test_protocol_compat_with_run_tracker() -> None:
    frames = [fd(f, [(box(300 + 5 * f, 400), 0.9)]) for f in range(1, 11)]
    rows, fps = run_tracker(ByteTracker(), frames)
    assert len(rows) == 10 and fps > 0
    ball_frames = [_ball_det(f) for f in range(10)]
    rows, _ = run_tracker(BallKalmanTracker(), ball_frames)
    assert len(rows) == 10
