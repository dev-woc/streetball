"""Reference-tracker unit tests.

Detections are hand-built here; nothing is loaded from a dataset. `IouTracker`
is the placeholder that lets the fixture harness run before WAY-51 exists, so
these tests pin its contract (stable ids for slow motion, ids expire, only
current-frame rows are emitted) rather than any accuracy claim.
"""

from streetball.mot import FrameDets, MotRow
from streetball.tracking import IouTracker, dets_from_gt, run_tracker


def _dets(frame: int, *boxes: tuple[float, float, float, float], score: float = 0.9) -> FrameDets:
    return FrameDets(frame=frame, boxes=list(boxes), scores=[score] * len(boxes))


def _row(frame: int, track_id: int, x: float, y: float = 0.0) -> MotRow:
    return MotRow(frame, track_id, x, y, 10.0, 10.0, 1.0)


def test_slow_box_keeps_one_id() -> None:
    tracker = IouTracker()
    ids = set()
    for f in range(1, 21):
        # 2px per frame against a 10px box: IoU stays near 0.67, well above 0.3.
        rows = tracker.update(_dets(f, (2.0 * f, 0.0, 2.0 * f + 10.0, 10.0)))
        assert len(rows) == 1
        ids.add(rows[0].track_id)
    assert ids == {1}


def test_two_well_separated_boxes_get_two_stable_ids() -> None:
    tracker = IouTracker()
    for f in range(1, 11):
        rows = tracker.update(_dets(f, (0.0, 0.0, 10.0, 10.0), (500.0, 0.0, 510.0, 10.0)))
        assert len(rows) == 2
        assert {r.track_id for r in rows} == {1, 2}


def test_output_conf_is_the_detection_score() -> None:
    tracker = IouTracker()
    rows = tracker.update(_dets(1, (0.0, 0.0, 10.0, 10.0), score=0.42))
    assert rows[0].conf == 0.42


def test_far_detection_starts_a_new_id() -> None:
    tracker = IouTracker()
    first = tracker.update(_dets(1, (0.0, 0.0, 10.0, 10.0)))[0]
    second = tracker.update(_dets(2, (900.0, 900.0, 910.0, 910.0)))[0]
    assert first.track_id != second.track_id


def test_track_is_not_reported_while_unmatched() -> None:
    tracker = IouTracker(max_age=30)
    tracker.update(_dets(1, (0.0, 0.0, 10.0, 10.0)))
    assert tracker.update(_dets(2)) == []  # nothing detected, nothing reported


def test_track_expires_after_max_age_and_id_is_not_reused() -> None:
    tracker = IouTracker(max_age=2)
    tracker.update(_dets(1, (0.0, 0.0, 10.0, 10.0)))
    tracker.update(_dets(2))
    tracker.update(_dets(3))
    assert tracker.update(_dets(4)) == []  # gap of 3 > max_age, track dropped
    reappeared = tracker.update(_dets(5, (0.0, 0.0, 10.0, 10.0)))[0]
    assert reappeared.track_id == 2  # fresh id, never recycles 1


def test_greedy_keeps_the_better_overlap() -> None:
    tracker = IouTracker(iou_thr=0.3)
    tracker.update(_dets(1, (0.0, 0.0, 10.0, 10.0)))
    # Two overlapping detections compete for the one track; the closer one wins
    # and the other becomes a new track.
    rows = tracker.update(_dets(2, (1.0, 0.0, 11.0, 10.0), (9.0, 0.0, 19.0, 10.0)))
    assert len(rows) == 2
    by_id = {r.track_id: r for r in rows}
    assert by_id[1].x == 1.0
    assert by_id[2].x == 9.0


def test_dets_from_gt_fills_gap_frames() -> None:
    gt = [_row(1, 1, 0.0), _row(2, 1, 1.0), _row(5, 1, 4.0)]
    dets = dets_from_gt(gt)
    assert [d.frame for d in dets] == [1, 2, 3, 4, 5]
    assert [len(d.boxes) for d in dets] == [1, 1, 0, 0, 1]
    assert dets[2].boxes == [] and dets[2].scores == []


def test_dets_from_gt_uses_row_confidences_and_xyxy() -> None:
    dets = dets_from_gt([MotRow(1, 1, 5.0, 6.0, 10.0, 20.0, 0.75)])
    assert dets[0].boxes == [(5.0, 6.0, 15.0, 26.0)]
    assert dets[0].scores == [0.75]


def test_dets_from_gt_empty() -> None:
    assert dets_from_gt([]) == []


def test_run_tracker_returns_rows_and_positive_fps() -> None:
    frames = [_dets(f, (float(f), 0.0, float(f) + 10.0, 10.0)) for f in range(1, 6)]
    rows, fps = run_tracker(IouTracker(), frames)
    assert len(rows) == 5
    assert fps > 0.0


def test_run_tracker_with_no_frames_reports_zero_fps() -> None:
    assert run_tracker(IouTracker(), []) == ([], 0.0)
