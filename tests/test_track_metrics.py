"""Tracking-metric unit tests.

Every sequence in this file is a handful of hand-built MOT rows. None of it is
dataset data, and no number here is a dataset result — these check that the
implementations match their definitions (TrackEval's, see track_metrics.py).
"""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from streetball.mot import MotRow
from streetball.track_metrics import hota, id_switches, idf1, linear_sum_assignment


def _row(
    frame: int, track_id: int, x: float, y: float = 0.0, w: float = 10.0, h: float = 10.0
) -> MotRow:
    return MotRow(frame, track_id, x, y, w, h, 1.0)


def _brute_force_min_cost(cost: np.ndarray) -> float:
    """Minimum total cost over all injective assignments, by exhaustive search."""
    n_rows, n_cols = cost.shape
    # Every row is assigned when columns are plentiful; otherwise every column is.
    # Permuting the smaller side keeps the search over valid injective maps.
    if n_rows <= n_cols:
        return min(
            sum(cost[i, cols[i]] for i in range(n_rows))
            for cols in itertools.permutations(range(n_cols), n_rows)
        )
    return min(
        sum(cost[rows[j], j] for j in range(n_cols))
        for rows in itertools.permutations(range(n_rows), n_cols)
    )


# --- linear_sum_assignment ---------------------------------------------------


@pytest.mark.parametrize("shape", [(3, 3), (3, 5), (5, 3), (1, 4), (4, 1), (2, 2), (6, 4)])
def test_assignment_matches_brute_force(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(0)
    for _ in range(25):
        cost = rng.random(shape) * 10
        rows, cols = linear_sum_assignment(cost)
        assert len(rows) == min(shape)
        assert len(set(rows.tolist())) == len(rows)  # each row at most once
        assert len(set(cols.tolist())) == len(cols)  # each column at most once
        assert cost[rows, cols].sum() == pytest.approx(_brute_force_min_cost(cost))


def test_assignment_prefers_the_obvious_diagonal() -> None:
    rows, cols = linear_sum_assignment(np.array([[1.0, 9.0], [9.0, 1.0]]))
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 0), (1, 1)]


def test_assignment_handles_empty_and_degenerate_shapes() -> None:
    for shape in [(0, 0), (0, 3), (3, 0)]:
        rows, cols = linear_sum_assignment(np.zeros(shape))
        assert rows.size == 0 and cols.size == 0
    rows, cols = linear_sum_assignment(np.array([[5.0]]))
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 0)]


def test_assignment_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="2-D"):
        linear_sum_assignment(np.zeros(3))
    with pytest.raises(ValueError, match="non-finite"):
        linear_sum_assignment(np.array([[1.0, np.inf]]))


# --- idf1 / hota / id_switches ----------------------------------------------


def test_perfect_tracking_scores_one() -> None:
    gt = [_row(f, tid, x=100.0 * tid) for f in range(1, 11) for tid in (1, 2)]
    assert idf1(gt, gt)["IDF1"] == pytest.approx(1.0)
    scores = hota(gt, gt)
    assert scores["HOTA"] == pytest.approx(1.0)
    assert scores["DetA"] == pytest.approx(1.0)
    assert scores["AssA"] == pytest.approx(1.0)
    assert scores["LocA"] == pytest.approx(1.0)
    assert id_switches(gt, gt) == 0


def test_loose_boxes_keep_idf1_but_cost_hota() -> None:
    # IoU is 0.64: past the 0.5 gate IDF1 uses, but below HOTA's top alpha (0.95),
    # so HOTA's alpha sweep is what notices the sloppy box. This is the documented
    # difference between the two metrics, not an accident of the implementation.
    gt = [_row(f, 1, 0.0) for f in range(1, 6)]
    pred = [_row(f, 1, 1.0, 1.0, 8.0, 8.0) for f in range(1, 6)]
    assert idf1(gt, pred)["IDF1"] == pytest.approx(1.0)
    scores = hota(gt, pred)
    assert scores["HOTA"] < 1.0
    assert scores["LocA"] < 1.0


def test_near_identical_boxes_score_a_perfect_hota() -> None:
    gt = [_row(f, 1, 0.0) for f in range(1, 6)]
    pred = [_row(f, 1, 0.05, 0.05, 9.9, 9.9) for f in range(1, 6)]  # IoU ~0.98
    scores = hota(gt, pred)
    assert scores["HOTA"] == pytest.approx(1.0)
    assert scores["LocA"] == pytest.approx(0.98, abs=0.01)


def test_swapping_two_ids_lowers_idf1_and_counts_a_switch() -> None:
    gt = [_row(f, tid, x=100.0 * tid) for f in range(1, 11) for tid in (1, 2)]
    pred = [
        _row(f, (3 - tid) if f > 5 else tid, x=100.0 * tid) for f in range(1, 11) for tid in (1, 2)
    ]
    assert idf1(gt, pred)["IDF1"] < 1.0
    assert id_switches(gt, pred) >= 1
    assert hota(gt, pred)["AssA"] < 1.0


def test_idf1_partial_overlap_splits_tp_fp_fn() -> None:
    # 10 gt detections, 10 pred detections, 5 frames matching -> TP=5, FP=FN=5.
    gt = [_row(f, 1, 0.0) for f in range(1, 11)]
    pred = [_row(f, 1, 0.0) if f <= 5 else _row(f, 1, 500.0) for f in range(1, 11)]
    scores = idf1(gt, pred)
    assert scores["IDTP"] == pytest.approx(5.0)
    assert scores["IDFP"] == pytest.approx(5.0)
    assert scores["IDFN"] == pytest.approx(5.0)
    assert scores["IDF1"] == pytest.approx(5 / (5 + 2.5 + 2.5))
    assert scores["IDP"] == pytest.approx(0.5)
    assert scores["IDR"] == pytest.approx(0.5)


def test_empty_prediction_scores_zero() -> None:
    gt = [_row(f, 1, 0.0) for f in range(1, 6)]
    scores = idf1(gt, [])
    assert scores["IDF1"] == 0.0
    assert scores["IDR"] == 0.0
    assert scores["IDFN"] == 5.0
    assert hota(gt, [])["HOTA"] == 0.0
    assert hota(gt, [])["LocA"] == 1.0


def test_empty_ground_truth_scores_zero() -> None:
    pred = [_row(f, 1, 0.0) for f in range(1, 6)]
    assert idf1([], pred)["IDF1"] == 0.0
    assert idf1([], pred)["IDFP"] == 5.0
    assert hota([], pred) == {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 1.0}
    assert id_switches([], pred) == 0


def test_both_empty_does_not_crash() -> None:
    assert idf1([], [])["IDF1"] == 0.0
    assert hota([], [])["HOTA"] == 0.0
    assert id_switches([], []) == 0


def test_extra_false_positive_track_lowers_deta_not_assa() -> None:
    gt = [_row(f, 1, 0.0) for f in range(1, 11)]
    pred = [_row(f, 1, 0.0) for f in range(1, 11)]
    pred += [_row(f, 2, 900.0) for f in range(1, 11)]  # a phantom track far away
    scores = hota(gt, pred)
    assert scores["DetA"] < 1.0
    assert scores["AssA"] == pytest.approx(1.0)  # the real track is still tracked cleanly
    assert scores["HOTA"] < 1.0


def test_idf1_threshold_is_respected() -> None:
    gt = [_row(f, 1, 0.0) for f in range(1, 6)]
    pred = [_row(f, 1, 6.0) for f in range(1, 6)]  # IoU = 40/160 = 0.25
    assert idf1(gt, pred, iou_thr=0.5)["IDF1"] == 0.0
    assert idf1(gt, pred, iou_thr=0.2)["IDF1"] == pytest.approx(1.0)


# --- malformed upstream rows (the WAY-147 regression) -------------------------
#
# Real TrackID3x3 ground truth contains duplicate (frame, id) rows and boxes with
# a negative width/height. Before sanitizing, the duplicate let one (gt id, pred
# id) cell of `potential` collect two matches, so IDTP could exceed the number of
# rows and IDFP/IDFN went negative -- `idf1(gt, gt)` returned 1.33, not 1.0. The
# rows below are hand-built to reproduce that; no dataset is read.


def _dirty_gt() -> list[MotRow]:
    """3 ids over 5 frames, plus a duplicate row and a negative-size box."""
    gt = [_row(f, tid, x=100.0 * tid) for f in range(1, 6) for tid in (1, 2, 3)]
    gt.append(_row(3, 1, x=100.0, y=1.0, w=11.0, h=11.0))  # duplicate (3, 1), other box
    gt.append(_row(4, 2, x=200.0, w=-10.0))  # negative width
    return gt


def test_duplicate_and_negative_size_rows_are_removed_by_sanitizing() -> None:
    # 15 clean rows + the 2 malformed ones; sanitizing must leave exactly the 15.
    assert len(_dirty_gt()) == 17
    assert idf1(_dirty_gt(), _dirty_gt())["IDTP"] == pytest.approx(15.0)


def test_idf1_oracle_is_exactly_one_on_dirty_input() -> None:
    gt = _dirty_gt()
    scores = idf1(gt, gt)
    assert scores["IDF1"] == 1.0  # exact, not approx: the defect produced 1.333
    assert scores["IDP"] == pytest.approx(1.0)
    assert scores["IDR"] == pytest.approx(1.0)


def test_idf1_oracle_counts_stay_in_range_on_dirty_input() -> None:
    scores = idf1(_dirty_gt(), _dirty_gt())
    assert 0.0 <= scores["IDP"] <= 1.0
    assert 0.0 <= scores["IDR"] <= 1.0
    assert scores["IDFP"] >= 0.0
    assert scores["IDFN"] >= 0.0


def test_hota_oracle_is_one_on_dirty_input() -> None:
    gt = _dirty_gt()
    assert hota(gt, gt)["HOTA"] == pytest.approx(1.0)


def test_id_switches_is_zero_on_dirty_input() -> None:
    gt = _dirty_gt()
    assert id_switches(gt, gt) == 0


def test_duplicates_in_pred_only_keep_idf1_in_range() -> None:
    # gt is clean; pred carries the duplicate and the degenerate box. IDF1 must
    # stay a probability even though the two sides no longer have equal length.
    gt = [_row(f, tid, x=100.0 * tid) for f in range(1, 6) for tid in (1, 2, 3)]
    pred = list(gt)
    pred.append(_row(3, 1, x=100.0, y=1.0, w=11.0, h=11.0))  # duplicate (3, 1)
    pred.append(_row(4, 2, x=200.0, w=-10.0))  # negative width
    scores = idf1(gt, pred)
    assert 0.0 <= scores["IDF1"] <= 1.0
    assert scores["IDF1"] == pytest.approx(1.0)  # sanitizing leaves an exact copy of gt
    assert scores["IDFP"] >= 0.0
    assert scores["IDFN"] >= 0.0


def test_duplicate_rows_do_not_inflate_idtp_when_pred_is_shorter() -> None:
    # The original failure mode: 2 gt rows per (frame, id) against 1 pred row
    # drove IDTP above len(pred) and IDFP negative, which pushed IDF1 to 1.333.
    clean = [_row(f, 1, 0.0) for f in range(1, 6)]
    doubled = clean + [replace(r, x=r.x + 0.5) for r in clean]
    scores = idf1(doubled, clean)
    assert scores["IDTP"] <= len(clean)
    assert scores["IDFP"] >= 0.0
    assert scores["IDFN"] >= 0.0
    assert scores["IDF1"] == pytest.approx(1.0)
