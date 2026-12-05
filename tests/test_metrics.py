import math

import pytest

from streetball.metrics import GT, Det, average_precision, iou, recall_at


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_perfect_detections_give_ap_1() -> None:
    gts = [GT("a", 0, (0, 0, 10, 10)), GT("b", 0, (5, 5, 20, 20))]
    dets = [Det(g.image, 0, 0.9, g.box) for g in gts]
    assert average_precision(dets, gts) == pytest.approx(1.0)


def test_high_score_false_positive_halves_precision() -> None:
    gts = [GT("a", 0, (0, 0, 10, 10))]
    dets = [Det("a", 0, 0.9, (50, 50, 60, 60)), Det("a", 0, 0.5, (0, 0, 10, 10))]
    assert average_precision(dets, gts) == pytest.approx(0.5)


def test_duplicate_detection_counts_once() -> None:
    gts = [GT("a", 0, (0, 0, 10, 10))]
    dets = [Det("a", 0, 0.9, (0, 0, 10, 10)), Det("a", 0, 0.8, (0, 0, 10, 10))]
    assert average_precision(dets, gts) == pytest.approx(1.0)
    assert recall_at(dets, gts, conf=0.85) == 1.0


def test_detection_in_other_image_does_not_match() -> None:
    gts = [GT("a", 0, (0, 0, 10, 10))]
    assert average_precision([Det("b", 0, 0.9, (0, 0, 10, 10))], gts) == 0.0


def test_no_gt_is_nan() -> None:
    assert math.isnan(average_precision([], []))
