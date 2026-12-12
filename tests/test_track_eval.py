from __future__ import annotations

import pytest

from streetball.mot import MotRow
from streetball.track_eval import dets_from_mot_rows, eval_tracks


def _row(frame: int, tid: int, x: float = 0.0, w: float = 10.0, h: float = 10.0) -> MotRow:
    return MotRow(frame, tid, x, 0.0, w, h, 0.9)


def test_dets_keep_multiple_minus_one_ids_and_fill_gaps() -> None:
    rows = [_row(1, -1, 0), _row(1, -1, 50), _row(4, -1, 0)]
    dets = dets_from_mot_rows(rows)
    assert [d.frame for d in dets] == [1, 2, 3, 4]
    assert len(dets[0].boxes) == 2
    assert dets[1].boxes == [] and dets[2].boxes == []


def test_dets_drop_degenerate_boxes() -> None:
    rows = [_row(1, -1), _row(1, -1, w=0.0), _row(1, -1, h=-3.0), _row(1, -1, x=float("nan"))]
    dets = dets_from_mot_rows(rows)
    assert len(dets) == 1 and len(dets[0].boxes) == 1


def test_dets_empty() -> None:
    assert dets_from_mot_rows([]) == []


def _gt() -> list[MotRow]:
    return [_row(f, t, x=100.0 * t) for f in range(1, 31) for t in (1, 2)]


def test_eval_perfect() -> None:
    gt = _gt()
    r = eval_tracks(gt, gt, 30.0, "L")
    assert r["IDF1"] == 1.0 and r["IDSW"] == 0
    assert r["label"] == "L"
    assert r["n_gt_tracks"] == 2 and r["n_pred_tracks"] == 2


def test_eval_per_minute_math() -> None:
    gt = _gt()
    pred = [
        MotRow(r.frame, r.track_id if r.frame < 15 else 3 - r.track_id, r.x, r.y, r.w, r.h, r.conf)
        for r in gt
    ]
    r = eval_tracks(gt, pred, 30.0, "L")
    assert r["frames"] == 30
    assert r["minutes"] == pytest.approx(30 / 30 / 60)
    assert isinstance(r["IDSW"], int) and r["IDSW"] > 0
    assert r["IDSW_per_min"] == pytest.approx(r["IDSW"] * 60.0)


def test_eval_no_fps_gives_none() -> None:
    gt = _gt()
    r = eval_tracks(gt, gt, None, "L")
    assert r["fps"] is None and r["minutes"] is None and r["IDSW_per_min"] is None
