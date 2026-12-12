"""MOT I/O unit tests.

All rows here are hand-built inside the test file. Nothing in this module reads a
dataset, and none of these numbers are dataset results.
"""

from pathlib import Path

import pytest

from streetball.mot import MotRow, by_frame, read_mot, write_mot


def _row(frame: int, track_id: int, x: float = 0.0, y: float = 0.0) -> MotRow:
    return MotRow(frame, track_id, x, y, 10.0, 20.0, 0.9)


def test_xyxy_is_xywh_corner() -> None:
    assert MotRow(1, 2, 5.0, 6.0, 10.0, 20.0, 1.0).xyxy() == (5.0, 6.0, 15.0, 26.0)


def test_round_trip(tmp_path: Path) -> None:
    rows = [_row(1, 1), _row(1, 2, x=30.0), _row(2, 1, x=1.5)]
    path = tmp_path / "out" / "tracks.txt"  # parent dir does not exist yet
    write_mot(path, rows)
    assert read_mot(path) == rows


def test_write_is_sorted_by_frame_then_id(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    write_mot(path, [_row(2, 1), _row(1, 7), _row(1, 3)])
    assert [(r.frame, r.track_id) for r in read_mot(path)] == [(1, 3), (1, 7), (2, 1)]


def test_write_emits_mot_trailer(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    write_mot(path, [MotRow(1, 1, 1.0, 2.0, 3.0, 4.0, 0.5)])
    assert path.read_text() == "1,1,1.00,2.00,3.00,4.00,0.50,-1,-1,-1\n"


def test_read_skips_blanks_and_ignores_extra_columns(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_text("1,1,10,20,30,40,0.9,-1,-1,-1\n\n2,1,11,21,30,40,0.8\n")
    rows = read_mot(path)
    assert len(rows) == 2
    assert rows[1] == MotRow(2, 1, 11.0, 21.0, 30.0, 40.0, 0.8)


def test_read_parses_float_encoded_ids(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_text("1.0,3.0,1,2,3,4,1\n")
    row = read_mot(path)[0]
    assert (row.frame, row.track_id) == (1, 3)


def test_too_few_columns_raises_with_location(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_text("1,1,10,20,30,40,0.9\n2,1,10,20,30\n")
    with pytest.raises(ValueError, match=r"t\.txt:2"):
        read_mot(path)


def test_unparseable_field_raises_with_location(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_text("1,1,10,20,30,40,0.9\n1,x,10,20,30,40,0.9\n")
    with pytest.raises(ValueError, match=r"t\.txt:2"):
        read_mot(path)


def test_by_frame_groups_in_read_order() -> None:
    rows = [_row(1, 1), _row(2, 1), _row(1, 2)]
    grouped = by_frame(rows)
    assert sorted(grouped) == [1, 2]
    assert [r.track_id for r in grouped[1]] == [1, 2]
    assert by_frame([]) == {}
