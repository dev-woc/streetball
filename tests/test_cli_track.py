from __future__ import annotations

import json
from pathlib import Path

import pytest

from streetball import cli
from streetball.mot import MotRow, read_mot, write_mot

pytest.importorskip("streetball.tracker")


def _dets(path: Path, n: int = 20, ball: bool = False) -> None:
    rows: list[MotRow] = []
    for f in range(1, n + 1):
        if ball:
            rows.append(MotRow(f, -1, 10.0 + 3 * f, 50.0, 8.0, 8.0, 0.9))
        else:
            rows.append(MotRow(f, -1, 100.0 + f, 100.0, 40.0, 100.0, 0.9))
            rows.append(MotRow(f, -1, 400.0 - f, 120.0, 40.0, 100.0, 0.9))
    write_mot(path, rows)


def test_track_and_eval(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dets, out = tmp_path / "d.txt", tmp_path / "o.txt"
    _dets(dets)
    assert cli.main(["track", "--dets", str(dets), "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["frames"] == 20
    rows = read_mot(out)
    assert rows and {r.track_id for r in rows} == {1, 2}
    assert cli.main(["track-eval", "--gt", str(out), "--pred", str(out)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["IDF1"] == 1.0
    assert res["label"] == "UNLABELLED - not a reported result"
    assert res["IDSW_per_min"] is None
    assert "HOTA" in res and res["IDSW"] == 0


def test_ball_single_id(tmp_path: Path) -> None:
    dets, out = tmp_path / "d.txt", tmp_path / "o.txt"
    bd, bo = tmp_path / "bd.txt", tmp_path / "bo.txt"
    _dets(dets)
    _dets(bd, ball=True)
    argv = ["track", "--dets", str(dets), "--out", str(out)]
    assert cli.main([*argv, "--ball-dets", str(bd), "--ball-out", str(bo)]) == 0
    rows = read_mot(bo)
    assert rows and len({r.track_id for r in rows}) == 1


def test_lone_ball_out_is_error() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["track", "--dets", "a", "--out", "b", "--ball-out", "c"])
    assert exc.value.code == 2


def test_lone_ball_dets_is_error() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["track", "--dets", "a", "--out", "b", "--ball-dets", "c"])
    assert exc.value.code == 2
