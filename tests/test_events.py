"""Event engine tests on hand-built synthetic sequences (no data, no GPU)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from streetball.cli import main
from streetball.events import (
    BoxScoreRow,
    Event,
    EventConfig,
    box_score,
    detect_events,
    read_events_jsonl,
    write_box_score_csv,
    write_events_jsonl,
)
from streetball.mot import MotRow, write_mot

HOOP = (500.0, 200.0, 540.0, 240.0)
CFG = EventConfig()
BALL_SIZE = 6.0

P1_XY = (320.0, 340.0)  # centre of P1's ball-holding spot
P2_AWAY_XY = (720.0, 340.0)  # P2 box, far from the hoop
P2_NEAR_XY = (420.0, 340.0)  # P2 box next to P1, for steals and flicker


def player(track_id: int, centre: tuple[float, float], frames: range) -> list[MotRow]:
    cx, cy = centre
    return [MotRow(f, track_id, cx - 20, cy - 40, 40, 80, 1.0) for f in frames]


def ball_rows(points: list[tuple[int, float, float]], conf: float = 0.9) -> list[MotRow]:
    h = BALL_SIZE / 2
    return [MotRow(f, 99, cx - h, cy - h, BALL_SIZE, BALL_SIZE, conf) for f, cx, cy in points]


def hold(start: int, n: int, xy: tuple[float, float]) -> list[tuple[int, float, float]]:
    return [(start + i, xy[0], xy[1]) for i in range(n)]


def path(start: int, xys: list[tuple[float, float]]) -> list[tuple[int, float, float]]:
    return [(start + i, x, y) for i, (x, y) in enumerate(xys)]


# Rises from P1 into the approach zone (440..600 x 140..300), then drops through the hoop.
ARC_UP = [(360, 280), (390, 240), (420, 200), (450, 165), (480, 170), (510, 185)]
IN_HOOP = (520.0, 215.0)
BELOW_RIM = [(522.0, 255.0), (524.0, 290.0), (525.0, 340.0)]


def make_ball(gap: int = 0) -> list[tuple[int, float, float]]:
    pts = hold(0, 6, P1_XY)
    pts += path(6, ARC_UP)
    f = 6 + len(ARC_UP)
    pts.append((f, *IN_HOOP))
    pts += path(f + 1 + gap, list(BELOW_RIM))
    return pts


def last_frame(pts: list[tuple[int, float, float]]) -> int:
    return max(f for f, _, _ in pts)


def run(
    players: list[MotRow], pts: list[tuple[int, float, float]], cfg: EventConfig = CFG
) -> list[Event]:
    return detect_events(players, ball_rows(pts), HOOP, cfg)


def kinds(events: list[Event]) -> list[str]:
    return [e.type for e in events]


def check_roundtrip(tmp_path: Path, events: list[Event]) -> None:
    p = tmp_path / "events.jsonl"
    write_events_jsonl(p, events)
    back = read_events_jsonl(p)
    assert back == events
    counts = box_score(back)
    ids = {e.player_track_id for e in events}
    for pid in ids:
        direct = BoxScoreRow(
            fga=sum(1 for e in events if e.type == "shot_attempt" and e.player_track_id == pid),
            fgm=sum(1 for e in events if e.type == "make" and e.player_track_id == pid),
            reb=sum(1 for e in events if e.type == "rebound" and e.player_track_id == pid),
        )
        if direct == (0, 0, 0):
            assert pid not in counts
        else:
            assert counts[pid] == direct


def test_make(tmp_path: Path) -> None:
    pts = make_ball()
    ev = run(player(1, P1_XY, range(last_frame(pts) + 1)), pts)
    assert [(e.type, e.player_track_id) for e in ev] == [("shot_attempt", 1), ("make", 1)]
    assert ev[0].shot_id == ev[1].shot_id == 1
    assert ev[0].frame == 5  # last frame P1 was the candidate
    assert ev[0].t == pytest.approx(5 / CFG.fps)
    assert box_score(ev) == {1: (1, 1, 0)}
    check_roundtrip(tmp_path, ev)


def test_miss_then_rebound(tmp_path: Path) -> None:
    pts = hold(0, 6, P1_XY)
    pts += path(6, [(360, 280), (390, 240), (420, 200), (450, 165), (470, 150)])
    pts += path(11, [(560, 145), (610, 150), (650, 250)])
    pts += hold(14, 4, P2_AWAY_XY)
    n = last_frame(pts) + 1
    players = player(1, P1_XY, range(n)) + player(2, P2_AWAY_XY, range(n))
    ev = run(players, pts)
    assert [(e.type, e.player_track_id, e.from_track_id, e.cause) for e in ev] == [
        ("shot_attempt", 1, None, None),
        ("miss", 1, None, None),
        ("rebound", 2, None, None),
        ("possession_change", 2, 1, "rebound"),
    ]
    assert len({e.shot_id for e in ev if e.shot_id is not None}) == 1
    assert box_score(ev) == {1: (1, 0, 0), 2: (0, 0, 1)}
    check_roundtrip(tmp_path, ev)


def test_offensive_rebound_no_possession_change(tmp_path: Path) -> None:
    pts = hold(0, 6, P1_XY)
    pts += path(6, [(360, 280), (390, 240), (420, 200), (450, 165), (470, 150)])
    pts += path(11, [(560, 145), (610, 150), (500, 250), (400, 300)])
    pts += hold(15, 4, P1_XY)
    ev = run(player(1, P1_XY, range(last_frame(pts) + 1)), pts)
    assert kinds(ev) == ["shot_attempt", "miss", "rebound"]
    assert [e.player_track_id for e in ev] == [1, 1, 1]
    assert box_score(ev) == {1: (1, 0, 1)}
    check_roundtrip(tmp_path, ev)


def test_steal_is_transfer(tmp_path: Path) -> None:
    pts = hold(0, 6, P1_XY) + hold(6, 6, P2_NEAR_XY)
    players = player(1, P1_XY, range(12)) + player(2, P2_NEAR_XY, range(12))
    ev = run(players, pts)
    assert len(ev) == 1
    e = ev[0]
    assert (e.type, e.player_track_id, e.from_track_id, e.cause) == (
        "possession_change",
        2,
        1,
        "transfer",
    )
    assert e.frame == 6  # first frame of the new holder's streak
    assert box_score(ev) == {}
    check_roundtrip(tmp_path, ev)


def test_flicker_shorter_than_min_frames(tmp_path: Path) -> None:
    assert CFG.possession_min_frames > 2
    pts = hold(0, 6, P1_XY) + hold(6, 2, P2_NEAR_XY) + hold(8, 6, P1_XY)
    players = player(1, P1_XY, range(14)) + player(2, P2_NEAR_XY, range(14))
    ev = run(players, pts)
    assert ev == []
    check_roundtrip(tmp_path, ev)


def test_rim_occlusion_no_phantom_make(tmp_path: Path) -> None:
    gap = CFG.max_occlusion_gap_frames + 5
    pts = make_ball(gap)
    ev = run(player(1, P1_XY, range(last_frame(pts) + 1)), pts)
    assert "make" not in kinds(ev)
    assert "miss" not in kinds(ev)
    assert kinds(ev) == ["shot_attempt"]
    assert box_score(ev) == {1: (1, 0, 0)}
    check_roundtrip(tmp_path, ev)


def test_occlusion_control_at_limit_still_makes(tmp_path: Path) -> None:
    pts = make_ball(CFG.max_occlusion_gap_frames)
    ev = run(player(1, P1_XY, range(last_frame(pts) + 1)), pts)
    assert kinds(ev) == ["shot_attempt", "make"]
    assert box_score(ev) == {1: (1, 1, 0)}
    check_roundtrip(tmp_path, ev)


def test_unresolved_shot_then_next_holder(tmp_path: Path) -> None:
    pts = make_ball(CFG.max_occlusion_gap_frames + 5)
    start = last_frame(pts) + 1
    pts += hold(start, 4, P2_AWAY_XY)
    n = last_frame(pts) + 1
    players = player(1, P1_XY, range(n)) + player(2, P2_AWAY_XY, range(n))
    ev = run(players, pts)
    assert kinds(ev) == ["shot_attempt", "possession_change"]
    assert (ev[1].player_track_id, ev[1].from_track_id, ev[1].cause) == (
        2,
        1,
        "unresolved_shot",
    )
    assert box_score(ev) == {1: (1, 0, 0)}
    check_roundtrip(tmp_path, ev)


def test_low_confidence_ball_is_ignored() -> None:
    pts = hold(0, 6, P1_XY)
    rows = ball_rows(pts, conf=CFG.ball_min_conf - 0.1)
    assert detect_events(player(1, P1_XY, range(6)), rows, HOOP, CFG) == []


def test_ball_row_choice_prefers_conf_then_low_id() -> None:
    # Two ball rows per frame: the higher-conf one sits in P2's box, so P2 holds.
    rows: list[MotRow] = []
    for f in range(6):
        rows.append(MotRow(f, 5, P1_XY[0] - 3, P1_XY[1] - 3, 6, 6, 0.5))
        rows.append(MotRow(f, 7, P2_NEAR_XY[0] - 3, P2_NEAR_XY[1] - 3, 6, 6, 0.9))
    players = player(1, P1_XY, range(6)) + player(2, P2_NEAR_XY, range(6))
    ev = detect_events(players, rows, HOOP, CFG)
    assert ev == []  # P2 is the first holder ever: no event
    rows2 = rows + [MotRow(f, 9, P1_XY[0] - 3, P1_XY[1] - 3, 6, 6, 0.9) for f in range(6, 12)]
    ev2 = detect_events(players + player(1, P1_XY, range(6, 12)), rows2, HOOP, CFG)
    assert [(e.player_track_id, e.from_track_id) for e in ev2] == [(1, 2)]


def test_empty_input() -> None:
    assert detect_events([], [], HOOP, CFG) == []


def test_box_score_omits_zero_players_and_counts() -> None:
    evs = [
        Event(0, 0.0, "shot_attempt", 3, shot_id=1),
        Event(1, 0.0, "possession_change", 4, from_track_id=3, cause="transfer"),
        Event(2, 0.0, "rebound", 4, shot_id=1),
        Event(3, 0.0, "make", 3, shot_id=2),
    ]
    assert box_score(evs) == {3: (1, 1, 0), 4: (0, 0, 1)}
    assert dict(Counter(e.type for e in evs))["rebound"] == 1


def test_write_box_score_csv(tmp_path: Path) -> None:
    p = tmp_path / "out" / "box_score.csv"
    write_box_score_csv(p, {2: BoxScoreRow(0, 0, 1), 1: BoxScoreRow(2, 1, 0)})
    assert p.read_text() == "player_track_id,fga,fgm,reb\n1,2,1,0\n2,0,0,1\n"


def test_cli_events_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pts = make_ball()
    n = last_frame(pts) + 1
    write_mot(tmp_path / "players.txt", player(1, P1_XY, range(n)))
    write_mot(tmp_path / "ball.txt", ball_rows(pts))
    out = tmp_path / "res"
    rc = main(
        [
            "events",
            "--players",
            str(tmp_path / "players.txt"),
            "--ball",
            str(tmp_path / "ball.txt"),
            "--hoop",
            "500,200,540,240",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    printed = capsys.readouterr().out
    assert '"shot_attempt": 1' in printed and '"make": 1' in printed
    events = read_events_jsonl(out / "events.jsonl")
    assert kinds(events) == ["shot_attempt", "make"]
    assert (out / "box_score.csv").read_text() == "player_track_id,fga,fgm,reb\n1,1,1,0\n"


def test_cli_events_bad_hoop(tmp_path: Path) -> None:
    write_mot(tmp_path / "p.txt", player(1, P1_XY, range(2)))
    write_mot(tmp_path / "b.txt", ball_rows(hold(0, 2, P1_XY)))
    with pytest.raises(SystemExit):
        main(
            [
                "events",
                "--players",
                str(tmp_path / "p.txt"),
                "--ball",
                str(tmp_path / "b.txt"),
                "--hoop",
                "1,2,3",
            ]
        )
