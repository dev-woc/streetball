"""Fixture-loader unit tests.

Everything below is a synthetic file written into tmp_path by this test module,
laid out the way each dataset lays itself out. It exercises the *parsers*, not
the datasets: no real TrackID3x3/SportsMOT/MUVY content is read, and no value
here is a dataset result. Real-data integration lives in agent 2's suite.
"""

from pathlib import Path

import pytest

from streetball.fixtures import (
    FIXTURE_ROOT_ENV,
    FixtureSeq,
    evaluate,
    fixture_root,
    load_muvy,
    load_sportsmot,
    load_trackid3x3,
)
from streetball.mot import FrameDets, MotRow
from streetball.tracking import IouTracker


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# --- fixture_root ------------------------------------------------------------


def test_fixture_root_defaults_to_data_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FIXTURE_ROOT_ENV, raising=False)
    assert fixture_root() == Path("data/fixtures")


def test_fixture_root_reads_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(FIXTURE_ROOT_ENV, str(tmp_path / "elsewhere"))
    assert fixture_root() == tmp_path / "elsewhere"


# --- empty roots -------------------------------------------------------------


def test_every_loader_returns_empty_on_empty_root(tmp_path: Path) -> None:
    assert load_trackid3x3(tmp_path) == []
    assert load_sportsmot(tmp_path) == []
    assert load_muvy(tmp_path) == []


def test_loaders_tolerate_a_missing_root(tmp_path: Path) -> None:
    missing = tmp_path / "not-fetched"
    assert load_trackid3x3(missing) == []
    assert load_sportsmot(missing) == []
    assert load_muvy(missing) == []


# --- TrackID3x3 --------------------------------------------------------------


def test_load_trackid3x3_parses_sequence(tmp_path: Path) -> None:
    _write(
        tmp_path / "trackid3x3" / "Outdoor" / "MOT" / "IMG_0104.txt",
        "1,1,2033.10,1363.50,137.70,391.50,1.00,-1,-1\n"
        "1,3,900.00,800.00,100.00,200.00,0.99,-1,-1\n"
        "2,1,2035.00,1365.00,137.00,391.00,0.10,-1,-1\n",
    )
    seqs = load_trackid3x3(tmp_path)
    assert len(seqs) == 1
    seq = seqs[0]
    assert seq.dataset == "trackid3x3"
    assert seq.name == "IMG_0104"
    assert seq.frame_rate is None
    assert seq.image_size == (3840, 2160)
    assert seq.gt is not None and len(seq.gt) == 3
    # Column 7 is not a 0/1 flag here (1.00, 0.99, 0.10 all occur), so nothing is filtered.
    assert {r.conf for r in seq.gt} == {1.0, 0.99, 0.1}
    assert [d.frame for d in seq.dets] == [1, 2]


def test_load_trackid3x3_ignores_other_files(tmp_path: Path) -> None:
    mot = tmp_path / "trackid3x3" / "Outdoor" / "MOT"
    _write(mot / "IMG_0104.txt", "1,1,0,0,10,10,1\n")
    _write(mot / "notes.txt", "not a mot file")
    assert [s.name for s in load_trackid3x3(tmp_path)] == ["IMG_0104"]


def test_load_trackid3x3_sanitizes_duplicate_and_negative_size_rows(tmp_path: Path) -> None:
    """Upstream TrackID3x3 GT ships duplicate (frame, id) rows and negative-size boxes.

    Unsanitized, those make ``idf1(gt, gt)`` exceed 1.0. The loader must hand back
    rows that are already safe to score, and dets derived from the same rows.
    """
    _write(
        tmp_path / "trackid3x3" / "Outdoor" / "MOT" / "IMG_0001.txt",
        "1,1,10,10,30,40,1.00,-1,-1\n"  # kept
        "1,1,12,12,31,41,0.99,-1,-1\n"  # dropped: duplicate (1, 1)
        "1,2,10,10,-30,40,1.00,-1,-1\n"  # dropped: negative width
        "2,1,11,11,30,40,1.00,-1,-1\n"  # kept
        "2,3,10,10,30,0,1.00,-1,-1\n"  # dropped: zero height
        "3,1,12,12,30,40,1.00,-1,-1\n",  # kept
    )
    seq = load_trackid3x3(tmp_path)[0]
    assert seq.gt is not None
    assert [(r.frame, r.track_id) for r in seq.gt] == [(1, 1), (2, 1), (3, 1)]
    # The first of the duplicate pair wins, so the kept box is the original one.
    assert seq.gt[0].w == 30.0 and seq.gt[0].h == 40.0
    assert all(r.w > 0.0 and r.h > 0.0 for r in seq.gt)
    # dets come from the sanitized rows, so the tracker never sees a bad box.
    assert [len(d.boxes) for d in seq.dets] == [1, 1, 1]
    assert all(b[2] > b[0] and b[3] > b[1] for d in seq.dets for b in d.boxes)


# --- SportsMOT ---------------------------------------------------------------

_SEQINFO = (
    "[Sequence]\n"
    "name=v_-6Os86HzwCs_c001\n"
    "imDir=img1\n"
    "frameRate=25\n"
    "seqLength=4\n"
    "imWidth=1280\n"
    "imHeight=720\n"
    "imExt=.jpg\n"
)


def _make_sportsmot_seq(root: Path, split: str, name: str, with_gt: bool = True) -> Path:
    seq_dir = root / "sportsmot" / split / name
    info = _SEQINFO.replace("v_-6Os86HzwCs_c001", name)
    _write(seq_dir / "seqinfo.ini", info)
    if with_gt:
        _write(
            seq_dir / "gt" / "gt.txt",
            "1, 7, 749, 217, 34, 125, 1, 1, 1\n"  # considered
            "1, 8, 100, 100, 30, 60, 0, 1, 1\n"  # column 7 == 0 -> distractor, dropped
            "2, 7, 751, 219, 34, 125, 1, 1, 1\n",
        )
    return seq_dir


def test_load_sportsmot_parses_seqinfo_and_gt(tmp_path: Path) -> None:
    _make_sportsmot_seq(tmp_path, "train", "v_-6Os86HzwCs_c001")
    seqs = load_sportsmot(tmp_path)
    assert len(seqs) == 1
    seq = seqs[0]
    assert seq.dataset == "sportsmot"
    assert seq.name == "v_-6Os86HzwCs_c001"
    assert seq.frame_rate == 25.0
    assert seq.image_size == (1280, 720)
    assert seq.gt is not None and len(seq.gt) == 2  # the 0-flag row is gone
    assert {r.track_id for r in seq.gt} == {7}
    assert [d.frame for d in seq.dets] == [1, 2]


def test_load_sportsmot_skips_sequences_without_gt(tmp_path: Path) -> None:
    _make_sportsmot_seq(tmp_path, "train", "with_gt")
    _make_sportsmot_seq(tmp_path, "test", "test_split_has_no_gt", with_gt=False)
    assert [s.name for s in load_sportsmot(tmp_path)] == ["with_gt"]


def test_load_sportsmot_honours_basketball_split_list(tmp_path: Path) -> None:
    _make_sportsmot_seq(tmp_path, "train", "basketball_seq")
    _make_sportsmot_seq(tmp_path, "train", "volleyball_seq")
    _write(tmp_path / "sportsmot" / "splits_txt" / "basketball.txt", "basketball_seq\n")
    assert [s.name for s in load_sportsmot(tmp_path)] == ["basketball_seq"]


def test_load_sportsmot_without_split_list_keeps_all(tmp_path: Path) -> None:
    _make_sportsmot_seq(tmp_path, "train", "a_seq")
    _make_sportsmot_seq(tmp_path, "val", "b_seq")
    assert sorted(s.name for s in load_sportsmot(tmp_path)) == ["a_seq", "b_seq"]


# --- MUVY --------------------------------------------------------------------

_MUVY = (
    "frame_id detec_id object_class_name confidence x1 y1 x2 y2\n"
    "6 d0 player 0.312 427 657 451 719\n"
    "6 d1 sports ball 0.900 100 100 110 110\n"  # dropped: not a person class
    "6 d2 referee 0.400 500 500 530 560\n"  # kept, maps to PLAYER
    "6 d3 player 0.100 600 600 630 660\n"  # dropped: below default min_conf
    "8 d0 player 0.800 430 660 455 720\n"
)


def _make_muvy(tmp_path: Path) -> Path:
    return _write(
        tmp_path / "muvy" / "basketball" / "basketball_event_01" / "cam_01" / "detections_info.txt",
        _MUVY,
    )


def test_load_muvy_parses_people_and_drops_ball(tmp_path: Path) -> None:
    _make_muvy(tmp_path)
    seqs = load_muvy(tmp_path)
    assert len(seqs) == 1
    seq = seqs[0]
    assert seq.dataset == "muvy"
    assert seq.name == "basketball/basketball_event_01/cam_01"
    assert seq.gt is None  # MUVY has no track ids
    assert seq.frame_rate is None and seq.image_size is None
    # Frames 6..8 emitted; frame 7 is a gap and gets an empty detection list.
    assert [d.frame for d in seq.dets] == [6, 7, 8]
    assert len(seq.dets[0].boxes) == 2  # player + referee
    assert seq.dets[1].boxes == []
    assert seq.dets[2].scores == [0.8]


def test_load_muvy_boxes_are_already_xyxy(tmp_path: Path) -> None:
    _make_muvy(tmp_path)
    assert load_muvy(tmp_path)[0].dets[0].boxes[0] == (427.0, 657.0, 451.0, 719.0)


def test_load_muvy_min_conf_is_configurable(tmp_path: Path) -> None:
    _make_muvy(tmp_path)
    low = load_muvy(tmp_path, min_conf=0.05)
    assert len(low[0].dets[0].boxes) == 3  # the 0.100 player now survives
    high = load_muvy(tmp_path, min_conf=0.5)
    assert len(high[0].dets[0].boxes) == 1  # only the referee clears 0.5


def test_load_muvy_keeps_only_basketball_cameras(tmp_path: Path) -> None:
    _make_muvy(tmp_path)
    _write(
        tmp_path / "muvy" / "soccer" / "soccer_event_01" / "cam_01" / "detections_info.txt",
        _MUVY,
    )
    assert [s.name for s in load_muvy(tmp_path)] == ["basketball/basketball_event_01/cam_01"]


def test_load_muvy_handles_class_names_with_spaces(tmp_path: Path) -> None:
    # "sports ball" is the only multi-word class; it must not shift the box fields.
    path = _write(
        tmp_path / "muvy" / "basketball" / "e" / "cam_01" / "detections_info.txt",
        "frame_id detec_id object_class_name confidence x1 y1 x2 y2\n"
        "1 d0 sports ball 0.900 100 100 110 110\n"
        "1 d1 player 0.500 200 200 240 280\n",
    )
    seq = load_muvy(tmp_path)[0]
    assert path.exists()
    assert seq.dets[0].boxes == [(200.0, 200.0, 240.0, 280.0)]


def test_load_muvy_single_word_class_is_not_dropped(tmp_path: Path) -> None:
    # A one-token class leaves 8 fields; a naive tok[2:-5] slice would come out
    # empty and silently discard every row in the file.
    _write(
        tmp_path / "muvy" / "basketball" / "e" / "cam_01" / "detections_info.txt",
        "frame_id detec_id object_class_name confidence x1 y1 x2 y2\n"
        "1 d0 player 0.500 200 200 240 280\n",
    )
    seq = load_muvy(tmp_path)[0]
    assert seq.dets[0].boxes == [(200.0, 200.0, 240.0, 280.0)]
    assert seq.dets[0].scores == [0.5]


def test_load_muvy_skips_files_with_no_kept_rows(tmp_path: Path) -> None:
    _write(
        tmp_path / "muvy" / "basketball" / "e" / "cam_01" / "detections_info.txt",
        "frame_id detec_id object_class_name confidence x1 y1 x2 y2\n"
        "1 d0 sports ball 0.900 1 1 2 2\n",
    )
    assert load_muvy(tmp_path) == []


# --- evaluate ----------------------------------------------------------------


def _seq(gt: list[MotRow] | None, dets: list[FrameDets]) -> FixtureSeq:
    return FixtureSeq("synthetic", "unit", gt, dets, None, None)


def test_evaluate_reports_metrics_when_gt_exists() -> None:
    gt = [MotRow(f, 1, float(f), 0.0, 10.0, 10.0, 1.0) for f in range(1, 6)]
    seq = _seq(gt, [FrameDets(f, [r.xyxy()], [r.conf]) for f, r in enumerate(gt, start=1)])
    result = evaluate(seq, IouTracker)
    assert result["dataset"] == "synthetic"
    assert result["name"] == "unit"
    assert result["frames"] == 5
    assert result["n_tracks"] == 1
    assert result["IDF1"] == pytest.approx(1.0)
    assert result["HOTA"] == pytest.approx(1.0)
    assert result["IDSW"] == 0
    assert set(result) >= {"IDP", "IDR", "DetA", "AssA", "LocA", "fps"}


def test_evaluate_omits_metrics_without_gt() -> None:
    seq = _seq(None, [FrameDets(1, [(0.0, 0.0, 10.0, 10.0)], [0.9])])
    result = evaluate(seq, IouTracker)
    assert result["n_tracks"] == 1
    assert result["frames"] == 1
    assert "IDF1" not in result
    assert "HOTA" not in result


def test_evaluate_uses_a_fresh_tracker_per_call() -> None:
    made: list[IouTracker] = []

    def factory() -> IouTracker:
        t = IouTracker()
        made.append(t)
        return t

    seq = _seq(None, [FrameDets(1, [(0.0, 0.0, 10.0, 10.0)], [0.9])])
    evaluate(seq, factory)
    evaluate(seq, factory)
    assert len(made) == 2 and made[0] is not made[1]
    # A shared tracker would have carried ids over; both runs must report one id.
    assert evaluate(seq, factory)["n_tracks"] == 1
