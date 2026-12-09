import json
from pathlib import Path

import cv2
import numpy as np

from streetball.coverage import build_report

# Coverage only cares about duration (frames / fps), not resolution, so the
# fixtures are tiny 1 fps clips: real files, real probe, seconds not minutes.
FPS = 1.0
SIZE = (64, 64)


def _write_video(path: Path, fps: float, size: tuple[int, int], n_frames: int) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        w.write(np.full((size[1], size[0], 3), i % 255, dtype=np.uint8))
    w.release()


def _sidecar(video: Path, **fields: object) -> None:
    path = video.with_suffix(video.suffix + ".meta.json")
    path.write_text(json.dumps(fields))


def test_empty_root_reports_filming_not_started(tmp_path: Path) -> None:
    report = build_report(tmp_path / "data" / "raw")
    assert report.filming_started is False
    assert report.num_games == 0
    assert any("not started" in n for n in report.notes)
    assert all(v is False for v in report.checks.values())


def test_existing_but_empty_dir_also_not_started(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    report = build_report(root)
    assert report.filming_started is False
    assert any("not started" in n for n in report.notes)


def test_scan_reads_real_durations_and_sidecars(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    v1 = root / "g1.mp4"
    _write_video(v1, FPS, SIZE, 60)  # 60s
    _sidecar(v1, court="court_a", session="day", fixed_camera=True)

    v2 = root / "g2.mp4"
    _write_video(v2, FPS, SIZE, 30)  # 30s, no sidecar

    report = build_report(root)
    assert report.filming_started is True
    assert report.num_games == 2
    assert report.total_duration_hours == round(90 / 3600, 2)
    assert report.courts == ["court_a"]
    assert report.sessions_present == ["day"]
    assert str(v2) in report.games_missing_metadata
    assert report.checks["games_in_range (5-10)"] is False  # only 2 games
    assert report.checks["day_and_evening_present"] is False


def test_checks_pass_when_spec_met(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    courts = ["court_a", "court_a", "court_b", "court_b", "court_a"]
    sessions = ["day", "evening", "day", "evening", "day"]
    for i, (court, session) in enumerate(zip(courts, sessions, strict=True)):
        v = root / f"g{i}.mp4"
        _write_video(v, FPS, SIZE, 1500)  # 1500s each -> 7500s total
        _sidecar(v, court=court, session=session, fixed_camera=True)

    report = build_report(root)
    assert report.num_games == 5
    assert report.total_duration_hours >= 2.0
    assert set(report.courts) == {"court_a", "court_b"}
    assert all(report.checks.values())


def test_missing_root_uses_same_check_keys_as_real_report(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    missing = build_report(tmp_path / "nope")
    root.mkdir()
    _write_video(root / "g.mp4", FPS, SIZE, 5)
    present = build_report(root)
    assert set(missing.checks) == set(present.checks)


def test_unreadable_video_is_reported_not_counted(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    (root / "corrupt.mp4").write_bytes(b"not a video")
    _write_video(root / "g.mp4", FPS, SIZE, 10)
    report = build_report(root)
    assert report.num_games == 1
    assert report.unreadable == [str(root / "corrupt.mp4")]
    assert any("could not be opened" in n for n in report.notes)
