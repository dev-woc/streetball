import json
from pathlib import Path

import cv2
import numpy as np

from streetball.ingest import ingest_file, ingest_paths, probe, validate


def _write_video(path: Path, fps: float, size: tuple[int, int], n_frames: int) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        w.write(np.full((size[1], size[0], 3), i % 255, dtype=np.uint8))
    w.release()


def test_probe_reads_real_metadata(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _write_video(video, 30.0, (1920, 1080), 30)
    meta = probe(video)
    assert meta.width == 1920
    assert meta.height == 1080
    assert meta.frame_count == 30
    assert meta.fps == 30.0


def test_validate_accepts_1080p_30fps(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _write_video(video, 30.0, (1920, 1080), 10)
    assert validate(probe(video)) == []


def test_validate_rejects_low_res(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _write_video(video, 30.0, (640, 480), 10)
    reasons = validate(probe(video))
    assert any("resolution" in r for r in reasons)


def test_validate_rejects_bad_container(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, 30.0, (1920, 1080), 10)
    reasons = validate(probe(video))
    assert any("container" in r for r in reasons)


def test_ingest_file_copies_and_writes_sidecar(tmp_path: Path) -> None:
    src = tmp_path / "src" / "game01.mp4"
    src.parent.mkdir()
    _write_video(src, 60.0, (1920, 1080), 20)
    dest_root = tmp_path / "data" / "raw"

    result = ingest_file(src, dest_root)
    assert result.accepted
    assert result.dest is not None
    assert Path(result.dest).exists()
    assert result.sidecar is not None
    sidecar = json.loads(Path(result.sidecar).read_text())
    assert sidecar["game_id"] == "game01"
    assert sidecar["court"] is None


def test_ingest_file_rejects_without_copying(tmp_path: Path) -> None:
    src = tmp_path / "src" / "bad.mp4"
    src.parent.mkdir()
    _write_video(src, 30.0, (320, 240), 5)
    dest_root = tmp_path / "data" / "raw"

    result = ingest_file(src, dest_root)
    assert not result.accepted
    assert result.dest is None
    assert not dest_root.exists()


def test_ingest_paths_mixed(tmp_path: Path) -> None:
    good = tmp_path / "good.mp4"
    bad = tmp_path / "bad.mov"
    _write_video(good, 30.0, (1920, 1080), 10)
    _write_video(bad, 30.0, (480, 360), 10)
    results = ingest_paths([good, bad], tmp_path / "raw")
    assert [r.accepted for r in results] == [True, False]


def test_ingest_refuses_to_overwrite_different_clip_with_same_name(tmp_path: Path) -> None:
    dest_root = tmp_path / "raw"
    day1 = tmp_path / "day1" / "IMG_0001.mp4"
    day2 = tmp_path / "day2" / "IMG_0001.mp4"
    day1.parent.mkdir()
    day2.parent.mkdir()
    _write_video(day1, 30.0, (1920, 1080), 10)
    _write_video(day2, 30.0, (1920, 1080), 20)

    assert ingest_file(day1, dest_root).accepted
    original = (dest_root / "IMG_0001.mp4").read_bytes()
    second = ingest_file(day2, dest_root)
    assert not second.accepted
    assert any("already exists" in r for r in second.reasons)
    assert (dest_root / "IMG_0001.mp4").read_bytes() == original
    # re-ingesting the identical file is a no-op success
    assert ingest_file(day1, dest_root).accepted
