import csv
from pathlib import Path

import cv2
import numpy as np

from streetball.sample import pick_indices, sample_video


def test_pick_indices_stratified_and_deterministic() -> None:
    idx = pick_indices(1000, 10, seed=1)
    assert idx == pick_indices(1000, 10, seed=1)
    assert len(idx) == 10
    assert all(i * 100 <= v < (i + 1) * 100 for i, v in enumerate(idx))


def test_pick_indices_edge_cases() -> None:
    assert pick_indices(0, 5) == []
    assert sorted(pick_indices(3, 10)) == [0, 1, 2]


def test_sample_video(tmp_path: Path) -> None:
    video = tmp_path / "game01.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(90):
        w.write(np.full((48, 64, 3), i, dtype=np.uint8))
    w.release()

    rows = sample_video(video, tmp_path / "frames", n=5)
    assert len(rows) == 5
    out = tmp_path / "frames" / "game01"
    assert all((out / r.file).exists() for r in rows)
    with (out / "manifest.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 5
