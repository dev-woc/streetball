"""Sample frames from game videos for labeling."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class SampledFrame:
    file: str
    frame_idx: int
    time_s: float
    blur: float  # variance of Laplacian; low = blurry (a hard case worth labeling)


def pick_indices(total: int, n: int, seed: int = 0) -> list[int]:
    """Stratified sampling: one random frame from each of n equal bins.

    Covers the whole game evenly while avoiding a fixed stride that could
    lock onto a periodic pattern.
    """
    if total <= 0 or n <= 0:
        return []
    n = min(n, total)
    rng = random.Random(seed)
    edges = [round(i * total / n) for i in range(n + 1)]
    return [rng.randrange(edges[i], edges[i + 1]) for i in range(n)]


def sample_video(video: Path, out_root: Path, n: int, seed: int = 0) -> list[SampledFrame]:
    """Write n frames to out_root/<game_id>/ plus manifest.csv. game_id = video stem."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    game = video.stem
    out_dir = out_root / game
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[SampledFrame] = []
    for idx in pick_indices(total, n, seed):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        name = f"{game}_f{idx:07d}.jpg"
        cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        rows.append(SampledFrame(name, idx, round(idx / fps, 3), round(blur, 1)))
    cap.release()

    with (out_dir / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "frame_idx", "time_s", "blur"])
        w.writerows((r.file, r.frame_idx, r.time_s, r.blur) for r in rows)
    return rows
