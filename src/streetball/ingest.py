"""FR-1: ingest raw game footage.

Accepts MP4/MOV, requires >=1080p and 30 or 60 fps (the phone-video formats the
filming checklist asks for — see docs/FILMING_CHECKLIST.md). Valid files are
copied into a flat raw-footage folder (default ``data/raw/``, gitignored) next
to a JSON sidecar that Jordan fills in by hand with facts no pixel-probe can
recover: which court, which session (day/evening), whether the camera was
really fixed and elevated. ``coverage.py`` reads those sidecars later.
"""

from __future__ import annotations

import filecmp
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

ACCEPTED_SUFFIXES = {".mp4", ".mov"}
MIN_SHORT_SIDE = 1080  # "1080p" — the shorter side, so portrait phone video counts
ACCEPTED_FPS = (30.0, 60.0)
FPS_TOLERANCE = 0.6  # phones often report 29.97/59.94

#: fields Jordan fills in by hand; a probe cannot infer court/lighting/rig.
SIDECAR_TEMPLATE = {
    "game_id": None,
    "court": None,
    "session": None,  # "day" | "evening"
    "fixed_camera": None,  # bool: tripod/mount, not handheld
    "camera_position": None,  # "baseline" | "fence" | other free text
    "notes": "",
}


@dataclass(frozen=True)
class VideoMeta:
    path: str
    suffix: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class IngestResult:
    path: str
    accepted: bool
    reasons: list[str]
    meta: VideoMeta | None
    dest: str | None
    sidecar: str | None

    def as_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["meta"] = self.meta.as_dict() if self.meta else None
        return d


def probe(video: Path) -> VideoMeta:
    """Read container/resolution/fps/duration with OpenCV. No frames are decoded."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open {video}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = frame_count / fps if fps > 0 else 0.0
    finally:
        cap.release()
    return VideoMeta(
        path=str(video),
        suffix=video.suffix.lower(),
        width=width,
        height=height,
        fps=round(fps, 3),
        frame_count=frame_count,
        duration_s=round(duration_s, 3),
    )


def validate(meta: VideoMeta) -> list[str]:
    """FR-1 checks. Empty list == accepted."""
    reasons = []
    if meta.suffix not in ACCEPTED_SUFFIXES:
        reasons.append(f"container {meta.suffix!r} not in {sorted(ACCEPTED_SUFFIXES)}")
    if min(meta.width, meta.height) < MIN_SHORT_SIDE:
        reasons.append(f"resolution {meta.width}x{meta.height} below 1080p short side")
    if meta.fps <= 0:
        reasons.append("fps could not be read from the container")
    elif not any(abs(meta.fps - target) <= FPS_TOLERANCE for target in ACCEPTED_FPS):
        reasons.append(f"fps {meta.fps} is not ~30 or ~60")
    if meta.frame_count <= 0:
        reasons.append("zero decodable frames")
    return reasons


def _sidecar_path(dest: Path) -> Path:
    return dest.with_suffix(dest.suffix + ".meta.json")


def ingest_file(src: Path, dest_root: Path) -> IngestResult:
    """Validate one file and, if it passes, copy it into dest_root with a sidecar."""
    try:
        meta = probe(src)
    except OSError as exc:
        return IngestResult(str(src), False, [str(exc)], None, None, None)

    reasons = validate(meta)
    if reasons:
        return IngestResult(str(src), False, reasons, meta, None, None)

    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / src.name
    if dest.exists() and not dest.samefile(src):
        # Phones reuse names like IMG_0001.MOV across days; never clobber a game
        # that's already been ingested. Same bytes == already ingested, fine.
        if dest.stat().st_size != src.stat().st_size or not filecmp.cmp(src, dest, shallow=False):
            return IngestResult(
                str(src),
                False,
                [f"{dest} already exists with different content — rename the clip first"],
                meta,
                None,
                None,
            )
    elif not dest.exists():
        shutil.copy2(src, dest)

    sidecar = _sidecar_path(dest)
    if not sidecar.exists():
        template = dict(SIDECAR_TEMPLATE)
        template["game_id"] = dest.stem
        sidecar.write_text(json.dumps(template, indent=2) + "\n")

    return IngestResult(str(src), True, [], meta, str(dest), str(sidecar))


def ingest_paths(srcs: list[Path], dest_root: Path) -> list[IngestResult]:
    return [ingest_file(s, dest_root) for s in srcs]
