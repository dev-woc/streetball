"""M1 (Film): scan ingested footage and report coverage against the filming spec.

Spec (docs/FILMING_CHECKLIST.md): 5-10 full games, 2+ hours total footage,
at least 2 courts, both day and evening light, fixed elevated camera, 60fps
where the phone allows. This script never invents numbers — if ``data/raw``
is empty it says so explicitly instead of reporting zeros that look measured.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from streetball.ingest import ACCEPTED_SUFFIXES, VideoMeta, probe

MIN_GAMES = 5
TARGET_GAMES = 10
MIN_TOTAL_HOURS = 2.0
MIN_COURTS = 2
SESSIONS_REQUIRED = {"day", "evening"}


@dataclass(frozen=True)
class GameEntry:
    path: str
    meta: VideoMeta
    sidecar_found: bool
    court: str | None
    session: str | None
    fixed_camera: bool | None
    camera_position: str | None

    def as_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["meta"] = self.meta.as_dict()
        return d


@dataclass(frozen=True)
class CoverageReport:
    root: str
    filming_started: bool
    num_games: int
    total_duration_hours: float
    courts: list[str]
    sessions_present: list[str]
    games_missing_metadata: list[str]
    checks: dict[str, bool]
    notes: list[str]
    games: list[GameEntry]

    def as_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["games"] = [g.as_dict() for g in self.games]
        return d


def _load_sidecar(video: Path) -> dict[str, object] | None:
    sidecar = video.with_suffix(video.suffix + ".meta.json")
    if not sidecar.exists():
        return None
    try:
        return dict(json.loads(sidecar.read_text()))
    except (json.JSONDecodeError, OSError):
        return None


def scan(root: Path) -> list[GameEntry]:
    """Probe every video under root; metadata comes only from a real sidecar file."""
    entries = []
    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in ACCEPTED_SUFFIXES)
    for video in videos:
        meta = probe(video)
        sidecar = _load_sidecar(video) or {}
        court = sidecar.get("court")
        session = sidecar.get("session")
        fixed_camera = sidecar.get("fixed_camera")
        camera_position = sidecar.get("camera_position")
        entries.append(
            GameEntry(
                path=str(video),
                meta=meta,
                sidecar_found=bool(sidecar),
                court=str(court) if court else None,
                session=str(session) if session else None,
                fixed_camera=bool(fixed_camera) if fixed_camera is not None else None,
                camera_position=str(camera_position) if camera_position else None,
            )
        )
    return entries


def build_report(root: Path) -> CoverageReport:
    if not root.exists():
        return CoverageReport(
            root=str(root),
            filming_started=False,
            num_games=0,
            total_duration_hours=0.0,
            courts=[],
            sessions_present=[],
            games_missing_metadata=[],
            checks={k: False for k in ("games", "hours", "courts", "sessions")},
            notes=[f"{root} does not exist — filming has not started yet."],
            games=[],
        )

    games = scan(root)
    notes: list[str] = []
    if not games:
        notes.append(f"No video files found under {root} — filming has not started yet.")

    total_hours = sum(g.meta.duration_s for g in games) / 3600.0
    courts = sorted({g.court for g in games if g.court})
    sessions = sorted({g.session for g in games if g.session})
    missing_meta = [g.path for g in games if not g.sidecar_found or not g.court or not g.session]
    if missing_meta:
        notes.append(
            f"{len(missing_meta)} video(s) have no court/session logged in their "
            ".meta.json sidecar — fill those in by hand, they can't be inferred."
        )

    checks = {
        "games_in_range (5-10)": MIN_GAMES <= len(games) <= TARGET_GAMES,
        "total_hours >= 2.0": total_hours >= MIN_TOTAL_HOURS,
        "courts >= 2": len(courts) >= MIN_COURTS,
        "day_and_evening_present": SESSIONS_REQUIRED.issubset(set(sessions)),
    }

    return CoverageReport(
        root=str(root),
        filming_started=bool(games),
        num_games=len(games),
        total_duration_hours=round(total_hours, 2),
        courts=courts,
        sessions_present=sessions,
        games_missing_metadata=missing_meta,
        checks=checks,
        notes=notes,
        games=games,
    )
