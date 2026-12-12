"""Load public basketball datasets into the shapes the tracker harness wants.

Three datasets feed WAY-147's dev/CI fixtures. Each ships its own directory
layout and its own idea of what a "row" is, so each gets a small adapter here;
everything downstream (`tracking.py`, `track_metrics.py`) only ever sees
`MotRow` / `FrameDets`.

The layouts are fixed by the datasets themselves and by WAY-147's fetch script:

- TrackID3x3  ``trackid3x3/Outdoor/MOT/IMG_*.txt``
- SportsMOT   ``sportsmot/{train,val,test}/<seq>/{seqinfo.ini,gt/gt.txt}``
- MUVY        ``muvy/{sport}/{event}/cam_XX/detections_info.txt``

Loaders are tolerant of a missing root (they return ``[]``) so the harness can
run before any dataset has been fetched.

Sources: https://github.com/open-starlab/TrackID3x3,
https://github.com/MCG-NJU/SportsMOT,
https://github.com/swperfi-project/muvy-dataset-scripts (retrieved 2026-12-12).
"""

from __future__ import annotations

import configparser
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from streetball.mot import FrameDets, MotRow, read_mot, sanitize_mot
from streetball.track_metrics import hota, id_switches, idf1
from streetball.tracking import Tracker, dets_from_gt, run_tracker

FIXTURE_ROOT_ENV = "STREETBALL_FIXTURES"
DEFAULT_FIXTURE_ROOT = Path("data/fixtures")

#: TrackID3x3's videos are 4K and the paper does not report a frame rate.
TRACKID3X3_IMAGE_SIZE = (3840, 2160)

#: MUVY class names that count as people on court. Kept as literals because
#: classes.ALIASES covers "referee" -> PLAYER but not "goalkeeper" (which is
#: still a person, so it belongs here); everything kept is treated as a player,
#: which is the same thing ALIASES would do for the names it knows.
MUVY_PERSON_CLASSES = {"player", "goalkeeper", "referee"}

#: frame, detec_id, class (>=1 token), confidence, x1, y1, x2, y2.
MIN_MUVY_TOKENS = 8


@dataclass(frozen=True)
class FixtureSeq:
    """One sequence from one dataset, normalised to our row types.

    ``gt`` is None when the dataset has no track ids (MUVY): there is nothing to
    score against, but the detections are still useful as tracker input.
    """

    dataset: str
    name: str
    gt: list[MotRow] | None
    dets: list[FrameDets]
    frame_rate: float | None
    image_size: tuple[int, int] | None


def fixture_root() -> Path:
    """Where the datasets live: ``$STREETBALL_FIXTURES`` or ``data/fixtures``."""
    env = os.environ.get(FIXTURE_ROOT_ENV)
    return Path(env) if env else DEFAULT_FIXTURE_ROOT


def load_trackid3x3(root: Path) -> list[FixtureSeq]:
    """Load TrackID3x3 Outdoor sequences.

    The GT files carry a confidence-like seventh column whose values are not a
    0/1 consider flag (0.99 and 0.10 both occur), so every row is kept as-is.

    Sanitized because upstream TrackID3x3 GT contains duplicate (frame, id) rows
    and negative-size boxes; see `mot.sanitize_mot` for why those break the
    identity metrics. ``dets`` is derived from the sanitized rows, so the tracker
    never sees a degenerate box.
    """
    mot_dir = root / "trackid3x3" / "Outdoor" / "MOT"
    if not mot_dir.is_dir():
        return []
    seqs: list[FixtureSeq] = []
    for path in sorted(mot_dir.glob("IMG_*.txt")):
        gt = sanitize_mot(read_mot(path))
        seqs.append(
            FixtureSeq(
                dataset="trackid3x3",
                name=path.stem,
                gt=gt,
                dets=dets_from_gt(gt),
                frame_rate=None,  # not reported by the paper
                image_size=TRACKID3X3_IMAGE_SIZE,
            )
        )
    return seqs


def _sportsmot_keep_names(root: Path) -> set[str] | None:
    """Sequence names listed in any splits_txt/basketball.txt, or None if absent."""
    split_root = root / "sportsmot"
    if not split_root.is_dir():
        return None
    lists = sorted(split_root.rglob("splits_txt/basketball.txt"))
    if not lists:
        return None
    keep: set[str] = set()
    for path in lists:
        for line in path.read_text().splitlines():
            name = line.strip()
            if name and not name.startswith("#"):
                keep.add(name)
    return keep


def load_sportsmot(root: Path) -> list[FixtureSeq]:
    """Load SportsMOT sequences (MOT17 layout, seqinfo.ini + gt/gt.txt).

    The test split ships no ground truth, so sequences without a sibling
    ``gt/gt.txt`` are skipped rather than returned with an empty gt. When the
    repo's ``splits_txt/basketball.txt`` is present, only the sequences it lists
    are kept — that file is what marks the basketball subset.

    Rows are sanitized after the distractor filter, on the same grounds as
    TrackID3x3 (see `load_trackid3x3`): a duplicate (frame, id) row or a
    negative-size box would otherwise corrupt IDF1/HOTA.
    """
    split_root = root / "sportsmot"
    if not split_root.is_dir():
        return []
    keep = _sportsmot_keep_names(root)

    seqs: list[FixtureSeq] = []
    for ini in sorted(split_root.rglob("seqinfo.ini")):
        gt_path = ini.parent / "gt" / "gt.txt"
        if not gt_path.is_file():
            continue

        parser = configparser.ConfigParser()
        parser.read(ini)
        if not parser.has_section("Sequence"):
            continue
        section = parser["Sequence"]
        name = section.get("name", ini.parent.name)
        if keep is not None and name not in keep:
            continue

        # MOT17 gt column 7 is the "consider" flag; 0 rows are distractors.
        gt = sanitize_mot([r for r in read_mot(gt_path) if r.conf != 0])
        frame_rate = section.getfloat("frameRate", fallback=None)
        width = section.getint("imWidth", fallback=None)
        height = section.getint("imHeight", fallback=None)
        image_size = (width, height) if width is not None and height is not None else None
        seqs.append(
            FixtureSeq(
                dataset="sportsmot",
                name=name,
                gt=gt,
                dets=dets_from_gt(gt),
                frame_rate=frame_rate,
                image_size=image_size,
            )
        )
    return seqs


def _parse_muvy_row(tok: list[str]) -> tuple[int, str, float, tuple[float, float, float, float]]:
    """Split one MUVY line.

    The class name is unquoted and may contain a space ("sports ball"), so it is
    whatever sits between the fixed prefix (frame, detec_id) and the fixed suffix
    (confidence, x1, y1, x2, y2) — counting from both ends keeps the box fields
    aligned no matter how many tokens the class name takes.
    """
    frame = int(tok[0])
    cls = " ".join(tok[2 : len(tok) - 5])
    conf = float(tok[-5])
    x1, y1, x2, y2 = (float(t) for t in tok[-4:])
    return frame, cls, conf, (x1, y1, x2, y2)


def load_muvy(root: Path, min_conf: float = 0.25) -> list[FixtureSeq]:
    """Load MUVY detections for basketball cameras.

    MUVY is detection-only: ``detect_id`` restarts every frame and there are no
    track ids, so ``gt`` is None. Boxes are already x1,y1,x2,y2.

    Detections are YOLO-World output at a very low confidence floor (0.005), so
    the default ``min_conf`` trims the long tail before it reaches a tracker.
    """
    muvy_root = root / "muvy"
    if not muvy_root.is_dir():
        return []

    seqs: list[FixtureSeq] = []
    for path in sorted(muvy_root.rglob("detections_info.txt")):
        if not any("basketball" in part.lower() for part in path.parts):
            continue

        boxes_by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
        scores_by_frame: dict[int, list[float]] = {}
        for line in path.read_text().splitlines():
            tok = line.split()
            if not tok or not tok[0].isdigit():
                continue  # header line: "frame_id detec_id object_class_name ..."
            if len(tok) < MIN_MUVY_TOKENS:
                raise ValueError(
                    f"{path}: expected at least {MIN_MUVY_TOKENS} tokens, got {len(tok)}: {line!r}"
                )
            frame, cls, conf, box = _parse_muvy_row(tok)
            if cls.lower() not in MUVY_PERSON_CLASSES:
                continue  # drops "sports ball"
            if conf < min_conf:
                continue
            boxes_by_frame.setdefault(frame, []).append(box)
            scores_by_frame.setdefault(frame, []).append(conf)

        if not boxes_by_frame:
            continue
        dets = [
            FrameDets(
                frame=f,
                boxes=boxes_by_frame.get(f, []),
                scores=scores_by_frame.get(f, []),
            )
            for f in range(min(boxes_by_frame), max(boxes_by_frame) + 1)
        ]
        seqs.append(
            FixtureSeq(
                dataset="muvy",
                name=path.parent.relative_to(muvy_root).as_posix(),
                gt=None,
                dets=dets,
                frame_rate=None,
                image_size=None,
            )
        )
    return seqs


def evaluate(
    seq: FixtureSeq, make_tracker: Callable[[], Tracker]
) -> dict[str, float | int | str | None]:
    """Run a fresh tracker over one sequence and score it where gt exists.

    ``make_tracker`` is a factory, not an instance, so each sequence starts from
    a clean tracker.
    """
    pred, fps = run_tracker(make_tracker(), seq.dets)
    out: dict[str, float | int | str | None] = {
        "dataset": seq.dataset,
        "name": seq.name,
        "frames": len(seq.dets),
        "fps": fps,
        "n_tracks": len({r.track_id for r in pred}),
    }
    if seq.gt is not None:
        identity = idf1(seq.gt, pred)
        hota_scores = hota(seq.gt, pred)
        out |= {
            "IDF1": identity["IDF1"],
            "IDP": identity["IDP"],
            "IDR": identity["IDR"],
            "HOTA": hota_scores["HOTA"],
            "DetA": hota_scores["DetA"],
            "AssA": hota_scores["AssA"],
            "LocA": hota_scores["LocA"],
            "IDSW": id_switches(seq.gt, pred),
        }
    return out
