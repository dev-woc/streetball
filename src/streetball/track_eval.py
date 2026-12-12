"""Helpers for running and scoring trackers from the CLI and eval scripts."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable

from streetball.mot import FrameDets, MotRow, by_frame
from streetball.track_metrics import hota, id_switches, idf1

logger = logging.getLogger(__name__)


def dets_from_mot_rows(rows: Iterable[MotRow]) -> list[FrameDets]:
    """Turn a detections MOT file into per-frame dets, gaps filled with empty frames.

    Deliberately does NOT call ``sanitize_mot``: that dedupes on (frame, track_id),
    and detector output usually uses id -1 for every row, so it would keep one
    detection per frame. Only non-finite rows and ``w <= 0`` / ``h <= 0`` boxes
    are dropped (and counted in the log).
    """
    kept: list[MotRow] = []
    n_dropped = 0
    for r in rows:
        if not all(math.isfinite(v) for v in (r.frame, r.track_id, r.x, r.y, r.w, r.h, r.conf)):
            n_dropped += 1
        elif r.w <= 0.0 or r.h <= 0.0:
            n_dropped += 1
        else:
            kept.append(r)
    if n_dropped:
        logger.warning("dets_from_mot_rows: dropped %d degenerate row(s)", n_dropped)
    if not kept:
        return []
    grouped = by_frame(kept)
    return [
        FrameDets(
            frame=f,
            boxes=[r.xyxy() for r in grouped.get(f, [])],
            scores=[r.conf for r in grouped.get(f, [])],
        )
        for f in range(min(grouped), max(grouped) + 1)
    ]


def eval_tracks(
    gt: list[MotRow], pred: list[MotRow], fps: float | None, label: str
) -> dict[str, object]:
    """Score ``pred`` against ``gt``. fps is never estimated: None gives null per-minute fields."""
    i = idf1(gt, pred)
    h = hota(gt, pred)
    idsw = id_switches(gt, pred)
    frames = (max(r.frame for r in gt) - min(r.frame for r in gt) + 1) if gt else 0
    minutes = frames / fps / 60.0 if fps else None
    return {
        "label": label,
        "IDF1": i["IDF1"],
        "IDP": i["IDP"],
        "IDR": i["IDR"],
        "HOTA": h["HOTA"],
        "DetA": h["DetA"],
        "AssA": h["AssA"],
        "LocA": h["LocA"],
        "IDSW": idsw,
        "frames": frames,
        "fps": fps,
        "minutes": minutes,
        "IDSW_per_min": idsw / minutes if minutes else None,
        "n_pred_tracks": len({r.track_id for r in pred}),
        "n_gt_tracks": len({r.track_id for r in gt}),
    }
