"""Detection metrics. Same code scores the pretrained and fine-tuned models.

AP uses all-point interpolation (VOC 2010+), so absolute values can differ
slightly from Ultralytics' 101-point COCO-style numbers. Deltas are what we report.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class Det:
    image: str
    cls: int
    score: float
    box: Box


@dataclass(frozen=True)
class GT:
    image: str
    cls: int
    box: Box


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(dets: list[Det], gts: list[GT], iou_thr: float = 0.5) -> list[bool]:
    """Greedy match by descending score; returns TP flag per det (in score order)."""
    gt_by_key: dict[tuple[str, int], list[GT]] = defaultdict(list)
    for g in gts:
        gt_by_key[(g.image, g.cls)].append(g)
    used: set[int] = set()
    flags: list[bool] = []
    for d in sorted(dets, key=lambda d: -d.score):
        best, best_iou = None, iou_thr
        for g in gt_by_key[(d.image, d.cls)]:
            if id(g) in used:
                continue
            v = iou(d.box, g.box)
            if v >= best_iou:
                best, best_iou = g, v
        if best is not None:
            used.add(id(best))
        flags.append(best is not None)
    return flags


def average_precision(dets: list[Det], gts: list[GT], iou_thr: float = 0.5) -> float:
    """AP for a single class. Returns nan when there is no ground truth."""
    if not gts:
        return float("nan")
    if not dets:
        return 0.0
    tp = np.array(match(dets, gts, iou_thr), dtype=float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / len(gts)
    precision = ctp / (ctp + cfp)
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]  # precision envelope
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def recall_at(dets: list[Det], gts: list[GT], conf: float, iou_thr: float = 0.5) -> float:
    if not gts:
        return float("nan")
    kept = [d for d in dets if d.score >= conf]
    return sum(match(kept, gts, iou_thr)) / len(gts)


def per_class(
    dets: list[Det], gts: list[GT], classes: list[int], conf: float = 0.25, iou_thr: float = 0.5
) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for c in classes:
        cd = [d for d in dets if d.cls == c]
        cg = [g for g in gts if g.cls == c]
        out[c] = {
            "ap50": average_precision(cd, cg, iou_thr),
            "recall": recall_at(cd, cg, conf, iou_thr),
            "n_gt": float(len(cg)),
        }
    return out
