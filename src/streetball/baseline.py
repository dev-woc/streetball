"""Run a YOLO model over sampled frames and score it against labels.

Labels are YOLO txt files (class cx cy w h, normalized) in project class ids,
as exported from CVAT / Label Studio, next to the images or in a parallel dir.
Without labels it still reports throughput and detection rates.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from streetball.classes import BALL, NAMES, PLAYER, class_map_for
from streetball.metrics import GT, Det, match, per_class

IMG_EXTS = {".jpg", ".jpeg", ".png"}
WARMUP = 5  # untimed frames: CUDA init, cuDNN autotune


def read_yolo_labels(path: Path, image: str, width: int, height: int) -> list[GT]:
    if not path.exists():
        return []
    out: list[GT] = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
        out.append(
            GT(
                image,
                c,
                (
                    (cx - w / 2) * width,
                    (cy - h / 2) * height,
                    (cx + w / 2) * width,
                    (cy + h / 2) * height,
                ),
            )
        )
    return out


def find_images(frames: Path) -> list[Path]:
    return sorted(p for p in frames.rglob("*") if p.suffix.lower() in IMG_EXTS)


def label_path(img: Path, frames: Path, labels: Path | None) -> Path:
    if labels is None:
        return img.with_suffix(".txt")
    return labels / img.relative_to(frames).with_suffix(".txt")


@dataclass
class FrameResult:
    image: str
    n_gt_player: int = 0
    n_gt_ball: int = 0
    missed_player: int = 0
    missed_ball: int = 0
    false_pos: int = 0
    dets: list[Det] = field(default_factory=list)

    @property
    def badness(self) -> int:
        return self.missed_player + 3 * self.missed_ball + self.false_pos


def run(
    frames: Path,
    weights: str,
    labels: Path | None = None,
    imgsz: int = 640,
    conf_eval: float = 0.25,
    out: Path = Path("results/baseline.json"),
    failures_dir: Path | None = Path("runs/baseline/failures"),
    top_k_failures: int = 25,
) -> dict[str, Any]:
    from ultralytics import YOLO  # heavy import, keep CLI startup fast

    images = find_images(frames)
    if not images:
        raise FileNotFoundError(f"no images under {frames}")
    model = YOLO(weights)
    cmap = class_map_for(model.names)

    dets: list[Det] = []
    gts: list[GT] = []
    per_frame: list[FrameResult] = []
    timings: list[float] = []
    have_labels = False

    for i, img in enumerate(images):
        name = str(img.relative_to(frames))
        frame = cv2.imread(str(img))  # decode outside the timer: disk speed isn't the model's
        t0 = time.perf_counter()
        # conf=0.001 so AP sees the full precision/recall curve.
        r = model.predict(frame, imgsz=imgsz, conf=0.001, verbose=False)[0]
        if i >= WARMUP:
            timings.append(time.perf_counter() - t0)
        h, w = r.orig_shape
        fdets = [
            Det(name, cmap[int(c)], float(s), tuple(map(float, b)))  # type: ignore[arg-type]
            for b, c, s in zip(
                r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), strict=True
            )
            if int(c) in cmap
        ]
        lp = label_path(img, frames, labels)
        have_labels |= lp.exists()
        fgts = read_yolo_labels(lp, name, w, h)
        dets += fdets
        gts += fgts
        per_frame.append(_frame_result(name, fdets, fgts, conf_eval))

    summary: dict[str, Any] = {
        "weights": weights,
        "imgsz": imgsz,
        "n_images": len(images),
        "labeled": have_labels,
        "gpu": _gpu_name(),
        "timing": "model.predict on a decoded frame (pre/post-process + inference), batch 1",
        "ms_per_frame": round(1000 * sum(timings) / max(len(timings), 1), 2),
        "fps": round(len(timings) / sum(timings), 1) if timings else None,
        "frac_frames_ball_detected": _frac(per_frame, BALL, conf_eval),
        "mean_players_detected": round(
            sum(sum(d.cls == PLAYER and d.score >= conf_eval for d in f.dets) for f in per_frame)
            / len(per_frame),
            2,
        ),
    }
    if have_labels:
        pc = per_class(dets, gts, list(NAMES), conf=conf_eval)
        summary["per_class"] = {NAMES[c]: _clean(v) for c, v in pc.items()}
        aps = [v["ap50"] for v in pc.values() if not math.isnan(v["ap50"])]
        summary["map50"] = round(sum(aps) / len(aps), 4) if aps else None

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    _write_failures(per_frame, out.with_name(out.stem + "_failures.csv"))
    if failures_dir is not None:
        _dump_failure_images(per_frame, frames, labels, failures_dir, top_k_failures, conf_eval)
    return summary


def _frame_result(name: str, dets: list[Det], gts: list[GT], conf: float) -> FrameResult:
    kept = [d for d in dets if d.score >= conf]
    fr = FrameResult(name, dets=dets)
    for c, attr in ((PLAYER, "player"), (BALL, "ball")):
        cg = [g for g in gts if g.cls == c]
        tp = sum(match([d for d in kept if d.cls == c], cg))
        setattr(fr, f"n_gt_{attr}", len(cg))
        setattr(fr, f"missed_{attr}", len(cg) - tp)
    if gts:
        fr.false_pos = len(kept) - sum(match(kept, gts))
    return fr


def _frac(frames: list[FrameResult], cls: int, conf: float) -> float:
    hit = sum(any(d.cls == cls and d.score >= conf for d in f.dets) for f in frames)
    return round(hit / len(frames), 4)


def _clean(d: dict[str, float]) -> dict[str, float | None]:
    return {k: (None if math.isnan(v) else round(v, 4)) for k, v in d.items()}


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def _write_failures(frames: list[FrameResult], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "gt_players", "missed_players", "gt_ball", "missed_ball", "false_pos"])
        for r in sorted(frames, key=lambda r: -r.badness):
            w.writerow(
                [r.image, r.n_gt_player, r.missed_player, r.n_gt_ball, r.missed_ball, r.false_pos]
            )


def _dump_failure_images(
    frames: list[FrameResult], root: Path, labels: Path | None, out: Path, k: int, conf: float
) -> None:
    """Draw GT (green) and detections (red) on the worst frames for review."""
    out.mkdir(parents=True, exist_ok=True)
    for r in sorted(frames, key=lambda r: -r.badness)[:k]:
        if r.badness == 0:
            break
        img = cv2.imread(str(root / r.image))
        if img is None:
            continue
        h, w = img.shape[:2]
        for g in read_yolo_labels(label_path(root / r.image, root, labels), r.image, w, h):
            x1, y1, x2, y2 = map(int, g.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        for d in r.dets:
            if d.score < conf:
                continue
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                img,
                f"{NAMES[d.cls]} {d.score:.2f}",
                (x1, max(y1 - 4, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )
        cv2.imwrite(str(out / r.image.replace("/", "__")), img)
