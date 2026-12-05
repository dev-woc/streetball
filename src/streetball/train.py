"""Fine-tune a YOLO detector on project-class data (thin, reproducible wrapper)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def train(
    data: Path,
    model: str = "weights/yolo11n.pt",
    imgsz: int = 640,
    epochs: int = 50,
    batch: int = 8,
    name: str = "ebard_yolo11n_640",
    seed: int = 0,
    patience: int = 15,
) -> Path:
    """Train, then copy best.pt to weights/<name>.pt and save the run config to results/."""
    from ultralytics import YOLO

    cfg: dict[str, Any] = dict(
        data=str(data.resolve()),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        seed=seed,
        # Seeded, but not bitwise deterministic: cuDNN deterministic kernels cost ~40%
        # on Pascal. Same-seed reruns match to within noise.
        deterministic=False,
        patience=patience,
        amp=False,  # Pascal (GTX 10xx) runs FP16 at 1/64 rate; AMP would slow training
        workers=8,
        project=str(Path("runs/train").resolve()),
        name=name,
        exist_ok=True,
        plots=True,
    )
    YOLO(model).train(**cfg)
    best = Path(cfg["project"]) / name / "weights" / "best.pt"
    dst = Path("weights") / f"{name}.pt"
    shutil.copy2(best, dst)
    Path("results/train").mkdir(parents=True, exist_ok=True)
    Path(f"results/train/{name}.json").write_text(
        json.dumps({"base_model": model, **cfg}, indent=2) + "\n"
    )
    return dst
