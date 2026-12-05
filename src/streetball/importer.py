"""Rewrite an external YOLO-format label set into project class ids."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from streetball.classes import NAMES, class_map_for


def convert_labels(src: Path, dst: Path, names: list[str]) -> Counter[str]:
    """Convert every .txt under src into dst (same relative paths). Returns class counts."""
    cmap = class_map_for(dict(enumerate(names)))
    counts: Counter[str] = Counter()
    for f in sorted(src.rglob("*.txt")):
        lines = []
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5 or int(parts[0]) not in cmap:
                continue
            c = cmap[int(parts[0])]
            counts[NAMES[c]] += 1
            lines.append(" ".join([str(c), *parts[1:5]]))
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + ("\n" if lines else ""))
    return counts
