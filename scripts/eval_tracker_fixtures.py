"""Score ByteTracker vs the IouTracker reference on TrackID3x3 (GT-derived dets).

Writes results/dev/tracker_fixtures.json. These are DEV FIXTURE numbers, not
reported results, and never belong in the README results table.

Usage:
    python scripts/fetch_fixtures.py trackid3x3
    python scripts/eval_tracker_fixtures.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

from streetball.fixtures import fixture_root, load_trackid3x3
from streetball.track_eval import eval_tracks
from streetball.tracker import ByteTrackConfig, ByteTracker
from streetball.tracking import IouTracker, run_tracker

LABEL = "DEV FIXTURE (TrackID3x3, GT-derived dets)"
OUT = Path("results/dev/tracker_fixtures.json")
NOTE = (
    "These are dev-fixture numbers on GT-derived detections, NOT reported results and never for "
    "the README results table. Reported tracking numbers remain blocked on WAY-50 real footage "
    "(WAY-51)."
)


def main() -> int:
    root = fixture_root()
    seqs = [s for s in load_trackid3x3(root) if s.gt]
    if not seqs:
        print("No TrackID3x3 fixtures found. Run: python scripts/fetch_fixtures.py trackid3x3")
        return 1

    sha: dict[str, object] = {}
    manifest = root / "trackid3x3" / "FETCH.json"
    if manifest.exists():
        files = json.loads(manifest.read_text()).get("files", {})
        sha = {k: v.get("sha256") for k, v in files.items() if isinstance(v, dict)}

    sequences: list[dict[str, object]] = []
    for seq in seqs:
        assert seq.gt is not None
        ours = eval_tracks(seq.gt, run_tracker(ByteTracker(), seq.dets)[0], None, LABEL)
        ref = eval_tracks(seq.gt, run_tracker(IouTracker(), seq.dets)[0], None, LABEL)
        sequences.append(
            {
                "name": seq.name,
                "label": LABEL,
                "bytetrack": ours,
                "iou_reference": ref,
                "idf1_delta": float(str(ours["IDF1"])) - float(str(ref["IDF1"])),
            }
        )

    out = {
        "label": LABEL,
        "note": NOTE,
        "generated_by": "python scripts/eval_tracker_fixtures.py",
        "run_date": date.today().isoformat(),
        "source_url": "https://github.com/open-starlab/TrackID3x3",
        "fixture_files": [
            {"name": f"{s.name}.txt", "sha256": sha.get(f"{s.name}.txt")} for s in seqs
        ],
        "bytetrack_config": asdict(ByteTrackConfig()),
        "iou_reference": {"iou_thr": 0.3, "max_age": 30},
        "idsw_per_min_note": (
            "TrackID3x3 does not report a frame rate, so IDSW per minute is null; "
            "raw IDSW counts are given."
        ),
        "sequences": sequences,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
