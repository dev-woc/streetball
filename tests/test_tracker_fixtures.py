"""ByteTracker must beat the IouTracker reference on every TrackID3x3 sequence (IDF1).

Detections are GT-derived, so this is a dev fixture comparison, not a reported result.
Default configs only. Full sequences, IDF1 only (no HOTA) for speed.

Exception: if the reference already scores IDF1 == 1.0 it cannot be beaten, so
we assert ByteTracker also reaches 1.0.
"""

from __future__ import annotations

import pytest

from streetball.fixtures import fixture_root, load_trackid3x3
from streetball.track_metrics import idf1
from streetball.tracker import ByteTracker
from streetball.tracking import IouTracker, run_tracker

pytestmark = pytest.mark.fixtures


def test_bytetrack_beats_iou_reference() -> None:
    seqs = load_trackid3x3(fixture_root())
    if not seqs:
        pytest.skip("TrackID3x3 fixtures absent; run scripts/fetch_fixtures.py trackid3x3")
    for seq in seqs:
        assert seq.gt is not None
        ours = idf1(seq.gt, run_tracker(ByteTracker(), seq.dets)[0])["IDF1"]
        ref = idf1(seq.gt, run_tracker(IouTracker(), seq.dets)[0])["IDF1"]
        msg = f"{seq.name}: ByteTracker IDF1={ours} IouTracker IDF1={ref}"
        if ref == 1.0:
            assert ours == 1.0, msg
        else:
            assert ours > ref, msg
