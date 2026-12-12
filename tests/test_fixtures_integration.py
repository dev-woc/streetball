"""Integration tests for the WAY-147 dataset fixtures (tracker / event-engine harness).

Every test here is marked ``fixtures`` and skips when its dataset is absent from
the fixture root (``$STREETBALL_FIXTURES`` or ``data/fixtures``). CI fetches only
TrackID3x3 Outdoor MOT ground truth, so the SportsMOT and MUVY tests always skip
there; they run on a dev box that has done the manual downloads.

Scope notes:

* **E-BARD is not tested here.** E-BARD is single broadcast frames, not MOT
  sequences: it has no frame axis to track over, so it does not fit the tracker
  harness and stays the detection baseline only (see ``results/BASELINE.md``).
* **Event engine: no test.** None of these datasets carry shot/rebound/possession
  event labels, so there is nothing to assert against. The event-engine path can
  only be fed tracker output once WAY-51's tracker exists; inventing event tests
  against datasets with no event ground truth would be fabricating a metric.
* The tracker used here (``IouTracker``) is a harness reference implementation,
  **not** the WAY-51 tracker.

These fixtures let CI exercise the tracker path and sanity-check the IDF1/HOTA/fps
tooling now. They do not produce the README's reported IDF1/fps numbers -- those
still require WAY-50 real pickup footage, and WAY-51 stays blocked by WAY-50 for
its reported numbers.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from streetball.fixtures import (
    FixtureSeq,
    fixture_root,
    load_muvy,
    load_sportsmot,
    load_trackid3x3,
)
from streetball.mot import FrameDets, MotRow
from streetball.track_metrics import hota, id_switches, idf1
from streetball.tracking import IouTracker, run_tracker

pytestmark = pytest.mark.fixtures

# Cap per-sequence work so CI stays fast. TrackID3x3 Outdoor clips are ~30 fps.
# The cap is for CI speed only; degenerate/duplicate upstream rows are covered by
# unit regression tests in tests/test_track_metrics.py and tests/test_mot.py.
MAX_FRAMES = 600

REFERENCE_IOW_THR = 0.3


def _cap(seq: FixtureSeq, max_frames: int = MAX_FRAMES) -> FixtureSeq:
    """Keep only the first ``max_frames`` frames of a sequence."""
    gt = None if seq.gt is None else [r for r in seq.gt if r.frame < max_frames]
    dets = [d for d in seq.dets if d.frame < max_frames]
    return FixtureSeq(
        dataset=seq.dataset,
        name=seq.name,
        gt=gt,
        dets=dets,
        frame_rate=seq.frame_rate,
        image_size=seq.image_size,
    )


def _busiest_pair(rows: list[MotRow]) -> tuple[int, int]:
    """The two track ids that co-occur in the most frames of ``rows``.

    Guarantees the perturbation below actually breaks something: a pair that never
    shares a frame would swap without changing any per-frame association.
    """
    ids_by_frame: dict[int, set[int]] = {}
    for row in rows:
        ids_by_frame.setdefault(row.frame, set()).add(row.track_id)
    seen: dict[tuple[int, int], int] = {}
    for ids in ids_by_frame.values():
        ordered = sorted(ids)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                seen[(a, b)] = seen.get((a, b), 0) + 1
    assert seen, "need at least one frame with two co-occurring track ids"
    return max(seen, key=lambda pair: seen[pair])


def _swap_two_ids_from_midpoint(rows: list[MotRow]) -> list[MotRow]:
    """Swap two of the busiest track ids, but only for rows at or after the midpoint frame.

    Rows before the midpoint are left untouched, so the swap is a pure
    "identity changes part-way through the sequence" error -- exactly what IDF1
    and ID-switch counting are supposed to punish.
    """
    assert rows, "cannot perturb an empty prediction"
    frames = [r.frame for r in rows]
    midpoint = (min(frames) + max(frames)) // 2
    tail = [r for r in rows if r.frame >= midpoint] or rows
    a, b = _busiest_pair(tail)
    mapping = {a: b, b: a}
    return [
        replace(r, track_id=mapping[r.track_id])
        if r.frame >= midpoint and r.track_id in mapping
        else r
        for r in rows
    ]


def _gt_sequences(seqs: list[FixtureSeq]) -> list[FixtureSeq]:
    return [s for s in seqs if s.gt]


def _load_trackid3x3() -> list[FixtureSeq]:
    seqs = load_trackid3x3(fixture_root())
    if not seqs:
        pytest.skip("TrackID3x3 fixtures absent; run scripts/fetch_fixtures.py trackid3x3")
    return seqs


def _load_sportsmot() -> list[FixtureSeq]:
    seqs = load_sportsmot(fixture_root())
    if not seqs:
        pytest.skip("SportsMOT fixtures absent; manual download only (see docs/FIXTURES.md)")
    return seqs


# --------------------------------------------------------------------------- #
# TrackID3x3 Outdoor MOT -- the CI fixture (CC BY 4.0 GT text files, GitHub)
# --------------------------------------------------------------------------- #


def test_trackid3x3_oracle_metrics_are_perfect() -> None:
    """Metrics compared against themselves must be exactly 1.0, or they are broken."""
    for seq in _gt_sequences(_load_trackid3x3()):
        gt = _cap(seq).gt
        assert gt is not None
        assert idf1(gt, gt)["IDF1"] == 1.0
        assert hota(gt, gt)["HOTA"] == pytest.approx(1.0)


def test_trackid3x3_reference_tracker_produces_sane_numbers() -> None:
    """The reference IoU tracker on GT-derived detections: plausible, not reported."""
    for seq in _gt_sequences(_load_trackid3x3()):
        capped = _cap(seq)
        assert capped.gt is not None
        pred, fps = run_tracker(IouTracker(), capped.dets)
        assert fps > 0
        assert len({r.track_id for r in pred}) >= 1
        assert 0.0 < idf1(capped.gt, pred)["IDF1"] <= 1.0


def test_trackid3x3_perturbation_lowers_idf1_and_shows_a_switch() -> None:
    """Swapping two predicted ids from the midpoint on must cost IDF1 and show an IDSW.

    This is the negative control: a metric that returned 1.0 no matter what would
    pass the oracle test above, so this confirms it actually penalizes bad ids.
    """
    for seq in _gt_sequences(_load_trackid3x3()):
        capped = _cap(seq)
        assert capped.gt is not None
        pred, _ = run_tracker(IouTracker(), capped.dets)
        perturbed = _swap_two_ids_from_midpoint(pred)
        assert idf1(capped.gt, perturbed)["IDF1"] < 1.0
        assert id_switches(capped.gt, perturbed) >= 1


# --------------------------------------------------------------------------- #
# SportsMOT -- metrics-only tracker eval sanity check. CC BY-NC 4.0, never
# redistributed and never cached in CI. These tests never write frames.
# --------------------------------------------------------------------------- #


def test_sportsmot_oracle_metrics_are_perfect() -> None:
    for seq in _gt_sequences(_load_sportsmot()):
        gt = _cap(seq).gt
        assert gt is not None
        assert idf1(gt, gt)["IDF1"] == 1.0
        assert hota(gt, gt)["HOTA"] == pytest.approx(1.0)


def test_sportsmot_reference_tracker_produces_sane_numbers() -> None:
    for seq in _gt_sequences(_load_sportsmot()):
        capped = _cap(seq)
        assert capped.gt is not None
        pred, fps = run_tracker(IouTracker(iou_thr=REFERENCE_IOW_THR), capped.dets)
        assert fps > 0
        assert len({r.track_id for r in pred}) >= 1
        assert 0.0 < idf1(capped.gt, pred)["IDF1"] <= 1.0


# --------------------------------------------------------------------------- #
# MUVY -- tracker smoke / throughput fixture. CC BY 4.0, manually extracted.
# No accuracy assertions: MUVY has no track-ID ground truth (its boxes are
# auto-generated YOLO-World detections), so IDF1/HOTA are undefined here.
# --------------------------------------------------------------------------- #


def test_muvy_tracker_runs_without_track_ids() -> None:
    seqs = load_muvy(fixture_root())
    if not seqs:
        pytest.skip("MUVY fixtures absent; manual 7.8 GB download required (see docs/FIXTURES.md)")
    for seq in seqs:
        assert seq.gt is None, "MUVY ground truth is None (no track IDs)"
        capped = _cap(seq)
        assert capped.dets, "expected detections in the first frames"
        pred, fps = run_tracker(IouTracker(), capped.dets)
        assert fps > 0
        assert len({r.track_id for r in pred}) >= 1


def test_muvy_detections_are_framed_correctly() -> None:
    """Cheap structural check: MUVY detections must carry frames as FrameDets."""
    seqs = load_muvy(fixture_root())
    if not seqs:
        pytest.skip("MUVY fixtures absent; manual 7.8 GB download required (see docs/FIXTURES.md)")
    for seq in seqs:
        for frame_dets in _cap(seq).dets:
            assert isinstance(frame_dets, FrameDets)
            assert frame_dets.frame >= 0
