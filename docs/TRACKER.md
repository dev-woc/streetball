# Tracker (WAY-154)

`streetball.tracker` holds two trackers, both satisfying `streetball.tracking.Tracker`
(`update(FrameDets) -> list[MotRow]`):

- `ByteTracker` — players, a ByteTrack-style two-stage tracker.
- `BallKalmanTracker` — the ball, a single-target Kalman filter.

`IouTracker` (`streetball.tracking`) remains the reference baseline; `ByteTracker` is
compared against it (see [`FIXTURES.md`](FIXTURES.md)).

## Design

### Players: ByteTracker

- **Two-stage association.** Detections with `score >= high_thresh` are matched to the
  predicted tracks first, using cost `1 - IoU * score` (`fuse_score`) and the
  `match_thresh` limit. Tracks left unmatched are then matched to the *low* detections
  (`low_thresh <= score < high_thresh`) using plain `1 - IoU` and `second_match_thresh`.
  Unconfirmed (just born) tracks are matched against the remaining high detections with
  `unconfirmed_match_thresh`. Assignment is Hungarian, via
  `streetball.track_metrics.linear_sum_assignment`, with threshold gating on the cost.
- **Kalman filter.** 8-dim constant-velocity state `[cx, cy, a, h, vx, vy, va, vh]`
  (centre, aspect ratio, height and their velocities). Noise follows ByteTrack: position
  std weight 1/20 and velocity std weight 1/160, scaled by box height.
- **Birth and death.** An unmatched high detection with `score >= new_track_thresh`
  starts a track. Tracks born after the first `update()` are only *output* from their
  second match (`min_hits = 2`), which suppresses one-frame false positives. A track that
  goes unmatched becomes lost and is kept for
  `max_time_lost = int(frame_rate / 30 * track_buffer)` frames; if it matches again it is
  re-activated with the **same id**. Duplicate tracks (IoU-distance below
  `1 - duplicate_iou`) are removed. Ids start at 1.
- **Inclusive low threshold (deviation).** Original ByteTrack uses a strict `score > 0.1`
  for the low set. Here it is inclusive (`score >= low_thresh`) because TrackID3x3
  ground truth contains rows with confidence exactly 0.10, which strict comparison would
  discard.
- **Output boxes.** Output rows carry the *matched detection box* and its score, not the
  Kalman-smoothed box.

### Ball: BallKalmanTracker

A 4-state constant-velocity filter `[cx, cy, vx, vy]`. Each frame a
detection (`>= min_score`) inside the Mahalanobis gate (`gate_chi2`, chi² 95 %, 2 dof,
on `(cx, cy)`) is taken as the measurement; detections outside the gate are ignored. With no measurement the filter predicts
through up to `max_gap` frames (rows have `conf = 0.0` and the last measured `w`/`h`),
then drops the track. At most one row per frame, always with `id = ball_id`.

## Parameters

`ByteTrackConfig`:

| Field | Default | Meaning |
|---|---|---|
| `high_thresh` | 0.5 | score >= this is a stage-1 detection |
| `low_thresh` | 0.1 | low <= score < high is a stage-2 detection (inclusive) |
| `new_track_thresh` | 0.6 | unmatched high detection at/above this starts a track |
| `match_thresh` | 0.8 | stage-1 max cost, cost = 1 - IoU*score |
| `second_match_thresh` | 0.5 | stage-2 max cost, 1 - IoU |
| `unconfirmed_match_thresh` | 0.7 | max cost for unconfirmed tracks |
| `track_buffer` | 30 | lost-track lifetime at 30 fps |
| `frame_rate` | 30.0 | `max_time_lost = int(frame_rate/30*track_buffer)` |
| `min_hits` | 2 | tracks born after the first update are output from their 2nd match |
| `fuse_score` | True | multiply IoU by detection score in stage 1 |
| `duplicate_iou` | 0.85 | duplicate-track removal threshold |

`BallKalmanConfig`:

| Field | Default | Meaning |
|---|---|---|
| `max_gap` | 10 | predict through <= this many missing frames, then drop |
| `gate_chi2` | 5.9915 | Mahalanobis² gate on (cx, cy) |
| `min_score` | 0.1 | minimum detection score |
| `accel_std` | 10.0 | process noise, px/frame² |
| `meas_std` | 3.0 | measurement noise, px |
| `init_vel_std` | 50.0 | initial velocity std, px/frame |
| `ball_id` | 1 | id written for the ball |

## CLI

```bash
# players (optionally the ball too)
streetball track --dets dets.txt --out tracks.txt \
    [--ball-dets ball.txt --ball-out ball_tracks.txt] \
    [--frame-rate 30] [--track-buffer 30] [--high-thresh 0.5] \
    [--low-thresh 0.1] [--new-track-thresh 0.6] [--max-gap 10]

# score tracker output against ground truth; prints JSON
streetball track-eval --gt gt.txt --pred tracks.txt [--fps FLOAT] \
    [--label "..."]
```

`--ball-dets` and `--ball-out` must be given together. `track` prints a JSON summary
(frames, n_tracks, tracker throughput fps, output paths). Detection files are MOT text;
every row may use id `-1`. `track-eval` never estimates fps: without `--fps` the
per-minute fields are `null`. Its default label is
`UNLABELLED - not a reported result`.

## Rerunning the fixture comparison

```bash
python scripts/fetch_fixtures.py trackid3x3
pytest -m fixtures tests/test_tracker_fixtures.py
python scripts/eval_tracker_fixtures.py     # writes results/dev/tracker_fixtures.json
```

The test asserts that `ByteTracker()` beats `IouTracker()` on IDF1 for every TrackID3x3
sequence (unless the reference is already a perfect 1.0, which cannot be beaten, in
which case ByteTracker must also reach 1.0).

## Status of the numbers

Every fixture number is labelled `DEV FIXTURE (TrackID3x3, GT-derived dets)` and lives
only in [`results/dev/tracker_fixtures.json`](../results/dev/tracker_fixtures.json). The
detections are derived from ground truth, so these are not reported results. The README
tracking rows stay blocked on WAY-50 (real footage) / WAY-51. This document contains no
numbers on purpose.

## Credits

ByteTrack — Yifu Zhang et al., MIT License, Copyright (c) 2021 Yifu Zhang.

- <https://github.com/ifzhang/ByteTrack>
- <https://raw.githubusercontent.com/ifzhang/ByteTrack/main/LICENSE>
- <https://raw.githubusercontent.com/ifzhang/ByteTrack/main/yolox/tracker/byte_tracker.py>
- <https://raw.githubusercontent.com/ifzhang/ByteTrack/main/yolox/tracker/matching.py>
- <https://raw.githubusercontent.com/ifzhang/ByteTrack/main/yolox/tracker/kalman_filter.py>

TrackID3x3: <https://github.com/open-starlab/TrackID3x3>.
