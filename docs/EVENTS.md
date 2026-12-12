# Event engine v0 (WAY-155)

Rule-based engine on tracker output (PRD §4.4), implemented in `src/streetball/events.py`
and unit-tested on **synthetic sequences only** (`tests/test_events.py`).

**No accuracy numbers are claimed.** The defaults are not tuned on any data. Real event
accuracy waits for WAY-50 footage and WAY-51 labels.

> Doc caveat: this file was written while `events.py` was being built in parallel. The
> `EventConfig` defaults, the exact JSONL field list and the CLI flags were not available to
> the doc author. They are marked *see source* below and must be filled in from
> `src/streetball/events.py` rather than guessed.

## Inputs

- Player MOT rows and ball MOT rows (`MotRow`, see `src/streetball/mot.py`: frame, track_id,
  x, y, w, h, conf; boxes are x/y/w/h pixels, y down).
- Ball: the highest-conf row per frame is used. A missing row means the ball is occluded.
- A fixed hoop box per video (pixels, y down; manual config for now).
- fps.

## Outputs

**Event log (JSONL)**, one event per line, sorted by frame. Event types: `shot_attempt`,
`make`, `miss`, `rebound`, `possession_change` (with a `cause`: `transfer`, `rebound`,
`made_basket`, `unresolved_shot`). Each line carries the frame and the player track id.
Exact field names and an example line: *see source* (`src/streetball/events.py`).

**Box-score CSV**, one row per `player_track_id` with FGA, FGM, REB.

## `EventConfig`

All defaults are untuned placeholders in pixels/frames and depend on resolution. Defaults: *see source*.

| Field | Meaning |
|---|---|
| `possession_margin_px` | Player box is grown by this much when testing whether it contains the ball centre |
| `possession_min_frames` | Consecutive observed frames with the same candidate needed to confirm a holder |
| `hoop_approach_margin_px` | Hoop box growth that defines the approach zone |
| `max_release_to_rim_frames` | Max frames from release to the free ball entering the approach zone |
| `max_occlusion_gap_frames` | Post-attempt ball dropout longer than this marks the shot occluded |
| `make_below_px` | Max distance below hoop.y2 where a sighting still counts as a make |
| `make_x_margin_px` | Horizontal margin around the hoop x-range for a make |
| `shot_resolve_timeout_frames` | A pending shot with no outcome after this many frames is unresolved |
| `rebound_window_frames` | After a miss, the first holder confirmed within this window gets the rebound |

## Rules

1. **Holder candidate.** The ball is observed and its centre is not inside the hoop box. The
   candidate is the player whose box, grown by `possession_margin_px`, contains the ball
   centre. Ties go to the nearest player box centre, then the lowest id. Otherwise the ball
   is free.
2. **Confirmation.** A holder is confirmed after `possession_min_frames` consecutive observed
   frames with the same candidate. Unobserved frames neither count nor break the streak. A
   different candidate or a free ball resets it. The event frame is the first frame of the
   streak.
3. **Possession changes.** The first holder ever emits no event. A new confirmed holder that
   differs from the current possessor, with no shot involved, gives `possession_change`
   cause `transfer`. This covers both steals and passes in v0.
4. **Release.** The release frame is the last frame the possessor was the candidate before
   the ball went free.
5. **Shot attempt.** A free ball's centre enters the approach zone (hoop grown by
   `hoop_approach_margin_px`) within `max_release_to_rim_frames` of a release. A
   `shot_attempt` is emitted for the releaser, stamped at the release frame. With no
   possessor there is no attempt.
6. **Resolution.**
   - A post-attempt ball dropout longer than `max_occlusion_gap_frames` marks the shot
     occluded, and an occluded shot gets no make or miss.
   - **Make**: the previous sighting was in the hoop box, or above the rim within hoop
     x-range, and the current sighting is below hoop.y2 (by at most `make_below_px`) within
     hoop x ± `make_x_margin_px`.
   - **Miss**: the ball leaves the approach zone, or a holder is confirmed while the shot is
     pending.
   - A shot that is occluded, has no outcome after `shot_resolve_timeout_frames`, or is still
     pending at the end of the video is **unresolved**. It has no make or miss, but still
     counts in FGA.
7. **After a resolution.**
   - After a miss, the first holder confirmed within `rebound_window_frames` gets `rebound`.
     If that holder is not the shooter, a `possession_change` cause `rebound` is also
     emitted.
   - After a make, a different next holder gives `possession_change` cause `made_basket`.
   - After an unresolved shot, a different next holder gives cause `unresolved_shot`, with no
     rebound.
8. **Order.** Events are sorted by frame.

## Box score

FGA = count of `shot_attempt`, FGM = count of `make`, REB = count of `rebound`, per
`player_track_id`. It is derived **only** from the event log. No points yet (2PT/3PT needs a
court model). Offensive/defensive rebounds are not split (needs a team split). Unresolved
shots make FGA ≥ FGM + misses.

## Known failure modes

- Passes are indistinguishable from steals, so `possession_change` over-counts until a team
  split exists.
- The fixed hoop box breaks if the camera moves.
- Image-space geometry: a ball passing in front of or behind the rim in 2D can look like a
  make (perspective).
- A ball that passes near the rim without being a shot (a lob or pass near the hoop) can be
  counted as an attempt.
- Long rim occlusion gives an unresolved shot. This is deliberate: no phantom makes, at the
  cost of missed FGM.
- Blocked shots that never reach the approach zone are not attempts.
- Tip-ins and putbacks with no clean release may be missed.
- Holder flicker in crowds near the rim can cause wrong rebound attribution.
- Dribble occlusion is tolerated; a ball missing for many frames delays confirmation.
- Tracker ID switches move stats between track IDs.
- The first possession emits no event.
- Free throws and timeouts are not modelled.
- Defaults are untuned placeholders in pixels and depend on resolution.

## Testing

`tests/test_events.py` covers synthetic scenarios:

- make;
- miss → rebound + possession_change;
- steal (transfer, no shot);
- rim occlusion with no phantom make, plus a short-gap control that does make;
- offensive rebound;
- holder flicker;
- JSONL round trip;
- box score equals event-log counts;
- the CLI.

### Fixture test: skipped

There is no `-m fixtures` event test, because none of the WAY-147 fixtures has event labels
(see [FIXTURES.md](FIXTURES.md)):

- TrackID3x3, SportsMOT and MUVY are tracks or detections only.
- E-BARD detection ([HF](https://huggingface.co/datasets/GabrieleGiudici/E-BARD-detection),
  retrieved 2026-12-12) is 1,800 frames sampled at 30 per game from 60 NBA 2024-25 games,
  with object boxes only: no events and no sequence or timestamp info. Caveat: the HF
  dataset viewer failed with `RowsPostProcessingError`, so the annotation fields were not
  inspected directly. This rests on the dataset card.
- BARD ([GitHub](https://github.com/GabrieleGiudic/BARD), CC BY 4.0, retrieved 2026-12-12)
  has per-clip play-by-play only (player jersey number, action, result, assisted,
  other_player, colour). It has no frame timestamps, boxes or track IDs, so it cannot be
  aligned to tracks.
- The other E-BARD sets ([repo](https://github.com/GabrieleGiudic/E-BARD): ObjectClassification,
  TeamAttribution, JerseyNumberRecognition) are not event-timestamp sets either.

Real event accuracy waits for WAY-50 footage and WAY-51 labels.
