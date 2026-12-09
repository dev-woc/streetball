# StreetBall — Product Requirements Document

Version: 0.1 — Draft
Date: December 2026
Status: For Review
Product Type: Local CV pipeline (not a hosted product, single-dev tool today)
Repo: `dev-woc/streetball` (`/run/media/jordan/WOC/code/streetball`)

## 1. Problem

Pickup basketball has no scorekeeper and no stats. Every "who's got next," "what was the
score," "did that count" argument exists because nobody is tracking makes, misses, rebounds,
or possessions — because tracking them by hand while also playing is impossible.

StreetBall turns a single phone video of a pickup game into a per-player box score, a shot
chart, and an annotated video — no scorekeeper, no wearables, no fixed camera rig. Point a
phone at the court, play, get real stats after.

## 2. Goals

1. Take ordinary phone footage (not broadcast-quality, not a fixed tripod necessarily) of a
   pickup game and produce an accurate per-player box score automatically.
2. Do it on consumer hardware — the dev target is a GTX 1060 6GB (Pascal), not a cloud GPU
   farm. If it runs on that, it runs on almost anything a hobbyist already owns.
3. Never claim a stat the pipeline can't actually support. Numbers in the README come only
   from the eval harness, never hand-typed — this stays true in every PRD claim too: no
   invented accuracy numbers, only the targets below until measured.

## 3. Non-Goals (Out of Scope — V1)

- Broadcast/professional game footage — this is pickup, no refs, no shot clock, no scoreboard
  overlay to read.
- Multi-camera synthesis — single phone video in, single annotated video out.
- Real-time/live inference — batch processing a recorded clip is the V1 target, not a live
  overlay while playing.
- Jersey-number or identity recognition across videos — player tracking IDs are per-video
  only (no "this is always Jordan" persistence across different games/clips in V1).
- Referee/foul detection — pickup has no refs; the E-BARD "referee" class is remapped to
  "player" (see `docs/DATA_SOURCES.md`), confirming fouls are explicitly not a V1 concern.

## 4. Pipeline / Functional Requirements

Five stages, each a hard dependency on the one before it:

**4.1 Detection**
- MUST detect players, the ball, and the hoop per frame, fine-tuned from a YOLO base
  (Ultralytics YOLO11, COCO-pretrained starting point; E-BARD basketball-domain data for
  fine-tuning).
- MUST treat the "referee" class as "player" (pickup has no refs — see `classes.py`).
- Target: Player mAP@0.5 ≥ 0.85 on held-out *own* footage (not E-BARD's val split, which
  leaks into its train split per `DATA_SOURCES.md` — our held-out games are our only
  trustworthy test set).
- Target: Ball recall ≥ 0.75 (the ball is small, fast, and frequently occluded — this is the
  hardest detection target in the pipeline).

**4.2 Tracking**
- MUST assign a stable per-video track ID to each player across frames (ByteTrack or
  DeepSORT) despite occlusion, camera motion, and players leaving/re-entering frame.
- MUST track the ball separately with a Kalman filter to handle fast motion and brief
  disappearance (behind a player, out of frame edge).
- Target: Tracking IDF1 ≥ 0.70, ID switches ≤ 1/min.

**4.3 Team Split**
- MUST assign each tracked player to one of two teams, without manual jersey-color input
  (pickup games mix random clothing, not uniforms) — likely jersey-color clustering or
  skins-vs-shirts heuristics, exact method TBD/open question (see §8).

**4.4 Event Engine**
- MUST detect shot attempts (ball trajectory toward hoop + release point) and classify each
  as make/miss.
- MUST attribute each shot attempt and rebound to the correct tracked player.
- MUST segment the game into possessions (which team/player has the ball, when possession
  changes via made basket, rebound, turnover-like loss of control).
- Target: shot attempt accuracy ≥ 90%, make/miss accuracy ≥ 85%, rebound attribution ≥ 75%.

**4.5 Output**
- MUST produce a per-player box score (points, rebounds, shot attempts/makes at minimum).
- MUST produce a shot chart (attempt locations, make/miss marked) per player or per team.
- MUST produce an annotated video (player boxes/IDs, ball track, shot events overlaid) for
  visual verification — this is also the primary debugging tool during development.

## 5. Non-Functional Requirements

| Category | Requirement |
|---|---|
| Hardware | Must run end-to-end on a GTX 1060 6GB (Pascal, sm_61). Torch pinned to the CUDA 12.6 wheel index because newer CUDA builds dropped Pascal kernels — any dependency bump must re-verify this. |
| Throughput | TBD — to be established on GTX 1060 as the baseline once M1+ is working; no cloud-GPU assumption. |
| Data handling | Raw footage stays local in `data/` (gitignored), never committed. Only consented demo clips get published. Splits are always by game, never by frame, to avoid leakage (the exact mistake flagged in E-BARD's own val/train overlap). |
| Licensing | Ultralytics is AGPL-3.0 — any shipped code/weights using it must stay AGPL-compatible. E-BARD data/models are CC BY 4.0, used for metrics/pretraining only, not redistributed as raw frames. |
| Code quality | `ruff` lint (E/F/I/UP/B), `mypy --strict` (with an explicit, documented exception for untyped Ultralytics imports), `pytest` with a `gpu` marker so CI can skip GPU-only tests. |

## 6. Milestones

- **M0 — Setup (current status).** Repo scaffold, dependency pinning solved (CUDA/Pascal
  issue), data sourcing and licensing documented, class mapping decided. Detection/baseline
  code exists (`baseline.py`, `classes.py`, `train.py`); tracking, team split, event engine,
  and output stages are not yet implemented.
- **M1 — Detection baseline measured.** Fine-tune on E-BARD, evaluate on our own held-out
  footage (not E-BARD's val split), hit or miss the mAP/ball-recall targets with real numbers
  in the README table.
- **M2 — Tracking.** ByteTrack/DeepSORT + ball Kalman filter wired to detection output,
  IDF1/ID-switch targets measured on our footage.
- **M3 — Team split + event engine.** Shot/make-miss/rebound/possession logic on top of
  tracked output.
- **M4 — Output.** Box score, shot chart, annotated video generation; first fully automatic
  phone-video-in to box-score-out run.

No dates attached yet — this is a side project with no committed ship date; milestones are
ordering, not a calendar.

## 7. Risks

| Risk | Impact | Notes |
|---|---|---|
| Ball detection/tracking fails under fast motion or heavy occlusion | High | The hardest sub-problem in the whole pipeline; ball recall target (0.75) is already set lower than player mAP (0.85) in acknowledgment of this. |
| Team-split heuristic doesn't generalize across games with ambiguous skins/shirts or similar-colored clothing | Medium | No fixed method chosen yet — open question. |
| E-BARD's frame-level train/val leakage gives a falsely rosy baseline number if ever mistakenly used as a test set | Medium | Already called out explicitly in `DATA_SOURCES.md`; PRD reinforces: own held-out games are the only valid test set. |
| Pascal (GTX 1060) GPU support erodes further as CUDA/Torch versions march forward | Medium | Already actively managed by pinning the cu126 wheel index; recheck on every dependency bump. |

## 8. Open Questions

1. Team-split method: jersey-color clustering vs. a learned embedding vs. manual-assist
   fallback when colors are too similar — not decided.
2. Possession-change detection: what signal set (ball-handler proximity + velocity? explicit
   rebound/turnover events only?) marks a possession change reliably enough for box-score
   accuracy — not decided.
3. Throughput target: once M1+ exists, what's an acceptable end-to-end processing time per
   minute of footage on a GTX 1060 — not yet benchmarked, so not yet a hard requirement.
4. Multi-game player identity (recognizing "this is the same person" across different pickup
   sessions) is explicitly out of scope for V1 — worth flagging as a possible V2 if the core
   pipeline works, but not assumed here.
