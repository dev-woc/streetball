# M1 Filming Checklist

Status: **not started** — no footage has been shot yet. This doc and the
`streetball ingest` / `streetball coverage` commands are the tooling side of
M1; the filming itself is on Jordan, with a phone, at an actual court.

Run `uv run streetball coverage` any time to see real progress against the
spec below — it reports zero/not-started honestly until files actually land
in `data/raw/`, it never fabricates numbers.

## Target (per PRD)

- 5 to 10 full games.
- 2+ hours of footage total.
- At least 2 different courts.
- Both day and evening light represented.
- Fixed, elevated camera for every clip (tripod/mount — not handheld).
- 60fps where the phone supports it; 30fps is the floor.

## Per-session setup

1. **Position**: baseline or high on the fence/backstop. Hoop and most of the
   half court must stay in frame for the whole clip — don't pan, don't zoom.
2. **Mount**: tripod, fence clamp, or equivalent. Handheld footage fails the
   "fixed camera" requirement even if everything else about it is fine —
   don't bother ingesting handheld clips, they won't pass detection/tracking
   later anyway (camera motion is explicitly called out as a tracking risk
   in the PRD).
3. **Camera settings**: 1080p minimum, 60fps if the phone's camera app
   supports it at that resolution without dropping frames, 30fps otherwise.
   Record MP4 (iOS Camera will give you MOV — both are fine, `ingest`
   accepts either).
4. **Record full games**, not highlight clips — the event engine needs
   continuous possessions, not cut-up clips.
5. **Log metadata while you're there** (you will not remember this later):
   court name/location, day or evening, who's playing if relevant for your
   own notes. The sidecar step below is where this gets written down.

## After each session

1. Copy clips off the phone.
2. Ingest them:
   ```bash
   uv run streetball ingest /path/to/phone/DCIM/*.MOV --dest data/raw
   ```
   This validates container (MP4/MOV), resolution (>=1080p short side), and
   fps (~30 or ~60) with a real probe of the file — it will reject and tell
   you why if a clip doesn't qualify (e.g. your phone auto-dropped to 24fps
   in low light).

   Phones reuse file names (`IMG_0001.MOV`) across days. If a clip with the
   same name but different content is already in `data/raw/`, ingest rejects
   it instead of overwriting the earlier game — rename it (e.g.
   `2026-12-12_court_b_IMG_0001.MOV`) and re-run. Re-ingesting the identical
   file is a harmless no-op.
3. Fill in the sidecar it writes next to each accepted file,
   `data/raw/<name>.ext.meta.json`:
   ```json
   {
     "game_id": "2026-12-09_court_a_evening",
     "court": "court_a",
     "session": "evening",
     "fixed_camera": true,
     "camera_position": "baseline",
     "notes": ""
   }
   ```
   `court` and `session` are required for the coverage report to count a
   game toward the "2+ courts" / "day and evening" targets — a probe can't
   see lighting conditions or GPS, so this is manual, on purpose.
4. Check coverage:
   ```bash
   uv run streetball coverage
   ```
   It reports total games, total hours, distinct courts, day/evening mix,
   and which clips are still missing sidecar metadata, against the targets
   above. Exit code is non-zero until every target is met.
   Files under `data/raw/` that OpenCV can't open (truncated copy, corrupt
   upload) are listed under `unreadable` and are never counted.

## Notes

- `data/` is gitignored end to end — raw footage and its sidecars never get
  committed. Only consented demo clips go in `demo/` and get published.
- Nothing here estimates footage coverage; every number `coverage` prints
  came from probing an actual file that exists on disk right now.

## Supplementary public data (WAY-87)

TrackID3x3 Outdoor (CC BY 4.0) is a stopgap that lives in `data/supplementary/`. It is not
counted by `streetball coverage` and does not replace the filming. See
[`supplementary/README.md`](../supplementary/README.md).
