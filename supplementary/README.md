# Supplementary public data (WAY-87)

**This is a supplement, not a replacement. It does not replace the 5–10 real filmed
games that M1 needs, and WAY-50 (the filming task) stays open.**

Sources were researched on 2026-12-10. Every source, its license and its verdict is in
[`manifest.json`](manifest.json).

## What is committed (and what isn't)

Only the manifest, this write-up and a test. No data rows were imported: the data is
large, and repo policy keeps footage out of git (`data/` and all `*.mp4`/`*.mov` files are
gitignored).

**Public pickup box scores or game logs: none were found.** Nothing in this directory
stands in for them.

## Best find: TrackID3x3 Outdoor

12 amateur outdoor 3x3 games (5 minutes each, university players), one fixed iPhone 13,
3840×2160, CC BY 4.0. Unknowns: the paper reports no fps and the annotation file format
is not documented.

- Repo: https://github.com/open-starlab/TrackID3x3
- Paper: https://arxiv.org/abs/2503.18282 (MMSports '25)
- DOI: https://doi.org/10.1145/3728423.3759400
- Data (Google Drive): https://drive.google.com/drive/folders/1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX

### Manual fetch

1. Open the Drive folder above in a browser and download the Outdoor files.
2. Put them in `data/supplementary/trackid3x3/` (gitignored).
3. The bundled `jersey-number-pipeline` is CC BY-NC 3.0 and is not covered by CC BY 4.0.

This is a manual download; no `gdown` dependency is added.

### Attribution (CC BY 4.0)

> TrackID3x3 dataset, licensed under CC BY 4.0
> (https://creativecommons.org/licenses/by/4.0/). See the paper
> https://arxiv.org/abs/2503.18282 (MMSports '25, DOI 10.1145/3728423.3759400) and
> https://github.com/open-starlab/TrackID3x3.

## Do not put these files in `data/raw/`

`streetball coverage` only scans `data/raw/`. Files placed there would inflate the M1
coverage numbers and contaminate the own-footage held-out eval. Keep supplementary data
in `data/supplementary/`. It is for train/dev only, never the held-out test set, and
`counts_toward_m1` is `false` for every entry.

## Other sources

APIDIS and SportsMOT are reference-only; DeepSportradar, NBA SportVU, Roboflow "basket
ball outdoor" and Wikimedia Commons were rejected. Reasons are in the manifest.

## Tracker fixtures (WAY-147)

TrackID3x3 Outdoor MOT GT, SportsMOT and MUVY are also wired in as local dev/CI
**fixtures** for the tracker/event-engine code path: TrackID3x3 via automatic
fetch, SportsMOT and MUVY by manual download only (non-redistributable / 7.8 GB).
They are harness sanity checks, not reported numbers — see
[`docs/FIXTURES.md`](../docs/FIXTURES.md). They do not produce the reported
IDF1/fps numbers in the README results table; those still require WAY-50 real
pickup footage, and WAY-51 stays blocked by WAY-50 for its reported numbers.
MUVY is the newest entry in the manifest (`muvy`, status `usable`,
`data/fixtures/muvy/`).
