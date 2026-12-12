# Tracker fixtures (WAY-147)

> **These fixtures let CI exercise the tracker/event-engine code path and
> sanity-check the IDF1/HOTA/fps tooling now. They do NOT produce the real
> reported IDF1/fps numbers for the README results table — those still require
> WAY-50 real pickup footage. WAY-51 stays blocked by WAY-50 for its reported
> numbers.**

WAY-147 wires public datasets in as local dev/CI fixtures so the tracker and
event-engine code path can be integration-tested **before** real footage exists.
Everything here is a harness fixture: a way to prove the code runs, the metrics
are computed correctly, and the plumbing is wired. None of it substitutes for
WAY-50, and none of it is a result.

## What "reference tracker" means

`streetball.tracking.IouTracker` is a deliberately simple IoU-matching **reference
implementation used by this harness**. It is **not** the WAY-51 tracker. WAY-51 is
the real ByteTrack/DeepSORT-class tracker that will produce the reported numbers.
Any IDF1/HOTA/fps value you see from these fixtures says something about the
harness, not about StreetBall's tracking quality.

`streetball.tracking.dets_from_gt` strips IDs off ground truth to make
"detections". Real detections never have ground-truth boxes, so the numbers from
those runs are an upper-bound sanity check by construction.

## Layout

Fixture root is `$STREETBALL_FIXTURES`, defaulting to `data/fixtures` (gitignored).
Nothing under it is ever committed.

```
data/fixtures/
  trackid3x3/
    FETCH.json                  # url, sha256, bytes, retrieved per file
    Outdoor/MOT/IMG_0104.txt    # 12 files: IMG_0104.txt .. IMG_0115.txt
  sportsmot/                    # manual download, MOT17 layout
    <seq>/seqinfo.ini
    <seq>/gt/gt.txt
  muvy/                         # manual download, basketball folders only
    <clip>/detections_info.txt
```

Every loader returns `[]` when its directory is missing, so all fixture tests
skip cleanly on a machine (or in CI) that has not fetched that dataset.

Upstream TrackID3x3 GT contains rows that break a naive oracle check —
non-positive-area boxes and duplicate `(frame, id)` rows — so the metrics
sanitize their input before scoring. `streetball.mot.sanitize_mot` drops rows
with any non-finite field, rows with `w <= 0` or `h <= 0`, and repeat
`(frame, track_id)` pairs (first row wins), logging how many it dropped;
`streetball.track_metrics.idf1` / `hota` / `id_switches` all call it on `gt`
and `pred` on entry, so `idf1(gt, gt)` is `1.0` on such a row set. `read_mot`
itself still filters nothing — sanitization happens in the metrics, not the
loader. The oracle assertions in `tests/test_fixtures_integration.py` therefore
hold, but they only run where the fixture data is present (`pytest -m fixtures`).

## Dataset roles

| Dataset | Role | Track IDs? | Why |
|---|---|---|---|
| TrackID3x3 Outdoor MOT GT | **primary CI fixture**; IDF1/HOTA oracle + reference-tracker check | yes | Small text files, CC BY 4.0, hosted on GitHub raw so CI can fetch them |
| SportsMOT basketball | metrics-only tracker eval sanity check | yes | CC BY-NC 4.0, **not redistributable** — manual download, never cached in CI |
| MUVY basketball | tracker smoke/throughput test | **no** | Phone-shot style, but detections are auto YOLO-World with no IDs → no accuracy number possible |
| E-BARD | detection baseline only | n/a | Single broadcast frames, not MOT sequences — no frame axis to track over, so it is not in the tracker harness |

Every row's source URL and license are in
[`docs/DATA_SOURCES.md`](DATA_SOURCES.md) and in [Licenses](#licenses-verified-2026-12-12)
below; all were retrieved 2026-12-12.

## Fetch

Automatic (the only automated download):

```bash
python3 scripts/fetch_fixtures.py trackid3x3                 # all 12 files
python3 scripts/fetch_fixtures.py trackid3x3 --files IMG_0104.txt   # what CI does
python3 scripts/fetch_fixtures.py trackid3x3 --root data/fixtures
```

It pulls `https://raw.githubusercontent.com/open-starlab/TrackID3x3/main/ground_truth/Outdoor/MOT/<name>`
into `<root>/trackid3x3/Outdoor/MOT/`, writes `<root>/trackid3x3/FETCH.json`
(url, sha256, bytes, retrieved UTC date per file), skips files that already
exist, and fails loudly on HTTP errors. Stdlib `urllib.request` + `hashlib` only —
no new dependencies. It never executes anything it downloads and writes only
under the chosen root.

Manual:

```bash
python3 scripts/fetch_fixtures.py sportsmot    # prints instructions + license, checks layout
python3 scripts/fetch_fixtures.py muvy         # same, plus how to verify the zip
python3 scripts/fetch_fixtures.py muvy --zip /path/to/MUVY_v01.zip
```

- **SportsMOT** requires accepting the competition terms on
  [CodaLab](https://codalab.lisn.upsaclay.fr/competitions/12424#participate) and
  forbids redistribution, so it can never be automated or cached in CI. Put the
  basketball sequences under `data/fixtures/sportsmot/` in MOT17 layout.
- **MUVY** is one 7.8 GB zip (`MUVY_v01.zip`, md5
  `607051346013728c1e14dcdd94f319c1`). Download it manually from
  [Zenodo](https://zenodo.org/records/13883315), verify the md5 with `--zip`,
  then extract **only** the basketball folders into `data/fixtures/muvy/`.

## Run

```bash
pytest -m fixtures                     # the integration tests (skip if data absent)
python3 scripts/eval_fixtures.py       # metrics table + results/fixtures/<dataset>.json
```

`scripts/eval_fixtures.py` loads every fixture present, runs
`evaluate(seq, IouTracker)`, and additionally runs an oracle sanity check per
ground-truth sequence: `idf1(gt, gt)` and `hota(gt, gt)` must both equal `1.0`,
otherwise the metrics are wrong and the script exits non-zero. It writes
`results/fixtures/<dataset>.json` containing the metrics, a `note` saying these
are harness sanity-check numbers from a reference IoU tracker on GT-derived
detections (not StreetBall's reported IDF1/fps), plus the source URL and run
date. **No such JSON is committed** — there is no data in the repo to produce
one, and the script writes a `.gitignore` (`*`) into `results/fixtures/` so the
output can't be committed by accident even if someone runs it in a real
checkout.

## What the tests cover

`tests/test_fixtures_integration.py`, all marked `@pytest.mark.fixtures` and
skipping via `pytest.skip(...)` when their loader returns `[]`:

- **TrackID3x3** — oracle (`idf1(gt, gt)["IDF1"] == 1.0`, `hota(gt, gt)["HOTA"] ≈ 1.0`);
  reference tracker on `dets_from_gt(gt)` gives `0 < IDF1 ≤ 1`, `fps > 0`,
  `n_tracks ≥ 1`; and a negative control that swaps two track ids from the
  midpoint frame onward and asserts `IDF1 < 1.0` and `id_switches ≥ 1`, so a
  metric that always returned 1.0 could not pass. Work is capped to the first
  ~600 frames per sequence to keep CI fast.
- **SportsMOT** — the same oracle and reference-tracker checks. Metrics only;
  frames are never written.
- **MUVY** — `gt is None`; asserts the tracker runs, `fps > 0`, `n_tracks ≥ 1`.
  No accuracy assertions: MUVY has no track-ID ground truth (YOLO-World auto
  detections).
- **E-BARD** — no tracker test. It is single broadcast frames, not MOT
  sequences, so it does not fit tracker testing and stays the detection baseline
  only.
- **Event engine** — synthetic tests only. The engine now exists
  (`src/streetball/events.py`) and is tested on synthetic sequences in
  `tests/test_events.py`. A fixture-based event test is still skipped because no
  fixture has timestamped, track-aligned event labels. See [EVENTS.md](EVENTS.md).
  - TrackID3x3, SportsMOT, MUVY: tracks or detections only, no events.
  - E-BARD detection: boxes on isolated frames, no events or timestamps.
  - BARD: per-clip play-by-play only, no frame timestamps, boxes or track IDs.

## CI

`.github/workflows/ci.yml` caches `data/fixtures/trackid3x3` under key
`trackid3x3-gt-v1` and then runs
`uv run python scripts/fetch_fixtures.py trackid3x3 --files IMG_0104.txt` before
`uv run pytest -m "not gpu"`. The TrackID3x3 fixture tests therefore run in CI;
SportsMOT and MUVY tests skip there (their data can't be cached or
redistributed).

## Licenses (verified 2026-12-12)

Every fixture dataset is gitignored even where redistribution is permitted. Source
rows with URLs and retrieved dates are in
[`docs/DATA_SOURCES.md`](DATA_SOURCES.md); the verifications:

- **TrackID3x3** — repo README: "Unless otherwise stated, all videos,
  annotations and intermediate files provided via the Google Drive link above are
  licensed under the Creative Commons Attribution 4.0 International License (CC
  BY 4.0)." Code outside `BoT-SORT/`, `CAMELTrack/` and
  `jersey-number-pipeline/` is Apache 2.0; BoT-SORT is MIT; CAMELTrack is Apache
  2.0; `jersey-number-pipeline` is CC BY-NC 3.0 (non-commercial) and we do not
  use it. The Google Drive top level
  (<https://drive.google.com/drive/folders/1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX>)
  shows only `color_histograms`, `output` and `videos` — no LICENSE file, no
  per-file license text — so the per-file Drive license could not be confirmed
  beyond the README clause. **We fetch nothing from Drive**: only
  `ground_truth/Outdoor/MOT/*.txt` from the GitHub repo, which the README's
  Apache-2.0 / CC BY 4.0 statements cover. Both permit redistribution with
  attribution; we keep it gitignored anyway. GT format: 9 comma-separated
  columns, e.g. `1,1,2033.10,1363.50,137.70,391.50,1.00,-1,-1`; 12 files,
  IMG_0104–IMG_0115; fps is not reported. Sources:
  <https://github.com/open-starlab/TrackID3x3> and
  <https://raw.githubusercontent.com/open-starlab/TrackID3x3/main/ground_truth/Outdoor/MOT/IMG_0104.txt>
  (paper: <https://arxiv.org/abs/2503.18282>), retrieved 2026-12-12.
- **SportsMOT** — README: "SportsMOT is licensed under a Creative Commons
  Attribution-NonCommercial 4.0 International License." and "You agree not to
  distribute the SportsMOT dataset without prior written permission." Usable only
  by accepting the competition terms at
  <https://codalab.lisn.upsaclay.fr/competitions/12424#participate>. Hugging Face
  card: license `cc-by-nc-4.0`, 36.5 GB, splits 45/45/150, MOT Challenge 17
  layout, `splits_txt/basketball.txt`; basketball is 720p 25 fps broadcast
  footage (NCAA, Olympic, pro). Sources:
  <https://github.com/MCG-NJU/SportsMOT> and
  <https://huggingface.co/datasets/MCG-NJU/SportsMOT>, retrieved 2026-12-12.
- **MUVY** — "MUVY: A multi-view user-generated sports video dataset" (Pessoa,
  Alencar, de Freitas, *Data in Brief*, 2026). Zenodo record license: "Creative
  Commons Attribution 4.0 International", version 1.0.0, published 2024-10-03;
  `MUVY_v01.zip` 7.8 GB, md5 `607051346013728c1e14dcdd94f319c1`, DOI
  10.5281/zenodo.13883315 (<https://zenodo.org/records/13883315>). The article is
  CC BY 4.0; it says source videos are YouTube Creative Commons videos and that
  use and redistribution "should be interpreted in accordance with the applicable
  Creative Commons license terms and YouTube's Terms of Service"
  (<https://pmc.ncbi.nlm.nih.gov/articles/PMC13333307/>). Basketball slice: 5
  events, 13 videos, 14,105 frames, 0:07:53; handheld phones, multiple
  viewpoints, mostly 30 fps (some 25), mostly 1280×720 or 640×360, views not
  synchronized. Annotations are auto-generated YOLO-World/L detections (conf
  0.005, NMS 0.45) visually checked by the authors, with **no track IDs**. The
  exact basketball folder name inside the zip is unverified — the Zenodo zip
  preview fails with "Too many files inside the ZIP file". Builder scripts:
  <https://github.com/swperfi-project/muvy-dataset-scripts> (no license file in
  that repo; we don't use its code). Retrieved 2026-12-12.
- **E-BARD** — CC BY 4.0 annotations on NBA broadcast frames
  (<https://huggingface.co/datasets/GabrieleGiudici/E-BARD-detection>, retrieved
  2026-12-12), already documented in [`docs/DATA_SOURCES.md`](DATA_SOURCES.md).
  Frames, not sequences, so it is skipped for tracker testing and stays the
  detection baseline.

## Tracker (WAY-154)

The WAY-154 `ByteTracker` is documented in [`docs/TRACKER.md`](TRACKER.md).
`IouTracker` remains the reference baseline: `tests/test_tracker_fixtures.py` compares
`ByteTracker` against it on TrackID3x3, and `scripts/eval_tracker_fixtures.py` writes the
dev-only comparison to `results/dev/tracker_fixtures.json` (labelled
`DEV FIXTURE (TrackID3x3, GT-derived dets)`, never a reported result).

## Related

- [`docs/DATA_SOURCES.md`](DATA_SOURCES.md) — every source, license and use.
- [`supplementary/README.md`](../supplementary/README.md) — the WAY-87 data survey.
- [`README.md`](../README.md) — results table (still blocked on WAY-50 for the
  tracking rows) and pipeline status.
