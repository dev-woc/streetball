# Data sources

Every external dataset or model used for training or evaluation, with its license.
Raw files live under `data/external/` and `weights/` (both gitignored); tracker
fixtures live under `data/fixtures/` (also gitignored).

| Source | What | License | Redistribution terms | Used for | Public repo? |
|---|---|---|---|---|---|
| [E-BARD detection](https://huggingface.co/datasets/GabrieleGiudici/E-BARD-detection) | 1,800 NBA broadcast frames, 60 games; basketball / hoop / player / referee boxes | CC BY 4.0 (annotations); frames are NBA broadcast footage | Annotations redistributable with attribution; source frames belong to the NBA | Pretraining and reference eval (detection domain fixture) | Metrics only. No frames. |
| [E-BARD models](https://huggingface.co/GabrieleGiudici/E-BARD-detection-models) | YOLOv8n fine-tuned on E-BARD (`BODD_yolov8n_0001.pt`, sha256 `dfe3534d…d641`, verified) | CC BY 4.0 | Redistributable with attribution | Domain-specific baseline | Metrics only. |
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | COCO-pretrained `yolo11n.pt`, `yolo11s.pt` | AGPL-3.0 | AGPL-3.0 | Generic baseline, fine-tune starting point | Code dependency |
| [TrackID3x3 Outdoor](https://github.com/open-starlab/TrackID3x3) | 12 amateur outdoor 3x3 games, fixed iPhone 13, 3840×2160 ([paper](https://arxiv.org/abs/2503.18282), DOI 10.1145/3728423.3759400) | CC BY 4.0 (dataset, unless otherwise stated); repo code Apache 2.0 | CC BY 4.0 / Apache-2.0 permit redistribution with attribution; we still keep it gitignored | Supplementary train/dev (never the held-out test set) **and** the Outdoor MOT ground-truth text files are now also the tracker **CI fixture** (WAY-147, sanity check only) | Metrics only. No frames. |
| [SportsMOT](https://github.com/MCG-NJU/SportsMOT) | Basketball subset of 67,635 frames, 720p, 25 fps, broadcast footage (NCAA, Olympic, pro); only 30 of 80 clips ship with GT | CC BY-NC 4.0 | **No redistribution without prior written permission.** Non-commercial; access requires accepting the competition terms on [CodaLab](https://codalab.lisn.upsaclay.fr/competitions/12424#participate) | Metrics-only tracker eval sanity check (domain fixture) — never a reported number | Metrics only. No frames. Never committed or cached in CI. |
| [MUVY](https://zenodo.org/records/13883315) | "MUVY: A multi-view user-generated sports video dataset" (Pessoa, Alencar, de Freitas, *Data in Brief*, 2026). Basketball slice: 5 events, 13 videos, 14,105 frames, 0:07:53, handheld phones, mostly 30 fps, mostly 1280×720 or 640×360, unsynchronized views | CC BY 4.0 (Zenodo record version 1.0.0, published 2024-10-03; DOI 10.5281/zenodo.13883315) | CC BY 4.0 permits redistribution with attribution; source clips are YouTube Creative Commons videos, so use/redistribution "should be interpreted in accordance with the applicable Creative Commons license terms and YouTube's Terms of Service" ([article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13333307/)) | Tracker smoke/throughput fixture (phone-shot style) | Metrics only. No frames. Never committed. |

Attribution: E-BARD by Gabriele Giudici, *E-BARD: A Multi-Task Extension of the Basketball
Action Recognition Dataset for Player Detection, Team Attribution and Jersey Number Recognition*.

## Tracker fixtures (WAY-147)

WAY-147 wires public datasets in as **local dev/CI fixtures** so the tracker and
event-engine code path can be integration-tested before real footage (WAY-50)
exists. Fetch, run and layout are documented in [`docs/FIXTURES.md`](FIXTURES.md).

**No fixture metrics are committed and none are reported.** No coding-phase run
against real data has happened (no network here, `data/` is empty), so this doc
records no IDF1/HOTA/fps numbers. `scripts/eval_fixtures.py` is how the numbers
get produced; it runs a *reference* IoU tracker on ground-truth-derived
detections, which is a harness sanity check of the IDF1/HOTA/fps tooling, not
StreetBall's tracker and not the README's reported numbers. Those still require
WAY-50 real pickup footage; WAY-51 stays blocked by WAY-50 for its reported
numbers.

| Dataset | Local path | Fetch method | Retrieved | Role |
|---|---|---|---|---|
| TrackID3x3 Outdoor MOT GT | `data/fixtures/trackid3x3/Outdoor/MOT/IMG_0104.txt`…`IMG_0115.txt` | Automatic: `python3 scripts/fetch_fixtures.py trackid3x3` (12 files, from [GitHub raw](https://raw.githubusercontent.com/open-starlab/TrackID3x3/main/ground_truth/Outdoor/MOT/IMG_0104.txt), repo [open-starlab/TrackID3x3](https://github.com/open-starlab/TrackID3x3)). CI fetches only `IMG_0104.txt` and caches it. Writes `data/fixtures/trackid3x3/FETCH.json` (url, sha256, bytes, retrieved). | 2026-12-12 | Domain fixture + oracle/sanity check. Has real per-player track IDs, so it is the IDF1/HOTA fixture. |
| SportsMOT basketball | `data/fixtures/sportsmot/**/seqinfo.ini` + `gt/gt.txt` | **Manual only.** Accept the terms at [CodaLab](https://codalab.lisn.upsaclay.fr/competitions/12424#participate), download, place under the local path. `scripts/fetch_fixtures.py sportsmot` prints these instructions and the license. | 2026-12-12 | Metrics-only tracker eval sanity check. Never redistributed, never cached in CI; tests skip in CI. |
| MUVY basketball | `data/fixtures/muvy/**/detections_info.txt` | **Manual only.** Download `MUVY_v01.zip` (7.8 GB, md5 `607051346013728c1e14dcdd94f319c1`) from [Zenodo](https://zenodo.org/records/13883315), verify with `scripts/fetch_fixtures.py muvy --zip …`, then extract only the basketball folders. | 2026-12-12 | Tracker smoke/throughput fixture. Its boxes are auto-generated YOLO-World detections with **no track IDs**, so it is not an IDF1 fixture. |

Notes:

- **E-BARD is not part of the tracker fixture harness.** Its rows are single
  broadcast frames, not MOT sequences, so there is no frame axis to track over.
  It stays the detection baseline only.
- **TrackID3x3 licensing, verified 2026-12-12.** The repo README states:
  "Unless otherwise stated, all videos, annotations and intermediate files
  provided via the Google Drive link above are licensed under the Creative
  Commons Attribution 4.0 International License (CC BY 4.0)." Code outside
  `BoT-SORT/`, `CAMELTrack/` and `jersey-number-pipeline/` is Apache 2.0;
  BoT-SORT is MIT, CAMELTrack is Apache 2.0, and `jersey-number-pipeline` is
  CC BY-NC 3.0 (non-commercial) — **we do not use it**. The Google Drive top
  level ([folder link](https://drive.google.com/drive/folders/1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX))
  shows only `color_histograms`, `output` and `videos`, with no LICENSE file and
  no per-file license text, so the per-file Drive license could not be confirmed
  beyond the README clause. We therefore pull **nothing** from Drive; the fixture
  fetches only `ground_truth/Outdoor/MOT/*.txt` from the GitHub repo, which the
  README's Apache-2.0 / CC BY 4.0 statements cover. GT format: 9 comma-separated
  columns, e.g. `1,1,2033.10,1363.50,137.70,391.50,1.00,-1,-1`; 12 files,
  IMG_0104–IMG_0115; fps is not reported. Sources:
  <https://github.com/open-starlab/TrackID3x3> and
  <https://raw.githubusercontent.com/open-starlab/TrackID3x3/main/ground_truth/Outdoor/MOT/IMG_0104.txt>,
  retrieved 2026-12-12.
- **SportsMOT licensing, verified 2026-12-12.** The upstream README states
  "SportsMOT is licensed under a Creative Commons Attribution-NonCommercial 4.0
  International License." and "You agree not to distribute the SportsMOT dataset
  without prior written permission." The Hugging Face card lists license
  `cc-by-nc-4.0`, 36.5 GB, splits train 45 / val 45 / test 150, MOT Challenge 17
  layout with `splits_txt/basketball.txt`. Sources:
  <https://github.com/MCG-NJU/SportsMOT> and
  <https://huggingface.co/datasets/MCG-NJU/SportsMOT>, retrieved 2026-12-12.
- **MUVY licensing, verified 2026-12-12.** Zenodo record license: "Creative
  Commons Attribution 4.0 International", version 1.0.0, published 2024-10-03.
  The article is CC BY 4.0 and states the source videos are YouTube Creative
  Commons videos. Sources:
  <https://zenodo.org/records/13883315> and
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC13333307/>, retrieved 2026-12-12.
  The basketball annotations are YOLO-World/L auto detections (conf 0.005, NMS
  0.45) visually checked by the authors, with **no track IDs**. The exact
  basketball folder name inside the zip is unverified (the Zenodo preview fails
  with "Too many files inside the ZIP file"). Builder scripts live at
  <https://github.com/swperfi-project/muvy-dataset-scripts> (no license file in
  that repo; we don't use its code).
- **Licenses verified 2026-12-12** for the tracker fixtures above; the E-BARD,
  Ultralytics and TrackID3x3 rows were first researched 2026-12-10.

## Notes

- **E-BARD splits by frame, not by game.** All 59 games in `yolo/val` also appear in
  `yolo/train`, so the E-BARD model's score on that split is optimistic. Never use E-BARD
  as our test set; our held-out games are our own footage.
- E-BARD's `data.yaml` swaps folders (`val: test/images`, `test: val/images`). Its model
  picked checkpoints on the `test` folder, so `val` is the folder it didn't tune on.
- Class mapping (`src/streetball/classes.py`): referee → player, since pickup has no refs.
- Ultralytics is AGPL-3.0, so this repo must be AGPL-compatible if it ships Ultralytics
  code or weights.
- **BARD, not used as an event fixture** (https://github.com/GabrieleGiudic/BARD, CC BY 4.0,
  retrieved 2026-12-12). It has only per-clip, multi-label play-by-play (player jersey
  number, action, result, assisted, other_player, colour), with no timestamps, boxes or
  track IDs, so it cannot be aligned to tracker output. We do not fetch it. See
  [EVENTS.md](EVENTS.md).
- Sources checked and rejected or reference-only (APIDIS, DeepSportradar, NBA SportVU,
  Roboflow, Wikimedia) are documented in [`supplementary/`](../supplementary/README.md).
