# Data sources

Every external dataset or model used for training or evaluation, with its license.
Raw files live under `data/external/` and `weights/` (both gitignored).

| Source | What | License | Used for | Public repo? |
|---|---|---|---|---|
| [E-BARD detection](https://huggingface.co/datasets/GabrieleGiudici/E-BARD-detection) | 1,800 NBA broadcast frames, 60 games; basketball / hoop / player / referee boxes | CC BY 4.0 (annotations); frames are NBA broadcast footage | Pretraining and reference eval | Metrics only. No frames. |
| [E-BARD models](https://huggingface.co/GabrieleGiudici/E-BARD-detection-models) | YOLOv8n fine-tuned on E-BARD (`BODD_yolov8n_0001.pt`, sha256 `dfe3534d…d641`, verified) | CC BY 4.0 | Domain-specific baseline | Metrics only. |
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | COCO-pretrained `yolo11n.pt`, `yolo11s.pt` | AGPL-3.0 | Generic baseline, fine-tune starting point | Code dependency |
| [TrackID3x3 Outdoor](https://github.com/open-starlab/TrackID3x3) | 12 amateur outdoor 3x3 games, fixed iPhone 13, 3840×2160 ([paper](https://arxiv.org/abs/2503.18282), DOI 10.1145/3728423.3759400) | CC BY 4.0 | Supplementary train/dev only, never the held-out test set | Metrics only. No frames. |

Attribution: E-BARD by Gabriele Giudici, *E-BARD: A Multi-Task Extension of the Basketball
Action Recognition Dataset for Player Detection, Team Attribution and Jersey Number Recognition*.

## Notes

- **E-BARD splits by frame, not by game.** All 59 games in `yolo/val` also appear in
  `yolo/train`, so the E-BARD model's score on that split is optimistic. Never use E-BARD
  as our test set; our held-out games are our own footage.
- E-BARD's `data.yaml` swaps folders (`val: test/images`, `test: val/images`). Its model
  picked checkpoints on the `test` folder, so `val` is the folder it didn't tune on.
- Class mapping (`src/streetball/classes.py`): referee → player, since pickup has no refs.
- Ultralytics is AGPL-3.0, so this repo must be AGPL-compatible if it ships Ultralytics
  code or weights.
- Sources checked and rejected or reference-only (APIDIS, SportsMOT, DeepSportradar, NBA SportVU,
  Roboflow, Wikimedia) are documented in [`supplementary/`](../supplementary/README.md).
