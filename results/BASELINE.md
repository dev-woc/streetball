# M2 baseline (reference data: E-BARD)

Run: `scripts/ebard_baseline.sh`. 180 held-out E-BARD frames (NBA broadcast, 1280×720),
GTX 1060 6GB, PyTorch FP32, batch 1. AP@0.5 is all-point interpolated; recall at conf 0.25.
FPS times `model.predict` on an already-decoded frame (pre/post-processing + inference),
after 5 warm-up frames.

| Model | Input | mAP@0.5 | Player AP | Ball AP | Ball recall | Hoop AP | FPS |
|---|---|---|---|---|---|---|---|
| YOLO11n (COCO) | 640 | 0.257 | 0.757 | 0.014 | 0.020 | 0 (no class) | 81 |
| YOLO11n (COCO) | 1280 | 0.280 | 0.795 | 0.044 | 0.060 | 0 (no class) | 49 |
| YOLO11s (COCO) | 1280 | 0.301 | 0.840 | 0.063 | 0.100 | 0 (no class) | 28 |
| E-BARD YOLOv8n | 704 | 0.882 | 0.963 | 0.700 | 0.540 | 0.985 | 142 |
| **Ours: YOLO11n fine-tuned on E-BARD** | 640 | **0.850** | 0.959 | 0.607 | 0.567 | 0.986 | 86 |

Fine-tuning: `streetball train configs/data_ebard.yaml` (YOLO11n COCO → E-BARD train,
1,441 frames, 640, batch 8, 50 epochs, seed 0, FP32), 133 min on the 1060. Config in
`results/train/ebard_yolo11n_640.json`. **+59.3 mAP points over the same model pretrained.**

The E-BARD model has seen these games in training (frame-level split), so its row is an
upper bound, not a clean number. Its published ball recall@50 is 0.566; we measure 0.540,
which sanity-checks this harness.

## Failure cases (from `runs/baseline/failures_*`, `results/ebard_val/*_failures.csv`)

1. **COCO can't see the basketball.** 135 of 150 balls missed by YOLO11s even at 1280.
   It is the class to fine-tune for first; pretrained is not a usable starting point.
2. **Ball in hand is missed** even when the ball in flight is caught. This is the
   possession case FR-9 depends on.
3. **Spectators become players.** Top failure frames have 17–26 false positives from fans
   courtside. Fix: drop detections whose box bottom (feet) falls outside the court polygon
   from FR-2 calibration. Pickup sidelines will have the same problem.
4. **Overlapping players merge** into one box in drives to the hoop; tracking (M4) will
   need to handle this.
5. **Hoop needs its own class**; COCO has none. E-BARD's hoop labels show it is easy to
   learn (0.985 AP) once labeled.

## Fine-tuned model

- Ball recall 0.02 → 0.57 and hoop 0 → 0.99 from 1,441 frames: the classes COCO can't do
  are learnable fast. Ball is still the weak class (65 of 150 missed).
- We trail E-BARD's own YOLOv8n on ball AP (0.61 vs 0.70) at a lower input size (640 vs
  704). Both saw these games in training.
- **YOLOv8n runs 1.65× faster than YOLO11n on this GPU** (142 vs 86 fps) at similar
  accuracy. YOLO11's attention block and depthwise convs suit newer GPUs; on Pascal, v8 is
  the better speed/accuracy trade. Worth a v8n fine-tune before committing.

## What this means for M3

- Confirmed: the PRD's "+10 points over pretrained" mAP target is met by a wide margin (+59 points)
  because pretrained ball and hoop are near 0. The real test is ball recall ≥ 0.75 on
  our own held-out game, which even the in-domain E-BARD model doesn't reach.
- Speed on the 1060: nano at 640 runs 80–140 fps detector-only; 1280 roughly halves it,
  so higher input for the ball is affordable.
  For the ball, try 960 or tiled inference before going to the s model.
- E-BARD train (1,441 frames, 15k player / 1.2k ball / 1.25k hoop boxes) is a good
  pretraining set before fine-tuning on our own labels.
