# StreetBall

Phone video of a pickup basketball game in, per-player box score and shot chart out. No scorekeeper.

Detection (fine-tuned YOLO) → tracking (ByteTrack/DeepSORT + ball Kalman filter) → team split →
event engine (shots, makes, rebounds, possessions) → box score, shot chart, annotated video.

> Status: **M0 (setup) — verified**. `uv sync`, `uv run streetball doctor`
> (`cuda_available: true` on the GTX 1060), and `uv run pytest` (15/15) all
> pass, and `docker build` + `docker run --rm --gpus all streetball` prove
> `torch.cuda.is_available()` inside the container via the NVIDIA Container
> Toolkit. Raw output in [`results/M0_VERIFICATION.md`](results/M0_VERIFICATION.md).
> Numbers below get filled in by the eval harness, never by hand.

> **M1 (Film): not started.** No game footage has been shot yet — the ingest
> and coverage tooling below is ready, `data/raw/` is empty. See
> [`docs/FILMING_CHECKLIST.md`](docs/FILMING_CHECKLIST.md) for the spec (5-10
> games, 2+ hours, 2+ courts, day+evening, fixed elevated camera, 60fps where
> the phone allows) and run `uv run streetball coverage` any time to check
> real progress against it.
>
> Public data found while filming is pending: [`supplementary/README.md`](supplementary/README.md) — a supplement, not a replacement for M1 footage.
>
> Public datasets are wired in as tracker/event-engine test fixtures (WAY-147):
> [`docs/FIXTURES.md`](docs/FIXTURES.md).

## Results

> **Note on what "held-out game" means right now:** M1 (film) hasn't happened —
> there is no pickup footage yet (see below), so these rows are measured on
> E-BARD's own held-out NBA-broadcast val split (180 frames, frame-level split
> per `results/BASELINE.md`), not our own footage as the PRD specifies for a
> clean number. Treat the mAP/recall figures as a detector sanity-check, not
> the PRD's target metric, until real footage exists.

| Metric | Pretrained (COCO, YOLO11n@640) | Fine-tuned (YOLO11n@640 on E-BARD) | Target | Source |
|---|---|---|---|---|
| Player mAP@0.5 | 0.757 | 0.959 | ≥ 0.85, +10 pts | `results/ebard_val/coco_yolo11n_640.json`, `ft_yolo11n_640.json` |
| Ball recall | 0.020 | 0.567 | ≥ 0.75 | same files |
| Overall mAP@0.5 (player+ball+hoop) | 0.257 | 0.850 | — | same files |
| Tracking IDF1 | – | – | ≥ 0.70 | **blocked — needs WAY-50 real pickup footage (WAY-51); only a reference IoU tracker exists for fixture/harness testing, see [`docs/FIXTURES.md`](docs/FIXTURES.md)** |
| ID switches / min | – | – | ≤ 1 | blocked, same reason (WAY-51 needs WAY-50 footage) |
| Shot attempt accuracy | – | – | ≥ 90% | **blocked — no event engine exists yet in `src/streetball/`**, so there is nothing to measure shots with |
| Make/miss accuracy | – | – | ≥ 85% | blocked, same reason |
| Rebound attribution | – | – | ≥ 75% | blocked, same reason |
| Throughput, detector only, PyTorch FP32 @640 | 107.2 fps (9.33ms) | — | — | `results/export_bench.json` |
| Throughput, detector only, PyTorch FP32 @1920×1088 | 30.6 fps (32.6ms) | — | — | `results/export_bench.json` |
| Throughput, detector only, ONNX Runtime (CUDA EP) @640 | 118.7 fps (8.42ms) | — | — | `results/export_bench.json` |
| Throughput, detector only, TensorRT FP16 | **not available — see blocker below** | — | TBD on GTX 1060 | `results/tensorrt_build_log.txt` |
| Throughput, full pipeline @1080p, end to end | – | – | ≥ 30 fps (MVP target) | **blocked — tracking/event/output stages don't exist yet; only the detector has been measured** |

> **Tracking rows are still blocked, and fixtures don't unblock them.**
> WAY-147 wires public datasets (TrackID3x3 Outdoor MOT, SportsMOT, MUVY) in as
> local dev/CI fixtures so the tracker/event-engine code path can be integration
> tested now — see [`docs/FIXTURES.md`](docs/FIXTURES.md). They are harness sanity
> checks that exercise the tracker/event-engine code path and the IDF1/HOTA/fps
> tooling (a *reference* IoU tracker on GT-derived detections), and do **not** produce
> the reported IDF1/fps above: those still require WAY-50 real pickup footage, and
> WAY-51 stays blocked by WAY-50 for its reported numbers.

### TensorRT FP16 on this GPU: confirmed blocker, not a workaround

TensorRT (pip `tensorrt==11.5.0.63`, the newest wheel for Python 3.12) refuses
to build an engine for this GTX 1060 (Pascal, sm_61, compute capability 6.1):

```
[TRT] [E] [caskUtils.cpp::smVersionToString::1077] Error Code 2: Internal Error
(Assertion SmVersion{0x0705} <= smVersion && smVersion <= SmVersion{0x0F09} failed.
In smVersionToString at /_src/runtime/gpu/cask/caskUtils.cpp:1077)
RuntimeError: TensorRT engine build failed, check logs for errors
```

`0x0705` is sm_61 (Pascal); TensorRT 11.5's cask builder only accepts
`0x0705 <= sm <= 0x0F09`, i.e. this read as an off-by-range check but in
practice **TensorRT 11.5 has dropped Pascal support outright**. The obvious
fallback, `tensorrt==8.6.1` (last version with documented Pascal support),
has no `cp312` wheel on the NVIDIA pip index — only `cp36`–`cp311`. Building
from source or downgrading the whole venv to Python 3.11 to chase a 5-year-old
TensorRT release isn't worth it for a 1060 that will be retired before this
project ships. **Conclusion: TensorRT FP16 deployment is off the table on
this dev GPU; the real options for M6 are PyTorch or ONNX Runtime (CUDA EP),
which already beats PyTorch slightly at 640×640 — 118.7 vs 107.2 fps.** Full
log: `results/tensorrt_build_log.txt`.

### Detector-only annotated demo

`results/demo/annotated.mp4` / `.gif` run the fine-tuned detector
(boxes + class + confidence only — **no tracking IDs, no event labels**,
since those stages don't exist in the repo) over a synthetic stand-in clip
stitched from 7 E-BARD held-out frames (no pickup footage exists yet). This
is a detector preview, not FR-13's annotated-video spec, which needs
tracking + the event engine first.

### What M6 needs before it can be real

Full M6 (deploy + demo, ≥30fps 1080p end to end, FR-13 annotated video with
IDs and event labels) depends on PRD milestones **M1 (film — not started),
M2 (tracking — not implemented), M3 (event engine — not implemented), and M4
(output — not implemented)**. None of those exist in `src/streetball/` yet
(only `baseline.py`/`classes.py`/`train.py` — detection code). What's real
today is the ONNX export (`weights/export/best.onnx`), the TensorRT blocker
finding above, and the detector-only benchmark/demo. The rest of this row
can't be honestly filled until M1–M4 land.

## Setup

Requires an NVIDIA GPU + driver and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streetball doctor     # prints GPU info, exits 0 if CUDA works
uv run pytest
```

Docker (needs the NVIDIA Container Toolkit):

```bash
docker build -t streetball .
docker run --rm --gpus all streetball
```

## Dev hardware

GTX 1060 6GB (Pascal, sm_61), driver 580. Torch is pinned to the CUDA 12.6 wheel index
because newer CUDA builds dropped Pascal kernels.

## Data

Raw footage stays local in `data/` (gitignored). Only consented demo clips are published.
Splits are by game, never by frame.

Ingest raw phone footage (validates container/resolution/fps, copies into
`data/raw/`, writes a metadata sidecar per clip):

```bash
uv run streetball ingest /path/to/phone/clips/*.MOV --dest data/raw
uv run streetball coverage   # reports games/hours/courts/day-evening vs the M1 spec
```

See [`docs/FILMING_CHECKLIST.md`](docs/FILMING_CHECKLIST.md) for the full filming spec.
