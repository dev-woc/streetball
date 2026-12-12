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
| Shot attempt accuracy | – | – | ≥ 90% | **blocked — rule-based event engine v0 exists (`src/streetball/events.py`, synthetic tests only, see [docs/EVENTS.md](docs/EVENTS.md)); accuracy needs labelled WAY-50 real games (WAY-51)** |
| Make/miss accuracy | – | – | ≥ 85% | blocked, same reason |
| Rebound attribution | – | – | ≥ 75% | blocked, same reason |
| Throughput, detector only, PyTorch FP32 @640 | 107.2 fps (9.33ms) | — | — | `results/export_bench.json` |
| Throughput, detector only, PyTorch FP32 @1920×1088 | 30.6 fps (32.6ms) | — | — | `results/export_bench.json` |
| Throughput, detector only, ONNX Runtime (CUDA EP) @640 | 118.7 fps (8.42ms) | — | — | `results/export_bench.json` |
| Throughput, detector only, TensorRT FP16 (GTX 1060) | **not available — Pascal dropped, see below** | — | — | n/a on this GPU |
| Throughput, detector only, TensorRT FP16 @640 (**RTX 4080, sm_89**) | 850.8 fps (1.18ms) | — | — | `results/pax/export_bench.json` |
| Throughput, detector only, TensorRT FP16 @1920×1088 (**RTX 4080, sm_89**) | 437.3 fps (2.29ms) | — | — | `results/pax/export_bench.json` |
| Throughput, full pipeline @1080p, end to end | – | – | ≥ 30 fps (MVP target) | **blocked — tracking/event/output stages don't exist yet; only the detector has been measured** |

> **Tracking rows are still blocked, and fixtures don't unblock them.**
> WAY-147 wires public datasets (TrackID3x3 Outdoor MOT, SportsMOT, MUVY) in as
> local dev/CI fixtures so the tracker/event-engine code path can be integration
> tested now — see [`docs/FIXTURES.md`](docs/FIXTURES.md). They are harness sanity
> checks that exercise the tracker/event-engine code path and the IDF1/HOTA/fps
> tooling (a *reference* IoU tracker on GT-derived detections), and do **not** produce
> the reported IDF1/fps above: those still require WAY-50 real pickup footage, and
> WAY-51 stays blocked by WAY-50 for its reported numbers.

### TensorRT FP16: not on the GTX 1060, measured for real on PAX's RTX 4080

TensorRT (pip `tensorrt==11.5.0.63`, the newest wheel for Python 3.12) refuses
to build an engine for this dev GTX 1060 (Pascal, sm_61, compute capability 6.1):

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
project ships.

**Dev/CI stays on the GTX 1060 with ONNX Runtime CUDA EP** (118.7 fps @640,
already beats PyTorch FP32 on this card) — that's the documented, working M3/M6
local-dev deploy path, unaffected by any of this.

**TensorRT FP16 deployment numbers are real, measured on a second machine**:
`john`'s desktop ("PAX", RTX 4080, sm_89), with his explicit OK for StreetBall
export/benchmark work there (never training). `scripts/pax_gpu.sh` drives it
over Tailscale SSH — see "TensorRT FP16 on PAX (RTX 4080)" below for the
workflow and `results/pax/export_bench.json` for the raw numbers. **A
`.engine` file is tied to the exact GPU architecture it was built on**: an
engine built on sm_89 will not load on sm_61 (or vice versa), so these
numbers are always reported as "RTX 4080 (sm_89)", never attributed to the
1060.

### TensorRT FP16 on PAX (RTX 4080)

`scripts/pax_gpu.sh` is a thin wrapper around SSH + rsync for running GPU
export/benchmark jobs on PAX without a manual tunnel each time:

```bash
scripts/pax_gpu.sh check            # reachability + VRAM headroom (refuses <3GB free)
scripts/pax_gpu.sh sync             # push code + weights + public ebard val set only
scripts/pax_gpu.sh run '<cmd>'      # run in the remote repo venv (foreground)
scripts/pax_gpu.sh bg  '<cmd>' NAME # run detached, log -> runs/remote/NAME.log
scripts/pax_gpu.sh log NAME         # tail a detached job's log
scripts/pax_gpu.sh pull             # pull results/ + runs/ back here
```

Rules this script enforces or documents: PAX is John's daily-driver box — his
`llama-server` normally holds ~10.5GB of the 16GB VRAM, so only the free
remainder (usually ~4-5GB) is available, `check` refuses to proceed below
3GB free, and nothing here ever stops his processes. Only the public E-BARD
val split is synced — raw StreetBall game footage never leaves this machine.
Scope John approved: occasional TensorRT export/benchmark runs for
StreetBall; **training on PAX is explicitly not covered** and would need a
separate OK.

To reproduce the numbers above: `sync`, then build an engine per input size
(a static-shape TensorRT engine only accepts the exact HxW it was built
for — `scripts/benchmark_export.py`'s `bench_tensorrt()` maps each
benchmarked size to its own `.engine` file), then `run` the benchmark and
`pull` the results:

```bash
scripts/pax_gpu.sh sync
scripts/pax_gpu.sh bg 'uv run yolo export model=runs/train/ebard_yolo11n_640/weights/best.pt format=engine half=True imgsz=640 device=0' trt_640
scripts/pax_gpu.sh bg 'uv run yolo export model=runs/train/ebard_yolo11n_640/weights/best.pt format=engine half=True imgsz=1088,1920 device=0' trt_1080p
# after both finish, rename best.engine -> best_1088x1920.engine for the 1080p one
scripts/pax_gpu.sh bg 'uv run python scripts/benchmark_export.py' bench
scripts/pax_gpu.sh log bench
scripts/pax_gpu.sh pull
```

Two measurement caveats from the first PAX run were found and fixed before
these numbers were accepted: (1) the onnxruntime-gpu row was silently
falling back to CPU because the latest wheel wants CUDA 13/cuDNN 9 system
libs PAX doesn't have — pinned to `onnxruntime-gpu==1.20.2` (CUDA 12.x/cuDNN
9.x, matching PAX's torch cu126 build) in `pax_gpu.sh`'s `sync` step, and
`benchmark_export.py` now re-execs itself with `LD_LIBRARY_PATH` actually set
in the environment (mutating `os.environ` from inside the already-running
interpreter didn't reliably affect onnxruntime's `dlopen` on this system).
(2) The original "1920x1088" TensorRT row was reusing the 640 engine's fixed
shape, so it wasn't a real 1080p measurement — fixed by building a dedicated
`imgsz=1088,1920` engine and benchmarking each size against its own engine.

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
M2 (tracking — not implemented), M3 (event engine — v0 rules implemented, synthetic-tested; no real-game accuracy), and M4
(output — not implemented)**. None of those exist in `src/streetball/` yet
(only `baseline.py`/`classes.py`/`train.py` — detection code). What's real
today is the ONNX export (`weights/export/best.onnx`), the TensorRT findings
above (Pascal-blocked on dev, FP16-measured on PAX's RTX 4080), and the
detector-only benchmark/demo. The rest of this row can't be honestly filled
until M1–M4 land.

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
