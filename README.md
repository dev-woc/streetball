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

## Results

| Metric | Pretrained | Fine-tuned | Target |
|---|---|---|---|
| Player mAP@0.5 (held-out game) | – | – | ≥ 0.85, +10 pts |
| Ball recall | – | – | ≥ 0.75 |
| Tracking IDF1 | – | – | ≥ 0.70 |
| ID switches / min | – | – | ≤ 1 |
| Shot attempt accuracy | – | – | ≥ 90% |
| Make/miss accuracy | – | – | ≥ 85% |
| Rebound attribution | – | – | ≥ 75% |
| Throughput (1080p, end to end) | – | – | TBD on GTX 1060 |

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
