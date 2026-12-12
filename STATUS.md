# StreetBall status

Last updated: 2026-12-12 (branch `way49-pax-tensorrt`, PR #4 open against
`dev-woc/streetball` main).

## Milestone status
- **M0 (setup)**: verified. See `results/M0_VERIFICATION.md`.
- **M1 (film)**: not started. No pickup footage shot yet.
- **M2 (detector fine-tune)**: done against E-BARD (held-out NBA broadcast
  split, not our own footage yet). See `results/BASELINE.md`.
- **M3 (tracking/event engine)**: not implemented.
- **M4 (output)**: not implemented.
- **M5 (stats engine)**: not implemented.
- **M6 (deploy + demo)**: detector export/benchmark only — see below.
  Full M6 blocked on M1–M4.

## WAY-49 (TensorRT path): resolved, PR open
Decision, recorded on Linear WAY-49:
- Dev/CI deploy target stays the **GTX 1060 (sm_61) + ONNX Runtime CUDA EP**
  (118.7 fps @640) — unchanged, already working. TensorRT 11.5 dropped
  Pascal support outright; no cp312 wheel exists for the last
  Pascal-compatible release (8.6.1), so this isn't fixable on the dev box.
- **TensorRT FP16 deployment numbers** are measured for real on John's PAX
  box (RTX 4080, sm_89), with his explicit OK for StreetBall
  export/benchmark work there (**training on PAX is not covered**).
  `scripts/pax_gpu.sh` (check|sync|run|bg|log|pull over Tailscale SSH) makes
  this repeatable without a manual tunnel each time. Numbers are always
  reported as "RTX 4080 (sm_89)", never attributed to the 1060 — `.engine`
  files are arch-locked.
- Two measurement caveats found on the first PAX run were fixed before any
  number was accepted: (1) onnxruntime-gpu was silently CPU-fallback-ing on
  PAX (pinned to 1.20.2, matches PAX's CUDA 12.x/cuDNN 9.x); (2) the old
  "1920x1088" TensorRT row reused the static 640 engine — built a dedicated
  `imgsz=1088,1920` engine and re-benched per-size.
- Real numbers (`results/pax/export_bench.json`, RTX 4080 sm_89): PyTorch
  387.4/226.2 fps, ONNX Runtime CUDA EP 557.3 fps @640, TensorRT FP16 850.8
  fps (1.18ms) @640 / 437.3 fps (2.29ms) @1920x1088.
- PR: https://github.com/dev-woc/streetball/pull/4 (carries
  `scripts/pax_gpu.sh`, `scripts/benchmark_export.py`,
  `README.md`, `results/pax/export_bench.json` only — not the other
  `results/pax/*` copies pulled locally, which stay untracked/local).
  WAY-49 moves to Done when this merges.

## Known caveats still open
- ONNX Runtime export is fixed-shape (640); the 1920x1088 ORT row fails and
  is documented as such, not worked around.
- PAX's leftover workspace (`~/jordan-gpu` on PAX, ~15GB) has not been
  cleaned up; out of scope for this PR.
- M1–M5 remain unstarted/unimplemented; full end-to-end M6 numbers can't be
  honestly filled until those land.

## Local repo note
Local `main` had diverged from `origin/main` (old `3270a42` M6 WIP commit vs
merged PRs #2/#3). This work went on a fresh branch (`way49-pax-tensorrt`)
off `origin/main` rather than rebasing the old divergent local `main`.
`main` here is clean and tracks `origin/main`.
