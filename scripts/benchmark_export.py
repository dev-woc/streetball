"""Benchmark PyTorch vs ONNX Runtime (and TensorRT if available) backends
for the StreetBall YOLO11n detector on the GTX 1060 6GB (Pascal, sm_61).

Measures mean fps, mean/p50/p95 latency ms over >=100 iterations (after 10
warmup) at batch size 1, for two input sizes: 640x640 and 1920x1088
(letterboxed to a multiple of 32), using a real decoded frame from the
validation set.

Only backends that actually produce successful inference are reported with
real numbers; failing backends are recorded with status='failed' and the
verbatim error -- numbers are never fabricated/estimated.
"""

import glob
import json
import os
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The pip-installed onnxruntime-gpu CUDA execution provider dynamically
# dlopens CUDA/cuDNN .so files at import time. torch's bundled nvidia-*-cu12
# wheels ship the matching libcublas.so.12 / libcudnn.so.9 / libnvrtc.so.12
# etc, but they live under site-packages/nvidia/*/lib, which is not on
# LD_LIBRARY_PATH by default. Mutating os.environ["LD_LIBRARY_PATH"] from
# inside the already-running process does NOT reliably affect ld.so's
# search path for onnxruntime's dlopen on every system (seen on PAX:
# get_available_providers() still listed CUDAExecutionProvider, but
# InferenceSession() silently fell back to CPU) -- so re-exec the
# interpreter once with the right LD_LIBRARY_PATH actually set in the
# environment before any CUDA/ORT import happens.
_nvidia_lib_root = os.path.join(REPO, ".venv/lib/python3.12/site-packages/nvidia")
if os.path.isdir(_nvidia_lib_root) and not os.environ.get("_STREETBALL_LD_PATCHED"):
    _extra_lib_dirs = [
        os.path.join(_nvidia_lib_root, sub, "lib")
        for sub in os.listdir(_nvidia_lib_root)
        if os.path.isdir(os.path.join(_nvidia_lib_root, sub, "lib"))
    ]
    os.environ["LD_LIBRARY_PATH"] = ":".join(
        _extra_lib_dirs + [os.environ.get("LD_LIBRARY_PATH", "")]
    )
    os.environ["_STREETBALL_LD_PATCHED"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import cv2  # noqa: E402 -- must follow the LD_LIBRARY_PATH re-exec above
import numpy as np  # noqa: E402

PT_WEIGHTS = os.path.join(REPO, "runs/train/ebard_yolo11n_640/weights/best.pt")
ONNX_WEIGHTS = os.path.join(REPO, "weights/export/best.onnx")
VAL_IMAGES_DIR = os.path.join(REPO, "data/external/ebard/yolo/val/images")
RESULTS_PATH = os.path.join(REPO, "results/export_bench.json")

INPUT_SIZES = [(640, 640), (1920, 1088)]  # (w, h), 1088 = 1080 rounded up to mult of 32
N_WARMUP = 10
N_ITERS = 120


def letterbox(img, new_shape):
    """Resize + pad image to new_shape=(w,h) keeping aspect ratio, stride 32 compatible."""
    new_w, new_h = new_shape
    h, w = img.shape[:2]
    r = min(new_w / w, new_h / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_h, new_w, 3), 114, dtype=np.uint8)
    top = (new_h - nh) // 2
    left = (new_w - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def load_frame():
    imgs = sorted(glob.glob(os.path.join(VAL_IMAGES_DIR, "*.jpg")))
    if not imgs:
        raise RuntimeError(f"No validation images found in {VAL_IMAGES_DIR}")
    frame = cv2.imread(imgs[0])
    if frame is None:
        raise RuntimeError(f"Failed to decode {imgs[0]}")
    return frame, imgs[0]


def to_blob(letterboxed_bgr):
    """BGR uint8 HWC -> float32 NCHW normalized [0,1]."""
    img = letterboxed_bgr[:, :, ::-1]  # BGR->RGB
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)[None, ...]  # NCHW
    return np.ascontiguousarray(img)


def summarize(latencies_ms):
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean_fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return mean_fps, mean_ms, p50, p95


def bench_pytorch(frame):
    from ultralytics import YOLO

    model = YOLO(PT_WEIGHTS)
    results = []
    for w, h in INPUT_SIZES:
        entry = {"backend": "pytorch", "input_size": f"{w}x{h}"}
        try:
            lb = letterbox(frame, (w, h))
            # ultralytics predict accepts a numpy BGR image directly
            for _ in range(N_WARMUP):
                model.predict(lb, imgsz=(h, w), device=0, verbose=False)
            lat = []
            for _ in range(N_ITERS):
                t0 = time.perf_counter()
                model.predict(lb, imgsz=(h, w), device=0, verbose=False)
                t1 = time.perf_counter()
                lat.append((t1 - t0) * 1000.0)
            mean_fps, mean_ms, p50, p95 = summarize(lat)
            entry.update(
                status="ok",
                mean_fps=mean_fps,
                mean_latency_ms=mean_ms,
                p50_ms=p50,
                p95_ms=p95,
            )
        except Exception as e:
            entry.update(
                status="failed",
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            )
        results.append(entry)
    return results


def bench_onnxruntime(frame):
    import onnxruntime as ort

    results = []
    providers_available = ort.get_available_providers()
    if "CUDAExecutionProvider" in providers_available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        provider_note = "CUDAExecutionProvider"
    else:
        providers = ["CPUExecutionProvider"]
        provider_note = "CPUExecutionProvider (CUDA EP unavailable)"

    for w, h in INPUT_SIZES:
        backend_name = f"onnxruntime[{provider_note}]"
        entry = {"backend": backend_name, "input_size": f"{w}x{h}"}
        try:
            # ONNX model was exported with fixed imgsz=640; for other sizes
            # we still feed a correctly-shaped letterboxed tensor and let
            # the session run with dynamic-shape fallback if the export
            # supports it, else this size's attempt fails and is recorded.
            sess = ort.InferenceSession(ONNX_WEIGHTS, providers=providers)
            input_name = sess.get_inputs()[0].name
            lb = letterbox(frame, (w, h))
            blob = to_blob(lb)
            for _ in range(N_WARMUP):
                sess.run(None, {input_name: blob})
            lat = []
            for _ in range(N_ITERS):
                t0 = time.perf_counter()
                sess.run(None, {input_name: blob})
                t1 = time.perf_counter()
                lat.append((t1 - t0) * 1000.0)
            mean_fps, mean_ms, p50, p95 = summarize(lat)
            entry.update(
                status="ok",
                mean_fps=mean_fps,
                mean_latency_ms=mean_ms,
                p50_ms=p50,
                p95_ms=p95,
                actual_providers=sess.get_providers(),
            )
        except Exception as e:
            entry.update(
                status="failed",
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            )
        results.append(entry)
    return results


def bench_tensorrt(frame):
    """Only attempted if a .engine file exists AND tensorrt is importable.

    Each input size needs its *own* engine: a static-shape TensorRT engine
    only accepts the exact HxW it was built for, so a 640x640 engine cannot
    be reused to produce a real 1920x1088 number (see WAY-49 caveat (2)) --
    this maps each INPUT_SIZES entry to the engine built for that shape.
    """
    engine_paths = {
        (640, 640): os.path.join(REPO, "runs/train/ebard_yolo11n_640/weights/best.engine"),
        (1920, 1088): os.path.join(
            REPO, "runs/train/ebard_yolo11n_640/weights/best_1088x1920.engine"
        ),
    }
    try:
        import tensorrt  # noqa: F401
    except Exception as e:
        return [
            {
                "backend": "tensorrt",
                "input_size": f"{w}x{h}",
                "status": "failed",
                "error": f"tensorrt package not importable: {type(e).__name__}: {e}",
            }
            for (w, h) in INPUT_SIZES
        ]
    from ultralytics import YOLO

    results = []
    for w, h in INPUT_SIZES:
        entry = {"backend": "tensorrt", "input_size": f"{w}x{h}"}
        engine_path = engine_paths.get((w, h))
        if engine_path is None or not os.path.exists(engine_path):
            entry.update(
                status="failed",
                error=(
                    f"No .engine file built for {w}x{h} at {engine_path} "
                    "(TensorRT build failed or was never run for this shape on this GPU)."
                ),
            )
            results.append(entry)
            continue
        try:
            model = YOLO(engine_path)
            lb = letterbox(frame, (w, h))
            for _ in range(N_WARMUP):
                model.predict(lb, imgsz=(h, w), device=0, verbose=False)
            lat = []
            for _ in range(N_ITERS):
                t0 = time.perf_counter()
                model.predict(lb, imgsz=(h, w), device=0, verbose=False)
                t1 = time.perf_counter()
                lat.append((t1 - t0) * 1000.0)
            mean_fps, mean_ms, p50, p95 = summarize(lat)
            entry.update(
                status="ok",
                mean_fps=mean_fps,
                mean_latency_ms=mean_ms,
                p50_ms=p50,
                p95_ms=p95,
                engine_path=os.path.relpath(engine_path, REPO),
            )
        except Exception as e:
            entry.update(
                status="failed",
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            )
        results.append(entry)
    return results


def main():
    frame, src = load_frame()
    print(f"Using source frame: {src}, shape={frame.shape}")

    all_results = []
    print("\n=== PyTorch backend ===")
    all_results.extend(bench_pytorch(frame))
    print("\n=== ONNX Runtime backend ===")
    all_results.extend(bench_onnxruntime(frame))
    print("\n=== TensorRT backend ===")
    all_results.extend(bench_tensorrt(frame))

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved results to {RESULTS_PATH}")
    for r in all_results:
        if r["status"] == "ok":
            print(
                f"{r['backend']:40s} {r['input_size']:10s} "
                f"fps={r['mean_fps']:.2f} mean_ms={r['mean_latency_ms']:.2f} "
                f"p50={r['p50_ms']:.2f} p95={r['p95_ms']:.2f}"
            )
        else:
            print(f"{r['backend']:40s} {r['input_size']:10s} FAILED: {r['error'].splitlines()[0]}")


if __name__ == "__main__":
    main()
