# M0 verification (real command output)

Run 2026-12-09, Ubuntu 26.04 "Resolute Raccoon", driver 580.196.07, GTX 1060 6GB.
Docker + the NVIDIA Container Toolkit were not installed on this host before this
run; both were installed as part of closing out M0 (`docker.io`/`docker-buildx`
from the Ubuntu repo, `nvidia-container-toolkit` 1.20.2-1 from NVIDIA's apt repo,
`nvidia-ctk runtime configure --runtime=docker`).

## `uv sync`

```
$ uv sync
Resolved 73 packages in 0.88ms
Checked 69 packages in 424ms
```

## `uv run streetball doctor` (host)

```
$ uv run streetball doctor
{
  "torch_version": "2.14.1+cu126",
  "cuda_available": true,
  "device_name": "NVIDIA GeForce GTX 1060 6GB",
  "compute_capability": "6.1",
  "vram_gb": 5.9,
  "matmul_ok": true
}
$ echo $?
0
```

## `uv run pytest`

```
$ uv run pytest -v
============================= test session starts ==============================
platform linux -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0
collected 15 items

tests/test_classes.py::test_coco_map_drops_other_classes PASSED          [  6%]
tests/test_classes.py::test_ebard_names PASSED                           [ 13%]
tests/test_classes.py::test_unrelated_model_raises PASSED                [ 20%]
tests/test_classes.py::test_convert_labels PASSED                        [ 26%]
tests/test_env.py::test_report_is_serializable PASSED                    [ 33%]
tests/test_env.py::test_cuda_works PASSED                                [ 40%]
tests/test_metrics.py::test_iou PASSED                                   [ 46%]
tests/test_metrics.py::test_perfect_detections_give_ap_1 PASSED          [ 53%]
tests/test_metrics.py::test_high_score_false_positive_halves_precision PASSED [ 60%]
tests/test_metrics.py::test_duplicate_detection_counts_once PASSED       [ 66%]
tests/test_metrics.py::test_detection_in_other_image_does_not_match PASSED [ 73%]
tests/test_metrics.py::test_no_gt_is_nan PASSED                          [ 80%]
tests/test_sample.py::test_pick_indices_stratified_and_deterministic PASSED [ 86%]
tests/test_sample.py::test_pick_indices_edge_cases PASSED                [ 93%]
tests/test_sample.py::test_sample_video PASSED                           [100%]

============================== 15 passed in 15.84s ==============================
```

## Docker toolchain install (host had neither before this run)

```
$ sudo apt-get install -y docker.io docker-buildx
... Setting up docker.io (29.1.3-0ubuntu4.1) ...
$ sudo systemctl start docker && sudo usermod -aG docker jordan
$ curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
$ sudo apt-get install -y nvidia-container-toolkit     # 1.20.2-1
$ sudo nvidia-ctk runtime configure --runtime=docker
$ sudo systemctl restart docker
```

Sanity check (official NVIDIA image, before building ours):

```
$ sudo docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
Wed Dec  9 07:59:55 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.196.07             Driver Version: 580.196.07     CUDA Version: 13.0     |
...
|   0  NVIDIA GeForce GTX 1060 6GB    Off |   00000000:0B:00.0  On |                  N/A |
...
```

## `docker build`

```
$ sudo docker build -t streetball .
...
#12 DONE 121.3s        (uv sync --locked --no-install-project --no-group dev: torch/torchvision/ultralytics cu126 wheels)
#13 DONE 0.4s          (COPY src ./src)
#14 DONE 1.2s          (uv sync --locked --no-group dev)
#15 exporting to image ... naming to docker.io/library/streetball:latest done
```

Image: `streetball:latest`, 23.1 GB on disk / 7.95 GB content (CUDA base + torch
cu126 + ultralytics). Build took ~14 min end to end on this machine, dominated by
the torch/cudnn/nccl wheel download+unpack (the ml dependency group).

## `docker run --rm --gpus all streetball` — the M0 acceptance bar

```
$ sudo docker run --rm --gpus all streetball
{
  "torch_version": "2.14.1+cu126",
  "cuda_available": true,
  "device_name": "NVIDIA GeForce GTX 1060 6GB",
  "compute_capability": "6.1",
  "vram_gb": 5.9,
  "matmul_ok": true
}
$ echo $?
0
```

`torch.cuda.is_available()` is true and a real CUDA matmul (`gpu_report()` in
`src/streetball/env.py`) runs correctly **inside the container**, not just on
the host venv. This is the M0 exit bar.

## Known caveat

`usermod -aG docker jordan` was applied, but POSIX group membership only takes
effect in a new login session, so `docker` commands in this session still need
`sudo` until Jordan logs out/in (or opens a fresh shell with `newgrp docker`).
All commands above ran fine under `sudo`; the daemon, socket, and NVIDIA
runtime config are otherwise set up for rootless use once that session exists.

## Fixes made to close M0

None needed in the repo itself — `uv sync`, `uv run streetball doctor`, and
`uv run pytest` already worked as scaffolded. The gap was infra, not code:
this host had no Docker and no NVIDIA Container Toolkit installed at all, so
the README's Docker instructions had never actually been exercised. Both are
now installed and configured, and `docker run --rm --gpus all streetball`
proves GPU passthrough end to end.
