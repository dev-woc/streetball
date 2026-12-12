#!/usr/bin/env bash
# Run StreetBall GPU jobs on PAX (John's RTX 4080, sm_89) over Tailscale SSH.
# Exists because TensorRT >=10.x dropped Pascal (sm_61): engines can't be built
# on the local GTX 1060. NOTE: a TensorRT .engine is tied to the GPU arch it was
# built on -- an engine built on PAX only runs on sm_89 (benchmark it there).
#
#   scripts/pax_gpu.sh check            # reachability + GPU/VRAM headroom
#   scripts/pax_gpu.sh sync             # push code + weights + ebard val set
#   scripts/pax_gpu.sh run '<cmd>'      # run in remote repo venv (foreground)
#   scripts/pax_gpu.sh bg  '<cmd>' NAME # run detached (nohup), log -> runs/remote/NAME.log
#   scripts/pax_gpu.sh log NAME         # tail a detached job's log
#   scripts/pax_gpu.sh pull             # pull results/ + runs/ back here
#
# Rules: PAX is John's daily-driver box. His llama-server normally holds ~10.5GB
# of the 16GB; never kill/stop his processes. `check` refuses below MIN_FREE_MB.
# Only the public ebard dataset is synced -- raw game footage never leaves this box.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
KEY="${PAX_KEY:-$HOME/.ssh/id_ed25519_pax}"
REMOTE_DIR="jordan-gpu/streetball"
MIN_FREE_MB="${MIN_FREE_MB:-3000}"

pax_ip() {
  # IP is not fixed -- resolve from tailscale every time.
  local ip
  ip="$(tailscale status 2>/dev/null | awk '$2=="pax"{print $1; exit}')"
  echo "${ip:-100.101.197.113}"
}
HOST="john@$(pax_ip)"
SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=10)
remote() { "${SSH[@]}" "$HOST" "cd ~/$REMOTE_DIR && export PATH=\$HOME/.local/bin:\$PATH && $1"; }

cmd="${1:-check}"; shift || true
case "$cmd" in
  check)
    "${SSH[@]}" "$HOST" 'nvidia-smi --query-gpu=name,compute_cap,memory.used,memory.total,utilization.gpu --format=csv,noheader'
    free=$("${SSH[@]}" "$HOST" 'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits' | tr -d ' ')
    echo "free VRAM: ${free} MiB (min ${MIN_FREE_MB})"
    [ "$free" -ge "$MIN_FREE_MB" ] || { echo "PAX GPU busy -- not enough VRAM, try later"; exit 2; }
    ;;
  sync)
    cd "$REPO"
    "${SSH[@]}" "$HOST" "mkdir -p ~/$REMOTE_DIR"
    rsync -az --delete -e "${SSH[*]}" \
      --exclude .venv --exclude .git --exclude .mypy_cache --exclude .ruff_cache \
      --exclude .pytest_cache --exclude __pycache__ --exclude 'data/' \
      --exclude 'runs/remote/' --exclude '.claude/settings.local.json' \
      ./ "$HOST:$REMOTE_DIR/"
    rsync -az -e "${SSH[*]}" --relative data/external/ebard/yolo/val "$HOST:$REMOTE_DIR/"
    # onnxruntime-gpu pin: latest (1.3x) wants CUDA 13 / cuDNN 9.x system libs
    # that aren't on PAX, so the CUDAExecutionProvider silently falls back to
    # CPU (see WAY-49 caveat 1). 1.20.2 is the last release on the CUDA
    # 12.x/cuDNN 9.x line that matches PAX's torch cu126 build.
    remote 'uv sync -q --python 3.12 && uv pip install -q "tensorrt-cu12>=10" "onnxruntime-gpu==1.20.2" onnx onnxslim'
    echo "synced -> $HOST:~/$REMOTE_DIR"
    ;;
  run)  remote "$1" ;;
  bg)
    name="${2:-job}"
    remote "mkdir -p runs/remote && setsid nohup bash -c $(printf %q "$1") > runs/remote/$name.log 2>&1 < /dev/null & echo started $name pid \$!"
    ;;
  log)  remote "tail -n ${2:-40} runs/remote/${1:-job}.log" ;;
  pull)
    cd "$REPO"
    mkdir -p results/pax runs/remote
    rsync -az -e "${SSH[*]}" "$HOST:$REMOTE_DIR/results/" results/pax/
    rsync -az -e "${SSH[*]}" "$HOST:$REMOTE_DIR/runs/" runs/remote/ || true
    echo "pulled -> results/pax/, runs/remote/"
    ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
