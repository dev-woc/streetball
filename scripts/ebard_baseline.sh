#!/usr/bin/env bash
# Reproduce results/ebard_val/*.json: fetch E-BARD, convert labels, score four baselines.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/external/ebard
mkdir -p "$D" weights/ebard
[ -f "$D/all.zip" ] || curl -fL -o "$D/all.zip" \
  https://huggingface.co/datasets/GabrieleGiudici/E-BARD-detection/resolve/main/all.zip
[ -f weights/ebard/BODD_yolov8n_0001.pt ] || curl -fL -o weights/ebard/BODD_yolov8n_0001.pt \
  https://huggingface.co/GabrieleGiudici/E-BARD-detection-models/resolve/main/BODD_yolov8n_0001.pt
echo "dfe3534d51bb21024d1a400c37f0c1fbf0c8b96ea9a56a5f3cb5454813bfd641  weights/ebard/BODD_yolov8n_0001.pt" \
  | sha256sum -c
[ -d "$D/yolo" ] || unzip -q "$D/all.zip" 'yolo/*' -d "$D"
NAMES=basketball,hoop,player,referee
for s in train val; do
  uv run streetball import-labels "$D/yolo/$s/labels" "$D/labels_project/$s" --names $NAMES
done

F="$D/yolo/val/images" L="$D/labels_project/val"
run() { uv run streetball baseline "$F" --labels "$L" --weights "$1" --imgsz "$2" \
          --out "results/ebard_val/$3.json" >/dev/null; }
run weights/yolo11n.pt 640 coco_yolo11n_640
run weights/yolo11n.pt 1280 coco_yolo11n_1280
run weights/yolo11s.pt 1280 coco_yolo11s_1280
run weights/ebard/BODD_yolov8n_0001.pt 704 ebard_yolov8n_704
run weights/ebard_yolo11n_640.pt 640 ft_yolo11n_640
