#!/usr/bin/env bash
# Build data/external/ebard/project/{train,test,val}/{images,labels} in project class ids.
# Images are hard links (real files): Ultralytics resolves symlinked dirs and would then
# read E-BARD's original labels, which use different class ids.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/external/ebard
for s in train test val; do
  uv run streetball import-labels "$D/yolo/$s/labels" "$D/labels_project/$s" \
    --names basketball,hoop,player,referee
  rm -rf "$D/project/$s" && mkdir -p "$D/project/$s"
  cp -al "$D/yolo/$s/images" "$D/project/$s/images"
  cp -r "$D/labels_project/$s" "$D/project/$s/labels"
done
