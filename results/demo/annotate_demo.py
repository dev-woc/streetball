"""Detector-only annotation of the synthetic demo clip.

Draws bounding boxes + class name + confidence score from the fine-tuned
YOLO detector (runs/train/ebard_yolo11n_640/weights/best.pt) onto each
frame of results/demo/source_clip.mp4. No tracking IDs, no event labels --
those subsystems do not exist in this repo yet.
"""

import os

import cv2
from ultralytics import YOLO

MODEL_PATH = "runs/train/ebard_yolo11n_640/weights/best.pt"
SRC_VIDEO = "results/demo/source_clip.mp4"
OUT_FRAMES_DIR = "results/demo/annotated_frames"
FPS = 15

os.makedirs(OUT_FRAMES_DIR, exist_ok=True)
for f in os.listdir(OUT_FRAMES_DIR):
    os.remove(os.path.join(OUT_FRAMES_DIR, f))

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(SRC_VIDEO)
idx = 0
color_map = {
    "player": (0, 255, 0),
    "ball": (0, 165, 255),
    "hoop": (255, 0, 255),
}
while True:
    ok, frame = cap.read()
    if not ok:
        break
    idx += 1
    results = model.predict(frame, verbose=False)[0]
    names = results.names
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        color = color_map.get(cls_name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA
        )
    out_path = os.path.join(OUT_FRAMES_DIR, f"frame_{idx:04d}.jpg")
    cv2.imwrite(out_path, frame)

cap.release()
print(f"Annotated {idx} frames into {OUT_FRAMES_DIR}")
