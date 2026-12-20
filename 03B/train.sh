set -eu
yolo checks
yolo detect train model=yolo11s.pt data=wrist.yaml epochs=20 imgsz=512 batch=64 device="${GPU:-0}" workers=6 seed=42 mosaic=0 hsv_h=0 hsv_s=0 degrees=7 scale=0.15 translate=0.05 project="$PWD/runs" name=wrist8
