set -eu
yolo detect val model=best.pt data=wrist.yaml split=test imgsz=512 device="${GPU:-0}" plots=True project="$PWD/runs" name=test
yolo detect predict model=best.pt source=examples imgsz=512 device="${GPU:-0}" conf=0.25 iou=0.5 save_txt=True save_conf=True project="$PWD/runs" name=all
yolo detect predict model=best.pt source=examples imgsz=512 device="${GPU:-0}" conf=0.25 iou=0.5 classes=2 save_txt=True save_conf=True project="$PWD/runs" name=fracture
yolo export model=best.pt format=torchscript imgsz=512 device="${GPU:-0}"
