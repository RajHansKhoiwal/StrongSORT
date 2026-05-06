"""
Run person detection using Ultralytics models (YOLOv8, YOLOv9, YOLOv11).

Outputs one detection .txt per camera in MOTChallenge format:
  frame, -1, bb_left, bb_top, bb_w, bb_h, conf, -1, -1, -1

Installation (one-time):
  pip install ultralytics

Model weights are auto-downloaded on first run.

Supported models:
  YOLOv8:  yolov8n.pt  yolov8s.pt  yolov8m.pt  yolov8l.pt  yolov8x.pt
  YOLOv9:  yolov9c.pt  yolov9e.pt
  YOLOv11: yolo11n.pt  yolo11s.pt  yolo11m.pt  yolo11l.pt  yolo11x.pt

Usage:
  python scripts/detect_ultralytics.py --model yolov8m.pt
  python scripts/detect_ultralytics.py --model yolov9c.pt  --det_dir det_yolov9c
  python scripts/detect_ultralytics.py --model yolo11m.pt  --det_dir det_yolo11m

  Optional:
    --data_dir  data/train          (default)
    --cameras   Cam1 Cam2 Cam3      (default)
    --conf      0.3                 (confidence threshold, default)
    --imgsz     1280                (inference size, default)
"""

import os
import sys
import argparse
from glob import glob

def detect_camera(cam_dir, output_txt, model, conf_thresh, img_size):
    img_dir = os.path.join(cam_dir, "img1")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    img_files = sorted(
        glob(os.path.join(img_dir, "*.jpg")) +
        glob(os.path.join(img_dir, "*.png"))
    )
    if not img_files:
        raise FileNotFoundError(f"No images in {img_dir}")

    os.makedirs(os.path.dirname(os.path.abspath(output_txt)), exist_ok=True)

    rows = []
    for img_path in img_files:
        frame_idx = int(os.path.splitext(os.path.basename(img_path))[0])

        results = model.predict(
            source=img_path,
            classes=[0],        # person only (COCO class 0)
            conf=conf_thresh,
            imgsz=img_size,
            verbose=False,
        )

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
            conf = float(box.conf[0].cpu())
            x, y, w, h = x1, y1, x2 - x1, y2 - y1
            rows.append(f"{frame_idx},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1")

    with open(output_txt, "w") as f:
        f.write("\n".join(rows))
    print(f"  Saved {len(rows)} detections → {output_txt}")


def main():
    parser = argparse.ArgumentParser(
        description="Person detection via Ultralytics (YOLOv8 / YOLOv9 / YOLOv11)"
    )
    parser.add_argument("--model",    default="yolov8m.pt",
                        help="Ultralytics model name or path to .pt file (default: yolov8m.pt)")
    parser.add_argument("--det_dir",  default=None,
                        help="Output dir for detection txt files. "
                             "Default: det_<model_stem>  e.g. det_yolov8m")
    parser.add_argument("--data_dir", default="data/train")
    parser.add_argument("--cameras",  nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--conf",     type=float, default=0.3,
                        help="Confidence threshold (default: 0.3)")
    parser.add_argument("--imgsz",    type=int,   default=1280,
                        help="Inference image size (default: 1280)")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit(
            "\n[ERROR] ultralytics not installed.\n"
            "Install with:  pip install ultralytics\n"
        )

    if args.det_dir is None:
        stem = os.path.splitext(os.path.basename(args.model))[0]
        args.det_dir = f"det_{stem}"

    print(f"Loading {args.model} ...")
    model = YOLO(args.model)

    for cam in args.cameras:
        cam_dir = os.path.join(args.data_dir, cam)
        out_txt = os.path.join(args.det_dir, f"{cam}.txt")
        print(f"\nDetecting in {cam} ...")
        detect_camera(cam_dir, out_txt, model, args.conf, args.imgsz)

    print(f"\nDone. Detection files → {args.det_dir}")
    print(
        f"\nNext step — extract OSNet features:\n"
        f"  python scripts/gen_npy_from_det.py \\\n"
        f"      --det_dir {args.det_dir} \\\n"
        f"      --npy_dir detections_{args.det_dir.replace('det_', '')} \\\n"
        f"      --model osnet_x1_0 \\\n"
        f"      --weights resources/networks/<osnet_weights>.pth"
    )


if __name__ == "__main__":
    main()
