"""
Run person detection using YOLOX.

Outputs one detection .txt per camera in MOTChallenge format:
  frame, -1, bb_left, bb_top, bb_w, bb_h, conf, -1, -1, -1

Installation (one-time):
  pip install yolox

  If pip install fails, install from source:
    git clone https://github.com/Megvii-BaseDetection/YOLOX
    cd YOLOX
    pip install -r requirements.txt
    pip install -e .
    cd ..

Download weights:
  https://github.com/Megvii-BaseDetection/YOLOX/releases
  Recommended: yolox_m.pth  (best speed/accuracy trade-off)
  Place in:    resources/networks/yolox_m.pth

Available exp names and their weights:
  yolox_nano   →  yolox_nano.pth   (input 416×416)
  yolox_tiny   →  yolox_tiny.pth   (input 416×416)
  yolox_s      →  yolox_s.pth      (input 640×640)
  yolox_m      →  yolox_m.pth      (input 640×640)  ← recommended
  yolox_l      →  yolox_l.pth      (input 640×640)
  yolox_x      →  yolox_x.pth      (input 640×640)

Usage:
  python scripts/detect_yolox.py ^
      --weights resources/networks/yolox_m.pth ^
      --exp_name yolox_m

  Optional:
    --det_dir   det_yolox            (default)
    --data_dir  data/train           (default)
    --cameras   Cam1 Cam2 Cam3       (default)
    --conf      0.3                  (confidence threshold, default)
    --nms       0.45                 (NMS threshold, default)
"""

import os
import sys
import argparse
import numpy as np
import cv2
import torch
from glob import glob

_repo_root = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _repo_root)
_yolox_src = os.path.join(_repo_root, "YOLOX")
if os.path.isdir(_yolox_src):
    sys.path.insert(0, _yolox_src)


def _preprocess(img_bgr, input_size):
    """Letterbox resize to input_size, returns (tensor, scale_ratio)."""
    h, w = img_bgr.shape[:2]
    th, tw = input_size
    r = min(th / h, tw / w)
    nh, nw = int(h * r), int(w * r)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((th, tw, 3), 114, dtype=np.uint8)
    padded[:nh, :nw] = resized
    tensor = torch.from_numpy(padded).permute(2, 0, 1).float().unsqueeze(0)
    return tensor, r


def detect_camera(cam_dir, output_txt, model, exp, conf_thresh, nms_thresh, device):
    from yolox.utils import postprocess

    img_dir = os.path.join(cam_dir, "img1")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    img_files = sorted(
        glob(os.path.join(img_dir, "*.jpg")) +
        glob(os.path.join(img_dir, "*.png"))
    )
    input_size = (exp.test_size[0], exp.test_size[1])
    os.makedirs(os.path.dirname(os.path.abspath(output_txt)), exist_ok=True)

    rows = []
    for img_path in img_files:
        frame_idx = int(os.path.splitext(os.path.basename(img_path))[0])
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  WARNING: cannot read {img_path}, skipping")
            continue

        tensor, ratio = _preprocess(bgr, input_size)
        tensor = tensor.to(device)

        with torch.no_grad():
            output = model(tensor)
            output = postprocess(output, exp.num_classes, conf_thresh, nms_thresh)

        if output[0] is None:
            continue

        dets = output[0].cpu().numpy()
        # YOLOX output columns: x1, y1, x2, y2, obj_conf, cls_conf, cls_id
        for det in dets:
            cls_id = int(det[6])
            if cls_id != 0:         # person only (COCO class 0)
                continue
            x1, y1, x2, y2 = det[:4] / ratio
            conf = float(det[4] * det[5])
            if conf < conf_thresh:
                continue
            x, y, w, h = float(x1), float(y1), float(x2 - x1), float(y2 - y1)
            rows.append(f"{frame_idx},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1")

    with open(output_txt, "w") as f:
        f.write("\n".join(rows))
    print(f"  Saved {len(rows)} detections → {output_txt}")


def main():
    parser = argparse.ArgumentParser(description="Person detection using YOLOX")
    parser.add_argument("--weights",  required=True,
                        help="Path to YOLOX .pth checkpoint")
    parser.add_argument("--exp_name", default="yolox_m",
                        choices=["yolox_nano", "yolox_tiny", "yolox_s",
                                 "yolox_m", "yolox_l", "yolox_x"],
                        help="YOLOX experiment name — must match the weights file (default: yolox_m)")
    parser.add_argument("--det_dir",  default="det_yolox")
    parser.add_argument("--data_dir", default="data/train")
    parser.add_argument("--cameras",  nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--conf",     type=float, default=0.3,
                        help="Confidence threshold (default: 0.3)")
    parser.add_argument("--nms",      type=float, default=0.45,
                        help="NMS IoU threshold (default: 0.45)")
    args = parser.parse_args()

    try:
        from yolox.exp import get_exp
    except ImportError:
        raise SystemExit(
            "\n[ERROR] YOLOX not installed.\n\n"
            "Install with:  pip install yolox\n\n"
            "Or from source:\n"
            "  git clone https://github.com/Megvii-BaseDetection/YOLOX\n"
            "  cd YOLOX && pip install -r requirements.txt && pip install -e . && cd ..\n\n"
            "Download weights from:\n"
            "  https://github.com/Megvii-BaseDetection/YOLOX/releases\n"
        )

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    exp = get_exp(None, args.exp_name)
    model = exp.get_model()
    ckpt = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    print(f"  YOLOX loaded  |  exp: {args.exp_name}  |  device: {device}")

    for cam in args.cameras:
        cam_dir = os.path.join(args.data_dir, cam)
        out_txt = os.path.join(args.det_dir, f"{cam}.txt")
        print(f"\nDetecting in {cam} ...")
        detect_camera(cam_dir, out_txt, model, exp, args.conf, args.nms, device)

    print(f"\nDone. Detection files → {args.det_dir}")
    print(
        f"\nNext step — extract OSNet features:\n"
        f"  python scripts/gen_npy_from_det.py \\\n"
        f"      --det_dir {args.det_dir} \\\n"
        f"      --npy_dir detections_{args.exp_name} \\\n"
        f"      --model osnet_x1_0 \\\n"
        f"      --weights resources/networks/<osnet_weights>.pth"
    )


if __name__ == "__main__":
    main()
