"""
Generate .npy detection files from detector output txt files + OSNet features.

This is the detector-based equivalent of gen_npy_osnet.py.
Instead of reading bboxes from gt/gt.txt, it reads from YOLO detector output txt files.

Sits between the detection step and the tracker:

  detect_ultralytics.py / detect_yolox.py
          │
          ▼  det_dir/Cam*.txt  (MOTChallenge: frame,-1,x,y,w,h,conf,-1,-1,-1)
          │
  gen_npy_from_det.py   ← this script
          │
          ▼  npy_dir/Cam*.npy  (same format as gen_npy_osnet.py output)
          │
  strong_sort.py

Usage:
  python scripts/gen_npy_from_det.py ^
      --det_dir   det_yolov8m ^
      --npy_dir   detections_yolov8m ^
      --model     osnet_x1_0 ^
      --weights   resources/networks/osnet_x1_0_msmt17_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth

  Optional:
    --data_dir   data/train      (default — needed to find img1/ frames)
    --cameras    Cam1 Cam2 Cam3  (default)
    --batch_size 64              (default)
    --conf       0.0             (minimum confidence to keep, 0 = keep all from txt)
"""

import os
import sys
import argparse
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from PIL import Image
from datetime import datetime

_repo_root = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _repo_root)
_torchreid_src = os.path.join(_repo_root, "deep-person-reid")
if os.path.isdir(_torchreid_src):
    sys.path.insert(0, _torchreid_src)

# Import encoder from sibling script
sys.path.insert(0, os.path.dirname(__file__))
from gen_npy_osnet import load_osnet_encoder


def process_camera(cam_dir, det_txt, output_npy, encoder, feat_dim, conf_thresh=0.0):
    img_dir = os.path.join(cam_dir, "img1")

    if not os.path.exists(det_txt):
        raise FileNotFoundError(f"Detection file not found: {det_txt}")

    det = np.loadtxt(det_txt, delimiter=",")
    if det.ndim == 1:
        det = det[np.newaxis, :]
    if len(det) == 0:
        print(f"  WARNING: no detections in {det_txt}, skipping")
        return

    # Confidence filter (col 6)
    if conf_thresh > 0.0:
        det = det[det[:, 6] >= conf_thresh]
        if len(det) == 0:
            print(f"  WARNING: all detections filtered by conf≥{conf_thresh}, skipping")
            return

    frames = sorted(set(det[:, 0].astype(int)))
    results = []

    for frame_idx in frames:
        img_path = os.path.join(img_dir, f"{frame_idx:06d}.jpg")
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  WARNING: cannot read {img_path}, skipping frame {frame_idx}")
            continue

        mask = det[:, 0].astype(int) == frame_idx
        rows = det[mask]
        bboxes = rows[:, 2:6]   # x, y, w, h

        feats = encoder(bgr, bboxes)    # (M, feat_dim)

        for i, row in enumerate(rows):
            # Output: [frame, -1, x, y, w, h, conf, -1, -1, -1, *features]
            entry = np.concatenate([
                [row[0], -1, row[2], row[3], row[4], row[5], row[6], -1, -1, -1],
                feats[i],
            ])
            results.append(entry)

    arr = np.array(results, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(output_npy)), exist_ok=True)
    np.save(output_npy, arr, allow_pickle=False)
    print(f"  Saved {len(results)} detections → {output_npy}  (shape {arr.shape})")


def main():
    parser = argparse.ArgumentParser(
        description="Generate .npy files from detector txt output + OSNet features"
    )
    parser.add_argument("--det_dir",    required=True,
                        help="Directory containing detection txt files (Cam1.txt, Cam2.txt, ...)")
    parser.add_argument("--npy_dir",    required=True,
                        help="Output directory for .npy files")
    parser.add_argument("--model",      default="osnet_x1_0",
                        help="OSNet model name (default: osnet_x1_0)")
    parser.add_argument("--weights",    required=True,
                        help="Path to OSNet .pth weights file")
    parser.add_argument("--data_dir",   default="data/train",
                        help="Root dataset directory containing Cam* folders")
    parser.add_argument("--cameras",    nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--conf",       type=float, default=0.0,
                        help="Min confidence threshold (0 = keep all, default: 0.0)")
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"OSNet weights not found: {args.weights}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading OSNet encoder ({args.model}, {device}) ...")
    encoder, feat_dim = load_osnet_encoder(args.model, args.weights, device, args.batch_size)

    print(datetime.now())
    for cam in args.cameras:
        cam_dir = os.path.join(args.data_dir, cam)
        det_txt = os.path.join(args.det_dir, f"{cam}.txt")
        out_npy = os.path.join(args.npy_dir, f"{cam}.npy")
        print(f"\nProcessing {cam} ...")
        process_camera(cam_dir, det_txt, out_npy, encoder, feat_dim, args.conf)

    print(f"\n{datetime.now()}")
    print(f"\nDone. .npy files → {args.npy_dir}")
    print(
        f"\nRun tracker:\n"
        f"  python strong_sort.py MyDataset val \\\n"
        f"      --dir_dataset {args.data_dir} --dir_dets {args.npy_dir} \\\n"
        f"      --dir_save results_{args.npy_dir.replace('detections_', '')} --EMA --MC --woC"
    )


if __name__ == "__main__":
    main()
