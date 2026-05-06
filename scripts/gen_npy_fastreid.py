"""
Generate .npy detection files using the FastReID BoT-S50 model.

Adapts others/generate_detections.py for the custom Cam1/2/3 GT dataset:
  - Removes the hardcoded Linux paths
  - Reads bboxes directly from gt/gt.txt instead of separate detection txt files
  - Handles FastReID import errors gracefully with setup instructions
  - Replicates the EXACT pixel-range transform from others/:
      ToTensor() then * 255.0  →  float [0, 255] (NOT normalised [0,1])

ReID model: BoT-S50 (Bag-of-Tricks, ResNet50 backbone, DukeMTMC pedestrian dataset)
Feature dim: 2048  →  .npy shape (N, 2058) = 10 header cols + 2048 features

Setup (one-time):
  1. Clone FastReID into the StrongSORT root (no pip install needed — used via sys.path):
       git clone https://github.com/JDAI-CV/fast-reid

  2. Install its dependencies:
       pip install faiss-cpu matplotlib prettytable easydict pyyaml yacs tabulate gdown

  2. Download DukeMTMC BoT-S50 weights from the FastReID Model Zoo:
       https://github.com/JDAI-CV/fast-reid/blob/master/MODEL_ZOO.md
       File: DukeMTMC / Bag of Tricks / bagtricks_R50 → model_best.pth

  3. Locate the config file inside the fast-reid repo:
       fast-reid/configs/DukeMTMC/bagtricks_R50.yml

Usage:
  python scripts/gen_npy_fastreid.py ^
      --config_file C:/path/to/fast-reid/configs/DukeMTMC/bagtricks_R50.yml ^
      --weights     C:/path/to/model_best.pth

  Optional overrides:
      --data_dir   data/train          (default)
      --output_dir detections_fastreid (default)
      --cameras    Cam1 Cam2 Cam3      (default)
      --batch_size 64                  (default)

Run tracker after this:
  python strong_sort.py MyDataset val ^
      --dir_dataset data/train --dir_dets detections_fastreid ^
      --dir_save results_fastreid --BoT --EMA --MC --woC
  (use --BoT to raise cosine threshold to 0.4, matching BoT feature scale)
"""

import os
import sys
import argparse
import numpy as np
import cv2
import torch
from torchvision import transforms
from PIL import Image
from datetime import datetime

_repo_root  = os.path.join(os.path.dirname(__file__), "..")
_fastreid_root = os.path.join(_repo_root, "fast-reid")
sys.path.insert(0, _repo_root)
# FastReID has no setup.py — add its folder directly to sys.path
sys.path.insert(0, _fastreid_root)


# ── FastReID model loader ─────────────────────────────────────────────────────
# Mirrors others/generate_detections.py::get_model() and get_transform(),
# but parameterised and with a clear error if FastReID is not installed.

def _load_fastreid_model(config_file, weights_path):
    """
    Build and return (model, device) using the FastReID API.
    Corresponds to others/generate_detections.py::get_model().
    """
    try:
        from fastreid.config import get_cfg
        from fastreid.utils.checkpoint import Checkpointer
        from fastreid.engine import DefaultTrainer
    except ImportError:
        raise SystemExit(
            "\n[ERROR] FastReID not found.\n\n"
            "FastReID has no setup.py — it is used via sys.path.\n"
            "This script expects the repo at:  fast-reid/  (inside StrongSORT root)\n\n"
            "If it is not there yet:\n"
            "  git clone https://github.com/JDAI-CV/fast-reid\n\n"
            "Then install its dependencies:\n"
            "  pip install faiss-cpu matplotlib prettytable easydict pyyaml yacs tabulate gdown\n\n"
            "Then retry — no pip install -e needed."
        )

    if not os.path.exists(config_file):
        raise FileNotFoundError(
            f"\n[ERROR] Config file not found: {config_file}\n"
            "Expected path inside the fast-reid repo, e.g.:\n"
            "  fast-reid/configs/DukeMTMC/bagtricks_R50.yml"
        )
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"\n[ERROR] Weights file not found: {weights_path}\n"
            "Download from FastReID Model Zoo:\n"
            "  https://github.com/JDAI-CV/fast-reid/blob/master/MODEL_ZOO.md\n"
            "  DukeMTMC → Bag of Tricks → bagtricks_R50 → model_best.pth"
        )

    cfg = get_cfg()
    cfg.merge_from_file(config_file)
    cfg.defrost()
    cfg.MODEL.BACKBONE.PRETRAIN = False   # don't re-download ImageNet weights
    cfg.MODEL.WEIGHTS           = weights_path
    cfg.OUTPUT_DIR              = "tmp_fastreid_log"
    cfg.freeze()

    model = DefaultTrainer.build_model(cfg)
    Checkpointer(model).load(weights_path)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"  FastReID BoT-S50 loaded on {device}")
    return model, device


def _get_transform(size=(256, 128)):
    """
    Replicates others/generate_detections.py::get_transform() exactly.
    Note: normalisation is intentionally OMITTED (commented out in original).
    The model expects float pixel values in [0, 255], not [0, 1].
    """
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        # Normalise is SKIPPED — original code multiplies by 255 after ToTensor
    ])


# ── Feature extraction ────────────────────────────────────────────────────────

def _extract_features(model, img_bgr, bboxes_xywh, device,
                      transform, batch_size=64):
    """
    Crop each bbox, apply transform * 255 (pixel-range float), run inference.
    Mirrors the frame-level loop in others/generate_detections.py.

    Returns ndarray (M, feature_dim).
    """
    h, w = img_bgr.shape[:2]
    patches = []

    for x, y, bw, bh in bboxes_xywh:
        x1, y1 = max(0, int(x)),        max(0, int(y))
        x2, y2 = min(w, int(x + bw)),   min(h, int(y + bh))

        if x2 <= x1 or y2 <= y1:
            # Degenerate bbox → zero patch (same shape as a valid crop after resize)
            patches.append(torch.zeros(3, 256, 128))
            continue

        # PIL crop: (left, upper, right, lower)
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        patch   = pil_img.crop((x1, y1, x2, y2))
        # others/ does: transform(patch) * 255.0
        patches.append(transform(patch) * 255.0)

    feats = []
    for start in range(0, len(patches), batch_size):
        batch = torch.stack(patches[start:start + batch_size]).to(device)
        with torch.no_grad():
            out = model(batch).detach().cpu().numpy()
        feats.append(out)

    return np.vstack(feats) if feats else np.empty((0, 0))


# ── GT → .npy loop ───────────────────────────────────────────────────────────

def process_camera(cam_dir, output_path, model, device, transform,
                   batch_size=64, min_visibility=0.0):
    gt_path = os.path.join(cam_dir, "gt", "gt.txt")
    img_dir  = os.path.join(cam_dir, "img1")

    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT file not found: {gt_path}")

    # GT columns: frame, id, bb_left, bb_top, bb_w, bb_h, conf, class, visibility
    gt = np.loadtxt(gt_path, delimiter=",")
    if gt.ndim == 1:
        gt = gt[np.newaxis, :]
    gt = gt[gt[:, 8] > min_visibility]

    frames  = sorted(set(gt[:, 0].astype(int)))
    results = []

    for frame_idx in frames:
        img_path = os.path.join(img_dir, f"{frame_idx:06d}.jpg")
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  WARNING: cannot read {img_path}, skipping frame {frame_idx}")
            continue

        mask   = gt[:, 0].astype(int) == frame_idx
        rows   = gt[mask]
        bboxes = rows[:, 2:6]  # x, y, w, h

        feats = _extract_features(model, bgr, bboxes, device, transform, batch_size)

        for i, row in enumerate(rows):
            # Output row: [frame, -1, x, y, w, h, conf, -1, -1, -1, *features]
            entry = np.concatenate([
                [row[0], -1, row[2], row[3], row[4], row[5], row[6], -1, -1, -1],
                feats[i],
            ])
            results.append(entry)

    arr = np.array(results, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.save(output_path, arr, allow_pickle=False)
    print(f"  Saved {len(results)} detections → {output_path}  (shape {arr.shape})")


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate .npy files using FastReID BoT-S50 ReID model "
                    "(wraps others/generate_detections.py)"
    )
    parser.add_argument("--config_file", required=True,
                        help="Path to FastReID YAML config, e.g. "
                             "fast-reid/configs/DukeMTMC/bagtricks_R50.yml")
    parser.add_argument("--weights",     required=True,
                        help="Path to BoT-S50 checkpoint (model_best.pth)")
    parser.add_argument("--data_dir",    default="data/train",
                        help="Directory containing Cam* sequence folders")
    parser.add_argument("--output_dir",  default="detections_fastreid",
                        help="Output directory for .npy files")
    parser.add_argument("--cameras",     nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--batch_size",  type=int, default=64,
                        help="Inference batch size")
    args = parser.parse_args()

    print("Loading FastReID BoT-S50 model...")
    model, device = _load_fastreid_model(args.config_file, args.weights)
    transform = _get_transform(size=(256, 128))

    # Log feature dim from a dummy forward pass
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 256, 128).to(device)
        feat_dim = model(dummy).shape[-1]
    print(f"  Feature dim: {feat_dim}  (.npy will have {feat_dim + 10} columns)")

    print(datetime.now())
    for cam in args.cameras:
        cam_dir = os.path.join(args.data_dir, cam)
        out     = os.path.join(args.output_dir, f"{cam}.npy")
        print(f"\nProcessing {cam}...")
        process_camera(cam_dir, out, model, device, transform, args.batch_size)

    print(f"\n{datetime.now()}")
    print(f"\nDone. .npy files written to: {args.output_dir}")
    print(
        f"\nRun tracker (use --BoT to set cosine threshold=0.4 for BoT features):\n"
        f"  python strong_sort.py MyDataset val \\\n"
        f"      --dir_dataset {args.data_dir} --dir_dets {args.output_dir} \\\n"
        f"      --dir_save results_fastreid --BoT --EMA --MC --woC"
    )


if __name__ == "__main__":
    main()
