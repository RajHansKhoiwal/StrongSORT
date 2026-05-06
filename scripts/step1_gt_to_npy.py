"""
Step 1: Convert GT .txt files to .npy detection files for StrongSORT.

Each .npy file has shape (N, 10 + feature_dim) with columns:
  [frame, -1, bb_left, bb_top, bb_w, bb_h, conf, -1, -1, -1, feat_0 ... feat_511]

Feature extraction uses a pretrained ResNet18 (torchvision, no extra downloads).
Pass --no_features to skip extraction and fill with zeros (IoU-only tracking).

Usage:
  python scripts/step1_gt_to_npy.py
  python scripts/step1_gt_to_npy.py --data_dir data/train --output_dir detections --cameras Cam1 Cam2 Cam3
  python scripts/step1_gt_to_npy.py --no_features   # skip CNN, zero-pad features
"""
import os
import argparse
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

FEATURE_DIM = 512  # ResNet18 global-avg-pool output


def build_extractor(device):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # Drop final FC layer; keep conv layers + adaptive avg pool → (N, 512, 1, 1)
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model.eval().to(device)
    return model


_transform = transforms.Compose([
    transforms.Resize((128, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def extract_features(model, img_bgr, bboxes_xywh, device, batch_size=64):
    """
    Crop each bbox from img_bgr and run through model.
    bboxes_xywh: ndarray (M, 4) in (x, y, w, h) format.
    Returns ndarray (M, FEATURE_DIM).
    """
    h, w = img_bgr.shape[:2]
    patches = []
    for x, y, bw, bh in bboxes_xywh:
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
        if x2 <= x1 or y2 <= y1:
            patches.append(torch.zeros(3, 128, 64))
            continue
        crop_rgb = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        patches.append(_transform(Image.fromarray(crop_rgb)))

    feats = []
    for start in range(0, len(patches), batch_size):
        batch = torch.stack(patches[start:start + batch_size]).to(device)
        with torch.no_grad():
            out = model(batch).squeeze(-1).squeeze(-1).cpu().numpy()
        feats.append(out)
    return np.vstack(feats)


def process_camera(cam_dir, output_path, model, device):
    gt_path = os.path.join(cam_dir, "gt", "gt.txt")
    img_dir = os.path.join(cam_dir, "img1")

    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT file not found: {gt_path}")

    # GT columns: frame, id, bb_left, bb_top, bb_w, bb_h, conf, class, visibility
    gt = np.loadtxt(gt_path, delimiter=",")
    if gt.ndim == 1:
        gt = gt[np.newaxis, :]

    # Filter out "don't care" / invisible annotations
    gt = gt[gt[:, 8] > 0]  # visibility > 0

    frames = sorted(set(gt[:, 0].astype(int)))
    results = []

    for frame_idx in frames:
        img_path = os.path.join(img_dir, f"{frame_idx:06d}.jpg")
        img = cv2.imread(img_path)
        if img is None:
            print(f"  WARNING: cannot read {img_path}, skipping frame {frame_idx}")
            continue

        mask = gt[:, 0].astype(int) == frame_idx
        rows = gt[mask]
        bboxes = rows[:, 2:6]  # bb_left, bb_top, bb_w, bb_h

        feats = extract_features(model, img, bboxes, device)

        for i, row in enumerate(rows):
            # [frame, -1, x, y, w, h, conf, -1, -1, -1, *features]
            entry = np.concatenate([
                [row[0], -1, row[2], row[3], row[4], row[5], row[6], -1, -1, -1],
                feats[i],
            ])
            results.append(entry)

    arr = np.array(results, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.save(output_path, arr, allow_pickle=False)
    print(f"  Saved {len(results)} detections → {output_path}")
    return len(results)


def process_camera_no_features(cam_dir, output_path, feature_dim=128):
    gt_path = os.path.join(cam_dir, "gt", "gt.txt")

    gt = np.loadtxt(gt_path, delimiter=",")
    if gt.ndim == 1:
        gt = gt[np.newaxis, :]

    gt = gt[gt[:, 8] > 0]
    N = len(gt)

    fixed = np.column_stack([
        gt[:, 0],                    # frame
        np.full(N, -1),              # -1
        gt[:, 2], gt[:, 3],          # bb_left, bb_top
        gt[:, 4], gt[:, 5],          # bb_w, bb_h
        gt[:, 6],                    # conf
        np.full(N, -1),              # -1
        np.full(N, -1),              # -1
        np.full(N, -1),              # -1
        np.zeros((N, feature_dim)),  # zero features
    ]).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.save(output_path, fixed, allow_pickle=False)
    print(f"  Saved {N} detections (zero features) → {output_path}")
    return N


def main():
    parser = argparse.ArgumentParser(description="Convert GT txt → StrongSORT .npy detection files")
    parser.add_argument("--data_dir", default="data/train",
                        help="Directory containing Cam* sequence folders")
    parser.add_argument("--output_dir", default="detections",
                        help="Output directory for .npy files")
    parser.add_argument("--cameras", nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--no_features", action="store_true",
                        help="Skip CNN extraction and use zero feature vectors "
                             "(only IoU-based tracking will work)")
    args = parser.parse_args()

    if args.no_features:
        print("Mode: zero features (IoU-only tracking)")
        for cam in args.cameras:
            cam_dir = os.path.join(args.data_dir, cam)
            out = os.path.join(args.output_dir, f"{cam}.npy")
            print(f"Processing {cam}...")
            process_camera_no_features(cam_dir, out)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Mode: ResNet18 features  |  device: {device}")
        print("Loading pretrained ResNet18...")
        model = build_extractor(device)
        for cam in args.cameras:
            cam_dir = os.path.join(args.data_dir, cam)
            out = os.path.join(args.output_dir, f"{cam}.npy")
            print(f"Processing {cam}...")
            process_camera(cam_dir, out, model, device)

    print("\nDone. .npy files written to:", args.output_dir)
    print("Verify with: python -c \"import numpy as np; a=np.load('detections/Cam1.npy'); print(a.shape)\"")


if __name__ == "__main__":
    main()
