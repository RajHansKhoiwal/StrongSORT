"""
Generate .npy detection files using OSNet ReID model.

OSNet (Omni-Scale Network) is a lightweight, purpose-built person ReID model.
This script is the PyTorch equivalent of tools/generate_detections.py —
it replaces the TF ImageEncoder + create_box_encoder with an OSNet encoder
and adapts generate_detections() to read from gt/gt.txt directly.

Key differences from tools/generate_detections.py:
  - PyTorch instead of TensorFlow (no .pb file needed)
  - OSNet instead of mars-small128 → 512-d features
  - Standard ImageNet normalisation  (mean/std, NOT pixel-range [0,255])
  - Reads bboxes from gt/gt.txt instead of det/det.txt
  - No FRCNN sequence filter — works with any camera names

OSNet variants and pretrained datasets:
  Model         Feature-dim   Speed     Accuracy
  osnet_x1_0    512-d         Medium    Best ← recommended
  osnet_x0_75   512-d         Fast      Good
  osnet_x0_5    512-d         Faster    Moderate
  osnet_x0_25   512-d         Fastest   Lower

  Pretrained dataset choices (--dataset):
    msmt17      Outdoor + indoor, 15 cameras, most diverse  ← recommended
    dukemtmc    Outdoor campus, 8 cameras
    market1501  Indoor mall, 6 cameras

Installation (one-time):
    pip install torchreid

  If pip install fails, install from source:
    git clone https://github.com/KaiyangZhou/deep-person-reid
    cd deep-person-reid
    pip install -r requirements.txt
    pip install -e .

Weights:
  Option A — Auto-download (default):
    python scripts/gen_npy_osnet.py --dataset msmt17
    Weights are saved to resources/networks/ and reused on next run.

  Option B — Use a local .pth file:
    python scripts/gen_npy_osnet.py --weights resources/networks/osnet_x1_0_msmt17.pth

Run tracker after this:
  python strong_sort.py MyDataset val ^
      --dir_dataset data/train --dir_dets detections_osnet ^
      --dir_save results_osnet --EMA --MC --woC
  (OSNet features use cosine distance; default threshold 0.3 is correct — do NOT use --BoT)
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── OSNet model zoo URLs (from KaiyangZhou/deep-person-reid) ─────────────────
_WEIGHTS_URLS = {
    "osnet_x1_0": {
        "imagenet":   "https://drive.google.com/uc?id=1LaG1EJpHrxdAxKnSCJ_i0u-nbxSAeiFY",
        "market1501": "https://drive.google.com/uc?id=1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA",
        "dukemtmc":   "https://drive.google.com/uc?id=1XPEFGi1I_d9MzwMrZCbFaUOEXzHGZL2C",
        "msmt17":     "https://drive.google.com/uc?id=112EMUfGPAeD7pk5I6sOJqjYJGmLSCIVg",
    },
    "osnet_x0_75": {
        "imagenet":   "https://drive.google.com/uc?id=1ozRaDSQw_EQ8_93OUmjDbvLXw9TnfPer",
        "market1501": "https://drive.google.com/uc?id=1IE3KRaTPV3cjnfACUMjAUVZKN-FkjgoF",
        "dukemtmc":   "https://drive.google.com/uc?id=1LNGQkJqDJcuKsngBCRHznoS1SZpQmfvE",
        "msmt17":     "https://drive.google.com/uc?id=1acITKAMZkLzRWTm3m6Z2mdOvP2xyBKO5",
    },
    "osnet_x0_5": {
        "imagenet":   "https://drive.google.com/uc?id=1PLB9rgqrUM7blFBgR9sGOBMYVCk5RpB5",
        "market1501": "https://drive.google.com/uc?id=1KoUVqBPHZAXknt9K3kpEdqZOaQxo47GS",
        "dukemtmc":   "https://drive.google.com/uc?id=1A5CbPLANqXAu5Kl1mNQdaXNdP-MVrAGH",
        "msmt17":     "https://drive.google.com/uc?id=1U3tYNVTM2WmrIOs9ECk7SSTFaLjbC5g3",
    },
    "osnet_x0_25": {
        "imagenet":   "https://drive.google.com/uc?id=1z1UghYvOTtjx7kEoRfmqSMu-z62J6MAj",
        "market1501": "https://drive.google.com/uc?id=1GxCJMFMKalGYTqJmUYlBDJxp4-yD4GRz",
        "dukemtmc":   "https://drive.google.com/uc?id=19a1r8IhQJOPOGYr1i9OxvqkYfcBkr4F2",
        "msmt17":     "https://drive.google.com/uc?id=1BBlRiAa97PVbIFvHDxfWtyRhqFOdIEm3",
    },
}


# ── Model loading ─────────────────────────────────────────────────────────────

def _download_weights(model_name, dataset, save_dir="resources/networks"):
    try:
        import gdown
    except ImportError:
        raise SystemExit(
            "\n[ERROR] gdown not installed.\n"
            "Install with:  pip install gdown\n"
            "Or download weights manually from the torchreid model zoo:\n"
            "  https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO\n"
            "Then pass the path with:  --weights path/to/file.pth"
        )

    if model_name not in _WEIGHTS_URLS or dataset not in _WEIGHTS_URLS[model_name]:
        raise ValueError(
            f"No URL registered for {model_name} + {dataset}.\n"
            f"Available: {list(_WEIGHTS_URLS.get(model_name, {}).keys())}"
        )

    url       = _WEIGHTS_URLS[model_name][dataset]
    filename  = f"{model_name}_{dataset}.pth"
    save_path = os.path.join(save_dir, filename)

    if os.path.exists(save_path):
        print(f"  Weights already cached: {save_path}")
        return save_path

    os.makedirs(save_dir, exist_ok=True)
    print(f"  Downloading {model_name} ({dataset}) → {save_path} ...")
    gdown.download(url, save_path, quiet=False)
    return save_path


def load_osnet_encoder(model_name, weights_path, device, batch_size=64):
    """
    OSNet equivalent of tools/generate_detections.py::create_box_encoder().
    Returns an encoder(bgr_image, boxes_xywh) → ndarray(M, 512) callable.
    """
    try:
        import torchreid
    except ImportError:
        raise SystemExit(
            "\n[ERROR] torchreid is not installed.\n\n"
            "Install with:  pip install torchreid\n\n"
            "If that fails (build issues), install from source:\n"
            "  git clone https://github.com/KaiyangZhou/deep-person-reid\n"
            "  cd deep-person-reid\n"
            "  pip install -r requirements.txt\n"
            "  pip install -e .\n"
        )

    model = torchreid.models.build_model(
        name=model_name,
        num_classes=1,       # irrelevant — we extract features, not logits
        pretrained=False,    # weights loaded separately below
        loss="softmax",
    )
    torchreid.utils.load_pretrained_weights(model, weights_path)
    model.eval().to(device)

    # Verify feature dim from a dummy forward pass
    with torch.no_grad():
        feat_dim = model(torch.zeros(1, 3, 256, 128).to(device)).shape[-1]
    print(f"  OSNet loaded  |  model: {model_name}  |  feature_dim: {feat_dim}  |  device: {device}")

    # ImageNet normalisation — OSNet was trained with standard normalisation,
    # unlike FastReID which uses pixel-range [0,255].
    _transform = T.Compose([
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def encoder(bgr_image, boxes_xywh):
        """
        Direct equivalent of create_box_encoder()'s inner encoder() function.
        bgr_image  : (H, W, 3) numpy array in BGR order (from cv2.imread)
        boxes_xywh : (M, 4) array of bboxes in (x, y, w, h) format
        Returns    : (M, feat_dim) float32 ndarray
        """
        h, w = bgr_image.shape[:2]
        patches = []

        for x, y, bw, bh in boxes_xywh:
            x1, y1 = max(0, int(x)),       max(0, int(y))
            x2, y2 = min(w, int(x + bw)),  min(h, int(y + bh))

            if x2 <= x1 or y2 <= y1:
                # Degenerate bbox — mirror the fallback in tools/ (random patch)
                patches.append(torch.zeros(3, 256, 128))
                continue

            crop_rgb = cv2.cvtColor(bgr_image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            patches.append(_transform(Image.fromarray(crop_rgb)))

        feats = []
        for start in range(0, len(patches), batch_size):
            batch = torch.stack(patches[start:start + batch_size]).to(device)
            with torch.no_grad():
                out = model(batch).cpu().numpy()
            feats.append(out)

        return np.vstack(feats) if feats else np.empty((0, feat_dim), dtype=np.float32)

    return encoder, feat_dim


# ── GT → .npy  (adapted from generate_detections() in tools/) ────────────────

def process_camera(cam_dir, output_path, encoder, min_visibility=0.0):
    """
    Adapted from tools/generate_detections.py::generate_detections().
    Changes:
      - Reads from gt/gt.txt instead of det/det.txt
      - No FRCNN filter
      - Works with any camera folder name
    """
    gt_path = os.path.join(cam_dir, "gt", "gt.txt")
    img_dir  = os.path.join(cam_dir, "img1")

    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT file not found: {gt_path}")

    # GT columns: frame, id, bb_left, bb_top, bb_w, bb_h, conf, class, visibility
    gt = np.loadtxt(gt_path, delimiter=",")
    if gt.ndim == 1:
        gt = gt[np.newaxis, :]
    gt = gt[gt[:, 8] > min_visibility]   # skip fully-occluded annotations

    frames  = sorted(set(gt[:, 0].astype(int)))
    results = []

    for frame_idx in frames:
        img_path = os.path.join(img_dir, f"{frame_idx:06d}.jpg")
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  WARNING: cannot read {img_path}, skipping")
            continue

        mask   = gt[:, 0].astype(int) == frame_idx
        rows   = gt[mask]
        bboxes = rows[:, 2:6]                     # x, y, w, h

        feats  = encoder(bgr, bboxes)             # (M, feat_dim)

        for i, row in enumerate(rows):
            # Output format mirrors tools/generate_detections.py:
            # [frame, -1, x, y, w, h, conf, -1, -1, -1, *features]
            entry = np.concatenate([
                [row[0], -1, row[2], row[3], row[4], row[5], row[6], -1, -1, -1],
                feats[i],
            ])
            results.append(entry)

    arr = np.array(results, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.save(output_path, arr, allow_pickle=False)
    print(f"  Saved {len(results)} detections → {output_path}  (shape {arr.shape})")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate .npy files using OSNet ReID "
                    "(PyTorch equivalent of tools/generate_detections.py)"
    )
    parser.add_argument("--model",      default="osnet_x1_0",
                        choices=list(_WEIGHTS_URLS.keys()),
                        help="OSNet variant (default: osnet_x1_0)")
    parser.add_argument("--dataset",    default="msmt17",
                        choices=["market1501", "dukemtmc", "msmt17", "imagenet"],
                        help="Pretrained dataset — used for auto-download if "
                             "--weights is not provided (default: msmt17)")
    parser.add_argument("--weights",    default=None,
                        help="Path to a local .pth file. If given, skips auto-download.")
    parser.add_argument("--data_dir",   default="data/train")
    parser.add_argument("--output_dir", default="detections_osnet")
    parser.add_argument("--cameras",    nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    # Resolve weights path
    if args.weights is None:
        weights_path = _download_weights(args.model, args.dataset)
    else:
        weights_path = args.weights
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading OSNet encoder  ({args.model}, {args.dataset}, {device}) ...")
    encoder, feat_dim = load_osnet_encoder(
        args.model, weights_path, device, args.batch_size
    )

    print(datetime.now())
    for cam in args.cameras:
        cam_dir = os.path.join(args.data_dir, cam)
        out     = os.path.join(args.output_dir, f"{cam}.npy")
        print(f"\nProcessing {cam}...")
        process_camera(cam_dir, out, encoder)

    print(f"\n{datetime.now()}")
    print(f"\nDone. .npy files → {args.output_dir}")
    print(
        f"\nRun tracker:"
        f"\n  python strong_sort.py MyDataset val"
        f"\n      --dir_dataset {args.data_dir} --dir_dets {args.output_dir}"
        f"\n      --dir_save results_osnet --EMA --MC --woC"
        f"\n"
        f"\n  NOTE: do NOT add --BoT — OSNet uses default cosine threshold 0.3"
    )


if __name__ == "__main__":
    main()
