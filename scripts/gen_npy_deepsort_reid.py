"""
Generate .npy detection files using the DeepSORT mars-small128 ReID model.

Adapts tools/generate_detections.py for the custom Cam1/2/3 GT dataset:
  - Removes the MOT17-only 'FRCNN' sequence filter
  - Adds TensorFlow 2.x compatibility (compat.v1 mode)
  - Reads bboxes directly from gt/gt.txt instead of det/det.txt
  - Writes one .npy per camera to --output_dir

ReID model: mars-small128.pb  (128-d cosine features, MARS pedestrian dataset)
Feature dim: 128   →  .npy shape (N, 138) = 10 header cols + 128 features

Download the model (~32 MB):
  https://drive.google.com/open?id=18fKzfqnqhqW3s9zwsCbnVJ5XF2JFeqMp
  Place it at:  resources/networks/mars-small128.pb
  (create the folder:  mkdir resources\\networks)

Usage:
  python scripts/gen_npy_deepsort_reid.py
  python scripts/gen_npy_deepsort_reid.py ^
      --model      resources/networks/mars-small128.pb ^
      --data_dir   data/train ^
      --output_dir detections_deepsort ^
      --cameras    Cam1 Cam2 Cam3

Run tracker after this:
  python strong_sort.py MyDataset val ^
      --dir_dataset data/train --dir_dets detections_deepsort ^
      --dir_save results_deepsort --EMA --MC --woC
"""

import os
import sys
import argparse
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── TF2 / TF1 compatibility ──────────────────────────────────────────────────
# tools/generate_detections.py was written for TF 1.x.
# We replicate its ImageEncoder / create_box_encoder here with compat.v1 so
# it works with both TF 1.x and TF 2.x without modifying the original file.

def _build_tf_encoder(model_path, input_name="images", output_name="features",
                      batch_size=32):
    """
    Load the frozen TF graph from mars-small128.pb and return an encoder.
    Mirrors tools/generate_detections.py::create_box_encoder with TF2 compat.
    """
    try:
        import tensorflow.compat.v1 as tf
        tf.disable_eager_execution()
        # In TF2, tf.compat.v1.gfile maps to tf.io.gfile; ensure it's present.
        if not hasattr(tf, "gfile"):
            tf.gfile = tf.io.gfile
    except (ImportError, AttributeError):
        try:
            import tensorflow as tf          # TF 1.x fallback
        except ImportError:
            raise SystemExit(
                "\n[ERROR] TensorFlow is not installed.\n"
                "Install with:  pip install tensorflow\n"
                "Then retry."
            )

    graph = tf.Graph()
    with graph.as_default():
        graph_def = tf.GraphDef()
        with tf.gfile.GFile(model_path, "rb") as fh:
            graph_def.ParseFromString(fh.read())
        tf.import_graph_def(graph_def, name="net")

    session = tf.Session(graph=graph)
    input_var  = graph.get_tensor_by_name(f"net/{input_name}:0")
    output_var = graph.get_tensor_by_name(f"net/{output_name}:0")

    image_shape = input_var.get_shape().as_list()[1:]   # e.g. [128, 64, 3]
    feature_dim = output_var.get_shape().as_list()[-1]  # 128
    print(f"  TF model loaded  |  input shape: {image_shape}  |  feature_dim: {feature_dim}")

    # Reuse extract_image_patch from tools/ (pure numpy, no TF dependency)
    from tools.generate_detections import extract_image_patch

    def encoder(bgr_image, boxes_xywh):
        """
        boxes_xywh: ndarray (M, 4) in (x, y, w, h) format.
        Returns ndarray (M, feature_dim).
        """
        patches = []
        for box in boxes_xywh:
            patch = extract_image_patch(bgr_image, box, image_shape[:2])
            if patch is None:
                patch = np.zeros(image_shape, dtype=np.uint8)
            patches.append(patch)

        patches_arr = np.asarray(patches, dtype=np.float32)  # (M, H, W, C)
        out = np.zeros((len(patches_arr), feature_dim), dtype=np.float32)

        # batch inference
        for start in range(0, len(patches_arr), batch_size):
            end   = start + batch_size
            batch = patches_arr[start:end]
            out[start:end] = session.run(
                output_var, feed_dict={input_var: batch}
            )
        return out

    return encoder, feature_dim


# ── GT → .npy loop ───────────────────────────────────────────────────────────

def process_camera(cam_dir, output_path, encoder, min_visibility=0.0):
    gt_path = os.path.join(cam_dir, "gt", "gt.txt")
    img_dir  = os.path.join(cam_dir, "img1")

    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT file not found: {gt_path}")

    # GT columns: frame, id, bb_left, bb_top, bb_w, bb_h, conf, class, visibility
    gt = np.loadtxt(gt_path, delimiter=",")
    if gt.ndim == 1:
        gt = gt[np.newaxis, :]
    gt = gt[gt[:, 8] > min_visibility]  # drop fully occluded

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

        feats = encoder(bgr, bboxes)  # (M, 128)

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
        description="Generate .npy files using DeepSORT mars-small128 ReID model "
                    "(wraps tools/generate_detections.py)"
    )
    parser.add_argument("--model",      default="resources/networks/mars-small128.pb",
                        help="Path to mars-small128.pb frozen TF graph")
    parser.add_argument("--data_dir",   default="data/train",
                        help="Directory containing Cam* sequence folders")
    parser.add_argument("--output_dir", default="detections_deepsort",
                        help="Output directory for .npy files")
    parser.add_argument("--cameras",    nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--batch_size", type=int, default=32,
                        help="TF inference batch size")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(
            f"\n[ERROR] Model file not found: {args.model}\n\n"
            "Download mars-small128.pb (~32 MB) from:\n"
            "  https://drive.google.com/open?id=18fKzfqnqhqW3s9zwsCbnVJ5XF2JFeqMp\n\n"
            f"Then place it at: {os.path.abspath(args.model)}\n"
            "  (run: mkdir resources\\networks  if the folder doesn't exist)"
        )

    print(f"Loading mars-small128 encoder from: {args.model}")
    encoder, feature_dim = _build_tf_encoder(args.model, batch_size=args.batch_size)
    print(f"  Feature dim: {feature_dim}  (cosine distance threshold should be ~0.3)")

    from datetime import datetime
    print(datetime.now())
    for cam in args.cameras:
        cam_dir = os.path.join(args.data_dir, cam)
        out     = os.path.join(args.output_dir, f"{cam}.npy")
        print(f"\nProcessing {cam}...")
        process_camera(cam_dir, out, encoder)

    print(f"\n{datetime.now()}")
    print(f"\nDone. .npy files written to: {args.output_dir}")
    print(
        f"\nRun tracker:\n"
        f"  python strong_sort.py MyDataset val \\\n"
        f"      --dir_dataset {args.data_dir} --dir_dets {args.output_dir} \\\n"
        f"      --dir_save results_deepsort --EMA --MC --woC"
    )


if __name__ == "__main__":
    main()
