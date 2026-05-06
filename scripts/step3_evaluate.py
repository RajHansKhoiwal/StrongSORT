"""
Step 3: Evaluate StrongSORT tracking results against ground truth.

Metrics computed (via motmetrics):
  MOTA   - Multi-Object Tracking Accuracy  (higher = better)
  MOTP   - Multi-Object Tracking Precision (lower = better, distance-based)
  IDF1   - ID F1 Score                     (higher = better)
  IDSW   - Identity Switches               (lower = better)
  FP     - False Positives
  FN     - False Negatives (Misses)
  Rcll   - Recall
  Prcn   - Precision
  MT     - Mostly Tracked  (>= 80% of life tracked)
  ML     - Mostly Lost     (<= 20% of life tracked)

Requirements:
  pip install motmetrics

Usage:
  python scripts/step3_evaluate.py
  python scripts/step3_evaluate.py --gt_dir data/train --pred_dir results --cameras Cam1 Cam2 Cam3
  python scripts/step3_evaluate.py --iou_threshold 0.5 --min_visibility 0.0
"""
import os
import argparse
import numpy as np

try:
    import motmetrics as mm
except ImportError:
    raise SystemExit(
        "motmetrics is not installed.\n"
        "Run:  pip install motmetrics"
    )


def load_mot_txt(path, is_gt=False, min_visibility=0.0, min_conf=0.0):
    """
    Load a MOT-format .txt file into a dict:  {frame_id -> list of (track_id, x, y, w, h)}

    GT columns:   frame, id, x, y, w, h, conf, class, visibility
    Pred columns: frame, id, x, y, w, h, conf, -1, -1, -1
    """
    data = {}
    if not os.path.exists(path):
        return data

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            frame = int(float(parts[0]))
            tid   = int(float(parts[1]))
            x, y  = float(parts[2]), float(parts[3])
            w, h  = float(parts[4]), float(parts[5])
            conf  = float(parts[6]) if len(parts) > 6 else 1.0

            if is_gt:
                visibility = float(parts[8]) if len(parts) > 8 else 1.0
                if conf < 1 or visibility < min_visibility:
                    continue  # skip "don't care" and occluded annotations
            else:
                if conf < min_conf:
                    continue

            data.setdefault(frame, []).append((tid, x, y, w, h))
    return data


def build_accumulator(gt_data, pred_data, iou_threshold):
    acc = mm.MOTAccumulator(auto_id=True)
    all_frames = sorted(set(list(gt_data.keys()) + list(pred_data.keys())))

    for frame in all_frames:
        gt_dets   = gt_data.get(frame, [])
        pred_dets = pred_data.get(frame, [])

        gt_ids   = [d[0] for d in gt_dets]
        pred_ids = [d[0] for d in pred_dets]

        # Convert (x,y,w,h) → (x1,y1,x2,y2) for IoU computation
        def to_xyxy(dets):
            if not dets:
                return np.empty((0, 4))
            return np.array([[d[1], d[2], d[1] + d[3], d[2] + d[4]] for d in dets])

        gt_boxes   = to_xyxy(gt_dets)
        pred_boxes = to_xyxy(pred_dets)

        if len(gt_boxes) > 0 and len(pred_boxes) > 0:
            dist = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=1.0 - iou_threshold)
        else:
            dist = np.full((len(gt_ids), len(pred_ids)), np.nan)

        acc.update(gt_ids, pred_ids, dist)

    return acc


def print_per_sequence(summary, mh):
    strsummary = mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap=mm.io.motchallenge_metric_names,
    )
    print(strsummary)


def main():
    parser = argparse.ArgumentParser(description="Evaluate StrongSORT results with MOT metrics")
    parser.add_argument("--gt_dir",    default="data/train",
                        help="Directory containing Cam*/gt/gt.txt")
    parser.add_argument("--pred_dir",  default="results",
                        help="Directory containing Cam*.txt prediction files")
    parser.add_argument("--cameras",   nargs="+", default=["Cam1", "Cam2", "Cam3"])
    parser.add_argument("--iou_threshold",  type=float, default=0.5,
                        help="IoU threshold for TP matching (default 0.5)")
    parser.add_argument("--min_visibility", type=float, default=0.0,
                        help="Skip GT entries with visibility below this value")
    args = parser.parse_args()

    metrics = [
        "num_frames", "mota", "motp", "idf1",
        "num_switches", "num_false_positives", "num_misses",
        "recall", "precision", "mostly_tracked", "mostly_lost",
    ]

    mh = mm.metrics.create()
    accumulators = []
    names = []

    for cam in args.cameras:
        gt_path   = os.path.join(args.gt_dir,  cam, "gt", "gt.txt")
        pred_path = os.path.join(args.pred_dir, f"{cam}.txt")

        if not os.path.exists(pred_path):
            print(f"  SKIP {cam}: prediction file not found at {pred_path}")
            continue
        if not os.path.exists(gt_path):
            print(f"  SKIP {cam}: GT file not found at {gt_path}")
            continue

        print(f"Evaluating {cam}...")
        gt_data   = load_mot_txt(gt_path,   is_gt=True,  min_visibility=args.min_visibility)
        pred_data = load_mot_txt(pred_path, is_gt=False)

        acc = build_accumulator(gt_data, pred_data, args.iou_threshold)
        accumulators.append(acc)
        names.append(cam)

    if not accumulators:
        print("\nNo results to evaluate. Check that prediction files exist in:", args.pred_dir)
        return

    print("\n" + "=" * 80)
    print("PER-SEQUENCE RESULTS")
    print("=" * 80)
    summary = mh.compute_many(accumulators, metrics=metrics, names=names, generate_overall=False)
    print_per_sequence(summary, mh)

    if len(accumulators) > 1:
        print("\n" + "=" * 80)
        print("OVERALL (all cameras combined)")
        print("=" * 80)
        summary_all = mh.compute_many(
            accumulators, metrics=metrics, names=names, generate_overall=True
        )
        overall = summary_all.loc[["OVERALL"]]
        print_per_sequence(overall, mh)


if __name__ == "__main__":
    main()
