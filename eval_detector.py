"""Evaluate ObstacleDetector accuracy (mAP@0.5), Contract A schema, and latency."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from detect import CLASS_NAMES, ObstacleDetector, match_and_estimate_motion
from preprocess import enhance_thin_wires

REQUIRED_KEYS = {"class_id", "class_name", "confidence", "bbox_xyxy", "bbox_norm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ML-H1 ObstacleDetector.")
    parser.add_argument(
        "--weights",
        type=str,
        default="models/yolo_mlh1.onnx",
        help="Path to .onnx or .pt weights",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="Dataset/ML-H1_obstacles/data.yaml",
        help="Path to data.yaml for mAP evaluation",
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="Dataset/ML-H1_obstacles/images/val",
        help="Directory of validation images for latency benchmark",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--limit", type=int, default=100, help="Max images for latency test")
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="Apply enhance_thin_wires() before ObstacleDetector.predict()",
    )
    parser.add_argument(
        "--skip-map",
        action="store_true",
        help="Skip Ultralytics val() mAP computation (run latency + schema check only)",
    )
    parser.add_argument(
        "--twist-dir",
        type=str,
        default=None,
        help="Optional directory with sample_pair_*_t.jpg / _t1.jpg pairs to verify Moving Threats",
    )
    parser.add_argument(
        "--twist-only",
        action="store_true",
        help="Run only Moving Threats pair verification (skip val latency and mAP)",
    )
    return parser.parse_args()


def validate_contract_a(detections: list[dict], img_w: int, img_h: int) -> None:
    """Assert every detection strictly matches Contract A."""
    for det in detections:
        missing = REQUIRED_KEYS - det.keys()
        if missing:
            raise AssertionError(f"Missing Contract A keys: {missing}")
        assert isinstance(det["class_id"], int) and 0 <= det["class_id"] < len(CLASS_NAMES)
        assert det["class_name"] == CLASS_NAMES[det["class_id"]]
        assert isinstance(det["confidence"], float) and 0.0 <= det["confidence"] <= 1.0
        x1, y1, x2, y2 = det["bbox_xyxy"]
        assert all(isinstance(v, int) for v in (x1, y1, x2, y2))
        assert 0 <= x1 <= x2 <= img_w and 0 <= y1 <= y2 <= img_h
        xc, yc, bw, bh = det["bbox_norm"]
        assert all(0.0 <= float(v) <= 1.0 for v in (xc, yc, bw, bh))


def benchmark_latency(
    detector: ObstacleDetector,
    val_dir: Path,
    limit: int,
    enhance: bool,
) -> None:
    """Measure per-image latency and verify Contract A output on validation images."""
    images = sorted(val_dir.glob("*.jpg"))[:limit]
    if not images:
        raise FileNotFoundError(f"No .jpg images found in {val_dir}")

    # Warmup
    warm_img = cv2.imread(str(images[0]))
    if enhance:
        warm_img = enhance_thin_wires(warm_img)
    for _ in range(3):
        detector.predict(warm_img)

    latencies_ms: list[float] = []
    total_boxes = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        inp = enhance_thin_wires(img) if enhance else img
        dets = detector.predict(inp)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        validate_contract_a(dets, w, h)
        latencies_ms.append(dt_ms)
        total_boxes += len(dets)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    print("\n=== Latency & Contract A Verification ===")
    print(f"Weights:         {detector.weights_path} ({detector.backend})")
    print(f"Enhance wires:   {enhance}")
    print(f"Images tested:   {len(arr)}")
    print(f"Total detections:{total_boxes}")
    print(f"Mean latency:    {arr.mean():.2f} ms")
    print(f"Median (p50):    {np.median(arr):.2f} ms")
    print(f"p95 latency:     {np.percentile(arr, 95):.2f} ms")


def evaluate_map(weights_path: Path, data_yaml: Path, imgsz: int) -> None:
    """Run Ultralytics validation for overall & per-class mAP@0.5."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path), task="detect")
    metrics = model.val(data=str(data_yaml.resolve()), imgsz=imgsz, verbose=False)
    box = metrics.box
    print("\n=== Validation mAP Summary ===")
    print(f"Overall mAP@0.5:      {box.map50:.4f}")
    print(f"Overall mAP@0.5:0.95: {box.map:.4f}")
    print(f"Mean Precision:       {box.mp:.4f}")
    print(f"Mean Recall:          {box.mr:.4f}")
    print("\nPer-class mAP@0.5:")
    for idx, name in enumerate(CLASS_NAMES):
        ap50 = float(box.ap50[idx]) if idx < len(box.ap50) else 0.0
        print(f"  {idx} ({name:11s}): {ap50:.4f}")


def verify_twist_pairs(detector: ObstacleDetector, twist_dir: Path, enhance: bool) -> None:
    """Verify Moving Threats frame-pair matching and evasive direction on sample pairs."""
    t_files = sorted(twist_dir.glob("*_t.jpg"))
    if not t_files:
        raise FileNotFoundError(f"No *_t.jpg pairs found in {twist_dir}")

    print("\n=== Moving Threats Frame-Pair Verification ===")
    for t_path in t_files:
        stem = t_path.name[:-6]
        t1_path = twist_dir / f"{stem}_t1.jpg"
        if not t1_path.exists():
            continue

        img_t = cv2.imread(str(t_path))
        img_t1 = cv2.imread(str(t1_path))
        if img_t is None or img_t1 is None:
            raise ValueError(f"Failed to load pair: {t_path.name}, {t1_path.name}")

        inp_t = enhance_thin_wires(img_t) if enhance else img_t
        inp_t1 = enhance_thin_wires(img_t1) if enhance else img_t1
        dets_t = detector.predict(inp_t)
        dets_t1 = detector.predict(inp_t1)
        records = match_and_estimate_motion(dets_t, dets_t1, img_t.shape[:2])

        if not records:
            print(f"  {stem}: NO MATCHED THREATS (t={len(dets_t)}, t1={len(dets_t1)})")
            continue
        top = records[0]
        print(
            f"  {stem}: {top['class_name']} | state={top['motion_state']} "
            f"(dir={top['crossing_dir']}) | area_ratio={top['area_ratio']:.2f}x | "
            f"dx={top['dx_px']:+.1f}px | evasive={top['evasive_side']}"
        )


def main() -> None:
    args = parse_args()
    detector = ObstacleDetector(
        weights_path=args.weights,
        imgsz=args.imgsz,
        conf_thresh=args.conf,
    )
    if args.twist_dir:
        verify_twist_pairs(detector=detector, twist_dir=Path(args.twist_dir), enhance=args.enhance)
        if args.twist_only:
            return
    benchmark_latency(
        detector=detector,
        val_dir=Path(args.val_dir),
        limit=args.limit,
        enhance=args.enhance,
    )
    if not args.skip_map:
        evaluate_map(Path(args.weights), Path(args.data), args.imgsz)


if __name__ == "__main__":
    main()
