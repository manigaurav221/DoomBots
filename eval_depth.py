"""Validate depth.py against ML-H1_obstacles/labels/val ground-truth boxes and benchmark latency."""

from pathlib import Path
import random
import time

import cv2
import numpy as np

from depth import DepthEstimator, annotate_distances
from preprocess import load_image_bgr

VAL_IMG_DIR = Path("ML-H1_obstacles/images/val")
VAL_LBL_DIR = Path("ML-H1_obstacles/labels/val")
MODEL_PATH = "models/depth_v2_small.onnx"

CLASSES = {
    0: "power_line",
    1: "tower",
    2: "airplane",
    3: "helicopter",
    4: "drone",
    5: "bird",
}


def load_gt_detections(lbl_path: Path, img_shape: tuple[int, int]) -> list[dict]:
    h, w = img_shape[:2]
    detections = []
    for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
        cid_s, xc_s, yc_s, bw_s, bh_s = line.strip().split()
        cid = int(cid_s)
        xc, yc, bw, bh = float(xc_s), float(yc_s), float(bw_s), float(bh_s)
        x1 = max(0, int((xc - bw / 2.0) * w))
        y1 = max(0, int((yc - bh / 2.0) * h))
        x2 = min(w, int((xc + bw / 2.0) * w))
        y2 = min(h, int((yc + bh / 2.0) * h))
        detections.append(
            {
                "class_id": cid,
                "class_name": CLASSES[cid],
                "confidence": 1.0,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_norm": [xc, yc, bw, bh],
            }
        )
    return detections


def benchmark_sizes(sample_img: np.ndarray) -> None:
    print("=== LATENCY BENCHMARK ===")
    for size in (518, 392, 266):
        est = DepthEstimator(MODEL_PATH, input_size=size)
        _ = est.predict(sample_img)  # warmup
        t0 = time.perf_counter()
        runs = 5
        for _ in range(runs):
            _ = est.predict(sample_img)
        avg_ms = (time.perf_counter() - t0) / runs * 1000.0
        print(f"  input_size={size:3d} -> {avg_ms:.1f} ms/img")


def main() -> None:
    val_imgs = sorted(VAL_IMG_DIR.glob("*.jpg"))
    if not val_imgs:
        print("No validation images found.")
        return

    random.seed(42)
    sample_paths = random.sample(val_imgs, min(10, len(val_imgs)))

    first_img = load_image_bgr(sample_paths[0])
    benchmark_sizes(first_img)

    estimator = DepthEstimator(MODEL_PATH, input_size=392)
    print("\n=== VAL GROUND-TRUTH DISTANCE CHECK (input_size=392) ===")

    all_pairs: list[tuple[float, float]] = []
    for img_path in sample_paths:
        img = load_image_bgr(img_path)
        lbl_path = VAL_LBL_DIR / f"{img_path.stem}.txt"
        dets = load_gt_detections(lbl_path, img.shape[:2])

        depth_map = estimator.predict(img)
        assert depth_map.shape == img.shape[:2], f"Shape mismatch: {depth_map.shape}"
        assert depth_map.dtype == np.float32
        assert 0.0 <= depth_map.min() <= depth_map.max() <= 1.0

        annotated = annotate_distances(depth_map, dets, img.shape[:2])
        summary = ", ".join(
            f"{d['class_name']}(rel={d['rel_depth']:.2f}, {d['distance_m']:.1f}m)"
            for d in annotated[:4]
        )
        print(f"  {img_path.name}: {summary}")
        for d in annotated:
            all_pairs.append((d["rel_depth"], d["distance_m"]))

    if len(all_pairs) >= 2:
        rels = np.array([p[0] for p in all_pairs])
        dists = np.array([p[1] for p in all_pairs])
        corr = float(np.corrcoef(rels, dists)[0, 1])
        print(f"\nCorrelation(rel_depth, distance_m) across {len(all_pairs)} boxes: {corr:.3f} (expected negative)")


if __name__ == "__main__":
    main()
