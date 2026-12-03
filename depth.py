"""Monocular depth estimation (Depth Anything V2 Small ONNX) and metric distance scaler."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Typical real-world reference sizes (meters) for pinhole distance calibration
CLASS_SIZE_M: dict[str, tuple[float, str]] = {
    "power_line": (3.0, "diag"),
    "tower": (28.0, "h"),
    "airplane": (30.0, "max"),
    "helicopter": (12.0, "max"),
    "drone": (0.6, "max"),
    "bird": (0.4, "max"),
}


def _snap_to_14(size: int) -> int:
    """Snap input dimension to the nearest positive multiple of 14 (ViT-S patch size)."""
    return max(14, int(round(size / 14) * 14))


class DepthEstimator:
    """ONNX Runtime wrapper for Depth Anything V2 Small."""

    def __init__(self, model_path: str = "models/depth_v2_small.onnx", input_size: int = 518) -> None:
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Depth ONNX model not found: {model_file}")

        self.input_size = _snap_to_14(input_size)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_file), sess_options=sess_opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC)
        norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return HxW float32 relative inverse-depth map normalized to [0.0 (far), 1.0 (near)]."""
        orig_h, orig_w = img_bgr.shape[:2]
        inp = self._preprocess(img_bgr)
        raw_depth = self.session.run([self.output_name], {self.input_name: inp})[0][0]

        d_min = float(raw_depth.min())
        d_max = float(raw_depth.max())
        if d_max - d_min > 1e-6:
            rel_depth = (raw_depth - d_min) / (d_max - d_min)
        else:
            rel_depth = np.zeros_like(raw_depth, dtype=np.float32)

        resized = cv2.resize(rel_depth.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return np.clip(resized, 0.0, 1.0).astype(np.float32)


def extract_inner_bbox_depth(depth_map: np.ndarray, bbox_xyxy: Iterable[float]) -> float:
    """
    Extract median relative depth from the central 45% of a bounding box to avoid sky bleed.
    Clamps crop dimensions to >= 1 px for thin wires or tiny objects.
    """
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))

    bw = x2 - x1
    bh = y2 - y1
    mx = int(bw * 0.275)
    my = int(bh * 0.275)

    cx1 = min(x2 - 1, x1 + mx)
    cy1 = min(y2 - 1, y1 + my)
    cx2 = max(cx1 + 1, x2 - mx)
    cy2 = max(cy1 + 1, y2 - my)

    crop = depth_map[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = depth_map[y1:y2, x1:x2]
    return float(np.median(crop))


def estimate_distance_meters(
    rel_depth: float,
    bbox_xyxy: Iterable[float],
    class_name: str,
    img_shape: tuple[int, ...],
    fov_deg: float = 84.0,
) -> float:
    """
    Fuse normalized relative inverse depth [0..1] with pinhole camera geometry (FOV ~ 84 deg)
    and typical physical object sizes to estimate metric distance in meters.
    """
    img_h, img_w = img_shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))

    focal_px = (img_w * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    real_m, mode = CLASS_SIZE_M.get(class_name, (2.0, "max"))
    if mode == "h":
        ref_px = bh
    elif mode == "diag":
        ref_px = math.hypot(bw, bh) * 0.35
    else:
        ref_px = max(bw, bh)

    d_pinhole = (real_m * focal_px) / max(ref_px, 1.0)
    d_pinhole = float(np.clip(d_pinhole, 1.5, 450.0))

    # Map relative inverse depth (1.0=near, 0.0=far) to a smooth monocular distance prior
    rel_clamped = float(np.clip(rel_depth, 0.02, 0.99))
    d_monocular = float(np.clip(4.0 / (rel_clamped ** 1.35), 2.0, 400.0))

    # Geometric blend in log space keeps estimates smooth and monotonic
    blended = math.exp(0.55 * math.log(d_pinhole) + 0.45 * math.log(d_monocular))
    return round(float(np.clip(blended, 1.0, 500.0)), 2)


def annotate_distances(
    depth_map: np.ndarray,
    detections: list[dict],
    img_shape: tuple[int, ...],
) -> list[dict]:
    """Add 'rel_depth' (float) and 'distance_m' (float) to each detection dict."""
    annotated: list[dict] = []
    for det in detections:
        bbox = det["bbox_xyxy"]
        rel_d = extract_inner_bbox_depth(depth_map, bbox)
        dist_m = estimate_distance_meters(rel_d, bbox, det["class_name"], img_shape)
        updated = dict(det)
        updated["rel_depth"] = round(rel_d, 4)
        updated["distance_m"] = dist_m
        annotated.append(updated)
    return annotated


def _box_iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def annotate_motion_depth(
    dets_t: list[dict],
    dets_t1: list[dict],
) -> list[dict]:
    """Match detections across frames t and t+1 to compute ``delta_distance_m``.

    ``delta_distance_m = distance_t1 - distance_t`` (< 0 confirms approach) acts
    as a secondary depth signal alongside bounding-box ``area_ratio``.
    """
    used_t: set[int] = set()
    annotated: list[dict] = []

    for det1 in dets_t1:
        updated = dict(det1)
        d1 = det1.get("distance_m")
        bbox1 = det1.get("bbox_xyxy")
        cls1 = str(det1.get("class_name", "")).strip().lower().replace(" ", "_")

        best_idx: int | None = None
        best_cost = float("inf")

        if bbox1 is not None and len(bbox1) == 4:
            xc1 = 0.5 * (float(bbox1[0]) + float(bbox1[2]))
            yc1 = 0.5 * (float(bbox1[1]) + float(bbox1[3]))

            for idx, det0 in enumerate(dets_t):
                if idx in used_t:
                    continue
                cls0 = str(det0.get("class_name", "")).strip().lower().replace(" ", "_")
                if cls0 != cls1:
                    continue
                bbox0 = det0.get("bbox_xyxy")
                if bbox0 is None or len(bbox0) != 4:
                    continue

                xc0 = 0.5 * (float(bbox0[0]) + float(bbox0[2]))
                yc0 = 0.5 * (float(bbox0[1]) + float(bbox0[3]))
                center_dist = math.hypot(xc1 - xc0, yc1 - yc0)
                iou = _box_iou(bbox0, bbox1)
                cost = center_dist - 200.0 * iou
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx

        delta_m: float | None = None
        depth_approaching = False
        if best_idx is not None:
            used_t.add(best_idx)
            d0 = dets_t[best_idx].get("distance_m")
            if (
                d1 is not None
                and d0 is not None
                and np.isfinite(d1)
                and np.isfinite(d0)
                and float(d0) > 0.0
            ):
                delta_m = round(float(d1) - float(d0), 2)
                depth_approaching = bool(float(d1) < 0.85 * float(d0) or delta_m < -2.0)

        updated["delta_distance_m"] = delta_m
        updated["depth_approaching"] = depth_approaching
        annotated.append(updated)

    return annotated
