"""End-to-end parallel perception and avoidance pipeline for ML-H1."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional, Sequence, Union

import cv2
import numpy as np
import pandas as pd

from preprocess import enhance_thin_wires, load_image_bgr

CLASSES: dict[int, str] = {
    0: "power_line",
    1: "tower",
    2: "airplane",
    3: "helicopter",
    4: "drone",
    5: "bird",
}
VALID_RISKS = ("Low", "Medium", "High", "Critical")
VALID_COMMANDS = (
    "Continue",
    "Yaw Left",
    "Yaw Right",
    "Climb",
    "Descend",
    "Brake",
    "Emergency Hover",
)
CSV_COLUMNS = ["filename", "detections", "risk", "command"]

try:
    from detect import ObstacleDetector as _RealObstacleDetector
except ImportError:
    _RealObstacleDetector = None

try:
    from detect import match_and_estimate_motion as _real_match_motion
except ImportError:
    _real_match_motion = None

try:
    from depth import (
        DepthEstimator as _RealDepthEstimator,
        annotate_distances as _real_annotate_distances,
    )
except ImportError:
    _RealDepthEstimator = None
    _real_annotate_distances = None

try:
    from grid import (
        analyze_frame_pair as _real_analyze_frame_pair,
        analyze_scene as _real_analyze_scene,
    )
except ImportError:
    _real_analyze_frame_pair = None
    _real_analyze_scene = None


def _detect_wire_boxes_cv(img_bgr: np.ndarray, max_boxes: int = 5) -> list[tuple[int, int, int, int, float]]:
    """
    Fast OpenCV thin-wire span detector used as pre-merge fallback when detect.py is absent.
    Finds dark/bright linear cables via blackhat+tophat morphology and HoughLinesP clustering.
    """
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 800.0 / max(w, h))
    sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 4.0:
        return []

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    wire_resp = cv2.max(blackhat, tophat)

    thresh_val = max(18.0, float(np.percentile(wire_resp, 93)))
    mask = (wire_resp >= thresh_val).astype(np.uint8) * 255

    min_len = max(45, int(0.11 * sw))
    lines = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180.0,
        threshold=42,
        minLineLength=min_len,
        maxLineGap=14,
    )
    if lines is None:
        return []

    # Keep non-vertical wire segments; exclude thin border chrome if analyzing screenshots
    margin_y = max(4, int(0.02 * sh))
    segments: list[tuple[int, int, int, int, float, float]] = []
    for raw in lines.reshape(-1, 4):
        lx1, ly1, lx2, ly2 = int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])
        if (ly1 < margin_y and ly2 < margin_y) or (ly1 > sh - margin_y and ly2 > sh - margin_y):
            continue
        dx, dy = lx2 - lx1, ly2 - ly1
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if angle > 90.0:
            angle -= 180.0
        elif angle <= -90.0:
            angle += 180.0
        # Reject near-vertical utility pole / tree trunk edges
        if abs(angle) > 72.0:
            continue
        segments.append((min(lx1, lx2), min(ly1, ly2), max(lx1, lx2), max(ly1, ly2), angle, length))

    if not segments:
        return []

    # Sort longest first and cluster nearby/collinear segments into enclosing boxes
    segments.sort(key=lambda s: s[5], reverse=True)
    clusters: list[dict[str, Any]] = []
    merge_pad = max(16, int(0.03 * sh))

    for sx1, sy1, sx2, sy2, ang, seg_len in segments:
        placed = False
        for cl in clusters:
            ang_diff = abs(ang - cl["angle"])
            if ang_diff > 90.0:
                ang_diff = 180.0 - ang_diff
            if ang_diff > 18.0:
                continue
            overlaps = (
                sx1 <= cl["x2"] + merge_pad
                and sx2 >= cl["x1"] - merge_pad
                and sy1 <= cl["y2"] + merge_pad
                and sy2 >= cl["y1"] - merge_pad
            )
            if overlaps:
                cl["x1"] = min(cl["x1"], sx1)
                cl["y1"] = min(cl["y1"], sy1)
                cl["x2"] = max(cl["x2"], sx2)
                cl["y2"] = max(cl["y2"], sy2)
                cl["score"] += seg_len
                placed = True
                break
        if not placed:
            clusters.append(
                {"x1": sx1, "y1": sy1, "x2": sx2, "y2": sy2, "angle": ang, "score": seg_len}
            )

    pad_px = max(12, int(0.02 * h))
    inv_scale = 1.0 / scale
    boxes: list[tuple[int, int, int, int, float]] = []
    for cl in sorted(clusters, key=lambda c: c["score"], reverse=True)[:max_boxes]:
        bx1 = max(0, int(cl["x1"] * inv_scale) - pad_px)
        by1 = max(0, int(cl["y1"] * inv_scale) - pad_px)
        bx2 = min(w - 1, int(cl["x2"] * inv_scale) + pad_px)
        by2 = min(h - 1, int(cl["y2"] * inv_scale) + pad_px)
        conf = float(np.clip(0.65 + 0.28 * (cl["score"] / max(1.0, sw)), 0.65, 0.94))
        boxes.append((bx1, by1, bx2, by2, round(conf, 4)))
    return boxes


def _detect_aerial_blobs_cv(
    img_bgr: np.ndarray,
    exclude_boxes: Sequence[tuple[int, int, int, int, float]],
    max_boxes: int = 4,
) -> list[tuple[int, int, int, int, float, int]]:
    """
    Lightweight fallback detector for compact aerial silhouettes (drone/bird)
    when detect.py is absent. Skips regions already claimed by wire spans.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 4.0:
        return []

    # Local contrast against blurred background catches dark/bright compact flyers
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(11.0, 0.025 * max(w, h)))
    diff = cv2.absdiff(gray, bg)
    thresh = max(24.0, float(np.percentile(diff, 97.5)))
    mask = (diff >= thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(w * h)
    candidates: list[tuple[int, int, int, int, float, int, float]] = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        if area < 0.0008 * frame_area or area > 0.22 * frame_area:
            continue
        aspect = bw / max(1.0, float(bh))
        if aspect < 0.35 or aspect > 4.0:
            continue

        x1, y1, x2, y2 = x, y, x + bw, y + bh
        # Skip if heavily overlapping any wire span box
        overlaps_wire = False
        for wx1, wy1, wx2, wy2, _ in exclude_boxes:
            ix = max(0, min(x2, wx2) - max(x1, wx1))
            iy = max(0, min(y2, wy2) - max(y1, wy1))
            if ix * iy > 0.35 * area:
                overlaps_wire = True
                break
        if overlaps_wire:
            continue

        pad = max(6, int(0.08 * max(bw, bh)))
        bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
        bx2, by2 = min(w - 1, x2 + pad), min(h - 1, y2 + pad)
        cls_id = 4 if aspect >= 1.15 else 5  # drone vs bird heuristic for fallback
        conf = float(np.clip(0.68 + 0.20 * min(1.0, area / (0.04 * frame_area)), 0.68, 0.89))
        candidates.append((bx1, by1, bx2, by2, round(conf, 4), cls_id, area))

    candidates.sort(key=lambda item: item[6], reverse=True)
    return [(x1, y1, x2, y2, conf, cid) for x1, y1, x2, y2, conf, cid, _ in candidates[:max_boxes]]


class _MockObstacleDetector:
    """Contract-compliant fallback detector used before detect.py is merged."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        imgsz: int = 640,
        conf_thresh: float = 0.25,
    ) -> None:
        self.weights_path = weights_path
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh

    def predict(self, img_bgr: np.ndarray) -> list[dict[str, Any]]:
        """Detect thin wires and compact flyers via CV fallback; return [] on clear uniform frames."""
        h, w = img_bgr.shape[:2]
        if float(img_bgr.mean()) > 235.0 and float(img_bgr.std()) < 10.0:
            return []

        wire_boxes = _detect_wire_boxes_cv(img_bgr)
        blob_boxes = _detect_aerial_blobs_cv(img_bgr, exclude_boxes=wire_boxes)

        detections: list[dict[str, Any]] = []
        combined = [
            (x1, y1, x2, y2, conf, 0) for x1, y1, x2, y2, conf in wire_boxes
        ] + list(blob_boxes)

        for x1, y1, x2, y2, conf, cid in combined:
            if conf < self.conf_thresh:
                continue
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            xc, yc = (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h)
            detections.append(
                {
                    "class_id": cid,
                    "class_name": CLASSES[cid],
                    "confidence": conf,
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox_norm": [round(xc, 4), round(yc, 4), round(bw, 4), round(bh, 4)],
                }
            )
        return detections


class _MockDepthEstimator:
    """Contract-compliant fallback depth model used before depth.py is merged."""

    def __init__(self, model_path: Optional[str] = None, input_size: int = 518) -> None:
        self.model_path = model_path
        self.input_size = input_size

    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return a smooth HxW relative inverse-depth map in [0.0, 1.0]."""
        h, w = img_bgr.shape[:2]
        vertical_grad = np.linspace(0.15, 0.70, h, dtype=np.float32)[:, None]
        return np.broadcast_to(vertical_grad, (h, w)).copy()


def _mock_annotate_distances(
    depth_map: np.ndarray,
    detections: list[dict[str, Any]],
    img_shape: tuple[int, int],
) -> list[dict[str, Any]]:
    """Fallback inner-bbox median depth and approximate meter estimation."""
    h, w = img_shape[:2]
    enriched: list[dict[str, Any]] = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        cx1 = max(0, min(w - 1, x1 + int(0.25 * bw)))
        cx2 = max(cx1 + 1, min(w, x2 - int(0.25 * bw)))
        cy1 = max(0, min(h - 1, y1 + int(0.25 * bh)))
        cy2 = max(cy1 + 1, min(h, y2 - int(0.25 * bh)))

        rel_depth = float(np.median(depth_map[cy1:cy2, cx1:cx2]))
        area_frac = (bw * bh) / max(1.0, float(w * h))
        # Monotonic heuristic in [4m, 250m] for pre-merge testing only.
        distance_m = float(np.clip(18.0 / max(rel_depth + area_frac, 0.08), 4.0, 250.0))

        item = dict(det)
        item["rel_depth"] = round(rel_depth, 4)
        item["distance_m"] = round(distance_m, 2)
        enriched.append(item)
    return enriched


def _mock_analyze_scene(
    detections: list[dict[str, Any]],
    depth_map: np.ndarray,
    img_shape: tuple[int, int],
) -> dict[str, Any]:
    """Fallback 3x3 grid clearance, risk rating, and 7-command planner."""
    h, w = img_shape[:2]
    grid = np.full((3, 3), 98.0, dtype=np.float32)

    min_dist = float("inf")
    dominant: Optional[dict[str, Any]] = None
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        dist = float(det.get("distance_m", 100.0))
        if dist < min_dist:
            min_dist = dist
            dominant = det

        penalty = float(np.clip(1800.0 / max(dist, 5.0), 10.0, 95.0))
        for r in range(3):
            ry1, ry2 = int(r * h / 3), int((r + 1) * h / 3)
            for c in range(3):
                cx1, cx2 = int(c * w / 3), int((c + 1) * w / 3)
                if min(x2, cx2) > max(x1, cx1) and min(y2, ry2) > max(y1, ry1):
                    grid[r, c] = max(0.0, grid[r, c] - penalty)

    if dominant is None or min_dist > 90.0:
        return {
            "grid_clearance": grid,
            "risk": "Low",
            "command": "Continue",
            "reason": "Forward airspace clear; no close hazards detected.",
            "escape_target_cell": None,
        }

    if min_dist <= 20.0:
        risk = "Critical"
    elif min_dist <= 45.0:
        risk = "High"
    elif min_dist <= 90.0:
        risk = "Medium"
    else:
        risk = "Low"

    candidates = {
        "Climb": ((0, 1), float(grid[0, 1])),
        "Yaw Left": ((1, 0), float(grid[1, 0])),
        "Yaw Right": ((1, 2), float(grid[1, 2])),
        "Descend": ((2, 1), float(grid[2, 1])),
    }
    best_cmd, (best_cell, best_clear) = max(candidates.items(), key=lambda kv: kv[1][1])

    if best_clear < 35.0:
        command = "Emergency Hover" if min_dist <= 15.0 else "Brake"
        target_cell = None
        reason = (
            f"{dominant['class_name']} at {min_dist:.1f}m blocks central corridors; "
            f"all escape sectors congested — execute {command}."
        )
    else:
        command = best_cmd
        target_cell = best_cell
        reason = (
            f"{dominant['class_name']} detected at {min_dist:.1f}m; "
            f"steering {command} toward {best_clear:.0f}% clear sector."
        )

    return {
        "grid_clearance": grid,
        "risk": risk,
        "command": command,
        "reason": reason,
        "escape_target_cell": target_cell,
    }


def format_detections_for_csv(detections: Sequence[dict[str, Any]]) -> str:
    """Serialize detections into the exact JSON schema required by ML-H1 results.csv."""
    payload = [
        {
            "class": str(det["class_name"]),
            "confidence": round(float(det["confidence"]), 4),
            "box": [int(v) for v in det["bbox_xyxy"]],
            "distance": round(float(det.get("distance_m", 0.0)), 2),
        }
        for det in detections
    ]
    return json.dumps(payload, separators=(",", ":"))


def build_results_dataframe(results: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Build a DataFrame with exact Mystic Laws columns: filename, detections, risk, command."""
    rows = [
        {
            "filename": str(item["filename"]),
            "detections": format_detections_for_csv(item["detections"]),
            "risk": str(item["risk"]),
            "command": str(item["command"]),
        }
        for item in results
    ]
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


class ObstacleAvoidancePipeline:
    """Parallel perception + metric distance + 3x3 avoidance planner."""

    def __init__(
        self,
        yolo_weights: Optional[str] = None,
        depth_weights: Optional[str] = None,
        imgsz: int = 640,
        depth_input_size: int = 392,
        conf_thresh: float = 0.25,
        force_mock: bool = False,
    ) -> None:
        use_real_det = (not force_mock) and (_RealObstacleDetector is not None)
        use_real_dep = (
            (not force_mock)
            and (_RealDepthEstimator is not None)
            and (_real_annotate_distances is not None)
        )
        use_real_grid = (not force_mock) and (_real_analyze_scene is not None)

        if use_real_det:
            try:
                self.detector = _RealObstacleDetector(
                    weights_path=yolo_weights, imgsz=imgsz, conf_thresh=conf_thresh
                )
            except (FileNotFoundError, TypeError, ValueError, RuntimeError):
                use_real_det = False
                self.detector = _MockObstacleDetector(
                    weights_path=yolo_weights, imgsz=imgsz, conf_thresh=conf_thresh
                )
        else:
            self.detector = _MockObstacleDetector(
                weights_path=yolo_weights, imgsz=imgsz, conf_thresh=conf_thresh
            )

        if use_real_dep:
            try:
                self.depth_estimator = _RealDepthEstimator(
                    model_path=depth_weights, input_size=depth_input_size
                )
            except (FileNotFoundError, TypeError, ValueError, RuntimeError):
                use_real_dep = False
                self.depth_estimator = _MockDepthEstimator(
                    model_path=depth_weights, input_size=depth_input_size
                )
        else:
            self.depth_estimator = _MockDepthEstimator(
                model_path=depth_weights, input_size=depth_input_size
            )

        # annotate_distances operates on depth_map + bboxes and requires no ONNX session
        use_real_dist = (not force_mock) and (_real_annotate_distances is not None)
        self._annotate_distances = (
            _real_annotate_distances if use_real_dist else _mock_annotate_distances
        )
        self._analyze_scene = _real_analyze_scene if use_real_grid else _mock_analyze_scene
        self._analyze_frame_pair = (
            _real_analyze_frame_pair if (use_real_grid and _real_analyze_frame_pair is not None) else None
        )

        self.using_mocks = {
            "detect": not use_real_det,
            "depth": not use_real_dep,
            "grid": not use_real_grid,
        }
        self._executor = ThreadPoolExecutor(max_workers=2)

    def close(self) -> None:
        """Release background worker threads."""
        self._executor.shutdown(wait=False)

    def run_image(
        self,
        source: Union[str, Path, bytes, np.ndarray],
        filename: Optional[str] = None,
        apply_wire_filter: bool = True,
    ) -> dict[str, Any]:
        """Run full perception + avoidance pipeline on one image."""
        t_start = time.perf_counter()

        img_bgr = load_image_bgr(source)
        if filename is None:
            filename = Path(source).name if isinstance(source, (str, Path)) else "frame.jpg"

        t_pre0 = time.perf_counter()
        enhanced_bgr = enhance_thin_wires(img_bgr) if apply_wire_filter else img_bgr
        t_pre1 = time.perf_counter()

        t_par0 = time.perf_counter()
        det_future = self._executor.submit(self.detector.predict, enhanced_bgr)
        dep_future = self._executor.submit(self.depth_estimator.predict, enhanced_bgr)
        detections = det_future.result()
        depth_map = dep_future.result()
        t_par1 = time.perf_counter()

        t_post0 = time.perf_counter()
        img_shape = img_bgr.shape[:2]
        detections = self._annotate_distances(depth_map, detections, img_shape)
        scene = self._analyze_scene(detections, depth_map, img_shape)
        t_post1 = time.perf_counter()

        total_ms = (t_post1 - t_start) * 1000.0
        return {
            "filename": filename,
            "image_bgr": img_bgr,
            "enhanced_bgr": enhanced_bgr,
            "depth_map": depth_map,
            "detections": detections,
            "grid_clearance": np.asarray(scene["grid_clearance"], dtype=np.float32),
            "risk": scene["risk"],
            "command": scene["command"],
            "reason": scene["reason"],
            "escape_target_cell": scene.get("escape_target_cell"),
            "timings_ms": {
                "preprocess": round((t_pre1 - t_pre0) * 1000.0, 2),
                "perception_parallel": round((t_par1 - t_par0) * 1000.0, 2),
                "postprocess": round((t_post1 - t_post0) * 1000.0, 2),
                "total": round(total_ms, 2),
            },
            "using_mocks": dict(self.using_mocks),
        }

    def run_batch(
        self,
        items: Sequence[tuple[str, Union[str, Path, bytes, np.ndarray]]],
        apply_wire_filter: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, float]]:
        """Process a batch of (filename, image_source) items and return results, CSV df, and throughput."""
        results: list[dict[str, Any]] = []
        total_items = len(items)
        t0 = time.perf_counter()

        for idx, (fname, src) in enumerate(items, start=1):
            res = self.run_image(src, filename=fname, apply_wire_filter=apply_wire_filter)
            results.append(res)
            if progress_callback is not None:
                progress_callback(idx, total_items, fname)

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        avg_ms = (
            sum(r["timings_ms"]["total"] for r in results) / total_items
            if total_items > 0
            else 0.0
        )
        stats = {
            "count": float(total_items),
            "elapsed_s": round(elapsed_s, 3),
            "avg_ms": round(avg_ms, 2),
            "images_per_sec": round(total_items / elapsed_s, 2) if total_items > 0 else 0.0,
        }
        return results, build_results_dataframe(results), stats

    def run_pair(
        self,
        source_t: Union[str, Path, bytes, np.ndarray],
        source_t1: Union[str, Path, bytes, np.ndarray],
        filename_t: str = "frame_t.jpg",
        filename_t1: str = "frame_t1.jpg",
        pair_id: str = "pair_01",
        apply_wire_filter: bool = True,
    ) -> dict[str, Any]:
        """Run temporal Moving Threats analysis across frame t and frame t+1."""
        t0 = time.perf_counter()
        res_t = self.run_image(source_t, filename=filename_t, apply_wire_filter=apply_wire_filter)
        res_t1 = self.run_image(source_t1, filename=filename_t1, apply_wire_filter=apply_wire_filter)

        img_shape = res_t1["image_bgr"].shape[:2]
        supports_motion_info = "motion_info" in inspect.signature(self._analyze_scene).parameters
        if self._analyze_frame_pair is not None:
            pair_scene = self._analyze_frame_pair(
                res_t["detections"],
                res_t1["detections"],
                res_t["depth_map"],
                res_t1["depth_map"],
                img_shape,
            )
        elif supports_motion_info and _real_match_motion is not None:
            motion_info = _real_match_motion(res_t["detections"], res_t1["detections"], img_shape)
            pair_scene = self._analyze_scene(
                res_t1["detections"],
                res_t1["depth_map"],
                img_shape,
                motion_info=motion_info,
            )
            pair_scene = dict(pair_scene)
            pair_scene.setdefault("motion_tracks", motion_info if isinstance(motion_info, list) else [])
            pair_scene.setdefault("primary_motion", "Detected")
        else:
            pair_scene = {
                "grid_clearance": res_t1["grid_clearance"],
                "risk": res_t1["risk"],
                "command": res_t1["command"],
                "reason": res_t1["reason"],
                "escape_target_cell": res_t1.get("escape_target_cell"),
                "motion_tracks": [],
                "primary_motion": "None",
                "latency_ms": 0.0,
            }

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pair_id": pair_id,
            "frame_t": res_t,
            "frame_t1": res_t1,
            "filename": res_t1["filename"],
            "detections": res_t1["detections"],
            "grid_clearance": np.asarray(pair_scene["grid_clearance"], dtype=np.float32),
            "risk": pair_scene["risk"],
            "command": pair_scene["command"],
            "reason": pair_scene["reason"],
            "escape_target_cell": pair_scene.get("escape_target_cell"),
            "motion_tracks": pair_scene.get("motion_tracks", []),
            "primary_motion": pair_scene.get("primary_motion", "None"),
            "timings_ms": {
                "frame_t": res_t["timings_ms"]["total"],
                "frame_t1": res_t1["timings_ms"]["total"],
                "motion_planner": round(float(pair_scene.get("latency_ms", 0.0)), 2),
                "total": round(total_ms, 2),
            },
            "using_mocks": dict(self.using_mocks),
        }

    def run_pair_batch(
        self,
        pair_items: Sequence[tuple[str, tuple[str, Any], tuple[str, Any]]],
        apply_wire_filter: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, float]]:
        """Process a batch of (pair_id, (name_t, src_t), (name_t1, src_t1)) pairs."""
        pair_results: list[dict[str, Any]] = []
        total_pairs = len(pair_items)
        t0 = time.perf_counter()

        for idx, (pid, (name_t, src_t), (name_t1, src_t1)) in enumerate(pair_items, start=1):
            res = self.run_pair(
                src_t,
                src_t1,
                filename_t=name_t,
                filename_t1=name_t1,
                pair_id=pid,
                apply_wire_filter=apply_wire_filter,
            )
            pair_results.append(res)
            if progress_callback is not None:
                progress_callback(idx, total_pairs, pid)

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        avg_ms = (
            sum(r["timings_ms"]["total"] for r in pair_results) / total_pairs
            if total_pairs > 0
            else 0.0
        )
        stats = {
            "count": float(total_pairs),
            "elapsed_s": round(elapsed_s, 3),
            "avg_ms": round(avg_ms, 2),
            "pairs_per_sec": round(total_pairs / elapsed_s, 2) if total_pairs > 0 else 0.0,
        }
        return pair_results, build_results_dataframe(pair_results), stats
