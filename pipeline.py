"""End-to-end parallel perception and avoidance pipeline for ML-H1."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional, Sequence, Union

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
    from depth import (
        DepthEstimator as _RealDepthEstimator,
        annotate_distances as _real_annotate_distances,
    )
except ImportError:
    _RealDepthEstimator = None
    _real_annotate_distances = None

try:
    from grid import analyze_scene as _real_analyze_scene
except ImportError:
    _real_analyze_scene = None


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
        """Generate deterministic synthetic detections from frame brightness/edges."""
        h, w = img_bgr.shape[:2]
        # Deterministic scenario from frame mean so test runs stay reproducible.
        mean_luma = float(img_bgr.mean())
        if mean_luma > 235.0:
            return []

        x1, y1 = int(0.18 * w), int(0.42 * h)
        x2, y2 = int(0.82 * w), int(0.48 * h)
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        xc, yc = (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h)
        return [
            {
                "class_id": 0,
                "class_name": CLASSES[0],
                "confidence": 0.91,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_norm": [round(xc, 4), round(yc, 4), round(bw, 4), round(bh, 4)],
            }
        ]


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

        self.detector = (
            _RealObstacleDetector(weights_path=yolo_weights, imgsz=imgsz, conf_thresh=conf_thresh)
            if use_real_det
            else _MockObstacleDetector(weights_path=yolo_weights, imgsz=imgsz, conf_thresh=conf_thresh)
        )
        self.depth_estimator = (
            _RealDepthEstimator(model_path=depth_weights)
            if use_real_dep
            else _MockDepthEstimator(model_path=depth_weights)
        )
        self._annotate_distances = (
            _real_annotate_distances if use_real_dep else _mock_annotate_distances
        )
        self._analyze_scene = _real_analyze_scene if use_real_grid else _mock_analyze_scene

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
