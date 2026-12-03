"""3x3 Free-Space Grid, Risk Rating, and Reactive Avoidance Planner (Track C).

Implements Contract C from ``Docs/TEAM_TASK_DIVISION.md``:
    analyze_scene(detections, depth_map, img_shape) -> dict
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

RISK_LEVELS: tuple[str, ...] = ("Low", "Medium", "High", "Critical")

FLIGHT_COMMANDS: tuple[str, ...] = (
    "Continue",
    "Yaw Left",
    "Yaw Right",
    "Climb",
    "Descend",
    "Brake",
    "Emergency Hover",
)

SECTOR_NAMES: tuple[tuple[str, ...], ...] = (
    ("Top-Left", "Top-Center", "Top-Right"),
    ("Mid-Left", "Mid-Center", "Mid-Right"),
    ("Bottom-Left", "Bottom-Center", "Bottom-Right"),
)

# Higher weight = larger safety penalty per overlap/proximity.
CLASS_HAZARD_WEIGHTS: dict[str, float] = {
    "power_line": 1.35,
    "tower": 1.25,
    "helicopter": 1.15,
    "airplane": 1.15,
    "drone": 1.05,
    "bird": 0.90,
}

# Cardinal escape corridors: (row, col) -> command
ESCAPE_CORRIDORS: tuple[tuple[tuple[int, int], str], ...] = (
    ((1, 0), "Yaw Left"),
    ((1, 2), "Yaw Right"),
    ((0, 1), "Climb"),
    ((2, 1), "Descend"),
)


def _normalize_class_name(name: str) -> str:
    """Normalize class labels such as 'power line' -> 'power_line'."""
    return str(name).strip().lower().replace(" ", "_")


def _proximity_factor(distance_m: float | None, rel_depth: float | None) -> float:
    """Map distance_m (preferred) or rel_depth to a [0.0, 1.0] threat factor."""
    if distance_m is not None and np.isfinite(distance_m) and distance_m > 0.0:
        if distance_m <= 10.0:
            return 1.0
        if distance_m <= 20.0:
            return 0.85 + 0.15 * (20.0 - distance_m) / 10.0
        if distance_m <= 45.0:
            return 0.55 + 0.30 * (45.0 - distance_m) / 25.0
        if distance_m <= 90.0:
            return 0.20 + 0.35 * (90.0 - distance_m) / 45.0
        return float(np.clip(0.20 * (90.0 / distance_m), 0.03, 0.20))

    if rel_depth is not None and np.isfinite(rel_depth):
        return float(np.clip(rel_depth, 0.0, 1.0))

    return 0.5


def _estimate_detection_distance(det: dict[str, Any], depth_map: np.ndarray | None, h: int, w: int) -> float:
    """Return distance_m if present, otherwise derive a conservative fallback from rel_depth."""
    dist = det.get("distance_m")
    if dist is not None and np.isfinite(dist) and dist > 0.0:
        return float(dist)

    rel = det.get("rel_depth")
    if rel is None and depth_map is not None and depth_map.size > 0:
        x1, y1, x2, y2 = det.get("bbox_xyxy", [0, 0, w, h])
        dh, dw = depth_map.shape[:2]
        sx1 = int(np.clip(round(x1 * dw / max(w, 1)), 0, dw - 1))
        sx2 = int(np.clip(round(x2 * dw / max(w, 1)), sx1 + 1, dw))
        sy1 = int(np.clip(round(y1 * dh / max(h, 1)), 0, dh - 1))
        sy2 = int(np.clip(round(y2 * dh / max(h, 1)), sy1 + 1, dh))
        rel = float(np.median(depth_map[sy1:sy2, sx1:sx2]))

    if rel is not None and np.isfinite(rel):
        # Monotonic fallback mapping: rel_depth 1.0 -> ~5m, 0.5 -> ~35m, 0.1 -> ~120m
        rel_c = float(np.clip(rel, 0.05, 1.0))
        return float(np.clip(5.0 / (rel_c ** 1.4), 3.0, 200.0))

    return 50.0


def _bbox_sector_overlaps(bbox_xyxy: list[int] | tuple[int, int, int, int], h: int, w: int) -> np.ndarray:
    """Compute fraction of each of the 3x3 cells covered by bbox_xyxy."""
    overlaps = np.zeros((3, 3), dtype=np.float32)
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    x1 = max(0.0, min(x1, float(w)))
    x2 = max(0.0, min(x2, float(w)))
    y1 = max(0.0, min(y1, float(h)))
    y2 = max(0.0, min(y2, float(h)))
    if x2 <= x1 or y2 <= y1:
        return overlaps

    row_edges = (0.0, h / 3.0, 2.0 * h / 3.0, float(h))
    col_edges = (0.0, w / 3.0, 2.0 * w / 3.0, float(w))

    for r in range(3):
        ry1, ry2 = row_edges[r], row_edges[r + 1]
        iy = max(0.0, min(y2, ry2) - max(y1, ry1))
        if iy <= 0.0:
            continue
        cell_h = max(ry2 - ry1, 1.0)
        for c in range(3):
            cx1, cx2 = col_edges[c], col_edges[c + 1]
            ix = max(0.0, min(x2, cx2) - max(x1, cx1))
            if ix <= 0.0:
                continue
            cell_w = max(cx2 - cx1, 1.0)
            overlaps[r, c] = (ix * iy) / (cell_w * cell_h)

    return overlaps


def compute_free_space_grid(
    detections: list[dict[str, Any]],
    depth_map: np.ndarray | None,
    img_shape: tuple[int, ...],
) -> np.ndarray:
    """Compute a (3, 3) float32 grid of safety clearances in [0.0, 100.0].

    Combines background dense depth occupancy (to catch unboxed terrain/walls)
    with bounding-box obstacle penalties weighted by class hazard and proximity.
    """
    h, w = int(img_shape[0]), int(img_shape[1])
    clearance = np.full((3, 3), 100.0, dtype=np.float32)

    # 1. Background dense depth occupancy per cell.
    if depth_map is not None and depth_map.size > 0:
        dmap = np.asarray(depth_map, dtype=np.float32)
        dh, dw = dmap.shape[:2]
        r_edges = (0, dh // 3, (2 * dh) // 3, dh)
        c_edges = (0, dw // 3, (2 * dw) // 3, dw)

        for r in range(3):
            for c in range(3):
                cell = dmap[r_edges[r]:r_edges[r + 1], c_edges[c]:c_edges[c + 1]]
                if cell.size == 0:
                    continue
                # 85th percentile captures near surfaces without being fooled by sky.
                sample = cell[::4, ::4] if (cell.shape[0] >= 16 and cell.shape[1] >= 16) else cell
                near_occ = float(np.percentile(sample, 85))
                # Only penalize meaningful near-field depth (> 0.35).
                if near_occ > 0.35:
                    bg_penalty = ((near_occ - 0.35) / 0.65) * 75.0
                    clearance[r, c] -= bg_penalty

    # 2. Detected obstacle bounding-box penalties.
    for det in detections:
        bbox = det.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue

        cls_name = _normalize_class_name(det.get("class_name", "drone"))
        cls_weight = CLASS_HAZARD_WEIGHTS.get(cls_name, 1.0)
        conf = float(np.clip(det.get("confidence", 1.0), 0.2, 1.0))
        dist_m = _estimate_detection_distance(det, depth_map, h, w)
        prox = _proximity_factor(dist_m, det.get("rel_depth"))

        overlaps = _bbox_sector_overlaps(bbox, h, w)
        # Even a thin power_line has small pixel area, so give touched cells a floor impact.
        min_touch_impact = 0.45 if cls_name == "power_line" else 0.25
        touched = overlaps > 0.0
        effective_overlap = np.where(touched, np.maximum(overlaps, min_touch_impact), 0.0)

        penalty = effective_overlap * (prox * 95.0) * cls_weight * (0.6 + 0.4 * conf)
        clearance -= penalty

    return np.clip(clearance, 0.0, 100.0).astype(np.float32)


def _find_dominant_hazard(
    detections: list[dict[str, Any]],
    depth_map: np.ndarray | None,
    h: int,
    w: int,
) -> dict[str, Any] | None:
    """Identify the highest-threat detection for risk assessment and explanation."""
    best: dict[str, Any] | None = None
    best_score = -1.0

    for det in detections:
        bbox = det.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        cls_name = _normalize_class_name(det.get("class_name", "drone"))
        dist_m = _estimate_detection_distance(det, depth_map, h, w)
        overlaps = _bbox_sector_overlaps(bbox, h, w)
        center_overlap = float(overlaps[1, 1] + 0.5 * (overlaps[0, 1] + overlaps[2, 1]))
        cls_weight = CLASS_HAZARD_WEIGHTS.get(cls_name, 1.0)
        prox = _proximity_factor(dist_m, det.get("rel_depth"))

        threat_score = prox * cls_weight * (1.0 + 0.8 * center_overlap)
        if threat_score > best_score:
            best_score = threat_score
            max_cell = tuple(int(v) for v in np.unravel_index(np.argmax(overlaps), (3, 3)))
            best = {
                "class_name": cls_name,
                "distance_m": dist_m,
                "overlaps": overlaps,
                "center_overlap": center_overlap,
                "sector": SECTOR_NAMES[max_cell[0]][max_cell[1]],
            }

    return best


def assess_risk(
    detections: list[dict[str, Any]],
    grid_clearance: np.ndarray,
    img_shape: tuple[int, ...],
    depth_map: np.ndarray | None = None,
) -> str:
    """Classify scene risk into 'Low', 'Medium', 'High', or 'Critical'."""
    h, w = int(img_shape[0]), int(img_shape[1])
    mid_center = float(grid_clearance[1, 1])

    if not detections:
        if mid_center < 30.0:
            return "Critical"
        if mid_center < 55.0:
            return "High"
        if mid_center < 75.0:
            return "Medium"
        return "Low"

    min_dist = min(_estimate_detection_distance(d, depth_map, h, w) for d in detections)
    dominant = _find_dominant_hazard(detections, depth_map, h, w)

    # Critical triggers
    if min_dist <= 20.0 or mid_center < 25.0:
        return "Critical"
    if dominant is not None:
        if (
            dominant["class_name"] in ("power_line", "tower")
            and dominant["center_overlap"] > 0.0
            and dominant["distance_m"] <= 30.0
        ):
            return "Critical"

    # High triggers
    if min_dist <= 45.0 or mid_center < 50.0:
        return "High"
    if dominant is not None and dominant["class_name"] == "power_line":
        mid_row_touched = int(np.sum(dominant["overlaps"][1, :] > 0.0))
        if mid_row_touched >= 2 and dominant["distance_m"] <= 65.0:
            return "High"

    # Medium triggers
    if min_dist <= 90.0 or mid_center < 75.0:
        return "Medium"

    return "Low"


def _select_primary_motion(motion_info: dict[str, Any] | list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Extract the highest-priority moving threat record from dict or list[dict]."""
    if not motion_info:
        return None
    if isinstance(motion_info, dict):
        return motion_info

    priority = {"approaching": 2, "crossing": 1, "static": 0}
    best: dict[str, Any] | None = None
    best_key = (-1, -1.0)
    for item in motion_info:
        if not isinstance(item, dict):
            continue
        state = str(item.get("motion_state", "static")).strip().lower()
        if state != "crossing" and item.get("depth_approaching"):
            state = "approaching"
        key = (priority.get(state, 0), float(item.get("area_ratio", 1.0)))
        if key > best_key:
            best_key = key
            best = item
    return best


def _moving_threat_override(
    motion_info: dict[str, Any] | list[dict[str, Any]] | None,
    grid_clearance: np.ndarray,
    w: int,
) -> tuple[str, str, tuple[int, int] | None] | None:
    """Apply Moving Threats Twist override for approaching/crossing objects."""
    m = _select_primary_motion(motion_info)
    if m is None:
        return None

    state = str(m.get("motion_state", "static")).strip().lower()
    if state != "crossing" and m.get("depth_approaching"):
        state = "approaching"
    if state not in ("approaching", "crossing"):
        return None

    cls_name = _normalize_class_name(m.get("class_name", "object"))
    area_ratio = float(m.get("area_ratio", 1.0))
    dx_px = float(m.get("dx_px", 0.0))
    dx_norm = float(m.get("dx_norm", dx_px / max(w, 1)))

    xc_t = m.get("xc_t")
    xc_t1 = m.get("xc_t1")
    if xc_t1 is None and isinstance(m.get("bbox_xyxy"), (list, tuple)) and len(m["bbox_xyxy"]) == 4:
        b = m["bbox_xyxy"]
        xc_t1 = 0.5 * (float(b[0]) + float(b[2]))
    if xc_t is None and xc_t1 is not None:
        xc_t = float(xc_t1) - dx_px

    if state == "approaching":
        if dx_norm > 0.01:
            cmd, cell = "Yaw Left", (1, 0)
        elif dx_norm < -0.01:
            cmd, cell = "Yaw Right", (1, 2)
        elif xc_t1 is not None:
            if float(xc_t1) >= 0.5 * w:
                cmd, cell = "Yaw Left", (1, 0)
            else:
                cmd, cell = "Yaw Right", (1, 2)
        else:
            left_clear = float(grid_clearance[1, 0])
            right_clear = float(grid_clearance[1, 2])
            cmd, cell = ("Yaw Left", (1, 0)) if left_clear >= right_clear else ("Yaw Right", (1, 2))

        return (
            cmd,
            f"{cls_name} approaching fast ({area_ratio:.2f}x); {cmd.lower()} to evade.",
            cell,
        )

    # Crossing: Continue if moving out of center; otherwise yaw away from path.
    half_w = 0.5 * w
    if xc_t is not None and xc_t1 is not None:
        moving_out = abs(float(xc_t1) - half_w) > abs(float(xc_t) - half_w)
    elif xc_t1 is not None:
        moving_out = (dx_norm > 0 and float(xc_t1) >= half_w) or (dx_norm < 0 and float(xc_t1) <= half_w)
    else:
        moving_out = True

    if moving_out:
        return (
            "Continue",
            f"{cls_name} crossing out of center ({dx_px:+.0f}px); continue heading (no braking).",
            None,
        )

    if dx_norm >= 0.0:
        cmd, cell = "Yaw Left", (1, 0)
    else:
        cmd, cell = "Yaw Right", (1, 2)

    return (
        cmd,
        f"{cls_name} crossing into center ({dx_px:+.0f}px); {cmd.lower()} away from path.",
        cell,
    )


def plan_maneuver(
    detections: list[dict[str, Any]],
    grid_clearance: np.ndarray,
    risk: str,
    img_shape: tuple[int, ...],
    depth_map: np.ndarray | None = None,
    motion_info: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> tuple[str, str, tuple[int, int] | None]:
    """Select one of the 7 flight commands, a 1-line reason, and escape target cell."""
    h, w = int(img_shape[0]), int(img_shape[1])

    motion_override = _moving_threat_override(motion_info, grid_clearance, w)
    if motion_override is not None:
        return motion_override

    mid_center = float(grid_clearance[1, 1])
    dominant = _find_dominant_hazard(detections, depth_map, h, w)

    escape_scores = {
        cmd: float(grid_clearance[cell[0], cell[1]])
        for cell, cmd in ESCAPE_CORRIDORS
    }
    max_escape = max(escape_scores.values())
    min_dist = (
        min(_estimate_detection_distance(d, depth_map, h, w) for d in detections)
        if detections
        else 999.0
    )

    # 1. Clear forward corridor -> Continue
    if risk == "Low" and mid_center >= 75.0:
        return (
            "Continue",
            f"Forward corridor clear ({mid_center:.0f}% clearance); maintain heading.",
            None,
        )

    # 2. Extreme close / boxed-in -> Emergency Hover
    if (min_dist < 12.0 and max_escape < 40.0) or (risk == "Critical" and max_escape < 30.0):
        hazard_desc = (
            f"{dominant['class_name']} at {dominant['distance_m']:.1f}m"
            if dominant
            else "near-field clutter"
        )
        return (
            "Emergency Hover",
            f"Critical {hazard_desc} with all escape corridors blocked (max {max_escape:.0f}%); hold position.",
            None,
        )

    # 3. Domain safety prior: Horizontal power_line spanning middle cells -> prefer Climb
    if dominant is not None and dominant["class_name"] == "power_line":
        overlaps = dominant["overlaps"]
        mid_row_touched = int(np.sum(overlaps[1, :] > 0.0))
        top_row_touched = int(np.sum(overlaps[0, :] > 0.0))
        if mid_row_touched >= 2 or (overlaps[1, 1] > 0.0 and top_row_touched <= 1):
            top_clear = float(grid_clearance[0, 1])
            if top_clear >= 55.0:
                return (
                    "Climb",
                    f"Horizontal power_line at {dominant['distance_m']:.1f}m across middle corridor; climb to Top-Center ({top_clear:.0f}% clear).",
                    (0, 1),
                )
            bot_clear = float(grid_clearance[2, 1])
            if bot_clear >= 65.0 and top_clear < 40.0:
                return (
                    "Descend",
                    f"Overhead power_line at {dominant['distance_m']:.1f}m blocks Top-Center; descend to Bottom-Center ({bot_clear:.0f}% clear).",
                    (2, 1),
                )

    # 4. Domain safety prior: Tall vertical tower in center column -> prefer Yaw Left / Yaw Right
    if dominant is not None and dominant["class_name"] == "tower":
        overlaps = dominant["overlaps"]
        center_col_touched = int(np.sum(overlaps[:, 1] > 0.0))
        if center_col_touched >= 2 or overlaps[1, 1] > 0.0:
            left_clear = float(grid_clearance[1, 0])
            right_clear = float(grid_clearance[1, 2])
            if max(left_clear, right_clear) >= 45.0:
                if left_clear >= right_clear:
                    return (
                        "Yaw Left",
                        f"Vertical tower in center corridor at {dominant['distance_m']:.1f}m; yaw left to Mid-Left ({left_clear:.0f}% clear).",
                        (1, 0),
                    )
                return (
                    "Yaw Right",
                    f"Vertical tower in center corridor at {dominant['distance_m']:.1f}m; yaw right to Mid-Right ({right_clear:.0f}% clear).",
                    (1, 2),
                )

    # 5. Moderate-close with tight exits -> Brake
    if (12.0 <= min_dist <= 25.0 and max_escape < 50.0) or (
        risk in ("High", "Critical") and max_escape < 45.0
    ):
        hazard_desc = (
            f"{dominant['class_name']} at {dominant['distance_m']:.1f}m"
            if dominant
            else "forward obstacle"
        )
        return (
            "Brake",
            f"Tight escape corridors (max {max_escape:.0f}% clear) near {hazard_desc}; decelerate immediately.",
            None,
        )

    # 6. General escape corridor ranking (slight preference against Descend unless clearly better)
    best_cell: tuple[int, int] = (1, 0)
    best_cmd = "Yaw Left"
    best_rank = -1.0

    for cell, cmd in ESCAPE_CORRIDORS:
        raw_clear = float(grid_clearance[cell[0], cell[1]])
        # Prefer lateral/climb over descending toward terrain when scores are tied.
        bias = -5.0 if cmd == "Descend" else 0.0
        rank_score = raw_clear + bias
        if rank_score > best_rank:
            best_rank = rank_score
            best_cell = cell
            best_cmd = cmd

    target_name = SECTOR_NAMES[best_cell[0]][best_cell[1]]
    target_clear = float(grid_clearance[best_cell[0], best_cell[1]])

    if dominant is not None:
        reason = (
            f"{dominant['class_name']} in {dominant['sector']} at {dominant['distance_m']:.1f}m; "
            f"{best_cmd.lower()} toward {target_name} ({target_clear:.0f}% clear)."
        )
    else:
        reason = (
            f"Near-field depth clutter in Mid-Center ({mid_center:.0f}% clear); "
            f"{best_cmd.lower()} toward {target_name} ({target_clear:.0f}% clear)."
        )

    return best_cmd, reason, best_cell


def analyze_scene(
    detections: list[dict[str, Any]],
    depth_map: np.ndarray | None,
    img_shape: tuple[int, ...],
    motion_info: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run 3x3 free-space scoring, risk assessment, and 7-command avoidance planning.

    Args:
        detections: List of detection dicts (Contract A/B) with ``bbox_xyxy``,
            ``class_name``, ``confidence``, and optional ``rel_depth`` / ``distance_m``.
        depth_map: HxW float32 relative inverse-depth map in [0.0, 1.0].
        img_shape: ``(height, width)`` or ``(height, width, channels)`` of the frame.
        motion_info: Optional Moving Threats Twist motion summary (single dict or
            list of dicts) from temporal frame-pair matching.

    Returns:
        Contract C dictionary with ``grid_clearance``, ``risk``, ``command``,
        ``reason``, ``escape_target_cell``, and ``latency_ms``.
    """
    t0 = time.perf_counter()

    grid_clearance = compute_free_space_grid(detections, depth_map, img_shape)
    risk = assess_risk(detections, grid_clearance, img_shape, depth_map=depth_map)

    primary_motion = _select_primary_motion(motion_info)
    if primary_motion is not None:
        m_state = str(primary_motion.get("motion_state", "static")).strip().lower()
        if m_state == "approaching" or primary_motion.get("depth_approaching"):
            if risk in ("Low", "Medium"):
                risk = "High"

    command, reason, escape_cell = plan_maneuver(
        detections,
        grid_clearance,
        risk,
        img_shape,
        depth_map=depth_map,
        motion_info=motion_info,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "grid_clearance": grid_clearance,
        "risk": risk,
        "command": command,
        "reason": reason,
        "escape_target_cell": escape_cell,
        "latency_ms": latency_ms,
    }


MOVING_THREAT_CLASSES: tuple[str, ...] = ("drone", "bird", "helicopter", "airplane")


def _box_center_and_area(bbox_xyxy: list[int] | tuple[int, int, int, int], h: int, w: int) -> tuple[float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(1.0, x2 - x1) / max(w, 1)
    bh = max(1.0, y2 - y1) / max(h, 1)
    xc = ((x1 + x2) * 0.5) / max(w, 1)
    yc = ((y1 + y2) * 0.5) / max(h, 1)
    return xc, yc, bw * bh


def _match_pair_detections(
    det_t: list[dict[str, Any]],
    det_t1: list[dict[str, Any]],
    h: int,
    w: int,
) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    """Greedily match detections from frame t to frame t+1 by class and center distance."""
    candidates: list[tuple[float, int, int]] = []
    for i, d0 in enumerate(det_t):
        b0 = d0.get("bbox_xyxy")
        if not b0 or len(b0) != 4:
            continue
        c0 = _normalize_class_name(d0.get("class_name", ""))
        xc0, yc0, _ = _box_center_and_area(b0, h, w)
        for j, d1 in enumerate(det_t1):
            b1 = d1.get("bbox_xyxy")
            if not b1 or len(b1) != 4:
                continue
            c1 = _normalize_class_name(d1.get("class_name", ""))
            if c0 != c1:
                continue
            xc1, yc1, _ = _box_center_and_area(b1, h, w)
            dist_norm = float(np.hypot(xc1 - xc0, yc1 - yc0))
            if dist_norm <= 0.45:
                candidates.append((dist_norm, i, j))

    candidates.sort(key=lambda item: item[0])
    used_t: set[int] = set()
    used_t1: set[int] = set()
    matches: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for dist_norm, i, j in candidates:
        if i in used_t or j in used_t1:
            continue
        used_t.add(i)
        used_t1.add(j)
        matches.append((det_t[i], det_t1[j], dist_norm))
    return matches


def analyze_frame_pair(
    detections_t: list[dict[str, Any]],
    detections_t1: list[dict[str, Any]],
    depth_map_t: np.ndarray | None,
    depth_map_t1: np.ndarray | None,
    img_shape: tuple[int, ...],
) -> dict[str, Any]:
    """Analyze frame t -> frame t+1 motion for drones/birds and pick sideways evasion.

    Determines whether matched moving threats are approaching fast, approaching,
    crossing left/right, or receding/stationary, and chooses a sideways maneuver
    (Yaw Left or Yaw Right away from the threat's motion) instead of braking when
    a threat is approaching fast.
    """
    t0 = time.perf_counter()
    h, w = int(img_shape[0]), int(img_shape[1])

    base_scene = analyze_scene(detections_t1, depth_map_t1, img_shape)
    grid_clearance = np.asarray(base_scene["grid_clearance"], dtype=np.float32)
    risk = str(base_scene["risk"])
    command = str(base_scene["command"])
    reason = str(base_scene["reason"])
    escape_cell = base_scene.get("escape_target_cell")

    matches = _match_pair_detections(detections_t, detections_t1, h, w)
    motion_tracks: list[dict[str, Any]] = []

    for d0, d1, _ in matches:
        cls_name = _normalize_class_name(d1.get("class_name", "drone"))
        xc0, yc0, area0 = _box_center_and_area(d0["bbox_xyxy"], h, w)
        xc1, yc1, area1 = _box_center_and_area(d1["bbox_xyxy"], h, w)

        dx = xc1 - xc0
        dy = yc1 - yc0
        area_ratio = area1 / max(area0, 1e-6)
        dist0 = _estimate_detection_distance(d0, depth_map_t, h, w)
        dist1 = _estimate_detection_distance(d1, depth_map_t1, h, w)
        dist_drop = dist0 - dist1

        is_fast_approach = (
            area_ratio >= 1.25
            or (dist_drop >= 5.0 and area_ratio >= 1.08)
            or (dist1 <= 25.0 and area_ratio >= 1.12)
        )
        is_approach = area_ratio >= 1.08 or dist_drop >= 2.0
        is_crossing = abs(dx) >= 0.035

        if is_fast_approach:
            motion_type = "Approaching Fast"
        elif is_approach:
            motion_type = "Approaching"
        elif is_crossing:
            motion_type = "Crossing Right" if dx > 0.0 else "Crossing Left"
        else:
            motion_type = "Stationary / Receding"

        lateral_dir = "Right" if dx > 0.012 else ("Left" if dx < -0.012 else "Head-On")
        threat_bonus = 1.4 if cls_name in ("drone", "bird") else 1.0
        urgency = (
            (3.0 if is_fast_approach else (1.8 if is_approach else (1.2 if is_crossing else 0.3)))
            * threat_bonus
            * _proximity_factor(dist1, d1.get("rel_depth"))
        )

        motion_tracks.append(
            {
                "class_name": cls_name,
                "bbox_t": [int(v) for v in d0["bbox_xyxy"]],
                "bbox_t1": [int(v) for v in d1["bbox_xyxy"]],
                "center_t": (int(round(xc0 * w)), int(round(yc0 * h))),
                "center_t1": (int(round(xc1 * w)), int(round(yc1 * h))),
                "xc0": xc0,
                "xc1": xc1,
                "dx": round(dx, 4),
                "dx_px": round((xc1 - xc0) * w, 1),
                "dy": round(dy, 4),
                "area_ratio": round(area_ratio, 2),
                "area_change_pct": round((area_ratio - 1.0) * 100.0, 1),
                "distance_t_m": round(dist0, 2),
                "distance_t1_m": round(dist1, 2),
                "motion_type": motion_type,
                "lateral_dir": lateral_dir,
                "urgency": round(urgency, 4),
            }
        )

    motion_tracks.sort(key=lambda tr: tr["urgency"], reverse=True)
    primary = next(
        (tr for tr in motion_tracks if tr["class_name"] in MOVING_THREAT_CLASSES and tr["motion_type"] != "Stationary / Receding"),
        motion_tracks[0] if motion_tracks else None,
    )

    if primary is not None and primary["motion_type"] in (
        "Approaching Fast",
        "Approaching",
        "Crossing Right",
        "Crossing Left",
    ):
        left_clear = float(grid_clearance[1, 0])
        right_clear = float(grid_clearance[1, 2])
        dx = float(primary["dx"])
        xc0 = float(primary["xc0"])
        xc1 = float(primary["xc1"])

        # Choose sideways direction away from the threat's lateral motion (or away from its frame side if head-on)
        if dx > 0.012:
            pref_cmd, pref_cell, pref_clear = "Yaw Left", (1, 0), left_clear
            alt_cmd, alt_cell, alt_clear = "Yaw Right", (1, 2), right_clear
            motion_desc = f"moving right (dx={dx:+.2f})"
        elif dx < -0.012:
            pref_cmd, pref_cell, pref_clear = "Yaw Right", (1, 2), right_clear
            alt_cmd, alt_cell, alt_clear = "Yaw Left", (1, 0), left_clear
            motion_desc = f"moving left (dx={dx:+.2f})"
        else:
            # Dead-center / head-on approach: steer away from threat's side (tie-break by clearer flank)
            if abs(xc1 - 0.50) >= 0.002:
                go_left = xc1 >= 0.50
            else:
                go_left = left_clear >= right_clear
            if go_left:
                pref_cmd, pref_cell, pref_clear = "Yaw Left", (1, 0), left_clear
                alt_cmd, alt_cell, alt_clear = "Yaw Right", (1, 2), right_clear
            else:
                pref_cmd, pref_cell, pref_clear = "Yaw Right", (1, 2), right_clear
                alt_cmd, alt_cell, alt_clear = "Yaw Left", (1, 0), left_clear
            motion_desc = "head-on toward center"

        if primary["motion_type"] in ("Approaching Fast", "Approaching"):
            # Always take sideways evasive action away from motion instead of simply braking
            if pref_clear >= 20.0 or pref_clear >= alt_clear - 20.0:
                command, escape_cell = pref_cmd, pref_cell
            else:
                command, escape_cell = alt_cmd, alt_cell

            if primary["motion_type"] == "Approaching Fast":
                risk = "Critical" if primary["distance_t1_m"] <= 35.0 else ("High" if risk == "Low" else risk)
            elif risk == "Low":
                risk = "Medium"

            reason = (
                f"{primary['class_name']} {primary['motion_type'].lower()} "
                f"({primary['area_ratio']:.2f}x, {motion_desc}) at {primary['distance_t1_m']:.1f}m; "
                f"sideways {command} away from motion."
            )
        else:
            moving_out_of_center = (abs(xc1 - 0.50) > abs(xc0 - 0.50) + 0.02) and (abs(xc1 - 0.50) > 0.12)
            if moving_out_of_center and float(grid_clearance[1, 1]) >= 25.0:
                command = "Continue"
                escape_cell = None
                risk = "Low"
                reason = (
                    f"{primary['class_name']} {primary['motion_type'].lower()} moving out of center "
                    f"({primary['dx_px']:+.0f}px, clearing forward path); continue heading without braking."
                )
            elif primary["distance_t1_m"] <= 60.0 or risk in ("High", "Critical"):
                # Crossing threat entering/staying near center -> steer away from its crossing path
                if pref_clear >= 25.0:
                    command, escape_cell = pref_cmd, pref_cell
                else:
                    command, escape_cell = alt_cmd, alt_cell
                if risk == "Low":
                    risk = "Medium"
                reason = (
                    f"{primary['class_name']} {primary['motion_type'].lower()} "
                    f"({motion_desc}) at {primary['distance_t1_m']:.1f}m; "
                    f"sideways {command} away from crossing path."
                )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "grid_clearance": grid_clearance,
        "risk": risk,
        "command": command,
        "reason": reason,
        "escape_target_cell": escape_cell,
        "motion_tracks": motion_tracks,
        "primary_motion": primary["motion_type"] if primary else "None",
        "latency_ms": latency_ms,
    }
