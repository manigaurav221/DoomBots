"""Cockpit Heads-Up Display (HUD) renderer for ML-H1 drone obstacle avoidance."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional, Sequence

import cv2
import numpy as np

# BGR colors for OpenCV drawing
RISK_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Low": (90, 220, 110),
    "Medium": (40, 220, 255),
    "High": (0, 145, 255),
    "Critical": (60, 60, 255),
}
HUD_GREEN = (90, 235, 120)
HUD_DARK_BG = (14, 24, 16)
HUD_WHITE = (240, 248, 242)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _box_risk_level(distance_m: float) -> str:
    if distance_m <= 20.0:
        return "Critical"
    if distance_m <= 45.0:
        return "High"
    if distance_m <= 90.0:
        return "Medium"
    return "Low"


def _blend_rect(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color_bgr: tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a filled rectangle onto canvas in-place."""
    h, w = canvas.shape[:2]
    x1 = max(0, min(w, pt1[0]))
    y1 = max(0, min(h, pt1[1]))
    x2 = max(0, min(w, pt2[0]))
    y2 = max(0, min(h, pt2[1]))
    if x2 <= x1 or y2 <= y1:
        return

    roi = canvas[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color_bgr
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _draw_grid_overlay(
    canvas: np.ndarray,
    grid_clearance: Optional[np.ndarray],
    scale: float,
    show_grid: bool,
) -> None:
    """Draw 3x3 free-space sector grid with light congestion tint and % CLEAR labels."""
    if not show_grid:
        return

    h, w = canvas.shape[:2]
    if grid_clearance is not None and grid_clearance.shape == (3, 3):
        for r in range(3):
            y1, y2 = int(r * h / 3), int((r + 1) * h / 3)
            for c in range(3):
                x1, x2 = int(c * w / 3), int((c + 1) * w / 3)
                clr = float(grid_clearance[r, c])
                if clr < 40.0:
                    _blend_rect(canvas, (x1, y1), (x2, y2), RISK_COLORS_BGR["Critical"], 0.16)
                elif clr < 70.0:
                    _blend_rect(canvas, (x1, y1), (x2, y2), RISK_COLORS_BGR["High"], 0.10)

    # Sector dividers
    for i in (1, 2):
        x = int(i * w / 3)
        y = int(i * h / 3)
        cv2.line(canvas, (x, 0), (x, h), (70, 145, 85), 1, cv2.LINE_AA)
        cv2.line(canvas, (0, y), (w, y), (70, 145, 85), 1, cv2.LINE_AA)

    if grid_clearance is not None and grid_clearance.shape == (3, 3):
        fscale = max(0.38, 0.48 * scale)
        pad_x = max(6, int(10 * scale))
        pad_y = max(14, int(20 * scale))
        top_offset = max(48, int(68 * scale))
        for r in range(3):
            y_base = int(r * h / 3) + (top_offset if r == 0 else pad_y)
            for c in range(3):
                x_base = int(c * w / 3) + pad_x
                clr = float(grid_clearance[r, c])
                color = (
                    RISK_COLORS_BGR["Critical"]
                    if clr < 40.0
                    else (RISK_COLORS_BGR["Medium"] if clr < 75.0 else HUD_GREEN)
                )
                cv2.putText(
                    canvas,
                    f"{clr:.0f}%",
                    (x_base, y_base),
                    FONT,
                    fscale,
                    color,
                    1,
                    cv2.LINE_AA,
                )


def _draw_artificial_horizon(canvas: np.ndarray, scale: float) -> None:
    """Draw a subtle aviation horizon reference and center reticle."""
    h, w = canvas.shape[:2]
    cx, cy = w // 2, h // 2
    span = int(0.18 * w)
    gap = int(0.03 * w)
    tick = max(6, int(10 * scale))

    cv2.line(canvas, (cx - span, cy), (cx - gap, cy), HUD_GREEN, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx + gap, cy), (cx + span, cy), HUD_GREEN, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx - span, cy), (cx - span, cy + tick), HUD_GREEN, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx + span, cy), (cx + span, cy + tick), HUD_GREEN, 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), max(4, int(6 * scale)), HUD_GREEN, 1, cv2.LINE_AA)


def _draw_escape_vector(
    canvas: np.ndarray,
    command: str,
    escape_target_cell: Optional[tuple[int, int]],
    risk: str,
    scale: float,
) -> None:
    """Draw directional escape arrow toward target cell or stop/hold reticle."""
    h, w = canvas.shape[:2]
    cx, cy = w // 2, h // 2
    thick = max(2, int(3 * scale))

    if escape_target_cell is not None:
        r, c = escape_target_cell
        tx = int((c + 0.5) * w / 3)
        ty = int((r + 0.5) * h / 3)
        # Keep arrow visible even if target is Mid-Center
        if abs(tx - cx) < 10 and abs(ty - cy) < 10:
            ty = max(int(0.25 * h), cy - int(0.16 * h))

        cv2.arrowedLine(
            canvas,
            (cx, cy),
            (tx, ty),
            HUD_GREEN,
            thick,
            cv2.LINE_AA,
            tipLength=0.18,
        )
        cv2.circle(canvas, (tx, ty), max(12, int(18 * scale)), HUD_GREEN, 2, cv2.LINE_AA)
    elif command in ("Brake", "Emergency Hover"):
        color = RISK_COLORS_BGR.get(risk, RISK_COLORS_BGR["Critical"])
        rad = max(18, int(26 * scale))
        cv2.circle(canvas, (cx, cy), rad, color, thick, cv2.LINE_AA)
        cv2.line(canvas, (cx - rad // 2, cy - rad // 2), (cx + rad // 2, cy + rad // 2), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (cx - rad // 2, cy + rad // 2), (cx + rad // 2, cy - rad // 2), color, thick, cv2.LINE_AA)
    elif command == "Continue":
        # Subtle forward-clear chevron above center reticle
        chev_w = max(10, int(14 * scale))
        chev_y = cy - max(18, int(24 * scale))
        pts = np.array(
            [[cx - chev_w, chev_y + chev_w // 2], [cx, chev_y - chev_w // 2], [cx + chev_w, chev_y + chev_w // 2]],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], isClosed=False, color=HUD_GREEN, thickness=thick, lineType=cv2.LINE_AA)


def _draw_detections(
    canvas: np.ndarray,
    detections: Sequence[dict[str, Any]],
    scale: float,
) -> None:
    """Draw color-coded bounding boxes and distance/risk labels."""
    h, w = canvas.shape[:2]
    fscale = max(0.45, 0.58 * scale)
    box_thick = max(2, int(2.5 * scale))
    text_thick = max(1, int(1.6 * scale))

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        dist = float(det.get("distance_m", 0.0))
        cls_label = str(det["class_name"]).replace("_", " ").upper()
        box_risk = _box_risk_level(dist)
        color = RISK_COLORS_BGR[box_risk]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick, cv2.LINE_AA)

        label = f"{cls_label} | {dist:.1f}m | {box_risk.upper()}"
        (tw, th), baseline = cv2.getTextSize(label, FONT, fscale, text_thick)
        pad = max(4, int(5 * scale))
        pill_w = tw + 2 * pad

        pill_y2 = y1 if y1 - th - 2 * pad >= 0 else min(h - 1, y1 + th + 2 * pad)
        pill_y1 = max(0, pill_y2 - th - 2 * pad)
        pill_x1 = max(0, min(x1, w - 1 - pill_w))
        pill_x2 = min(w - 1, pill_x1 + pill_w)

        _blend_rect(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), HUD_DARK_BG, 0.80)
        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, 1)
        cv2.putText(
            canvas,
            label,
            (pill_x1 + pad, pill_y2 - pad - baseline // 2 + 2),
            FONT,
            fscale,
            HUD_WHITE,
            text_thick,
            cv2.LINE_AA,
        )


def _draw_top_bar_and_ticker(
    canvas: np.ndarray,
    risk: str,
    command: str,
    reason: str,
    grid_clearance: Optional[np.ndarray],
    latency_ms: float,
    num_detections: int,
    scale: float,
) -> None:
    """Draw top cockpit telemetry panels and bottom action log ticker."""
    h, w = canvas.shape[:2]
    bar_h = max(36, int(50 * scale))
    fscale = max(0.40, 0.55 * scale)
    fthick = max(1, int(1.5 * scale))
    pad = max(8, int(12 * scale))

    # Top banner
    _blend_rect(canvas, (0, 0), (w, bar_h), HUD_DARK_BG, 0.78)
    cv2.line(canvas, (0, bar_h), (w, bar_h), HUD_GREEN, 1)

    risk_color = RISK_COLORS_BGR.get(risk, HUD_GREEN)
    left_txt = f"RISK: {risk.upper()} | OBS: {num_detections}"
    cmd_txt = f"CMD: {command.upper()}"
    right_txt = ""
    if grid_clearance is not None and grid_clearance.shape == (3, 3):
        right_txt = f"TOP: {float(grid_clearance[0, 1]):.0f}% | MID: {float(grid_clearance[1, 1]):.0f}%"

    # Shrink top-bar font if needed so left, center, and right telemetry never overlap
    bar_fscale = fscale
    while bar_fscale > 0.30:
        lw = cv2.getTextSize(left_txt, FONT, bar_fscale, fthick)[0][0]
        cw = cv2.getTextSize(cmd_txt, FONT, bar_fscale * 1.05, fthick)[0][0]
        rw = cv2.getTextSize(right_txt, FONT, bar_fscale, fthick)[0][0] if right_txt else 0
        if lw + cw + rw + 6 * pad <= w:
            break
        bar_fscale -= 0.04

    lw = cv2.getTextSize(left_txt, FONT, bar_fscale, fthick)[0][0]
    cw = cv2.getTextSize(cmd_txt, FONT, bar_fscale * 1.05, fthick)[0][0]
    rw = cv2.getTextSize(right_txt, FONT, bar_fscale, fthick)[0][0] if right_txt else 0
    y_text = int(bar_h * 0.66)

    cv2.putText(canvas, left_txt, (pad, y_text), FONT, bar_fscale, risk_color, fthick, cv2.LINE_AA)

    right_x = w - rw - pad if right_txt else w - pad
    free_start = pad + lw + pad
    free_end = right_x - pad
    cmd_x = max(free_start, min((w - cw) // 2, free_end - cw))
    cv2.putText(canvas, cmd_txt, (cmd_x, y_text), FONT, bar_fscale * 1.05, HUD_WHITE, fthick, cv2.LINE_AA)

    if right_txt:
        cv2.putText(canvas, right_txt, (max(pad, right_x), y_text), FONT, bar_fscale, HUD_GREEN, fthick, cv2.LINE_AA)

    # Bottom action log ticker (preserve timestamp and Latency suffix; truncate only reason)
    tick_h = max(28, int(36 * scale))
    y_top = h - tick_h
    _blend_rect(canvas, (0, y_top), (w, h), HUD_DARK_BG, 0.82)
    cv2.line(canvas, (0, y_top), (w, y_top), HUD_GREEN, 1)

    timestamp = datetime.now().strftime("%H:%M:%S")
    ticker_fscale = max(0.34, 0.46 * scale)
    prefix = f"[ACTION LOG {timestamp}] "
    suffix = f" | Latency: {latency_ms:.1f}ms"
    avail_w = max(80, w - 2 * pad)

    reason_txt = reason.strip()
    log_msg = f"{prefix}{reason_txt}{suffix}"
    if cv2.getTextSize(log_msg, FONT, ticker_fscale, 1)[0][0] > avail_w:
        while reason_txt and cv2.getTextSize(f"{prefix}{reason_txt}...{suffix}", FONT, ticker_fscale, 1)[0][0] > avail_w:
            reason_txt = reason_txt[:-1]
        log_msg = f"{prefix}{reason_txt}...{suffix}" if reason_txt else f"{prefix.strip()}{suffix}"

    cv2.putText(
        canvas,
        log_msg,
        (pad, h - max(8, int(11 * scale))),
        FONT,
        ticker_fscale,
        HUD_WHITE,
        1,
        cv2.LINE_AA,
    )


def draw_cockpit_hud(
    img_bgr: np.ndarray,
    detections: Sequence[dict[str, Any]],
    scene_result: dict[str, Any],
    latency_ms: float = 0.0,
    show_grid: bool = True,
) -> np.ndarray:
    """Render the live Drone Cockpit HUD overlay onto a copy of img_bgr."""
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.50, min(w, h) / 850.0)

    grid_clearance = scene_result.get("grid_clearance")
    if grid_clearance is not None:
        grid_clearance = np.asarray(grid_clearance, dtype=np.float32)

    risk = str(scene_result.get("risk", "Low"))
    command = str(scene_result.get("command", "Continue"))
    reason = str(scene_result.get("reason", ""))
    escape_target_cell = scene_result.get("escape_target_cell")

    _draw_grid_overlay(canvas, grid_clearance, scale=scale, show_grid=show_grid)
    _draw_artificial_horizon(canvas, scale=scale)
    _draw_escape_vector(canvas, command=command, escape_target_cell=escape_target_cell, risk=risk, scale=scale)
    _draw_detections(canvas, detections=detections, scale=scale)
    _draw_top_bar_and_ticker(
        canvas,
        risk=risk,
        command=command,
        reason=reason,
        grid_clearance=grid_clearance,
        latency_ms=latency_ms,
        num_detections=len(detections),
        scale=scale,
    )
    return canvas
