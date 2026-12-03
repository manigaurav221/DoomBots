"""YOLOv11/YOLOv8 obstacle detector matching Locked Module Contract A."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

CLASS_NAMES: tuple[str, ...] = (
    "power_line",
    "tower",
    "airplane",
    "helicopter",
    "drone",
    "bird",
)


def _letterbox(
    img_bgr: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image to square `new_shape` while preserving aspect ratio."""
    h, w = img_bgr.shape[:2]
    ratio = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * ratio)), int(round(h * ratio)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img_resized = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img_bgr

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (dw, dh)


def _format_detection(
    cls_id: int,
    conf: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
) -> dict:
    """Build a Contract A detection dictionary clipped to image bounds."""
    x1_c = max(0, min(img_w - 1, int(round(x1))))
    y1_c = max(0, min(img_h - 1, int(round(y1))))
    x2_c = max(0, min(img_w, int(round(x2))))
    y2_c = max(0, min(img_h, int(round(y2))))

    bw = max(0.0, float(x2_c - x1_c))
    bh = max(0.0, float(y2_c - y1_c))
    xc = float(x1_c) + bw / 2.0
    yc = float(y1_c) + bh / 2.0

    name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)
    return {
        "class_id": int(cls_id),
        "class_name": name,
        "confidence": float(round(conf, 4)),
        "bbox_xyxy": [x1_c, y1_c, x2_c, y2_c],
        "bbox_norm": [
            float(round(xc / img_w, 6)),
            float(round(yc / img_h, 6)),
            float(round(bw / img_w, 6)),
            float(round(bh / img_h, 6)),
        ],
    }


class ObstacleDetector:
    """ONNX Runtime obstacle detector with Ultralytics `.pt` fallback."""

    def __init__(
        self,
        weights_path: str,
        imgsz: int = 640,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")

        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.backend = "onnx" if self.weights_path.suffix.lower() == ".onnx" else "pt"

        if self.backend == "onnx":
            import onnxruntime as ort

            available = ort.get_available_providers()
            if providers is None:
                chosen = [
                    p
                    for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                    if p in available
                ] or available
            else:
                chosen = list(providers)

            self.session = ort.InferenceSession(str(self.weights_path), providers=chosen)
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                self.imgsz = int(inp.shape[2])
            self.model = None
        else:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights_path))
            self.session = None
            self.input_name = ""

    def predict(
        self,
        img_bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
    ) -> list[dict]:
        """Run obstacle detection on a BGR image and return Contract A dicts."""
        if img_bgr is None or img_bgr.ndim != 3 or img_bgr.size == 0:
            raise ValueError("Expected non-empty HxWx3 BGR image.")

        thresh = self.conf_thresh if conf_thresh is None else float(conf_thresh)
        img_h, img_w = img_bgr.shape[:2]

        if self.backend == "pt":
            results = self.model.predict(
                img_bgr,
                imgsz=self.imgsz,
                conf=thresh,
                iou=self.iou_thresh,
                verbose=False,
            )
            detections: list[dict] = []
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
                    detections.append(
                        _format_detection(cls_id, float(conf), x1, y1, x2, y2, img_w, img_h)
                    )
            return detections

        return self._predict_onnx(img_bgr, thresh, img_w, img_h)

    def _predict_onnx(
        self,
        img_bgr: np.ndarray,
        thresh: float,
        img_w: int,
        img_h: int,
    ) -> list[dict]:
        padded, ratio, (dw, dh) = _letterbox(img_bgr, new_shape=self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        blob = blob[np.newaxis, ...]

        raw = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(raw, axis=0)

        # End-to-end NMS-exported ONNX: (N, 6) -> [x1, y1, x2, y2, conf, cls_id]
        if preds.ndim == 2 and preds.shape[1] == 6:
            keep = preds[:, 4] >= thresh
            preds = preds[keep]
            detections: list[dict] = []
            for x1, y1, x2, y2, conf, cls_id in preds:
                detections.append(
                    _format_detection(
                        int(cls_id),
                        float(conf),
                        (x1 - dw) / ratio,
                        (y1 - dh) / ratio,
                        (x2 - dw) / ratio,
                        (y2 - dh) / ratio,
                        img_w,
                        img_h,
                    )
                )
            return detections

        # Standard Ultralytics ONNX output: (4 + C, N) -> transpose to (N, 4 + C)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        scores_all = preds[:, 4:]
        class_ids = np.argmax(scores_all, axis=1)
        confidences = scores_all[np.arange(scores_all.shape[0]), class_ids]

        mask = confidences >= thresh
        if not np.any(mask):
            return []

        boxes_xywh = preds[mask, :4]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        w = boxes_xywh[:, 2]
        h = boxes_xywh[:, 3]

        nms_boxes = np.stack([x1, y1, w, h], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), thresh, self.iou_thresh)
        if len(indices) == 0:
            return []

        detections = []
        for idx in np.asarray(indices).flatten():
            bx1 = (x1[idx] - dw) / ratio
            by1 = (y1[idx] - dh) / ratio
            bx2 = (x1[idx] + w[idx] - dw) / ratio
            by2 = (y1[idx] + h[idx] - dh) / ratio
            detections.append(
                _format_detection(
                    int(class_ids[idx]),
                    float(confidences[idx]),
                    bx1,
                    by1,
                    bx2,
                    by2,
                    img_w,
                    img_h,
                )
            )
        return detections


def _box_center_area(bbox_xyxy: Sequence[int | float]) -> tuple[float, float, float]:
    """Return (xc, yc, area) for a [x1, y1, x2, y2] bounding box."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return x1 + w / 2.0, y1 + h / 2.0, w * h


def match_and_estimate_motion(
    dets_t: Sequence[dict],
    dets_t1: Sequence[dict],
    img_shape: tuple[int, int],
    max_center_dist_norm: float = 0.40,
) -> list[dict]:
    """
    Match detections from frame `t` to frame `t+1` and classify threat kinematics.

    Returns one motion record per matched object in `dets_t1`, sorted by
    approaching priority and area ratio.
    """
    img_h, img_w = int(img_shape[0]), int(img_shape[1])
    if img_h <= 0 or img_w <= 0 or not dets_t or not dets_t1:
        return []

    diag = float(np.hypot(img_w, img_h))
    candidates: list[tuple[float, float, int, int]] = []
    for i_t, d_t in enumerate(dets_t):
        xc_t, yc_t, _ = _box_center_area(d_t["bbox_xyxy"])
        for i_t1, d_t1 in enumerate(dets_t1):
            if d_t["class_name"] != d_t1["class_name"]:
                continue
            xc_t1, yc_t1, _ = _box_center_area(d_t1["bbox_xyxy"])
            dist_norm = float(np.hypot(xc_t1 - xc_t, yc_t1 - yc_t)) / diag
            if dist_norm <= max_center_dist_norm:
                candidates.append((dist_norm, -float(d_t1["confidence"]), i_t, i_t1))

    candidates.sort(key=lambda item: (item[0], item[1]))
    used_t: set[int] = set()
    used_t1: set[int] = set()
    motion_records: list[dict] = []

    for _, _, i_t, i_t1 in candidates:
        if i_t in used_t or i_t1 in used_t1:
            continue
        used_t.add(i_t)
        used_t1.add(i_t1)

        d_t = dets_t[i_t]
        d_t1 = dets_t1[i_t1]
        xc_t, yc_t, area_t = _box_center_area(d_t["bbox_xyxy"])
        xc_t1, yc_t1, area_t1 = _box_center_area(d_t1["bbox_xyxy"])

        area_ratio = area_t1 / area_t
        dx_px = xc_t1 - xc_t
        dy_px = yc_t1 - yc_t
        dx_norm = dx_px / img_w
        dy_norm = dy_px / img_h

        crossing_dir = "none"
        if area_ratio >= 1.25:
            motion_state = "approaching"
            if dx_norm > 0.01:
                evasive_side = "Yaw Left"
            elif dx_norm < -0.01:
                evasive_side = "Yaw Right"
            else:
                evasive_side = "Yaw Left" if xc_t1 >= img_w * 0.5 else "Yaw Right"
        elif abs(dx_norm) >= 0.05 and area_ratio < 1.20:
            motion_state = "crossing"
            crossing_dir = "right" if dx_norm > 0 else "left"
            moving_away_from_center = abs(xc_t1 - img_w * 0.5) >= abs(xc_t - img_w * 0.5)
            if moving_away_from_center:
                evasive_side = "Continue"
            else:
                evasive_side = "Yaw Left" if dx_norm > 0 else "Yaw Right"
        else:
            motion_state = "static"
            evasive_side = "Continue"

        motion_records.append(
            {
                "det_t1_index": i_t1,
                "class_name": d_t1["class_name"],
                "confidence": float(d_t1["confidence"]),
                "bbox_t": list(d_t["bbox_xyxy"]),
                "bbox_t1": list(d_t1["bbox_xyxy"]),
                "area_ratio": round(float(area_ratio), 3),
                "dx_px": round(float(dx_px), 2),
                "dy_px": round(float(dy_px), 2),
                "dx_norm": round(float(dx_norm), 4),
                "dy_norm": round(float(dy_norm), 4),
                "motion_state": motion_state,
                "crossing_dir": crossing_dir,
                "evasive_side": evasive_side,
            }
        )

    priority = {"approaching": 0, "crossing": 1, "static": 2}
    motion_records.sort(key=lambda r: (priority[r["motion_state"]], -r["area_ratio"]))
    return motion_records
