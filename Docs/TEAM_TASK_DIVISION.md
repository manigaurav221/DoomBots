# Parallel Team Task Division & Integration Plan (`ML-H1`)

**Team:** DoomBots  
**Members:** Gaurav Mani Tripathi (`20253101`), Prabhat Dubey (`20253192`), Rajveer Singh (`20253222`), Tanu Patel (`20253300`)  
**Branches:** `gaurav`, `prabhat`, `rajveer`, `tanu` → merge into `main`  
**References:** [`Docs/ARCHITECTURE.md`](./ARCHITECTURE.md) · [`Docs/IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md)

---

## 1. How All 4 Members Work in Parallel Without Blocking

To prevent anyone from waiting on trained model weights or another person's code, all four tracks communicate strictly through **locked module interfaces**:

```
preprocess.py ──▶ detect.py (Gaurav) ──┐
                                       ├──▶ depth.py (Prabhat) ──▶ grid.py (Rajveer) ──▶ app.py / hud.py (Tanu)
preprocess.py ─────────────────────────┘
```

- **Gaurav** only needs `preprocess.py` + dataset (`ML-H1_obstacles/`).
- **Prabhat** can test `depth.py` immediately using ground-truth `.txt` labels from `ML-H1_obstacles/labels/val/` converted to pixel boxes—zero dependency on YOLO weights.
- **Rajveer** can build and unit-test `grid.py` immediately using synthetic detection dicts + dummy depth arrays—zero dependency on YOLO or Depth Anything weights.
- **Tanu** can build `pipeline.py`, `hud.py`, `app.py`, and `results.csv` export immediately using lightweight mock stubs matching the contracts below—zero dependency on live models until integration.

---

## 2. Locked Module Contracts (Do Not Change Signatures Without Team Sync)

### Contract A — `detect.py` (Owner: Gaurav)
```python
class ObstacleDetector:
    def __init__(self, weights_path: str, imgsz: int = 640, conf_thresh: float = 0.25) -> None: ...
    def predict(self, img_bgr: np.ndarray) -> list[dict]: ...
```
Each item in the returned `list[dict]`:
```python
{
    "class_id": int,                    # 0..5
    "class_name": str,                  # power_line | tower | airplane | helicopter | drone | bird
    "confidence": float,                # 0.0..1.0
    "bbox_xyxy": [int, int, int, int],  # [x1, y1, x2, y2] in original img_bgr pixels
    "bbox_norm": [float, float, float, float],  # [xc, yc, w, h] in 0..1
}
```

### Contract B — `depth.py` (Owner: Prabhat)
```python
class DepthEstimator:
    def __init__(self, model_path: str, input_size: int = 518) -> None: ...
    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return HxW float32 relative inverse-depth map normalized to [0.0 (far), 1.0 (near)]."""

def annotate_distances(
    depth_map: np.ndarray,
    detections: list[dict],
    img_shape: tuple[int, int],
) -> list[dict]:
    """Add 'rel_depth' (float) and 'distance_m' (float) to each detection dict."""
```

### Contract C — `grid.py` (Owner: Rajveer)
```python
def analyze_scene(
    detections: list[dict],
    depth_map: np.ndarray,
    img_shape: tuple[int, int],
) -> dict: ...
```
Returned `dict`:
```python
{
    "grid_clearance": np.ndarray,  # shape (3, 3) float, 0.0 (blocked) .. 100.0 (clear)
    "risk": str,                   # "Low" | "Medium" | "High" | "Critical"
    "command": str,                # "Continue" | "Yaw Left" | "Yaw Right" | "Climb" | "Descend" | "Brake" | "Emergency Hover"
    "reason": str,                 # crisp 1-line explanation
    "escape_target_cell": tuple[int, int] | None,  # (row, col) in 0..2, or None for Continue/Brake/Hover
}
```

---

## 3. File Ownership & Parallel Task Assignments

To ensure **zero merge conflicts**, each member edits only their owned files:

| Member | Branch | Owned Files | Do Not Edit |
| :--- | :--- | :--- | :--- |
| **Gaurav Mani Tripathi** | `gaurav` | `detect.py`, `train_yolo.py` (or training notebook), `eval_detector.py` | `depth.py`, `grid.py`, `app.py` |
| **Prabhat Dubey** | `prabhat` | `depth.py`, `preprocess.py` (existing), `eval_depth.py` | `detect.py`, `grid.py`, `app.py` |
| **Rajveer Singh** | `rajveer` | `grid.py`, `tests/test_grid_scenarios.py` | `detect.py`, `depth.py`, `app.py` |
| **Tanu Patel** | `tanu` | `requirements.txt`, `pipeline.py`, `hud.py`, `app.py`, `README.md` | `detect.py`, `depth.py`, `grid.py` |

---

### Track A — Gaurav Mani Tripathi (`branch: gaurav`)
**Role:** Object Detection Training, Evaluation & ONNX Export (`detect.py`)

1. **Train Baseline Detector (GPU):**
   - Fine-tune `yolo11s.pt` (fallback `yolov8s.pt`) on `ML-H1_obstacles/data.yaml` at `imgsz=640`, `epochs=40–50`.
   - Apply `enhance_thin_wires()` consistently if training on enhanced frames (or benchmark raw vs. enhanced on `val` so training & inference match).
2. **Evaluate & Log Metrics:**
   - Compute overall `mAP@0.5` and **per-class `mAP@0.5`** for all 6 classes (`power_line`, `tower`, `airplane`, `helicopter`, `drone`, `bird`).
   - If GPU time remains, fine-tune at `imgsz=960` or `1024` to lift small-object recall (`drone` 0.30% median area, `bird` 0.86% median area).
3. **Export & Benchmark ONNX:**
   - Export `best.pt` to ONNX (`models/yolo_mlh1.onnx`) and benchmark FP16 vs. FP32/INT8 latency on the actual demo laptop CPU/GPU.
4. **Implement `detect.py`:**
   - Implement `ObstacleDetector` matching Contract A with letterbox resize, ONNX Runtime inference, NMS, and `.pt` fallback.
- **Done Criteria:** `detect.py` returns valid Contract A dicts, validation `mAP@0.5` table is logged, and inference latency is measured.

---

### Track B — Prabhat Dubey (`branch: prabhat`)
**Role:** Monocular Depth & Metric Distance Calibration (`depth.py`)

1. **Export Depth Anything V2 Small:**
   - Load `Depth-Anything-V2-Small` (`vits`), export to ONNX (`models/depth_v2_small.onnx`), and benchmark inference on the demo laptop (`~25 ms` target; test `input_size=518` vs. `384` for speed/sharpness trade-off).
2. **Implement Inner-BBox Median Depth:**
   - Implement `extract_inner_bbox_depth()` using the central `40%–50%` crop of `[x1, y1, x2, y2]` (clamped to `>= 1 px` for thin wires) and `np.median()` to prevent sky bleed.
3. **Implement Metric Distance Calibration (Meters):**
   - Implement `estimate_distance_meters()` fusing normalized relative inverse depth with pinhole camera geometry (`FOV ≈ 84°`) and typical class physical sizes (`power_line`, `tower`, `airplane`, `helicopter`, `drone`, `bird`), clamped to realistic bounds.
4. **Verify Without Waiting on YOLO:**
   - Write a small validation script (`eval_depth.py`) reading `ML-H1_obstacles/labels/val/*.txt` ground-truth boxes to confirm close objects consistently yield smaller meter distances than distant objects.
- **Done Criteria:** `depth.py` matches Contract B, runs within budget, and produces sane meter distances on `val` images.

---

### Track C — Rajveer Singh (`branch: rajveer`)
**Role:** 3×3 Free-Space Grid, Risk Rating & Reactive Avoidance (`grid.py`)

1. **Implement 3×3 Free-Space Grid:**
   - Partition frame into `Top/Mid/Bottom × Left/Center/Right` cells and score each `0.0%` (blocked) to `100.0%` (clear) using obstacle overlap, proximity (`distance_m` / `rel_depth`), class hazard weight (`power_line` and `tower` highest), and unboxed near-field depth occupancy.
2. **Implement 4-Level Risk Assessment:**
   - Classify each frame as `Low`, `Medium`, `High`, or `Critical` based on minimum distance, center-corridor overlap, and class criticality.
3. **Implement 7-Command Avoidance Planner:**
   - Output strictly one of: `Continue`, `Yaw Left`, `Yaw Right`, `Climb`, `Descend`, `Brake`, `Emergency Hover`.
   - Encode aerial safety priors critical for the **20 hidden scenario images**:
     - Clear forward corridor → `Continue`.
     - Horizontal `power_line` spanning middle cells → prefer `Climb` (if `Top-Center` clear) over lateral yaw.
     - Tall vertical `tower` in center column → prefer `Yaw Left` or `Yaw Right` toward higher-clearance flank.
     - Extreme close obstacle (`< 10–12 m`) with blocked escape cells → `Emergency Hover`; tight moderate-close corridor → `Brake`.
   - Generate a crisp, informative 1-line `reason` string.
4. **Build Scenario Unit Tests (`tests/test_grid_scenarios.py`):**
   - Test all 7 commands and 4 risk levels with synthetic edge cases (clear sky, head-on wire, centered tower, right-side bird, multi-obstacle box-in) so behavior is 100% deterministic.
- **Done Criteria:** `grid.py` matches Contract C and `tests/test_grid_scenarios.py` passes all scenarios.

---

### Track D — Tanu Patel (`branch: tanu`)
**Role:** Parallel Pipeline, Cockpit HUD, Streamlit App & Repo Docs (`pipeline.py`, `hud.py`, `app.py`)

1. **Setup `requirements.txt` & Pipeline Orchestrator (`pipeline.py`):**
   - Create `requirements.txt` so every teammate has identical dependencies.
   - Build `pipeline.py` running `enhance_thin_wires()` → parallel `ThreadPoolExecutor(max_workers=2)` (`ObstacleDetector.predict` + `DepthEstimator.predict`) → `annotate_distances()` → `analyze_scene()` while recording `latency_ms`.
   - Start with temporary mock stubs for `detect`/`depth`/`grid` so UI development proceeds at full speed immediately.
2. **Build Cockpit HUD Renderer (`hud.py`):**
   - Render translucent 3×3 grid overlay with sector `% CLEAR` labels.
   - Render artificial horizon, color-coded bounding boxes (`CLASS | XXm | RISK`), top telemetry bar (`COMMAND`, `RISK`, sector clearances), directional escape reticle arrow, and bottom `[ACTION LOG]` ticker with latency.
3. **Build Streamlit App (`app.py`):**
   - **Single Image Mode:** Upload `.jpg`/`.png`, show live Cockpit HUD, risk badge, recommended command, one-line reason, 3×3 grid breakdown, detection table, and latency (`ms`).
   - **Batch ZIP Mode:** Upload `.zip` of `.jpg`/`.png` images, process batch with progress bar + throughput (`img/s`), preview outputs, download annotated images `.zip`, and **one-click download `results.csv`** with exact columns: `filename`, `detections` (JSON list of `{class, confidence, box, distance}`), `risk`, `command`.
4. **Maintain `README.md`:**
   - Fill in all 9 Round 2 Rulebook sections once model `mAP@0.5` scores and twist details are ready.
- **Done Criteria:** `streamlit run app.py` works end-to-end with single images and ZIP batches, outputs valid `results.csv`, and hits `< 200 ms/image` once real models are plugged in.

---

## 4. Synchronized Hackathon Schedule (11:00 AM – 6:00 PM)

| Time Window | Activity | Sync / Git Action |
| :--- | :--- | :--- |
| **11:00 AM – 1:00 PM** | **Parallel Build Sprint 1:** All 4 tracks build & unit-test independently on own branches. | Push hourly commits on `gaurav`, `prabhat`, `rajveer`, `tanu`. |
| **1:00 PM – 2:00 PM** | **Integration Checkpoint 1 (Lunch/Break):** Merge all 4 branches into `main`; replace mock stubs in `pipeline.py` with real `detect.py`, `depth.py`, `grid.py`. | Test end-to-end on 5 `val` images + 1 sample `.zip`. |
| **2:00 PM – 2:15 PM** | **Time Stone Twist Reveal:** Review twist requirement; assign twist subtasks to the owning module(s) without breaking working baseline. | Commit clean pre-twist tag/checkpoint on `main`. |
| **2:15 PM – 4:30 PM** | **Parallel Build Sprint 2:** Implement twist + high-res YOLO refinement + distance calibration & scenario tuning. | Hourly commits pushed to GitHub. |
| **4:30 PM – 5:30 PM** | **Integration Checkpoint 2 & Verification:** Merge twist updates to `main`, benchmark `< 200 ms/img` on demo laptop, validate `results.csv` schema, finalize `README.md`. | Final merge PRs into `main`. |
| **5:30 PM – 6:00 PM** | **Code Freeze & Q&A Prep:** Cache ONNX models locally, launch Streamlit app, conduct 15-min team walkthrough of all 5 modules. | Final commit pushed **before 6:00 PM sharp**. |

---

## 5. Pre-Evaluation Cross-Knowledge Walkthrough (5:30 PM)

Per Round 2 Rulebook Section VIII (*"Every team member must be able to explain any part of the code and approach"*), spend 15 minutes before freeze walking through:
1. **Gaurav explains `detect.py`:** Why `YOLOv11s` + ONNX, how `imgsz` handles small `drone`/`bird` boxes, and what `mAP@0.5` was achieved.
2. **Prabhat explains `preprocess.py` & `depth.py`:** Why full-frame CLAHE + unsharp avoids horizon seams (`10.13 ms`), why inner-bbox median avoids sky bleed, and how relative depth converts to meters.
3. **Rajveer explains `grid.py`:** How the 3×3 clearance scores, 4 risk levels, and 7 avoidance commands work (especially `power_line` vs. `tower` logic).
4. **Tanu explains `pipeline.py`, `hud.py`, `app.py`:** How parallel ONNX inference keeps total latency `< 200 ms` and how `results.csv` matches the Mystic Laws schema.
