# Step-by-Step Progress & Implementation Plan (`ML-H1`)

**Team:** DoomBots (Gaurav Mani Tripathi, Rajveer Singh, Prabhat Dubey, Tanu Patel)  
**Problem Statement:** `ML-H1` — Vision-Based Obstacle Detection & Avoidance for Drones  
**Hackathon Window:** 3 December 2026 · 9:00 AM – 6:00 PM (Time Stone Twist at 2:00 PM)

---

## 1. Current Progress Audit (Verified in Repository)

| Workstream | Status | Existing Files & Evidence | Notes |
| :--- | :---: | :--- | :--- |
| **Problem & Rulebook Analysis** | Done | [`Docs/Project_Agamotto_ML_Track_Problem_Statements.pdf`](./Project_Agamotto_ML_Track_Problem_Statements.pdf), [`Docs/Project_Agamotto_Round2_Rulebook.pdf`](./Project_Agamotto_Round2_Rulebook.pdf) | All Foundational, Ascended Mastery, Mystic Laws, and Round 2 rules mapped. |
| **Round 1 Abstract** | Done | [`Docs/DoomBots_ML-H1_Agamotto.pdf`](./DoomBots_ML-H1_Agamotto.pdf) | Architecture, tech stack, HUD design, and modular plan defined. |
| **Repo & Git Hygiene** | Done | [`.gitignore`](../.gitignore), Git branches (`main`, `gaurav`, `prabhat`, `rajveer`, `tanu`) | `.zip`, `Dataset/`, `ML-H1_obstacles/`, `*.pt`, `*.onnx` ignored. |
| **Dataset Integrity Audit** | Done | [`eda/01_data_audit.py`](../eda/01_data_audit.py), [`eda/EDA_SUMMARY.md`](../eda/EDA_SUMMARY.md) | `3,066` train & `540` val images verified (`0` missing/corrupt/malformed). |
| **Exploratory Data Analysis** | Done | [`eda/02_eda.py`](../eda/02_eda.py), [`eda/plots/`](../eda/plots/) | Identified small-object risk (`drone` 0.30%, `bird` 0.86%), `tower` aspect `0.26`, `power_line` 8.2 boxes/img. |
| **Thin-Wire Filter Prototype** | Done | [`eda/03_wire_filter_prototype.py`](../eda/03_wire_filter_prototype.py), [`preprocess.py`](../preprocess.py) | `enhance_thin_wires()` benchmarked at `10.13 ms` on `1280×720` with zero horizon seam. |
| **Dependency Lock (`requirements.txt`)** | **Pending** | — | Needed for reproducible local & judge workstation setup. |
| **Detector Training & ONNX Export (`detect.py`)** | **Pending** | — | Fine-tune `YOLOv11s`/`YOLOv8s`, log `mAP@0.5` overall & per-class, export ONNX. |
| **Depth & Distance Calibration (`depth.py`)** | **Pending** | — | Integrate Depth Anything V2 Small (ONNX) + inner-bbox median + meter scaling. |
| **3×3 Grid, Risk & Avoidance (`grid.py`)** | **Pending** | — | 9-sector clearance scoring, 4 risk levels, 7 commands + 1-line reason + unit tests. |
| **Parallel Pipeline & HUD (`app.py`)** | **Pending** | — | Thread-parallel inference (`<200 ms`), Cockpit HUD overlay, ZIP batch + `results.csv`. |
| **Time Stone Twist Integration** | **Pending** | — | Revealed at **2:00 PM**; must integrate cleanly without breaking baseline. |
| **Final `README.md` & Evaluation Prep** | **Pending** | [`README.md`](../README.md) (currently placeholder) | Must contain all 9 mandatory Round 2 Rulebook sections before **6:00 PM**. |

---

## 2. Step-by-Step Implementation Plan

### Step 1 — Environment Setup & Dataset Verification (9:00 AM – 9:20 AM)
- **Goal:** Ensure every teammate's local environment and cloud training notebook (Colab/Kaggle) can run preprocessing, training, ONNX Runtime, and Streamlit smoothly.
- **Tasks:**
  1. Create `requirements.txt` covering `ultralytics`, `onnxruntime` (or `onnxruntime-gpu`), `opencv-python-headless`, `numpy`, `pandas`, `streamlit`, `Pillow`, `torch`, `torchvision`, `huggingface_hub` / `transformers` (for Depth Anything V2 export), `pyyaml`.
  2. Confirm `ML-H1_obstacles/` is placed locally (ignored by git) and `data.yaml` points cleanly to `images/train` and `images/val`.
  3. Optionally generate an enhanced training/val copy (or train with `enhance_thin_wires` applied consistently in both training & inference) — **important:** if the detector is evaluated on wire-enhanced frames at inference time, validate `mAP@0.5` with the exact same preprocessing!
- **Deliverable:** `requirements.txt` committed; training notebook/script ready.

### Step 2 — Object Detector Training, Evaluation & ONNX Export (`detect.py`) (9:20 AM – 11:00 AM)
- **Goal:** Meet the Foundational `mAP@0.5` requirement across all 6 classes and export a fast ONNX model.
- **Tasks:**
  1. **Fast Baseline Training (GPU — Colab/Kaggle):**
     - Train `yolo11s.pt` (fallback `yolov8s.pt`) on `ML-H1_obstacles/data.yaml` at `imgsz=640`, `epochs=40–50`, `batch=16` (or `32`), `patience=10`.
     - Record overall `mAP@0.5` and **per-class `mAP@0.5`** (`power_line`, `tower`, `airplane`, `helicopter`, `drone`, `bird`) — these metrics are required in `README.md` and judge Q&A.
  2. **Small-Object Boost (if time/GPU permits):**
     - Per [`eda/EDA_SUMMARY.md`](../eda/EDA_SUMMARY.md), `drone` (`0.30%` area) and `bird` (`0.86%` area) benefit from higher resolution. Fine-tune from baseline best weights at `imgsz=960` (or `1024`) for 15–25 epochs and compare `mAP@0.5` before keeping.
  3. **ONNX Export:**
     - Export `best.pt` to ONNX (`opset=12`, `half=True` if running on GPU/FP16-capable EP, or FP32/dynamic quantized INT8 benchmarked on the actual demo laptop CPU — **verify which is faster on your exact laptop hardware before 1:00 PM!**).
  4. **Implement `detect.py`:**
     - Class `ObstacleDetector`: loads ONNX Runtime session (with `.pt` fallback), handles letterbox preprocessing, NMS, and coordinate unscaling.
     - Exposes `predict(img_bgr: np.ndarray, conf_thresh: float = 0.25) -> list[dict]`.
     - Includes a standalone CLI evaluation helper to report `mAP@0.5` and average detection latency on `val`.
- **Deliverable:** Working `detect.py`, saved weights in `models/` (keep git-ignored if large, or document download/path clearly), and logged validation `mAP@0.5`.

### Step 3 — Monocular Depth & Metric Distance Calibration (`depth.py`) (10:00 AM – 11:30 AM, in parallel)
- **Goal:** Predict relative depth maps in `~25 ms` and convert inner-bbox median depth into reliable metric distances (meters).
- **Tasks:**
  1. Download/export **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf` or official `vits` checkpoint) to ONNX (`input_size=518×518` or `384×384` if faster while retaining sharp wire edges). Benchmark latency on the demo laptop.
  2. **Implement `depth.py`:**
     - Class `DepthEstimator`: runs ONNX Runtime inference and returns a normalized relative inverse-depth map (`H × W`, `0.0` far to `1.0` near).
     - `extract_inner_bbox_depth(depth_map, bbox_xyxy, inner_ratio=0.5) -> float`: crops central 50% of bbox (clamped to >=1 px) and takes `np.median()` to eliminate sky bleed.
     - `estimate_distance_meters(rel_depth, bbox_xyxy, class_name, img_shape) -> float`: combines relative inverse depth with pinhole camera geometry (`FOV ≈ 84°`) and typical physical sizes per class (`power_line`, `tower`, `airplane`, `helicopter`, `drone`, `bird`).
     - Expose `annotate_distances(depth_map, detections, img_shape) -> list[dict]`.
  3. Sanity-check distance outputs across 10–15 `val` images with close vs. far objects to confirm monotonic ordering and realistic meter ranges.
- **Deliverable:** Working `depth.py` with benchmarked latency and verified meter calibration.

### Step 4 — 3×3 Free-Space Grid, Risk Rating & Avoidance Planner (`grid.py`) (11:00 AM – 12:15 PM)
- **Goal:** Deterministic, physically sound avoidance planning optimized for both safety and the **20 hidden scenario images** scored by the judges.
- **Tasks:**
  1. **Implement `grid.py`:**
     - `compute_free_space_grid(detections, depth_map, img_shape) -> np.ndarray`: returns `(3, 3)` clearance percentages (`0.0`–`100.0`).
       - Distribute each obstacle's hazard footprint across overlapped cells (using bbox-cell IoU/coverage), weighted by proximity (`distance_m` / `rel_depth`) and class severity (`power_line`, `tower` weighted higher for collision lethality).
       - Apply mild background depth penalty for unboxed near-field surfaces.
     - `assess_risk(detections, grid_clearance) -> str`: returns `Low`, `Medium`, `High`, or `Critical`.
     - `plan_maneuver(detections, grid_clearance, risk) -> tuple[str, str, tuple[int, int] | None]`: returns `(command, reason, escape_cell)` strictly from the 7 legal commands:
       - `Continue`, `Yaw Left`, `Yaw Right`, `Climb`, `Descend`, `Brake`, `Emergency Hover`.
     - **Domain-Specific Scenario Rules:**
       - Clear center corridor & `Low` risk → `Continue`.
       - Horizontal `power_line` across middle row → prefer `Climb` if `Top-Center` is clear (`>= 65%`), else `Brake` / `Emergency Hover`.
       - Tall `tower` in center column → prefer `Yaw Left` or `Yaw Right` toward whichever side column has higher clearance.
       - Close/multiple center obstacles (`< 12 m`) with no clear escape (`max escape clearance < 40%`) → `Emergency Hover`; moderate-close (`12–25 m`) with tight exits → `Brake`.
       - `reason` string: crisp one-liner citing obstacle class, distance in meters, sector, and why the chosen direction is safest.
  2. Create a deterministic unit test script (`tests/test_grid_scenarios.py`) covering synthetic scenarios (clear sky, centered power line, left bird, center tower, boxed-in clutter, close drone) to verify all 7 commands and 4 risk levels trigger predictably.
- **Deliverable:** Working `grid.py` + passing synthetic scenario tests.

### Step 5 — Parallel Pipeline, Cockpit HUD & Streamlit App (`app.py`) (12:15 PM – 1:00 PM & post-break)
- **Goal:** Complete an end-to-end working Pass-Tier + HUD Streamlit app **before** or right around the 2:00 PM twist so the team has a solid baseline.
- **Tasks:**
  1. **Parallel Pipeline Helper (`pipeline.py` or inside `app.py`):**
     - `enhance_thin_wires()` → parallel `ThreadPoolExecutor` (`detector.predict` + `depth_estimator.predict`) → `annotate_distances` → `compute_free_space_grid` → `assess_risk` → `plan_maneuver`.
     - Measure per-image wall-clock `latency_ms` and batch throughput (`img/s`).
  2. **Cockpit HUD Renderer (`draw_cockpit_hud`):**
     - Draw 3×3 translucent sector grid with clearance % badges.
     - Draw color-coded bounding boxes (`Low`=green, `Medium`=yellow, `High`=orange, `Critical`=red) with `CLASS | XXm | RISK`.
     - Draw artificial horizon line, top telemetry bar (`COMMAND`, `RISK`, `TOP/MID/BOT CLEARANCE`), directional escape vector arrow, and bottom `[ACTION LOG]` ticker with latency.
  3. **Streamlit App (`app.py`):**
     - **Mode 1 — Single Image:** Upload `.jpg`/`.png`, display HUD-annotated image, risk badge, command, one-line reason, 3×3 clearance grid visual, detection table, and inference latency.
     - **Mode 2 — Batch ZIP:** Upload `.zip` containing `.jpg`/`.png` files, run pipeline across all images, show progress + throughput (`img/s`), gallery preview of worst/critical frames, download annotated images `.zip`, and **download `results.csv`** with exact columns `filename,detections,risk,command`.
- **Deliverable:** End-to-end functional `streamlit run app.py` passing single image + ZIP batch tests.

### Step 6 — 2:00 PM Time Stone Twist Integration (2:00 PM – 4:30 PM)
- **Goal:** Absorb the mandatory twist requirement revealed at 2:00 PM without breaking the working baseline.
- **Protocol (per Round 2 Rulebook Section VII):**
  1. Create a feature branch or clean commit checkpoint *before* editing for the twist.
  2. Read the `ML-H1` twist carefully; identify which single module (`preprocess.py`, `detect.py`, `depth.py`, `grid.py`, or `app.py`) owns the new behavior.
  3. Implement the twist additively, test against any coordinator-provided sample files, and verify `results.csv` still strictly satisfies the input/output contract (unless the twist modifies it).

### Step 7 — Benchmarking, Validation, `README.md` & 6:00 PM Freeze (4:30 PM – 6:00 PM)
- **Tasks:**
  1. Run latency benchmark on 50 validation images on the **exact evaluation laptop**; verify `< 200 ms/image` average.
  2. Verify `results.csv` schema on a test ZIP upload (parse every `detections` JSON string, check all `risk` and `command` values are from the valid sets).
  3. Write comprehensive [`README.md`](../README.md) covering all **9 mandatory items** from Round 2 Rulebook Section V:
     1. Project title and PS Code (`ML-H1`)
     2. Team name and member details (name, reg no, branch, year)
     3. Problem understanding and proposed solution
     4. Tech stack, libraries, APIs, and datasets used
     5. Model approach, features used, and validation scores (`mAP@0.5` overall & per-class)
     6. Setup and run instructions (`pip install -r requirements.txt`, `streamlit run app.py`, model loading)
     7. Time Stone Twist: what was built and how to use it
     8. Pre-trained models, code snippets, and external resources with credits
     9. Deployed link (if any), known limitations, and future improvements
  4. **Final Checks before 6:00 PM:**
     - Hourly commits pushed to GitHub (no force-push, no commits after 6:00 PM).
     - Trained weights saved locally and Streamlit app running and warmed up before 6:00 PM evaluation starts.
     - All 4 team members review `preprocess.py`, `detect.py`, `depth.py`, `grid.py`, and `app.py` so everyone can answer Q&A on any component.

---

## 3. Suggested Team Work Split (Parallel Execution)

Full module contracts, branch boundaries, and integration checkpoints are detailed in [`Docs/TEAM_TASK_DIVISION.md`](./TEAM_TASK_DIVISION.md):

| Team Member | Branch | Primary Ownership | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Gaurav Mani Tripathi** | `gaurav` | `detect.py` + YOLO Training | Fine-tune `YOLOv11s`/`YOLOv8s`, compute per-class `mAP@0.5`, export & benchmark ONNX |
| **Prabhat Dubey** | `prabhat` | `depth.py` + `preprocess.py` | Depth Anything V2 Small ONNX setup, inner-bbox median depth, pinhole metric distance scaler |
| **Rajveer Singh** | `rajveer` | `grid.py` + Scenario Tests | 3×3 free-space grid, risk rating, 7-command heuristic planner, synthetic unit tests |
| **Tanu Patel** | `tanu` | `pipeline.py`, `hud.py`, `app.py`, `README.md` | Parallel pipeline, Cockpit HUD overlay, Streamlit UI (single + ZIP + `results.csv`), `requirements.txt` |

---

## 4. Round 2 Operational Checklist

- [ ] Public GitHub repo submitted on Google Form before 9:00 AM
- [ ] Hourly git commits & pushes maintained throughout 9:00 AM – 6:00 PM
- [ ] `requirements.txt` verified in clean venv on evaluation laptop
- [ ] Overall & per-class `mAP@0.5` recorded on validation set
- [ ] End-to-end latency `< 200 ms` verified on evaluation laptop
- [ ] `results.csv` schema (`filename`, `detections`, `risk`, `command`) validated
- [ ] 2:00 PM Time Stone Twist implemented, tested, and documented
- [ ] `README.md` completed with all 9 required sections before 6:00 PM
- [ ] Trained models cached locally & Streamlit app running at workstation at 6:00 PM
