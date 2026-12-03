# End-to-End Project Process, Model Training & Technical Architecture Guide (`ML-H1`)

**Project:** Vision-Based Obstacle Detection & Avoidance for Drones (`ML-H1`)  
**Team:** DoomBots — Gaurav Mani Tripathi (`20253101`), Prabhat Dubey (`20253192`), Rajveer Singh (`20253222`), Tanu Patel (`20253300`)  
**Target:** Real-time (`< 200 ms/image`) aerial hazard perception, metric distance estimation, 3×3 free-space grid scoring, and deterministic 7-command avoidance planning with a Cockpit HUD.

---

## Overview: System Pipeline & Competitive Edge

```
Input Image / ZIP Frame
  │
  ▼  [Phase 1: preprocess.py]  (~10.13 ms)
  │  Full-frame LAB CLAHE + Unsharp Mask (sharpens faint wires without horizon seams)
  │
  ├───────────────────────────────────────────┐
  ▼  [Phase 2: detect.py]                     ▼  [Phase 3: depth.py]
  │  YOLOv11s (ONNX Runtime)                  │  Depth Anything V2 Small (ONNX Runtime)
  │  6-class 2D bboxes + confidence           │  Dense HxW relative inverse-depth map
  └───────────────────┬───────────────────────┘  (Executed concurrently via ThreadPoolExecutor)
                      ▼
     [Phase 3b: depth.py -> annotate_distances()]  (~2 ms)
     Inner-BBox Central Crop Median + Pinhole/Class-Prior Metric Calibration (meters)
                      │
                      ▼
     [Phase 4: grid.py -> analyze_scene()]  (~2 ms)
     3×3 Free-Space Clearance Grid + 4-Level Risk + 7-Command Aerial Safety Planner
                      │
                      ▼
     [Phase 5: hud.py + app.py]  (~10–15 ms)
     Cockpit HUD Overlay + Single/Batch ZIP Streamlit UI + results.csv Export
```

### Why This Architecture Wins (Core Technical Edges)
1. **Parallel Perception (`ThreadPoolExecutor`):** Object detection (`detect.py`) and monocular depth (`depth.py`) share no input dependency and run concurrently, keeping total end-to-end latency within `~115–170 ms` (`< 200 ms/image` target).
2. **Domain-Specific Wire & Small-Object Handling:** Full-frame mild LAB CLAHE + unsharp masking enhances faint `power_line` edges in `10.13 ms` without creating horizon seams, while `YOLOv11s` (`imgsz=640` baseline, `960/1024` upgrade path) targets tiny `drone` (`0.30%` median area) and `bird` (`0.86%`) boxes.
3. **Sky-Bleed-Resistant Metric Depth:** Instead of averaging depth over a full bounding box (which includes sky pixels around thin wires and narrow towers), `depth.py` takes `np.median()` over the central `40%–50%` inner crop and fuses relative disparity with pinhole geometry (`FOV ≈ 84°`) and class size priors.
4. **Physically Grounded Avoidance Priors:** `grid.py` distinguishes horizontal `power_line` hazards (prefer `Climb` over lateral yaw) from tall vertical `tower` hazards (prefer `Yaw Left`/`Yaw Right` toward the clearer flank).
5. **Zero-Blocking Parallel Team Execution:** Locked Contracts A, B, and C + strict file ownership allow all 4 members to build and unit-test independently on separate branches (`gaurav`, `prabhat`, `rajveer`, `tanu`).

---

## Phase 0: Problem Analysis, Dataset Audit & Exploratory Data Analysis (EDA)

### Technologies & Scripts Used
- **Audit Script:** [`eda/01_data_audit.py`](../eda/01_data_audit.py)
- **EDA Script:** [`eda/02_eda.py`](../eda/02_eda.py)
- **Summary & Plots:** [`eda/EDA_SUMMARY.md`](../eda/EDA_SUMMARY.md), `eda/plots/`
- **Libraries:** Python, `pathlib`, `cv2` (OpenCV), `numpy`, `matplotlib`/`pandas`

### What Phase 0 Does
1. **Integrity Verification (`01_data_audit.py`):**
   - Verified `3,066` training images + `3,066` label files and `540` validation images + `540` label files.
   - Confirmed `0` missing labels, `0` orphan files, `0` corrupt images, `0` empty labels, and `0` out-of-bounds YOLO coordinates.
2. **Resolution & Bounding Box Geometry Profiling (`02_eda.py`):**
   - Image resolutions: `1024×1024` (`~71%`) and `1280×720` (`~29%`).
   - Computed per-class box counts, image frequency, median area %, 10th-percentile pixel dimensions (`p10`), and median aspect ratios (`w/h`):

| Class ID | Class Name | Train Boxes | Train Images | Median Area (%) | p10 Width (px) | p10 Height (px) | Median Aspect (`w/h`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `power_line` | 7,279 | 890 (29.0%) | 4.27% | 18.9 | 23.5 | 0.77 |
| `1` | `tower` | 708 | 417 (13.6%) | 7.23% | 28.8 | 102.4 | 0.26 |
| `2` | `airplane` | 753 | 544 (17.7%) | 1.50% | 27.0 | 32.2 | 1.18 |
| `3` | `helicopter` | 726 | 544 (17.7%) | 1.82% | 43.0 | 51.0 | 0.91 |
| `4` | `drone` | 588 | 545 (17.8%) | 0.30% | 29.9 | 37.0 | 0.94 |
| `5` | `bird` | 1,139 | 541 (17.6%) | 0.86% | 39.0 | 40.0 | 0.83 |

### Problems Identified & How Subsequent Phases Tackle Them
- **Tiny Targets (`drone`, `bird`):** `drone` has the smallest median area (`0.30%`) and fewest boxes (`588`). Addressed by using `YOLOv11s` (stronger small-object feature pyramid than nano models) at `imgsz=640` baseline with a `960`/`1024` fine-tuning path.
- **Extreme Vertical Aspect Ratio (`tower`):** Median `w/h = 0.26` and lowest image presence (`13.6%`). Addressed by preserving aspect ratio via letterbox padding (`_letterbox`) instead of squashing images, and avoiding aggressive aspect-ratio distortion.
- **Faint Multi-Box `power_line` Hazards:** `~8.2` boxes per image across both sky-facing and top-down/nadir views. Addressed by full-frame thin-wire contrast enhancement in Phase 1.

---

## Phase 1: Image Loading & Thin-Wire Preprocessing (`preprocess.py`)

### Technologies Used
- **File:** [`preprocess.py`](../preprocess.py) (prototyped & benchmarked in [`eda/03_wire_filter_prototype.py`](../eda/03_wire_filter_prototype.py))
- **Libraries:** OpenCV (`cv2`), NumPy (`np`)

### Step-by-Step Implementation Details
1. **`load_image_bgr(source)`:**
   - Accepts `str` / `Path` (via `cv2.imread`), raw `bytes` / `bytearray` from Streamlit uploads or `.zip` archives (via `np.frombuffer` + `cv2.imdecode`), or an existing `np.ndarray`.
   - Standardizes all inputs into `HxWx3` `uint8` BGR format.
2. **`enhance_thin_wires(img_bgr, alpha=0.30)`:**
   - **Color Space Conversion:** Converts BGR to `CIE LAB` (`cv2.COLOR_BGR2LAB`) so contrast enhancement only modifies luminance (`L` channel) without shifting object colors (`a`, `b` channels).
   - **Mild CLAHE:** Applies Contrast Limited Adaptive Histogram Equalization (`cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))`) to the `L` channel, pulling faint overhead wires out of bright skies or textured ground.
   - **Unsharp Masking:** Reconstructs BGR, applies `cv2.GaussianBlur(..., sigmaX=1.2)`, and blends `cv2.addWeighted(img_clahe, 1.0 + alpha, blur, -alpha, 0)` with `alpha=0.30` to sharpen thin wire edges.

### Problem Tackled & Edge Achieved
- **Problem:** Sky-only cropping prototypes created an artificial horizontal seam at the sky/ground boundary, causing false `power_line` edges and missing nadir/top-down power lines over roads/vegetation.
- **Edge:** Full-frame mild `LAB` CLAHE + unsharp runs in **`10.13 ms`** on `1280×720` with **zero horizon seams** and works identically for sky and nadir views.

---

## Phase 2: Object Detection Training, Evaluation & ONNX Export (`train_yolo.py`, `detect.py`, `eval_detector.py`)

### Technologies Used
- **Model Architecture:** `YOLOv11s` (`yolo11s.pt`, 181 layers, `9,430,114` parameters, `21.7 GFLOPs`; automatic fallback to `yolov8s.pt`)
- **Frameworks:** `ultralytics`, PyTorch `2.11.0+cu128` (CUDA on NVIDIA GeForce RTX 4050 Laptop GPU), `onnx` + `onnxslim` (`opset=12`, `simplify=True`), `onnxruntime`, `cv2.dnn.NMSBoxes`
- **Files (Owned by Gaurav, branch `gaurav`):**
  - [`train_yolo.py`](../train_yolo.py)
  - [`detect.py`](../detect.py)
  - [`eval_detector.py`](../eval_detector.py)

### Step-by-Step Training Process (`train_yolo.py`)
1. **Model & Dataset Loading:** Loads `yolo11s.pt` pretrained COCO weights and remaps the detection head to the 6 `ML-H1` classes defined in `Dataset/ML-H1_obstacles/data.yaml`.
2. **GPU Training Configuration:**
   - `imgsz=640`, `epochs=40`, `batch=16` (`~3.85–3.97 GB` VRAM on RTX 4050 6GB), `patience=10` (early stopping).
   - **Mixed Precision (`amp=True`):** Uses FP16/FP32 automatic mixed precision to accelerate training and reduce VRAM usage.
   - **Optimizer & Schedule:** `AdamW(lr=0.001, momentum=0.9)` with cosine learning rate decay (`cos_lr=True`) for smooth late-epoch convergence on small objects.
   - **Windows DataLoader Fix (`workers=0`):** Multiprocessing workers (`workers=4`) caused `cv2.error: Insufficient memory` (`OutOfMemoryError`) due to OpenCV/CUDA DLL commit duplication across Windows child processes. Setting `workers=0` runs data loading in the main process with zero OOM crashes.
3. **Validation & Checkpoint Selection:** Evaluates `best.pt` on the `540`-image `val` split and logs overall `mAP@0.5`, `mAP@0.5:0.95`, mean precision/recall, and **per-class `mAP@0.5`** for all 6 classes, saving weights to `models/yolo_mlh1.pt`.
4. **ONNX Export:** Exports `best.pt` to `models/yolo_mlh1.onnx` using `opset=12` and `simplify=True` (`onnxslim`) for fast, PyTorch-free production inference.

### Inference & Locked Contract A (`detect.py`)
- **`ObstacleDetector(weights_path, imgsz=640, conf_thresh=0.25, iou_thresh=0.45)`:**
  - Automatically selects `onnxruntime.InferenceSession` (`CUDAExecutionProvider` if available, else `CPUExecutionProvider`) for `.onnx`, or `ultralytics.YOLO` for `.pt` fallback.
  - **`_letterbox()`:** Resizes and pads the BGR frame to `(imgsz, imgsz)` with `(114, 114, 114)` border while preserving aspect ratio, preventing distortion of narrow `tower` (`w/h=0.26`) boxes.
  - **Tensor Prep:** Converts BGR → RGB, `HWC` → `CHW`, normalizes to `[0.0, 1.0]` `float32`, adds batch dimension.
  - **Decoding & NMS:** Transposes `(1, 4+C, N)` output, filters by `conf_thresh`, runs `cv2.dnn.NMSBoxes(..., iou_thresh=0.45)`, unscales coordinates back to original `(img_w, img_h)` pixels, and clips to image boundaries.
  - **Contract A Output:** Returns `list[dict]` where each dict contains `class_id` (`0..5`), `class_name`, `confidence`, `bbox_xyxy` (`[x1, y1, x2, y2]` ints), and `bbox_norm` (`[xc, yc, w, h]` floats in `0..1`).

### Evaluation & Benchmarking (`eval_detector.py`)
- Validates every returned detection against **Contract A** assertions (required keys, types, class ID/name alignment, pixel bounds).
- Benchmarks mean, median (`p50`), and `p95` latency (`ms/img`) on `val` images (with optional `--enhance` to compare raw vs. `enhance_thin_wires()`).
- Computes overall and per-class `mAP@0.5`.

---

## Phase 3: Monocular Depth Estimation & Metric Distance Calibration (`depth.py`)

### Technologies Used
- **Model:** `Depth Anything V2 Small` (`vits`, exported to ONNX `models/depth_v2_small.onnx`)
- **Runtime:** ONNX Runtime (`~25 ms` target at `518×518` or `384×384`) + NumPy
- **Owner:** Prabhat Dubey (`branch: prabhat`, files: `depth.py`, `eval_depth.py`)

### Step-by-Step Implementation Details (Contract B)
1. **`DepthEstimator.predict(img_bgr) -> np.ndarray`:**
   - Runs ONNX inference and resizes the predicted disparity map to `(img_h, img_w)` `float32`, normalized to `[0.0 (far), 1.0 (near)]`.
2. **`extract_inner_bbox_depth(depth_map, bbox_xyxy, inner_ratio=0.5)`:**
   - Crops only the **central `40%–50%`** of `[x1, y1, x2, y2]` (clamped to `>= 1 px` so thin `power_line` boxes remain valid) and computes `np.median()`.
   - **Problem Tackled (Sky Bleed):** Taking the mean over an entire bounding box around a thin wire or lattice tower includes mostly distant sky pixels, corrupting depth toward infinity. Central-crop median eliminates corner sky bleed.
3. **`estimate_distance_meters(rel_depth, bbox_xyxy, class_name, img_shape)`:**
   - Fuses normalized relative inverse depth with pinhole camera geometry (`FOV ≈ 84°`, $f_{px} \approx \frac{W}{2\tan(\text{FOV}/2)}$) and typical class physical dimensions (`drone` ~0.5 m, `bird` ~0.4 m, `tower` ~4–6 m width / ~25 m height, `helicopter` ~10 m, `airplane` ~30 m, `power_line` span heuristics).
   - Clamps outputs to realistic aerial bounds (e.g., `[1.5 m, 500.0 m]`), preserving within-frame relative depth ordering.
4. **`annotate_distances(depth_map, detections, img_shape)`:**
   - Enriches each Contract A detection dict with `"rel_depth"` and `"distance_m"`.
5. **Independent Verification (`eval_depth.py`):**
   - Reads ground-truth `.txt` boxes from `Dataset/ML-H1_obstacles/labels/val/` to verify monotonic distance ordering without waiting for YOLO weights.

---

## Phase 4: 3×3 Free-Space Grid, Risk Rating & Avoidance Planner (`grid.py`)

### Technologies Used
- **Implementation:** Pure NumPy deterministic spatial scoring & rule-based flight planner
- **Owner:** Rajveer Singh (`branch: rajveer`, files: `grid.py`, `tests/test_grid_scenarios.py`)

### Step-by-Step Implementation Details (Contract C)
1. **3×3 Free-Space Grid (`compute_free_space_grid`):**
   - Partitions the frame into `Top / Mid / Bottom × Left / Center / Right` (`(3, 3)` float array, `0.0%` blocked to `100.0%` clear).
   - Computes cell penalties from:
     - **Obstacle Overlap & Proximity:** Bounding-box coverage over each cell weighted by proximity (`1 / distance_m` or `rel_depth`) and **class hazard weight** (`power_line` and `tower` weighted highest due to collision lethality).
     - **Unboxed Near-Field Depth:** Mild background penalty from `depth_map` so unboxed terrain, trees, or buildings also reduce cell clearance.
2. **4-Level Risk Rating (`assess_risk`):**
   - Outputs `"Low"`, `"Medium"`, `"High"`, or `"Critical"` based on minimum obstacle distance, center-corridor (`Mid-Center`) overlap, and obstacle class criticality.
3. **7-Command Avoidance Planner (`plan_maneuver`):**
   - Strictly outputs one of: `Continue`, `Yaw Left`, `Yaw Right`, `Climb`, `Descend`, `Brake`, `Emergency Hover`, plus a 1-line `reason` and `escape_target_cell: (row, col) | None`.
   - **Aerial Safety Priors:**
     - Clear forward corridor & `Low` risk → `Continue`.
     - Horizontal `power_line` spanning middle cells → prefer **`Climb`** (if `Top-Center` clear) over lateral yaw, since yawing sideways still intersects a horizontal wire.
     - Tall vertical `tower` in center column → prefer **`Yaw Left`** or **`Yaw Right`** toward the higher-clearance flank.
     - Extreme close obstacle (`< 10–12 m`) with blocked escape cells → **`Emergency Hover`**; moderate-close tight corridor → **`Brake`**.
4. **Deterministic Scenario Unit Tests (`tests/test_grid_scenarios.py`):**
   - Validates all 7 commands and 4 risk levels against synthetic edge cases (clear sky, head-on wire, centered tower, right-side bird, boxed-in clutter).

---

## Phase 5: Parallel Pipeline, Cockpit HUD & Streamlit App (`pipeline.py`, `hud.py`, `app.py`)

### Technologies Used
- **Concurrency:** `concurrent.futures.ThreadPoolExecutor(max_workers=2)`
- **Visualization & UI:** OpenCV (`hud.py`), Streamlit (`app.py`), `pandas` / `json` / `zipfile`
- **Owner:** Tanu Patel (`branch: tanu`, files: `requirements.txt`, `pipeline.py`, `hud.py`, `app.py`, `README.md`)

### Step-by-Step Implementation Details
1. **Parallel Pipeline (`pipeline.py`):**
   - Runs `enhance_thin_wires()` → parallel `ThreadPoolExecutor(max_workers=2)` (`ObstacleDetector.predict` + `DepthEstimator.predict`) → `annotate_distances()` → `analyze_scene()`, recording wall-clock `latency_ms`.
   - Uses lightweight mock stubs initially so UI development never blocks on model training.
2. **Cockpit HUD Renderer (`hud.py`):**
   - Translucent 3×3 sector grid with per-cell `% CLEAR` badges.
   - Artificial horizon line, top telemetry bar (`COMMAND`, `RISK`, sector clearances), directional escape reticle arrow, color-coded bounding boxes (`CLASS | XXm | RISK`), and bottom `[ACTION LOG]` ticker with latency.
3. **Streamlit Interface (`app.py`):**
   - **Single Image Mode:** Upload `.jpg`/`.png`, view live Cockpit HUD, risk badge, command, 1-line reason, 3×3 grid breakdown, detection table, and latency (`ms`).
   - **Batch ZIP Mode:** Upload `.zip` of `.jpg`/`.png` images, process batch with progress bar and throughput (`img/s`), download annotated images `.zip`, and export **`results.csv`** matching the exact Mystic Laws schema:
     - Columns: `filename`, `detections` (JSON list of `{class, confidence, box, distance}`), `risk`, `command`.

---

## Phase 6: Git Workflow, Integration, Time Stone Twist & Freeze Protocol

1. **Parallel Branching & Conflict-Free Ownership:**
   - Branches `gaurav`, `prabhat`, `rajveer`, `tanu` develop independently against Locked Contracts A, B, and C, then merge into `main` at integration checkpoints.
   - `.gitignore` excludes `Dataset/`, `ML-H1_obstacles/`, `*.zip`, `runs/`, `*.pt`, and `*.onnx` to keep Git pushes fast and clean.
2. **Time Stone Twist Readiness (2:00 PM):**
   - Clean module separation ensures any new constraint (sensor/UI/rule/metric) is isolated to a single owning module without breaking trained weights or `results.csv` schema.
3. **Final Verification & Freeze (4:30 PM – 6:00 PM):**
   - Benchmark `< 200 ms/image` end-to-end latency on the demo laptop.
   - Validate `results.csv` JSON/enum schema on batch ZIP output.
   - Populate all 9 mandatory Round 2 Rulebook sections in [`README.md`](../README.md) and conduct a 15-minute cross-knowledge team walkthrough.
