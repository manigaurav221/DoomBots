# Detailed Feature & Integration Documentation — Track D (Tanu Patel)

**Project:** Vision-Based Obstacle Detection & Avoidance for Drones (`ML-H1`)  
**Team:** DoomBots (Project Agamotto · Machine Learning Track · Hard Tier)  
**Author / Track Owner:** Tanu Patel (`20253300`, Branch: `tanu`)  
**Scope:** Parallel Inference Pipeline (`pipeline.py`), Drone Cockpit HUD (`hud.py`), Streamlit Flight Dashboard (`app.py`), Environment & Launchers (`requirements.txt`, `run_app.sh`, `run_app.ps1`), and Automated Verification (`tests/`)

---

## 1. Role & Integration Overview

While Tracks A, B, and C build the individual ML and planning engines (`detect.py`, `depth.py`, `grid.py`), **Track D** connects every component into a single sub-200ms end-to-end application that accepts the exact competition inputs (`.jpg`/`.png` or `.zip`), executes perception concurrently, renders an aviation-grade Heads-Up Display (HUD), and exports judge-compliant `results.csv` and annotated images.

```mermaid
flowchart TB
    UI["app.py — Streamlit Flight Dashboard<br/>(@st.cache_resource, Single Image & Batch ZIP, CSV/ZIP Export)"]
    PIPE["pipeline.py — ObstacleAvoidancePipeline<br/>(ThreadPoolExecutor, Live/Mock Auto-Wiring, Latency & CSV Formatter)"]
    PRE["preprocess.py (Track B)<br/>load_image_bgr() & enhance_thin_wires()"]
    DET["detect.py (Track A) / CV Fallback<br/>ObstacleDetector.predict() -> Contract A"]
    DEP["depth.py (Track B)<br/>DepthEstimator.predict() + annotate_distances() -> Contract B"]
    GRID["grid.py (Track C)<br/>analyze_scene() -> Contract C"]
    HUD["hud.py — Cockpit HUD Renderer<br/>draw_cockpit_hud() (3x3 Grid, Wire Highlight, Escape Vector, Ticker)"]

    UI --> PIPE
    PIPE --> PRE
    PRE --> DET
    PRE --> DEP
    DET --> DEP
    DEP --> GRID
    GRID --> UI
    PIPE --> HUD
    HUD --> UI
```

---

## 2. Complete Feature Breakdown (What It Does · Problem Solved · Implementation)

### 2.1 Parallel Perception & Planning Pipeline ([`pipeline.py`](../pipeline.py))

#### A. Concurrent Perception Execution (`ObstacleAvoidancePipeline`, `ThreadPoolExecutor`)
- **What it does:** Orchestrates image decoding, thin-wire preprocessing, parallel execution of object detection and monocular depth estimation using a persistent `concurrent.futures.ThreadPoolExecutor(max_workers=2)`, metric distance annotation, and 3×3 scene analysis, while recording per-stage wall-clock timings (`preprocess`, `perception_parallel`, `postprocess`, `total`).
- **Problem solved:**
  1. Running YOLO object detection and Depth Anything V2 sequentially adds their runtimes together, pushing total frame time past the 200 ms Ascended Mastery target. Running both independent streams concurrently reduces perception latency toward `max(T_detect, T_depth)` instead of `T_detect + T_depth`.
  2. Creating and destroying a thread pool per image adds unnecessary OS overhead inside batch ZIP loops; keeping `self._executor` alive on the cached pipeline eliminates repeated thread startup cost.

#### B. Automatic Live-vs-Mock Wiring & Resilient Weight Fallback
- **What it does:** Imports `ObstacleDetector` (`detect.py`), `DepthEstimator` & `annotate_distances` (`depth.py`), and `analyze_scene` (`grid.py`) via guarded `try/except ImportError` blocks. During initialization, it also wraps real model instantiation in `try/except (FileNotFoundError, TypeError, ValueError, RuntimeError)` and records live status in `self.using_mocks` (`{"detect": bool, "depth": bool, "grid": bool}`). Additionally, `annotate_distances` from `depth.py` is wired independently whenever `depth.py` is present (since distance fusion operates on any `depth_map` array without requiring an ONNX file).
- **Problem solved:**
  1. Allows UI, HUD, and integration development to run in parallel without blocking on trained YOLO weights or ONNX exports.
  2. Prevents the Streamlit app from crashing at startup if a `.onnx` or `.pt` file has not yet been placed in `models/`.
  3. Zero-code-change transition: as soon as `detect.py` and weights are added, the pipeline automatically switches from fallback to live inference.

#### C. Thin-Wire Computer Vision Fallback Detector (`_detect_wire_boxes_cv` in `_MockObstacleDetector`)
- **What it does:** When `detect.py` is not yet merged, replaces static placeholder boxes with a fast OpenCV thin-wire proposal detector:
  1. Rejects uniform/blank bright frames (`mean > 235` and `std < 10`, or `std < 4`).
  2. Downscales the working frame (`max_dim <= 800 px`) for speed.
  3. Applies `5×5` morphological `cv2.MORPH_BLACKHAT` (dark cables against bright sky) and `cv2.MORPH_TOPHAT` (bright metallic cables against dark trees/clouds), taking `cv2.max(blackhat, tophat)`.
  4. Thresholds at `max(18.0, percentile(93))` and runs `cv2.HoughLinesP` (`lines.reshape(-1, 4)` for OpenCV 4.x/5.x compatibility).
  5. Filters out near-vertical edges (`|angle| > 72°`) to avoid falsely boxing wooden utility poles or tree trunks, and clusters nearby/collinear segments (`angle_diff <= 18°`, `merge_pad`) into up to 5 padded bounding boxes (`class_id=0`, `power_line`).
- **Problem solved:** A hardcoded dummy box cannot track actual wires in real test photos during pre-merge demos. This fallback ensures real overhead and diagonal cables are localized and enclosed cleanly until Gaurav's fine-tuned YOLO detector is merged.

#### D. Strict Mystic Laws `results.csv` Serialization (`format_detections_for_csv`, `build_results_dataframe`)
- **What it does:** Serializes per-image predictions into a `pandas.DataFrame` with exact column names and order `["filename", "detections", "risk", "command"]`, where `detections` is compact JSON (`[{"class": ..., "confidence": ..., "box": [x1, y1, x2, y2], "distance": ...}]`).
- **Problem solved:** Automated judge scoring scripts expect exact CSV column names and JSON field keys (`class`, `confidence`, `box`, `distance`) — even for empty results or frames with zero detections (`[]`). Centralizing serialization prevents schema drift between single-image and batch-ZIP downloads.

#### E. Batch Evaluation & Throughput Profiler (`run_batch`)
- **What it does:** Iterates over uploaded image batches, invokes `progress_callback(done, total, filename)` for live Streamlit progress bars, and computes batch telemetry (`count`, `elapsed_s`, `avg_ms`, `images_per_sec`).
- **Problem solved:** Problem statement `ML-H1` states that processing speed (`images per second`) is recorded by judges alongside `mAP@0.5` and command accuracy.

---

### 2.2 Drone Cockpit Heads-Up Display ([`hud.py`](../hud.py))

#### A. 3×3 Free-Space Sector Grid Overlay (`_draw_grid_overlay`, `_blend_rect`)
- **What it does:** Divides the camera frame into 9 equal sectors (`Top/Mid/Bottom × Left/Center/Right`), overlays translucent alpha-blended danger tints (`< 40%` clearance in red, `< 70%` in orange), draws crisp sector divider lines, and renders color-coded `%` clearance values inside every sector.
- **Problem solved:** Turns the raw `(3, 3)` float matrix from `grid.py` into an instant visual safety map directly on the camera feed.

#### B. Aviation Artificial Horizon & Center Boresight (`_draw_artificial_horizon`)
- **What it does:** Draws a central green horizon reference bar with wing-tip ticks and a center boresight reticle.
- **Problem solved:** Anchors the pilot/judge's visual reference to the drone's forward flight corridor (`Mid-Center`), making it obvious which hazards threaten the center path.

#### C. Geometric Escape Vector & Hold Reticle (`_draw_escape_vector`)
- **What it does:** Renders directional flight guidance directly from `grid.py`'s output:
  - **`Climb` / `Descend` / `Yaw Left` / `Yaw Right`:** Draws a green `cv2.arrowedLine` from the frame center to the center of `escape_target_cell` with a circular target reticle.
  - **`Brake` / `Emergency Hover`:** Draws a high-visibility risk-colored cross-circle hold reticle at center.
  - **`Continue`:** Draws a subtle green forward chevron above center.
- **Problem solved:** OpenCV's `cv2.putText` only supports ASCII and renders Unicode arrows (`▲`, `◄`, `►`) as `???`. Drawing geometric vectors with OpenCV primitives ensures clean rendering across all OS fonts and clearly distinguishes all 7 flight commands.

#### D. Thin-Wire Pixel Highlighting & Corner-Bracketed Boxes (`_highlight_power_line_roi`, `_draw_corner_brackets`, `_draw_detections`)
- **What it does:**
  1. For `power_line` detections, crops the **clean original image** (`src_bgr`) inside `bbox_xyxy` (preventing the HUD's own green grid lines from being highlighted).
  2. Computes `MORPH_BLACKHAT` + `MORPH_TOPHAT` ridge response, runs `cv2.HoughLinesP` (suppressing short vertical pole/post edges inside horizontal boxes), and alpha-blends a risk-colored glow + bright white core directly onto the wire pixels.
  3. Encloses every detection in a risk-colored bounding box (`Low`=green, `Medium`=yellow, `High`=orange, `Critical`=red) reinforced with aviation corner brackets (`_draw_corner_brackets`) and a dark translucent pill showing `CLASS | XX.Xm | RISK`.
- **Problem solved:** Thin power lines spanning diagonally across a large bounding box are hard to spot at a glance inside an empty rectangle. Highlighting the actual wire contour inside the enclosing box makes faint cables unmistakable against bright sky or busy trees.

#### E. Edge-Safe Layout Clamping, Top Bar & Action Log Ticker (`_draw_top_bar_and_ticker`)
- **What it does:**
  1. **Safe Pill Placement:** Clamps detection label pills below the top telemetry bar (`safe_top = bar_h + 2`), above the bottom ticker (`safe_bottom = h - tick_h - 2`), and inside the right frame boundary (`pill_x1 = max(0, min(x1, w - 1 - pill_w))`).
  2. **Overlap-Free Top Telemetry Bar:** Iteratively scales `bar_fscale` using `cv2.getTextSize()` so `RISK | OBS`, `CMD`, and `TOP | MID` never collide on narrow frames (`480p`/`640px`).
  3. **Latency-Preserving Bottom Ticker:** Truncates only the middle `reason` text by exact pixel width so `[ACTION LOG HH:MM:SS]` and `| Latency: XX.Xms` are always visible.
- **Problem solved:** Prevents clipped box labels on edge objects, overlapping header text on low-res inputs, and lost latency telemetry when `grid.py` emits long explanatory sentences.

---

### 2.3 Interactive Streamlit Flight Dashboard ([`app.py`](../app.py))

#### A. Cached Pipeline & Automatic Weight Discovery (`load_pipeline`, `_resolve_default_weight`)
- **What it does:** Uses `@st.cache_resource` so ONNX Runtime sessions and thread pools stay resident in RAM across UI interactions. Scans candidate paths (`models/yolo_mlh1.onnx`, `models/best.onnx`, `models/best.pt`, `best.pt`, `models/depth_v2_small.onnx`) to pre-populate sidebar defaults automatically.
- **Problem solved:** Eliminates 1–3 second model reload penalties per image click and prevents path mismatches when teammates drop weights under slightly different filenames.

#### B. Sidebar Controls & Live Module Status
- **What it does:** Exposes controls for detector/depth weight paths, YOLO `imgsz` (`640`/`960`/`1024`), Depth `input_size` (`266`/`392`/`518`), confidence threshold (`0.10–0.80`), thin-wire filter toggle, 3×3 grid overlay toggle, and force-mock toggle, plus a **Module Status** readout showing `LIVE` vs `MOCK FALLBACK` for `detect`, `depth`, and `grid`.
- **Problem solved:** Gives judges and operators full transparency over which models are active and lets CPU-bound workstations tune `depth_input_size` (`266` vs `392` vs `518`) for optimal latency.

#### C. Single Image Inspection Mode (`_render_single_image_tab`)
- **What it does:** Accepts a single `.jpg`/`.jpeg`/`.png` upload and displays:
  - Color-coded **Collision Risk** card (`Low`/`Medium`/`High`/`Critical`), **Avoidance Command**, **Obstacles Detected**, **Total Latency**, and **One-Line Reason**.
  - **Cockpit HUD View** tab + **Original / Wire Filter / Depth** 3-panel comparison tab (rendering normalized depth with `cv2.COLORMAP_INFERNO`).
  - **3×3 Free-Space Clearance (%)** matrix and **Detected Hazards** table (`Class`, `Confidence`, `Distance (m)`, `Box`).
  - Expandable **Stage Latency Breakdown (ms)** (`Wire Filter`, `Parallel YOLO + Depth`, `Distance + 3×3 Grid`, `Total Pipeline`).
  - Download buttons for `results.csv` and `<stem>_hud.png`.
- **Problem solved:** Directly satisfies the single-image PS requirement while providing visual proof of the thin-wire filter, monocular depth map, and sub-200ms breakdown for judge Q&A.

#### D. Batch ZIP Evaluation Mode (`_render_batch_zip_tab`, `extract_images_from_zip`, `build_annotated_zip_bytes`)
- **What it does:** Accepts a `.zip` archive, extracts `.jpg`/`.jpeg`/`.png` entries in deterministic filename order while skipping directories, `__MACOSX`, and `._*` AppleDouble files, runs `pipeline.run_batch()` with a live progress bar, displays batch KPIs (`Images Processed`, `Avg Latency / Image`, `Throughput img/s`, `Critical Frames`), renders **Risk Distribution** and **Command Distribution** summaries alongside the `results.csv` preview, provides a **Filter by Risk Level** Frame Inspector, and enables one-click download of `results.csv` and `annotated_hud_outputs.zip`.
- **Problem solved:** Automates hidden-test evaluation at 6:00 PM, avoids macOS ZIP metadata crashes (`cv2.imdecode` failing on `._*` files), and lets the team immediately jump to `Critical`/`High` edge-case frames during live demos.

---

### 2.4 Environment, Launchers & Automated Testing

| File | Purpose | Problem Solved |
| :--- | :--- | :--- |
| [`requirements.txt`](../requirements.txt) | Pins runtime & training packages (`streamlit`, `opencv-python`, `numpy`, `pandas`, `pillow`, `pyyaml`, `matplotlib`, `onnxruntime`, `ultralytics`, `torch`, `torchvision`, `onnx`, `transformers`, `huggingface-hub`) | Guarantees reproducible environment setup across all 4 laptops and judge evaluation machines. |
| [`run_app.sh`](../run_app.sh) | POSIX Bash launcher (auto-detects `.venv/Scripts/python.exe` on Git Bash or `.venv/bin/python` on Linux/macOS, checks `streamlit`, forwards CLI args) | One-command startup on Unix/Git Bash without manually activating `.venv`. |
| [`run_app.ps1`](../run_app.ps1) | Windows PowerShell launcher (resolves repo root, verifies `.venv` & `streamlit`, forwards CLI args) | One-command startup on Windows workstations (`.\run_app.ps1`). |
| [`tests/test_pipeline.py`](../tests/test_pipeline.py) | Validates mock & live `grid`/`depth` integration, `(3, 3)` grid bounds, valid risk/command enums, empty/non-empty `results.csv` JSON schemas | Catches contract or schema regressions before commits. |
| [`tests/test_hud.py`](../tests/test_hud.py) | Benchmarks 720p HUD rendering latency (`~1.9–7.1 ms`) and tests edge cases (top-edge `y=0` boxes, right-edge boxes, narrow `480p` frames, `Continue` & `Emergency Hover`, long ticker truncation) | Ensures zero visual clipping and sub-10ms HUD overhead. |
| [`tests/test_app.py`](../tests/test_app.py) | Tests ZIP extraction (`__MACOSX` filtering), annotated ZIP packaging, and headless `streamlit.testing.v1.AppTest` render | Verifies the Streamlit app boots cleanly with zero exceptions after every edit. |

---

## 3. Technologies Used & Architectural Rationale

| Technology / Library | Where Used | Technical Role & Why Chosen |
| :--- | :--- | :--- |
| **Python 3.13 + `.venv`** | Entire repo | Isolated reproducible runtime matching team workstations. |
| **Streamlit (`1.68.0`)** | `app.py` | Required by Round 2 rules; `@st.cache_resource`, `st.file_uploader`, `st.download_button`, and `st.progress` deliver single/ZIP testing in pure Python. |
| **OpenCV (`cv2 5.1.0`)** | `preprocess.py`, `hud.py`, `pipeline.py` | Fast C++-backed image decoding, LAB CLAHE, `MORPH_BLACKHAT`/`TOPHAT`, `HoughLinesP`, `COLORMAP_INFERNO`, and anti-aliased HUD primitives (`~2–10 ms`). |
| **NumPy (`2.5.5`)** | `pipeline.py`, `hud.py`, `depth.py`, `grid.py` | Zero-copy array slicing for inner-bbox crops, grid masking, and vectorized depth normalization. |
| **ONNX Runtime (`1.32.0`)** | `depth.py`, `detect.py` | Hardware-agnostic graph optimization (`ORT_ENABLE_ALL`) supporting CPU and CUDA providers without heavy framework overhead at inference time. |
| **`concurrent.futures.ThreadPoolExecutor`** | `pipeline.py` | Standard-library thread pool enabling parallel detector + depth ONNX execution (C extensions release the GIL during inference). |
| **Pandas (`3.1.2`) & `json`** | `pipeline.py`, `app.py` | Structured table previews, risk/command aggregations, and strict RFC-compliant JSON-in-CSV serialization for `results.csv`. |
| **`zipfile` & `io.BytesIO`** | `app.py` | In-memory ZIP extraction and packaging without writing temporary clutter to disk. |
| **Hugging Face Hub (`huggingface_hub`)** | Local model setup | Downloads `onnx-community/depth-anything-v2-small` (`models/depth_v2_small.onnx`) cleanly into the git-ignored `models/` directory. |

---

## 4. How Track D Integrates With All Other Tracks

### End-to-End Data Contract Flow

1. **Input Ingestion (`app.py` → `pipeline.py` → `preprocess.py`):**
   - `app.py` extracts image bytes from single upload or `.zip` archive (`extract_images_from_zip`) and passes `(filename, raw_bytes)` to `ObstacleAvoidancePipeline`.
   - `pipeline.py` calls `load_image_bgr()` and `enhance_thin_wires()` from [`preprocess.py`](../preprocess.py) (Prabhat) to produce `enhanced_bgr`.

2. **Parallel Perception (`pipeline.py` → `detect.py` & `depth.py`):**
   - Worker 1 calls `ObstacleDetector.predict(enhanced_bgr)` (Track A — Gaurav, or `_MockObstacleDetector` CV fallback) returning Contract A dicts (`class_id`, `class_name`, `confidence`, `bbox_xyxy`, `bbox_norm`).
   - Worker 2 concurrently calls `DepthEstimator.predict(enhanced_bgr)` (Track B — Prabhat, `models/depth_v2_small.onnx`) returning an `H×W` `float32` normalized inverse-depth map `[0.0, 1.0]`.

3. **Metric Distance Calibration (`pipeline.py` → `depth.py`):**
   - `annotate_distances(depth_map, detections, img_shape)` extracts the central 45% inner-bbox median depth (`extract_inner_bbox_depth`) and blends monocular depth with pinhole camera geometry (`FOV ≈ 84°`) and `CLASS_SIZE_M` priors (`estimate_distance_meters`), adding `rel_depth` and `distance_m` (meters) to every detection dict (Contract B).

4. **Free-Space Planning & Risk Assessment (`pipeline.py` → `grid.py`):**
   - `analyze_scene(detections, depth_map, img_shape)` ([`grid.py`](../grid.py) — Rajveer) returns Contract C: `grid_clearance` `(3, 3)`, `risk` (`Low`/`Medium`/`High`/`Critical`), `command` (one of 7 flight maneuvers), `reason`, and `escape_target_cell`.

5. **Cockpit HUD Rendering & Output Generation (`hud.py` & `app.py`):**
   - `draw_cockpit_hud()` renders the 3×3 grid, artificial horizon, escape vector, wire-highlighted bounding boxes, top telemetry bar, and action log ticker onto `img_bgr` in `~2–3 ms` on 720p.
   - `build_results_dataframe()` builds the exact 4-column `results.csv` (`filename`, `detections`, `risk`, `command`) for download, while `build_annotated_zip_bytes()` packages `<stem>_hud.png` files for batch export.

### Twist Readiness (2:00 PM Time Stone Twist)
Because `pipeline.py`, `hud.py`, and `app.py` communicate strictly via Contract A/B/C dictionaries and isolated helper functions:
- Adding a new input field, telemetry parameter, or CSV column only touches `app.py` and `build_results_dataframe()` in `pipeline.py`.
- Adding a new HUD visual indicator only touches `hud.py`.
- Adding new avoidance constraints or hazard classes only touches `grid.py` / `detect.py` without breaking the UI or batch export pipeline.
