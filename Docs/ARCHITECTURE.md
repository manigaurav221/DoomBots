# System Architecture — Vision-Based Obstacle Detection & Avoidance for Drones (`ML-H1`)

**Team:** DoomBots (Gaurav Mani Tripathi, Rajveer Singh, Prabhat Dubey, Tanu Patel)  
**Track / Tier / PS Code:** Machine Learning · Hard (`The Power of the Infinite Loop`) · `ML-H1`  
**References:**
- Team Abstract: [`Docs/DoomBots_ML-H1_Agamotto.pdf`](./DoomBots_ML-H1_Agamotto.pdf)
- Problem Statement: [`Docs/Project_Agamotto_ML_Track_Problem_Statements.pdf`](./Project_Agamotto_ML_Track_Problem_Statements.pdf) (Pages 12–13)
- Round 2 Rules: [`Docs/Project_Agamotto_Round2_Rulebook.pdf`](./Project_Agamotto_Round2_Rulebook.pdf)
- EDA Findings: [`eda/EDA_SUMMARY.md`](../eda/EDA_SUMMARY.md)

---

## 1. Architectural Objectives & Constraints

The system must process drone camera frames (single images or ZIP batches), detect aerial hazards, estimate metric distance, evaluate collision risk, and issue an avoidance maneuver with a clear one-line explanation — all within an onboard-grade latency budget.

| Requirement | Source | Target / Specification |
| :--- | :--- | :--- |
| **6 Obstacle Classes** | PS `ML-H1` | `0: power_line`, `1: tower`, `2: airplane`, `3: helicopter`, `4: drone`, `5: bird` |
| **Risk Ratings (4 levels)** | PS `ML-H1` | `Low`, `Medium`, `High`, `Critical` |
| **Flight Commands (7 actions)** | PS `ML-H1` | `Continue`, `Yaw Left`, `Yaw Right`, `Climb`, `Descend`, `Brake`, `Emergency Hover` |
| **Input Formats** | PS `ML-H1` | Single image (`.jpg` / `.png`) or `.zip` batch of images |
| **Output Formats** | PS `ML-H1` | Annotated cockpit HUD images + `results.csv` (`filename`, `detections`, `risk`, `command`) |
| **Hidden-Test Metrics** | PS `ML-H1` | Overall & per-class `mAP@0.5`, command accuracy on 20 scenario images, throughput (img/s) |
| **Ascended Mastery Bonuses** | PS `ML-H1` & Abstract | Metric distance (m), 3×3 free-space grid, thin-wire enhancement, `<200 ms` inference, modular code |
| **Twist Resilience** | Round 2 Rulebook | Decoupled modules (`preprocess.py`, `detect.py`, `depth.py`, `grid.py`, `app.py`) ready for 2:00 PM twist |

---

## 2. End-to-End Pipeline & Data Flow

```mermaid
flowchart LR
    IN["Input Image / ZIP Batch<br/>(JPG / PNG)"] --> PRE["preprocess.py<br/>load_image_bgr()<br/>enhance_thin_wires() (~10 ms)"]
    PRE --> PAR_DET["detect.py<br/>YOLOv11s / YOLOv8s<br/>ONNX FP16 (6 classes)"]
    PRE --> PAR_DEP["depth.py<br/>Depth Anything V2 Small<br/>ONNX FP16 (~25 ms)"]
    PAR_DET --> DIST["depth.py<br/>Inner-BBox Median Depth<br/>& Metric Distance (m)"]
    PAR_DEP --> DIST
    DIST --> GRID["grid.py<br/>3×3 Free-Space Grid<br/>Risk & 7-Command Planner"]
    GRID --> HUD["app.py / HUD Renderer<br/>Cockpit HUD Overlay + Action Log<br/>Annotated Image + results.csv"]
```

### Parallel Execution Model
- Preprocessing (`enhance_thin_wires`) produces an edge-enhanced BGR frame in `~10.13 ms` (measured on `1280×720` in [`eda/03_wire_filter_prototype.py`](../eda/03_wire_filter_prototype.py)).
- **Object Detection** (`detect.py`) and **Monocular Depth** (`depth.py`) have no dependency on each other's inputs and run concurrently via `concurrent.futures.ThreadPoolExecutor(max_workers=2)` over ONNX Runtime sessions.
- **Distance Calibration**, **3×3 Grid Safety Scoring**, and **HUD Rendering** run sequentially in pure NumPy/OpenCV (`< 15 ms` combined).

---

## 3. Target Latency Budget (< 200 ms / image)

| Stage | Module | Implementation | Target Budget |
| :--- | :--- | :--- | :---: |
| Image Decode & Thin-Wire Filter | `preprocess.py` | OpenCV LAB CLAHE (`clipLimit=1.4`) + Unsharp (`alpha=0.30`) | `~10 ms` (verified `10.13 ms` on 720p) |
| Object Detection + Depth (Parallel) | `detect.py` + `depth.py` | ONNX Runtime FP16 (`YOLOv11s` + `Depth Anything V2 Small`) | `~90–140 ms` wall-clock |
| Inner-BBox Depth & Metric Scaling | `depth.py` | NumPy median over inner 40%–50% bbox + class prior geometry | `~2 ms` |
| 3×3 Grid, Risk & Avoidance Logic | `grid.py` | Vectorized grid projection + deterministic rule planner | `~2 ms` |
| Cockpit HUD Overlay Drawing | `app.py` / `hud.py` | OpenCV primitives (horizon, boxes, grid tint, vector arrow, ticker) | `~10–15 ms` |
| **Total End-to-End** | **Pipeline** | **Single-frame perception + planning + HUD** | **`~115–170 ms` (`< 200 ms`)** |

---

## 4. Module-by-Module Architecture & Interfaces

Keeping each stage in an isolated module ensures clean ownership across the 4-person team and allows fast adaptation when the Round 2 Time Stone Twist is announced at 2:00 PM.

### 4.1 `preprocess.py` *(Implemented)*
- **File:** [`preprocess.py`](../preprocess.py)
- **Responsibilities:**
  - `load_image_bgr(source) -> np.ndarray`: Normalizes file paths (`str`/`Path`), raw `bytes`/`bytearray` (e.g., Streamlit uploads or ZIP entries), or existing `np.ndarray` into a BGR image.
  - `enhance_thin_wires(img_bgr, alpha=0.30) -> np.ndarray`: Applies full-frame LAB luminance CLAHE (`clipLimit=1.4`, `tileGridSize=(8, 8)`) followed by Gaussian unsharp masking (`sigmaX=1.2`, `alpha=0.30`).
- **Design Rationale (from EDA):** Earlier sky-crop prototypes introduced artificial edge seams at the horizon; full-frame mild CLAHE + unsharp runs in `10.13 ms` without horizon artifacts and handles both sky-facing and nadir/top-down `power_line` views.

### 4.2 `detect.py` *(To Implement)*
- **Responsibilities:**
  - Load fine-tuned `YOLOv11s` (or `YOLOv8s` fallback) exported to ONNX FP16 (with `.pt` fallback for GPU/debugging).
  - Pre-process BGR frame (letterbox resize to model `imgsz` — `640` baseline or `960`/`1024` for small `drone`/`bird` recall, RGB normalization, NCHW FP16/FP32 tensor).
  - Run ONNX Runtime inference + confidence thresholding + Non-Maximum Suppression (NMS).
  - Map boxes back to original `(img_w, img_h)` pixel coordinates.
- **Dataset-Informed Training Strategy (from [`eda/EDA_SUMMARY.md`](../eda/EDA_SUMMARY.md)):**
  - **Small objects:** `drone` (`0.30%` median area, `588` boxes) and `bird` (`0.86%` median area) suffer at low resolutions. Train baseline at `imgsz=640`, then fine-tune/upgrade to `imgsz=960` or `1024` if GPU budget allows.
  - **Extreme aspect ratios:** `tower` (`0.26` median `w/h`) and `power_line` (`~8.2` boxes/img) require mosaic/scale augmentation without aggressive aspect distortion.
- **Output Data Contract (`Detection` list):**
  ```python
  {
      "class_id": int,          # 0..5
      "class_name": str,        # power_line | tower | airplane | helicopter | drone | bird
      "confidence": float,      # 0.0..1.0
      "bbox_xyxy": [int, int, int, int],  # [x1, y1, x2, y2] in original pixel space
      "bbox_norm": [float, float, float, float],  # normalized [xc, yc, w, h]
  }
  ```

### 4.3 `depth.py` *(To Implement)*
- **Responsibilities:**
  - Load `Depth Anything V2 Small` (`vits`, ONNX FP16) via ONNX Runtime.
  - Predict a dense relative inverse-depth (disparity) map resized to `(img_h, img_w)` and normalized cleanly.
  - **Inner-BBox Median Depth:** For each detected box `[x1, y1, x2, y2]`, crop the **central region** (e.g., inner 40%–50% of width and height, with a minimum 1px guard for thin wires) and compute `np.median(...)`. This prevents bright sky or distant ground pixels inside the bounding box corners from biasing the object's depth.
  - **Metric Distance Calibration (Meters):** Combine relative inverse depth with apparent bounding-box geometry and known real-world physical priors per class:
    - Pinhole approximation using assumed standard UAV camera FOV (e.g., horizontal FOV $\approx 84^\circ \Rightarrow f_{px} \approx \frac{W}{2 \tan(\text{FOV}/2)}$) and typical class reference dimensions (e.g., `drone` ~0.5 m, `bird` ~0.4 m, `tower` width ~4–6 m / height ~25 m, `helicopter` ~10 m, `airplane` ~30 m, `power_line` span/sag heuristics).
    - Fuse monocular relative-depth ordering (which is scale-consistent across objects within the same frame) with class-size pinhole bounds so relative ordering is preserved while metric estimates stay physically plausible (clamped e.g. `[1.5 m, 500.0 m]`).
- **Output Data Contract:**
  - Dense `depth_map: np.ndarray` (`H × W`, normalized `0.0` far → `1.0` near).
  - Enriched detections adding:
    ```python
    "rel_depth": float,       # 0.0 (far) .. 1.0 (near)
    "distance_m": float,      # estimated metric distance in meters
    ```

### 4.4 `grid.py` *(To Implement)*
- **Responsibilities:**
  1. **3×3 Free-Space Grid:** Divide the frame into 9 sectors:
     - Rows: `Top` (`0`), `Mid` (`1`), `Bottom` (`2`)
     - Cols: `Left` (`0`), `Center` (`1`), `Right` (`2`)
     - Compute per-sector **Safety Clearance Score** from `0%` (completely blocked / imminent collision) to `100%` (clear airspace) by combining:
       - Overlapping obstacle bounding boxes weighted by **class hazard factor** (e.g. `power_line` and `tower` carry elevated risk) and **proximity** (`1 / distance_m` or `rel_depth`).
       - Background dense depth occupancy in each cell so unboxed nearby surfaces (trees/buildings/ground) also reduce clearance.
  2. **Image-Level Risk Rating (`Low`, `Medium`, `High`, `Critical`):**
     - Driven by minimum distance, center-corridor (`Mid-Center`) overlap, and obstacle class:
       - `Critical`: Very close obstacle (e.g., `<= 20 m`, or `power_line`/`tower` in center corridor `<= 30 m`), or severe blockage across center & neighbors.
       - `High`: Close obstacle (`20–45 m`) in forward flight corridor or `power_line` spanning multiple middle sectors.
       - `Medium`: Moderate-range obstacle (`45–90 m`) or peripheral threat requiring proactive course correction.
       - `Low`: Distant (`> 90 m`) or no obstacles detected; forward corridor clear.
  3. **Reactive Avoidance Manoeuvre Logic (7 Commands):**
     - Allowed commands: `Continue`, `Yaw Left`, `Yaw Right`, `Climb`, `Descend`, `Brake`, `Emergency Hover`.
     - Decision logic:
       - If forward corridor (`Mid-Center`, plus `Top-Center`/`Bottom-Center` for tall `tower` or spanning `power_line`) is clear above threshold and risk is `Low` → **`Continue`**.
       - If **all** escape sectors are critically blocked (or `Critical` obstacle at extreme close range `< 10 m` with no safe lateral/vertical exit) → **`Emergency Hover`** (or **`Brake`** if moderate-close and deceleration corridor is needed before turning).
       - Otherwise, rank candidate escape corridors (`Mid-Left` → `Yaw Left`, `Mid-Right` → `Yaw Right`, `Top-Center` → `Climb`, `Bottom-Center` → `Descend`) using their free-space clearance scores, with domain safety priors:
         - Horizontal `power_line` spanning `Mid-Left`, `Mid-Center`, `Mid-Right`: strongly prefer **`Climb`** (if `Top-Center` is clear) over lateral yaw, because yawing sideways still intersects a horizontal wire.
         - Tall vertical `tower` spanning `Top-Center`/`Mid-Center`/`Bottom-Center`: strongly prefer **`Yaw Left`** or **`Yaw Right`** toward the higher-clearance side.
         - Ground/low clutter (`Bottom` blocked) → prefer **`Climb`**; high overhead threat (`Top` blocked) → prefer **`Descend`** (if altitude/bottom sector is safe).
     - Emit a concise **one-line reason** explaining the dominant hazard, its sector & distance, and why the chosen sector is safest.
- **Output Data Contract:**
  ```python
  {
      "grid_clearance": np.ndarray,  # shape (3, 3), values 0.0..100.0 (%)
      "risk": str,                   # "Low" | "Medium" | "High" | "Critical"
      "command": str,                # one of the 7 exact commands
      "reason": str,                 # clear one-line explanation
      "escape_target_cell": tuple[int, int] | None,  # (row, col) for HUD arrow
      "latency_ms": float,
  }
  ```

### 4.5 `app.py` & HUD Renderer *(To Implement)*
- **Responsibilities:**
  - **Cockpit HUD Overlay:**
    - Subtle translucent 3×3 sector grid with per-cell clearance % and risk tinting.
    - Artificial horizon & simulated flight telemetry banner (`SPEED`, `ALTITUDE`, `RISK`, `COMMAND`).
    - Color-coded bounding boxes labeled `CLASS | XXm | RISK` (e.g., `POWER LINE | 16m | CRITICAL`).
    - Directional escape arrow / reticle pointing toward the recommended escape vector (`Yaw Left`, `Yaw Right`, `Climb`, `Descend`, or `STOP`/`HOVER` indicator).
    - Bottom action log ticker (`[ACTION LOG HH:MM:SS] ... Latency: XXXms`).
  - **Streamlit Interface:**
    - **Single Image Mode:** Upload `.jpg`/`.png`, view Original vs. Enhanced/Depth side-by-side (optional toggle) and live Cockpit HUD, per-object table, 3×3 grid heatmap, risk badge, command, one-line reason, and latency readout.
    - **Batch ZIP Mode:** Upload `.zip` of `.jpg`/`.png` images, process all images with progress bar + throughput (`img/s`, avg `ms/img`), preview annotated frames, download annotated outputs ZIP, and **one-click download `results.csv`**.

---

## 5. Exact Output CSV Contract (`results.csv`)

Per [`Project_Agamotto_ML_Track_Problem_Statements.pdf`](file:///C:/Users/DELL/Doombots/DoomBots/Docs/Project_Agamotto_ML_Track_Problem_Statements.pdf) (Page 13, Section 6 *The Mystic Laws*):
> Output format: Annotated images and a CSV with columns `filename`, `detections` (`class`, `confidence`, `box`, `distance`), `risk` and `command`.

To guarantee strict compatibility with automated judge scoring scripts:
- Primary required columns in exact order:
  1. `filename`: Original image filename (e.g. `img_0042.jpg`)
  2. `detections`: JSON-serialized list of dicts:
     ```json
     [{"class": "power_line", "confidence": 0.91, "box": [120, 305, 1140, 342], "distance": 16.4}]
     ```
  3. `risk`: `"Low"` | `"Medium"` | `"High"` | `"Critical"`
  4. `command`: `"Continue"` | `"Yaw Left"` | `"Yaw Right"` | `"Climb"` | `"Descend"` | `"Brake"` | `"Emergency Hover"`
- Optional auxiliary columns (if helpful for inspection, verify they don't interfere, or place after the 4 required columns): `reason`, `latency_ms`.

---

## 6. Risk Mitigation & Twist-Readiness

| Potential Failure Mode | Mitigation Built into Architecture |
| :--- | :--- |
| **Missed thin wires against bright sky** | `enhance_thin_wires()` in `preprocess.py` boosts local contrast without horizon seams; higher training resolution (`imgsz=960`/`1024`) if GPU permits. |
| **Sky bleed corrupting wire/tower depth** | Inner-bbox central crop median in `depth.py` ignores edge/corner pixels of bounding boxes. |
| **Latency > 200 ms on laptop CPU** | Both models exported to ONNX FP16/optimized ONNX Runtime and executed concurrently via `ThreadPoolExecutor`. |
| **Mid-hackathon 2:00 PM Time Stone Twist** | Clean module separation (`preprocess.py`, `detect.py`, `depth.py`, `grid.py`, `app.py`) isolates sensor/UI/rule/metric changes to a single module without touching trained weights or UI scaffolding. |
