# Vision-Based Obstacle Detection & Avoidance for Drones

**PS Code:** `ML-H1` | **Track:** Machine Learning | **Tier:** Hard (*Power of the Infinite Loop*)

---

## 1. Team Details
**Team Name:** DoomBots

| Member Name | Registration No. | Branch & Academic Year | Role / Track |
| :--- | :---: | :--- | :--- |
| Gaurav Mani Tripathi | 20253101 | B.Tech CSE, 2nd Year | Object Detection (`detect.py`, YOLO Training & ONNX) |
| Prabhat Dubey | 20253192 | B.Tech CSE, 2nd Year | EDA, Preprocessing & Monocular Depth (`preprocess.py`, `depth.py`) |
| Rajveer Singh | 20253222 | B.Tech CSE, 2nd Year | 3×3 Free-Space Grid & Avoidance Planner (`grid.py`) |
| Tanu Patel | 20253300 | B.Tech CSE, 2nd Year | Parallel Pipeline, Cockpit HUD & Streamlit UI (`pipeline.py`, `hud.py`, `app.py`) |

---

## 2. Problem Understanding & Proposed Solution
Low-altitude UAVs (< 120 m) face critical collision hazards from thin power lines, transmission towers, birds, helicopters, airplanes, and other drones. Traditional LiDAR is heavy and power-hungry, while cloud inference introduces 100–500 ms of network latency.

**Proposed Solution:**
We built an onboard-ready vision pipeline and Streamlit Cockpit HUD that processes drone camera frames (single image or batch ZIP) and outputs obstacle detections, metric distance estimates, risk ratings, and evasive flight commands:
1. **Thin-Wire Enhancement (`preprocess.py`):** Full-frame mild CLAHE + unsharp boost (`10.13 ms` on `1280×720`) to sharpen faint power lines across both sky and top-down aerial backgrounds without horizon seams.
2. **Obstacle Detection (`detect.py`):** Fine-tuned Ultralytics YOLOv11s/YOLOv8s detector across 6 hazard classes (`power_line`, `tower`, `airplane`, `helicopter`, `drone`, `bird`).
3. **Monocular Depth & Metric Distance (`depth.py`):** Depth Anything V2 Small (ONNX) extracts an inner-bbox median depth (preventing sky bleed) and fuses it with pinhole camera geometry (`FOV ≈ 84°`) and class physical sizes to estimate distance in meters.
4. **3×3 Free-Space Grid & Avoidance (`grid.py`):** Splits the view into 9 sectors (`0%` blocked to `100%` clear), assigns a risk level (`Low`, `Medium`, `High`, `Critical`), and recommends one of 7 commands (`Continue`, `Yaw Left`, `Yaw Right`, `Climb`, `Descend`, `Brake`, `Emergency Hover`) with a one-line reason.
5. **Cockpit HUD & Batch CSV (`app.py`, `hud.py`):** Renders an interactive HUD overlay and exports `results.csv` (`filename`, `detections`, `risk`, `command`).

---

## 3. Tech Stack, Libraries, APIs & Datasets Used
- **Object Detection:** Ultralytics (`YOLOv11s` / `YOLOv8s`), ONNX Runtime
- **Monocular Depth:** Depth Anything V2 Small (`onnx-community/depth-anything-v2-small`), ONNX Runtime
- **Vision & Math:** OpenCV (`cv2`), NumPy
- **UI & Visualization:** Streamlit, Matplotlib
- **Dataset:** `ML-H1_obstacles` (`3,066` train images, `540` val images across 6 classes in YOLO format; `1024×1024` and `1280×720` resolutions)

---

## 4. ML Track: Model Approach, Features & Validation Score
- **Preprocessing & EDA (`eda/`, `preprocess.py`):**
  - Audited all `3,066` train and `540` val image-label pairs (`0` corrupt/missing/out-of-bounds).
  - Identified small-object challenge: `drone` (`0.30%` median area) and `bird` (`0.86%` median area); `tower` tall aspect ratio (`0.26`).
  - Full-frame `enhance_thin_wires()` runs in `10.13 ms` on `1280×720`.
- **Detector (`detect.py`):**
  - Model: `[TBD: YOLOv11s / YOLOv8s, imgsz=640/960]`
  - Validation `mAP@0.5` (Overall): `[TBD]`
  - Per-Class `mAP@0.5`: `power_line: [TBD]`, `tower: [TBD]`, `airplane: [TBD]`, `helicopter: [TBD]`, `drone: [TBD]`, `bird: [TBD]`
- **Depth & Distance Calibration (`depth.py`, `eval_depth.py`):**
  - ONNX Runtime `DepthEstimator` (`input_size=518/392/266`), central 45% inner-bbox median depth + pinhole geometric fusion.
  - Verified on `val` ground-truth boxes (`34` boxes across `10` images): monotonic negative correlation (`r = -0.566`) between relative inverse depth and estimated meter distance.

---

## 5. Setup & Run Instructions

### 1. Clone & Create Virtual Environment
```powershell
git clone https://github.com/<your-org-or-user>/DoomBots.git
cd DoomBots
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Download / Place Model Weights
Place the trained YOLO weights and Depth Anything V2 Small ONNX model in `models/`:
- `models/yolo_mlh1.onnx` (or `models/best.pt`)
- `models/depth_v2_small.onnx` (from `onnx-community/depth-anything-v2-small` on Hugging Face):
```powershell
mkdir models
python -c "from huggingface_hub import hf_hub_download; import shutil; p = hf_hub_download('onnx-community/depth-anything-v2-small', 'onnx/model.onnx'); shutil.copy(p, 'models/depth_v2_small.onnx')"
```

### 3. Run the Streamlit App
```powershell
streamlit run app.py
```
Upload a single `.jpg`/`.png` image or a `.zip` batch of images, inspect the Cockpit HUD, and download `results.csv`.

---

## 6. Time Stone Twist (2:00 PM)
- **Requirement (*Moving Threats*):** Accept image pairs (frame $t$ and frame $t+1$) containing drones or birds, determine from bounding-box motion whether the object is approaching or crossing, and choose a sideways evasive maneuver away from its motion instead of simply braking when approaching fast.
- **What we built:**
  - `analyze_frame_pair()` in [`grid.py`](grid.py): Greedily matches detections between frame $t$ and $t+1$, computes center displacement (`dx`, `dy`), bounding-box area growth (`area_change_pct`), and distance drop (`dist_t - dist_t+1`) to classify threats as `Approaching Fast`, `Approaching`, `Crossing Left`, `Crossing Right`, or `Stationary / Receding`. Overrides braking with a sideways evasion (`Yaw Left` or `Yaw Right` opposite to the threat's lateral motion vector or frame side) when a moving threat is approaching fast.
  - `run_pair()` & `run_pair_batch()` in [`pipeline.py`](pipeline.py): Processes single frame pairs and batched pair archives while outputting standard `results.csv` columns.
  - Motion vector overlay in [`hud.py`](hud.py): Renders frame $t$ ghost boxes, $t \to t+1$ motion arrows, and box-growth tags on frame $t+1$.
  - **Moving Threats (Frame Pair $t \to t+1$)** tab in [`app.py`](app.py): Supports uploading a single $(t, t+1)$ image pair or a ZIP of pairs (subfolders or sorted consecutive frames), displaying kinematics tables, pair HUDs, and `results.csv` export.
- **How to use it:** Open `streamlit run app.py` (or `.\run_app.ps1`), switch to the **Moving Threats (Frame Pair t → t+1)** tab, and upload either Frame $t$ + Frame $t+1$ or a `.zip` containing pairs.

---

## 7. Pre-Trained Models, External Resources & Credits
- **Ultralytics YOLOv11 / YOLOv8:** Pre-trained COCO detection weights fine-tuned on `ML-H1_obstacles` — [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Depth Anything V2 Small:** Pre-trained monocular depth model — [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) & ONNX export from [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small)
- **Dataset:** `ML-H1_obstacles.zip` provided by Aeroverse · Aero Club, MNNIT Allahabad (Project Agamotto Round 2)

---

## 8. Deployed Link, Known Limitations & Future Improvements
- **Deployed Link:** Local workstation deployment (`streamlit run app.py`)
- **Known Limitations:**
  - Monocular metric distance relies on typical class physical sizes and assumed camera FOV (`~84°`), so unusually sized objects or extreme focal lengths may introduce scale drift.
  - CPU-only ONNX execution for `DepthEstimator` is slower than GPU (`~464 ms` at `266×266` on CPU vs. `< 25 ms` on GPU).
- **Future Improvements:**
  - INT8/FP16 quantization for Depth Anything V2 Small on CPU/edge devices.
  - Temporal smoothing across consecutive video frames (Kalman filter on `distance_m` and command hysteresis).
